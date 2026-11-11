//! The stream layout (spec 3.6): an entry that can be written without
//! knowing its length and read without seeking.
//!
//! ```text
//! fixed header (40 bytes, flag STREAM, num_frames = num_blocks = 0)
//! meta_len: u32, metadata chunks
//! frame 0: frame header (14 bytes), block 0
//! frame 1: ...
//! trailer: "OMtr", num_frames, num_blocks, block index, chunks, CRC, size, "OMen"
//! ```
//!
//! Blocks are the blocks of the indexed layout, bit for bit, so the two
//! layouts convert into each other without recoding. A reader with random
//! access finds the trailer from the end of the entry and seeks as in the
//! indexed layout; a reader without it decodes frame by frame, and
//! resynchronizes on the frame headers after damage.

use crate::container::{chunks, push_padding, CHUNK_MD5, CHUNK_PAD};
use crate::decode::decode_range;
use crate::encode::{encode_planned, encode_with, EncoderConfig, Extras, Plan};
use crate::format::*;
use crate::md5::Md5;
use crate::Error;

/// Bytes of the head before the metadata chunks.
const HEAD: usize = FIXED_HEADER_SIZE + 4;
/// The longest run of lost blocks that is filled with silence. A frame
/// whose number is further ahead than this is taken for damage, not for a
/// gap: a corrupt number must not turn into hours of silence.
pub const MAX_GAP_BLOCKS: u32 = 4096;
/// And the most samples of silence the push decoder will make for one gap.
const MAX_GAP_SAMPLES: u64 = 1 << 24;
/// Trailer bytes besides the index and its chunks.
const TRAILER_FIXED: usize = 4 + 8 + 4 + 4 + 4 + 4 + 4;

fn u32_at(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

fn u64_at(d: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(d[at..at + 8].try_into().unwrap())
}

/// The 14-byte frame header: sync, check, block size, block number, frames - 1.
fn frame_header(size: u32, number: u32, frames: u32) -> [u8; FRAME_HEAD] {
    let mut h = [0u8; FRAME_HEAD];
    h[..2].copy_from_slice(&FRAME_SYNC);
    h[4..8].copy_from_slice(&size.to_le_bytes());
    h[8..12].copy_from_slice(&number.to_le_bytes());
    h[12..14].copy_from_slice(&((frames - 1) as u16).to_le_bytes());
    let check = crc32c::crc32c(&h[4..]) as u16;
    h[2..4].copy_from_slice(&check.to_le_bytes());
    h
}

struct Frame {
    size: usize,
    number: u32,
    frames: u32,
}

/// The frame header at the start of `d`, if its sync and check hold and its
/// fields are possible. None also when fewer than 14 bytes are there.
fn frame_at(d: &[u8], info: &StreamInfo) -> Option<Frame> {
    if d.len() < FRAME_HEAD || d[..2] != FRAME_SYNC {
        return None;
    }
    if crc32c::crc32c(&d[4..FRAME_HEAD]) as u16 != u16::from_le_bytes([d[2], d[3]]) {
        return None;
    }
    let f = Frame {
        size: u32_at(d, 4) as usize,
        number: u32_at(d, 8),
        frames: u16::from_le_bytes([d[12], d[13]]) as u32 + 1,
    };
    // crc, size table, at least a byte per payload; and no payload is much
    // larger than its samples stored verbatim.
    let c = info.channels as usize;
    let min = 4 + 5 * c;
    let max = 4 + c * (4 + 64 + f.frames as usize * 5);
    (f.frames <= info.block_size && f.size >= min && f.size <= max).then_some(f)
}

/// Whether the block in `body` (CRC first) is intact.
fn block_ok(body: &[u8]) -> bool {
    body.len() >= 4 && crc32c::crc32c(&body[4..]) == u32_at(body, 0)
}

/// The fixed header of a stream entry and the end of its head.
fn parse_head(data: &[u8]) -> Result<(StreamInfo, usize), Error> {
    let info = StreamInfo::parse(data)?;
    if !info.is_stream() {
        return Err(Error::Invalid("not a stream-layout entry".into()));
    }
    if info.num_frames != 0 {
        return Err(Error::Invalid("a stream head must leave num_frames 0".into()));
    }
    if data.len() < HEAD {
        return Err(Error::Truncated);
    }
    let meta = u32_at(data, FIXED_HEADER_SIZE) as u64;
    if meta > MAX_METADATA {
        return Err(Error::Invalid("metadata larger than 64 MiB".into()));
    }
    let end = HEAD + meta as usize;
    if data.len() < end {
        return Err(Error::Truncated);
    }
    if header_crc(&data[..FIXED_HEADER_SIZE], &data[FIXED_HEADER_SIZE..end]) != u32_at(data, 32) {
        return Err(Error::Corrupt("header CRC mismatch"));
    }
    Ok((info, end))
}

/// `[lo, hi)` of the metadata chunks in the head.
pub(crate) fn head_area(data: &[u8]) -> Result<(usize, usize), Error> {
    let (_, end) = parse_head(data)?;
    Ok((HEAD, end))
}

struct Trailer {
    start: usize,
    num_frames: u64,
    offsets: Vec<u64>,
    chunks_at: (usize, usize),
}

/// The trailer at the end of `data`, if there is a valid one.
fn parse_trailer(data: &[u8], info: &StreamInfo, body_start: usize) -> Option<Trailer> {
    let n = data.len();
    if n < body_start + TRAILER_FIXED || &data[n - 4..] != END_MAGIC {
        return None;
    }
    let size = u32_at(data, n - 8) as usize;
    if size < TRAILER_FIXED || size > n - body_start {
        return None;
    }
    let start = n - size;
    let t = &data[start..];
    if &t[..4] != TRAILER_MAGIC || crc32c::crc32c(&t[..size - 12]) != u32_at(t, size - 12) {
        return None;
    }
    let num_frames = u64_at(t, 4);
    let nb = u32_at(t, 12) as usize;
    if num_frames.div_ceil(info.block_size as u64) != nb as u64 {
        return None;
    }
    let index_end = 16usize.checked_add(8usize.checked_mul(nb + 1)?)?;
    if index_end + 4 > size - 12 {
        return None;
    }
    let offsets: Vec<u64> = (0..=nb).map(|k| u64_at(t, 16 + 8 * k)).collect();
    let min = (FRAME_HEAD + 4 + 5 * info.channels as usize) as u64;
    if offsets[0] != body_start as u64
        || offsets[nb] != start as u64
        || offsets.windows(2).any(|w| w[0].checked_add(min).is_none_or(|m| w[1] < m))
    {
        return None;
    }
    let meta = u32_at(t, index_end) as usize;
    if index_end + 4 + meta != size - 12 {
        return None;
    }
    Some(Trailer { start, num_frames, offsets, chunks_at: (start + index_end + 4, start + size - 12) })
}

/// What a walk over the frames of a stream found.
struct Scan {
    /// Offset of the frame header of every block that is there, by block number.
    blocks: Vec<(u32, usize, usize, u32)>, // number, offset, end, frames
    /// Where the last intact frame ends.
    end: usize,
    /// Whether every byte up to `end` belonged to a frame in sequence.
    clean: bool,
}

/// Walk the frames from `at`. With `resync`, damage is skipped by searching
/// for the next frame whose header and block CRC hold; without it the walk
/// stops at the first byte that is not an intact frame.
fn scan(data: &[u8], info: &StreamInfo, mut at: usize, stop: usize, resync: bool) -> Scan {
    let mut out = Scan { blocks: Vec::new(), end: at, clean: true };
    let mut next = 0u32;
    while at < stop {
        let good = frame_at(&data[at..stop], info).and_then(|f| {
            let end = at.checked_add(FRAME_HEAD + f.size)?;
            let in_reach = f.number >= next && f.number - next <= MAX_GAP_BLOCKS;
            (end <= stop && in_reach && block_ok(&data[at + FRAME_HEAD..end])).then_some((f, end))
        });
        match good {
            Some((f, end)) => {
                if f.number != next {
                    out.clean = false;
                }
                out.blocks.push((f.number, at, end, f.frames));
                next = f.number.saturating_add(1);
                at = end;
                out.end = end;
            }
            None if resync => {
                out.clean = false;
                // The next place a frame could start.
                at = match data[at + 1..stop].windows(2).position(|w| w == FRAME_SYNC) {
                    Some(p) => at + 1 + p,
                    None => stop,
                };
            }
            None => break,
        }
    }
    out
}

fn collect_meta(area: &[u8], tags: &mut Vec<(String, String)>, md5: &mut Option<[u8; 16]>) -> Result<(), Error> {
    let (t, m) = parse_metadata(area)?;
    tags.extend(t);
    if m.is_some() {
        *md5 = m;
    }
    Ok(())
}

/// The header of a stream-layout entry, from its trailer or, when it has
/// none (still being written, or cut short), from walking its frames.
/// `info` has `num_frames` and `num_blocks` filled in; `block_offsets[k]` is
/// where the frame of block `k` starts and the last one is where the frames
/// end.
pub(crate) fn parse_header(data: &[u8]) -> Result<Header, Error> {
    let (mut info, body) = parse_head(data)?;
    let mut tags = Vec::new();
    let mut md5 = None;
    collect_meta(&data[HEAD..body], &mut tags, &mut md5)?;
    let offsets;
    if let Some(t) = parse_trailer(data, &info, body) {
        collect_meta(&data[t.chunks_at.0..t.chunks_at.1], &mut tags, &mut md5)?;
        info.num_frames = t.num_frames;
        offsets = t.offsets;
    } else {
        let s = scan(data, &info, body, data.len(), false);
        if !s.clean {
            return Err(Error::Corrupt("stream has missing blocks; recover() salvages it"));
        }
        // Only the last block may be short, and what follows the frames may
        // only be the start of a frame that was never finished.
        let b = info.block_size;
        if s.blocks.iter().rev().skip(1).any(|f| f.3 != b) {
            return Err(Error::Corrupt("short block inside a stream"));
        }
        let rest = &data[s.end..];
        if rest.len() >= FRAME_HEAD && frame_at(rest, &info).is_none_or(|f| rest.len() >= FRAME_HEAD + f.size) {
            return Err(Error::Corrupt("stream is damaged; recover() salvages it"));
        }
        info.num_frames = s.blocks.iter().map(|f| f.3 as u64).sum();
        offsets = s.blocks.iter().map(|f| f.1 as u64).chain([s.end as u64]).collect();
        md5 = None; // a checksum in the head cannot describe an unfinished stream
    }
    info.num_blocks = (offsets.len() - 1) as u32;
    info.validate()?;
    Ok(Header { info, valid_frames: vec![info.num_frames; info.channels as usize], block_offsets: offsets, tags, md5 })
}

/// After the head of `out` changed size by `delta`: move the trailer's offsets.
pub(crate) fn shift_trailer(out: &mut [u8], delta: i64) -> Result<(), Error> {
    let n = out.len();
    if n < 8 || &out[n - 4..] != END_MAGIC {
        return Ok(()); // no trailer: nothing holds an offset
    }
    let size = u32_at(out, n - 8) as usize;
    let start = n.checked_sub(size).ok_or(Error::Corrupt("bad trailer"))?;
    let nb = u32_at(out, start + 12) as usize;
    for k in 0..=nb {
        let at = start + 16 + 8 * k;
        let v = (u64_at(out, at) as i64 + delta) as u64;
        out[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    let crc = crc32c::crc32c(&out[start..n - 12]);
    out[n - 12..n - 8].copy_from_slice(&crc.to_le_bytes());
    Ok(())
}

/// See `container::fix_crcs`.
pub(crate) fn fix_crcs(d: &mut [u8]) {
    if StreamInfo::parse(d).is_err() || d.len() < HEAD {
        return;
    }
    let end = HEAD.saturating_add(u32_at(d, FIXED_HEADER_SIZE) as usize);
    if end > d.len() {
        return;
    }
    let crc = header_crc(&d[..FIXED_HEADER_SIZE], &d[FIXED_HEADER_SIZE..end]);
    d[32..36].copy_from_slice(&crc.to_le_bytes());
    let mut at = end;
    while at + FRAME_HEAD <= d.len() && d[at..at + 2] == FRAME_SYNC {
        let check = crc32c::crc32c(&d[at + 4..at + FRAME_HEAD]) as u16;
        d[at + 2..at + 4].copy_from_slice(&check.to_le_bytes());
        let Some(z) = (at + FRAME_HEAD).checked_add(u32_at(d, at + 4) as usize) else { return };
        if z > d.len() || z < at + FRAME_HEAD + 4 {
            return;
        }
        let c = crc32c::crc32c(&d[at + FRAME_HEAD + 4..z]);
        d[at + FRAME_HEAD..at + FRAME_HEAD + 4].copy_from_slice(&c.to_le_bytes());
        at = z;
    }
    let n = d.len();
    if n >= at + TRAILER_FIXED && &d[n - 4..] == END_MAGIC {
        let size = u32_at(d, n - 8) as usize;
        if size >= TRAILER_FIXED && size <= n {
            let crc = crc32c::crc32c(&d[n - size..n - 12]);
            d[n - 12..n - 8].copy_from_slice(&crc.to_le_bytes());
        }
    }
}

// --------------------------------------------------------------------------
// Encoder
// --------------------------------------------------------------------------

/// Writes a stream-layout entry piece by piece.
///
/// `head()` gives the bytes that open the entry; each `push` returns the
/// frames that became complete; `finish` returns the last frames and the
/// trailer. The concatenation is the entry. Blocks are coded as the indexed
/// encoder codes them; inter-channel references are chosen per group of
/// `group_blocks` blocks, which is also how much audio is held back.
pub struct StreamEncoder {
    channels: usize,
    sample_rate: u32,
    bits: u32,
    float: bool,
    cfg: EncoderConfig,
    group_frames: usize,
    buf: Vec<i32>,
    head: Vec<u8>,
    offset: u64,
    offsets: Vec<u64>,
    frames: u64,
    md5: Option<Md5>,
    /// Which channels look for a reference, and where: probed on one group
    /// and kept for `REPROBE_GROUPS`, since probing costs several times what
    /// coding the probed blocks does.
    plan: Plan,
    /// Blocks coded with the current plan.
    plan_age: usize,
    /// Frames the group that makes a plan must hold.
    probe_frames: usize,
}

/// Blocks coded with one reference plan before the encoder probes again.
const REPROBE_BLOCKS: usize = 1024;
/// Blocks a plan is made from (the indexed encoder probes as many).
const PROBE_BLOCKS: usize = 8;
/// Samples held back by default: small enough to stay in the cache between
/// arriving and being coded, which is worth more than 10% of encoding speed
/// on multichannel audio.
const GROUP_SAMPLES: usize = 1 << 17;

impl StreamEncoder {
    /// An encoder of integer samples of `bits_per_sample` bits.
    pub fn new(
        channels: usize,
        sample_rate: u32,
        bits_per_sample: u32,
        cfg: &EncoderConfig,
        tags: &[(String, String)],
        padding: u32,
    ) -> Result<Self, Error> {
        Self::build(channels, sample_rate, bits_per_sample, false, cfg, tags, padding)
    }

    /// An encoder of 32-bit float samples (`push_f32`). A stream cannot know
    /// in advance whether its samples are scaled integers, so they are coded
    /// as bit patterns (spec 3.4); `to_indexed` does not change that.
    pub fn new_f32(
        channels: usize,
        sample_rate: u32,
        cfg: &EncoderConfig,
        tags: &[(String, String)],
        padding: u32,
    ) -> Result<Self, Error> {
        Self::build(channels, sample_rate, 32, true, cfg, tags, padding)
    }

    fn build(
        channels: usize,
        sample_rate: u32,
        bits: u32,
        float: bool,
        cfg: &EncoderConfig,
        tags: &[(String, String)],
        padding: u32,
    ) -> Result<Self, Error> {
        let mut info = StreamInfo::new(channels as u32, bits, sample_rate, cfg.block_size, 0)?;
        info.flags = FLAG_STREAM;
        if float {
            info.sample_format = FORMAT_FLOAT_BITS;
        }
        info.validate()?;
        let mut meta = write_metadata(tags, None)?;
        push_padding(&mut meta, padding as usize);
        if meta.len() as u64 > MAX_METADATA {
            return Err(Error::Invalid("metadata larger than 64 MiB".into()));
        }
        let mut head = info.to_bytes().to_vec();
        head.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        head.extend_from_slice(&meta);
        let crc = header_crc(&head[..FIXED_HEADER_SIZE], &head[FIXED_HEADER_SIZE..]);
        head[32..36].copy_from_slice(&crc.to_le_bytes());
        Ok(StreamEncoder {
            channels,
            sample_rate,
            bits,
            float,
            cfg: EncoderConfig { md5: false, ..cfg.clone() },
            group_frames: (GROUP_SAMPLES / (cfg.block_size as usize * channels)).clamp(1, 32) * cfg.block_size as usize,
            probe_frames: PROBE_BLOCKS * cfg.block_size as usize,
            buf: Vec::new(),
            offset: head.len() as u64,
            head,
            offsets: Vec::new(),
            frames: 0,
            md5: cfg.md5.then(Md5::default),
            plan: Plan::default(),
            plan_age: 0,
        })
    }

    /// Blocks coded together, which is how long a sample can wait before its
    /// frame comes out. By default 1 to 32 blocks (about 2^17 samples), and 8
    /// blocks whenever the encoder decides anew which channels are predicted
    /// from which (at the start and every 1024 blocks). Setting it makes
    /// every group exactly this size: 1 gives the shortest delay, at some
    /// cost in size on microphone arrays, whose references are then chosen
    /// from single blocks.
    pub fn set_group_blocks(&mut self, blocks: u32) {
        self.group_frames = blocks.max(1) as usize * self.cfg.block_size as usize;
        self.probe_frames = self.group_frames;
    }

    /// The bytes that open the entry.
    pub fn head(&self) -> &[u8] {
        &self.head
    }

    /// Add interleaved samples (a whole number of frames); returns the
    /// frames that are complete.
    pub fn push(&mut self, samples: &[i32]) -> Result<Vec<u8>, Error> {
        if self.float {
            return Err(Error::Invalid("this encoder takes float samples (push_f32)".into()));
        }
        if samples.len() % self.channels != 0 {
            return Err(Error::Invalid("samples length is not a multiple of channels".into()));
        }
        if let Some(h) = &mut self.md5 {
            h.update_samples(samples, self.bits);
        }
        self.buf.extend_from_slice(samples);
        self.drain(false)
    }

    /// `push` for an encoder made by `new_f32`.
    pub fn push_f32(&mut self, samples: &[f32]) -> Result<Vec<u8>, Error> {
        if !self.float {
            return Err(Error::Invalid("this encoder takes integer samples (push)".into()));
        }
        if samples.len() % self.channels != 0 {
            return Err(Error::Invalid("samples length is not a multiple of channels".into()));
        }
        if let Some(h) = &mut self.md5 {
            h.update_f32(samples);
        }
        self.buf.extend(samples.iter().map(|x| crate::float::fold_bits(x.to_bits() as i32)));
        self.drain(false)
    }

    fn drain(&mut self, all: bool) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        loop {
            if self.plan_age >= REPROBE_BLOCKS {
                self.plan = Plan::default();
                self.plan_age = 0;
            }
            // The group that makes the plan is as long as the probe wants.
            let frames = if self.plan_age == 0 { self.probe_frames.max(self.group_frames) } else { self.group_frames };
            let per = frames * self.channels;
            let take = if self.buf.len() >= per {
                per
            } else if all && !self.buf.is_empty() {
                self.buf.len()
            } else {
                break;
            };
            self.plan_age += take.div_ceil(self.cfg.block_size as usize * self.channels);
            let float = self.float.then_some((FORMAT_FLOAT_BITS, 0));
            let extras = Extras { float, ..Default::default() };
            let entry = encode_planned(
                &self.buf[..take], self.channels, self.sample_rate, self.bits, None, &self.cfg, &extras,
                Some(&mut self.plan),
            )?;
            let h = Header::parse(&entry)?;
            for (k, w) in h.block_offsets.windows(2).enumerate() {
                let body = &entry[w[0] as usize..w[1] as usize];
                let number = u32::try_from(self.offsets.len())
                    .map_err(|_| Error::Invalid("more than 2^32 - 1 blocks".into()))?;
                let frames = h.info.block_frames(k as u64) as u32;
                self.offsets.push(self.offset);
                out.extend_from_slice(&frame_header(body.len() as u32, number, frames));
                out.extend_from_slice(body);
                self.offset += (FRAME_HEAD + body.len()) as u64;
                self.frames += frames as u64;
            }
            self.buf.drain(..take);
        }
        Ok(out)
    }

    /// The remaining frames and the trailer. The entry is complete.
    pub fn finish(mut self) -> Result<Vec<u8>, Error> {
        let mut out = self.drain(true)?;
        let mut chunks = Vec::new();
        if let Some(h) = self.md5.take() {
            chunks = write_metadata(&[], Some(h.finish()))?;
        }
        self.offsets.push(self.offset);
        out.extend_from_slice(&trailer(self.frames, &self.offsets, &chunks));
        Ok(out)
    }
}

fn trailer(num_frames: u64, offsets: &[u64], chunks: &[u8]) -> Vec<u8> {
    let mut t = Vec::with_capacity(TRAILER_FIXED + 8 * offsets.len() + chunks.len());
    t.extend_from_slice(TRAILER_MAGIC);
    t.extend_from_slice(&num_frames.to_le_bytes());
    t.extend_from_slice(&((offsets.len() - 1) as u32).to_le_bytes());
    for o in offsets {
        t.extend_from_slice(&o.to_le_bytes());
    }
    t.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    t.extend_from_slice(chunks);
    let crc = crc32c::crc32c(&t);
    t.extend_from_slice(&crc.to_le_bytes());
    t.extend_from_slice(&((t.len() + 8) as u32).to_le_bytes());
    t.extend_from_slice(END_MAGIC);
    t
}

// --------------------------------------------------------------------------
// Conversion and recovery
// --------------------------------------------------------------------------

/// An indexed entry from its parts. `bodies` are whole blocks, CRC first.
fn assemble(mut info: StreamInfo, num_frames: u64, meta: &[u8], bodies: &[&[u8]]) -> Result<Vec<u8>, Error> {
    info.flags = 0;
    info.num_frames = num_frames;
    info.num_blocks = bodies.len() as u32;
    info.validate()?;
    let hs = info.header_size() + meta.len();
    let mut out = Vec::with_capacity(hs + bodies.iter().map(|b| b.len()).sum::<usize>());
    out.extend_from_slice(&info.to_bytes());
    for _ in 0..info.channels {
        out.extend_from_slice(&num_frames.to_le_bytes());
    }
    let mut off = hs as u64;
    out.extend_from_slice(&off.to_le_bytes());
    for b in bodies {
        off += b.len() as u64;
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(meta);
    let crc = header_crc(&out[..FIXED_HEADER_SIZE], &out[FIXED_HEADER_SIZE..]);
    out[32..36].copy_from_slice(&crc.to_le_bytes());
    for b in bodies {
        out.extend_from_slice(b);
    }
    Ok(out)
}

/// The metadata area of the indexed form: the head's chunks, then the
/// trailer's, with the padding last.
fn merged_meta(areas: &[&[u8]], keep_md5: bool) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut pad = 0;
    for area in areas {
        for (kind, body) in chunks(area)? {
            if &kind == CHUNK_PAD {
                pad += 8 + body.len();
            } else if &kind != CHUNK_MD5 || keep_md5 {
                out.extend_from_slice(&kind);
                out.extend_from_slice(&(body.len() as u32).to_le_bytes());
                out.extend_from_slice(body);
            }
        }
    }
    push_padding(&mut out, pad);
    Ok(out)
}

/// A complete stream-layout entry as an indexed one: the same blocks, tags
/// and checksum, with the index in front. Nothing is recoded.
pub fn to_indexed(data: &[u8]) -> Result<Vec<u8>, Error> {
    let (info, body) = parse_head(data)?;
    let t = parse_trailer(data, &info, body).ok_or(Error::Corrupt("stream has no trailer; recover() salvages it"))?;
    let bodies: Vec<&[u8]> =
        t.offsets.windows(2).map(|w| &data[w[0] as usize + FRAME_HEAD..w[1] as usize]).collect();
    let meta = merged_meta(&[&data[HEAD..body], &data[t.chunks_at.0..t.chunks_at.1]], true)?;
    assemble(info, t.num_frames, &meta, &bodies)
}

/// An indexed entry as a stream-layout one (for sending it over a pipe).
pub fn to_stream(data: &[u8]) -> Result<Vec<u8>, Error> {
    let h = Header::parse(data)?;
    if h.info.is_stream() {
        return Ok(data.to_vec());
    }
    if *h.block_offsets.last().unwrap() != data.len() as u64 {
        return Err(Error::Invalid("entry size does not match the block index".into()));
    }
    if h.info.version == VERSION_V1 || h.info.flags & FLAG_PADDED != 0 {
        return Err(Error::Invalid("version 1 and padded entries have no stream form".into()));
    }
    let area = &data[h.info.header_size()..h.block_offsets[0] as usize];
    let mut head_meta = Vec::new();
    let mut tail_meta = Vec::new();
    for (kind, body) in chunks(area)? {
        let to = if &kind == CHUNK_MD5 { &mut tail_meta } else { &mut head_meta };
        to.extend_from_slice(&kind);
        to.extend_from_slice(&(body.len() as u32).to_le_bytes());
        to.extend_from_slice(body);
    }
    let mut info = h.info;
    info.flags = FLAG_STREAM;
    info.num_frames = 0;
    info.num_blocks = 0;
    let mut out = info.to_bytes().to_vec();
    out.extend_from_slice(&(head_meta.len() as u32).to_le_bytes());
    out.extend_from_slice(&head_meta);
    let crc = header_crc(&out[..FIXED_HEADER_SIZE], &out[FIXED_HEADER_SIZE..]);
    out[32..36].copy_from_slice(&crc.to_le_bytes());
    let mut offsets = Vec::with_capacity(h.block_offsets.len());
    for (k, w) in h.block_offsets.windows(2).enumerate() {
        let body = &data[w[0] as usize..w[1] as usize];
        offsets.push(out.len() as u64);
        out.extend_from_slice(&frame_header(body.len() as u32, k as u32, h.info.block_frames(k as u64) as u32));
        out.extend_from_slice(body);
    }
    offsets.push(out.len() as u64);
    out.extend_from_slice(&trailer(h.info.num_frames, &offsets, &tail_meta));
    Ok(out)
}

/// What `recover` salvaged.
#[derive(Debug, Clone)]
pub struct Recovered {
    /// An indexed entry holding every block that survived.
    pub entry: Vec<u8>,
    /// Blocks found intact.
    pub blocks: u32,
    /// Blocks that were missing or damaged, replaced by silence so that the
    /// audio after them keeps its position in time.
    pub lost_blocks: u32,
    /// Whether the stream had its trailer (it was finished, if damaged).
    pub had_trailer: bool,
}

/// Salvage a stream-layout entry that was cut short or damaged: every frame
/// whose header and CRC hold is kept, found by its sync code if need be.
pub fn recover(data: &[u8]) -> Result<Recovered, Error> {
    let (info, body) = parse_head(data)?;
    let t = parse_trailer(data, &info, body);
    let stop = t.as_ref().map_or(data.len(), |t| t.start);
    let s = scan(data, &info, body, stop, true);
    let b = info.block_size;
    let c = info.channels as usize;
    // A block of silence of each size that is needed, coded once.
    let silence = |frames: u32| -> Result<Vec<u8>, Error> {
        let cfg = EncoderConfig { block_size: b, level: 0, ..Default::default() };
        let e = encode_with(&vec![0i32; frames as usize * c], c, info.sample_rate, info.bits_per_sample, None, &cfg, &Extras::default())?;
        let h = Header::parse(&e)?;
        Ok(e[h.block_offsets[0] as usize..].to_vec())
    };
    let full_silence = silence(b)?;
    let mut plan: Vec<Option<(usize, usize)>> = Vec::new(); // per block: its bytes, or silence
    let mut lost = 0u32;
    let count = s.blocks.len();
    for (i, &(number, at, end, frames)) in s.blocks.iter().enumerate() {
        while (plan.len() as u64) < number as u64 {
            plan.push(None);
            lost += 1;
        }
        // A short block is only possible at the very end.
        if frames != b && i + 1 != count {
            plan.push(None);
            lost += 1;
        } else {
            plan.push(Some((at + FRAME_HEAD, end)));
        }
    }
    let last_frames = match (s.blocks.last(), plan.last()) {
        (Some(f), Some(Some(_))) => f.3,
        _ => b,
    };
    let bodies: Vec<&[u8]> = plan.iter().map(|p| p.map_or(&full_silence[..], |(a, z)| &data[a..z])).collect();
    let num_frames = if bodies.is_empty() { 0 } else { (bodies.len() as u64 - 1) * b as u64 + last_frames as u64 };
    // The checksum only describes the audio if all of it is there.
    let complete = lost == 0 && t.as_ref().is_some_and(|t| t.num_frames == num_frames);
    let mut areas: Vec<&[u8]> = vec![&data[HEAD..body]];
    if let Some(t) = &t {
        areas.push(&data[t.chunks_at.0..t.chunks_at.1]);
    }
    let meta = merged_meta(&areas, complete)?;
    let entry = assemble(info, num_frames, &meta, &bodies)?;
    let kept = plan.iter().filter(|p| p.is_some()).count() as u32;
    Ok(Recovered { entry, blocks: kept, lost_blocks: lost, had_trailer: t.is_some() })
}

// --------------------------------------------------------------------------
// Decoder
// --------------------------------------------------------------------------

/// Decodes a stream-layout entry as its bytes arrive, without seeking.
///
/// `push` takes whatever bytes are at hand and returns the samples of the
/// blocks they completed. After damage the decoder finds the next intact
/// frame by its sync code; blocks lost in between come out as silence, so
/// that what follows keeps its position in time.
pub struct StreamDecoder {
    info: Option<StreamInfo>,
    tags: Vec<(String, String)>,
    buf: Vec<u8>,
    next: u32,
    lost: u32,
    frames: u64,
    done: bool,
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamDecoder {
    pub fn new() -> Self {
        StreamDecoder { info: None, tags: Vec::new(), buf: Vec::new(), next: 0, lost: 0, frames: 0, done: false }
    }

    /// The stream's parameters, once its head has arrived. `num_frames` is 0:
    /// a stream does not know its length.
    pub fn info(&self) -> Option<&StreamInfo> {
        self.info.as_ref()
    }

    /// The tags in the head.
    pub fn tags(&self) -> &[(String, String)] {
        &self.tags
    }

    /// Blocks replaced by silence so far.
    pub fn lost_blocks(&self) -> u32 {
        self.lost
    }

    /// Frames returned so far.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Whether the trailer has been reached.
    pub fn finished(&self) -> bool {
        self.done
    }

    /// Add bytes; returns the interleaved samples that became decodable
    /// (the coded integers; `samples_to_f32` maps those of a float stream).
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<i32>, Error> {
        let mut out = Vec::new();
        if self.done {
            return Ok(out);
        }
        self.buf.extend_from_slice(bytes);
        let mut at = 0;
        if self.info.is_none() {
            match parse_head(&self.buf) {
                Ok((info, end)) => {
                    self.tags = parse_metadata(&self.buf[HEAD..end])?.0;
                    self.info = Some(info);
                    at = end;
                }
                Err(Error::Truncated) => return Ok(out),
                Err(e) => return Err(e),
            }
        }
        let info = self.info.unwrap();
        let c = info.channels as usize;
        let b = info.block_size as usize;
        loop {
            let rest = &self.buf[at..];
            if rest.len() >= 4 && &rest[..4] == TRAILER_MAGIC {
                self.done = true;
                at = self.buf.len();
                break;
            }
            if rest.len() < FRAME_HEAD {
                break;
            }
            match frame_at(rest, &info) {
                Some(f)
                    if f.number >= self.next
                        && f.number - self.next <= MAX_GAP_BLOCKS
                        && (f.number - self.next) as u64 * b as u64 * c as u64 <= MAX_GAP_SAMPLES =>
                {
                    if rest.len() < FRAME_HEAD + f.size {
                        break; // wait for the rest of the block
                    }
                    let body = &rest[FRAME_HEAD..FRAME_HEAD + f.size];
                    let n = f.frames as usize;
                    let mut one = info;
                    one.flags = 0;
                    one.num_frames = n as u64;
                    one.num_blocks = 1;
                    let sel: Vec<usize> = (0..c).collect();
                    let start = out.len();
                    let gap = (f.number - self.next) as usize;
                    out.resize(start + (gap * b + n) * c, 0);
                    let dst = &mut out[start + gap * b * c..];
                    if decode_range(&one, body, &[0, f.size as u64], 0, &sel, 0, n as u64, true, 1, dst).is_ok() {
                        self.lost += gap as u32;
                        self.frames += (gap * b + n) as u64;
                        self.next = f.number + 1;
                        at += FRAME_HEAD + f.size;
                        continue;
                    }
                    out.truncate(start); // a false sync, or a damaged block
                }
                _ => {}
            }
            // Not a frame here: look for the next sync code.
            match rest[1..].windows(2).position(|w| w == FRAME_SYNC) {
                Some(p) => at += 1 + p,
                None => {
                    at = self.buf.len() - 1; // the last byte may start a sync
                    break;
                }
            }
        }
        self.buf.drain(..at);
        Ok(out)
    }
}
