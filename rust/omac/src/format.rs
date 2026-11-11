//! Entry header, channel lengths and block index (spec section 3).

use crate::Error;

pub const MAGIC: &[u8; 4] = b"OMAC";
/// Written by the encoder. Version 1 entries (single-predictor payloads, no
/// reference channels) are still decoded.
pub const VERSION: u16 = 2;
pub const VERSION_V1: u16 = 1;

/// A sub-block of at least this many frames may be split in two (spec 5.4).
pub const MIN_SPLIT: usize = 32;
pub const MAX_TREE_DEPTH: u32 = 8;
pub const MAX_REF_TAPS: usize = 16;
/// Width of the signed reference delay field, in frames.
pub const REF_DELAY_BITS: u32 = 9;
/// Longest chain of reference channels (a channel whose reference has a
/// reference, and so on).
pub const MAX_REF_DEPTH: u32 = 8;

pub const FIXED_HEADER_SIZE: usize = 40;
pub const FLAG_PADDED: u16 = 1;
/// Stream layout (spec 3.6): blocks are framed and the index is a trailer.
pub const FLAG_STREAM: u16 = 2;
/// Bytes of the frame header before each block of a stream-layout entry.
pub const FRAME_HEAD: usize = 14;
pub const FRAME_SYNC: [u8; 2] = [0xff, 0x4d];
pub const TRAILER_MAGIC: &[u8; 4] = b"OMtr";
pub const END_MAGIC: &[u8; 4] = b"OMen";

pub const MIN_BLOCK: u32 = 16;
pub const MAX_BLOCK: u32 = 65536;
pub const MIN_BPS: u32 = 4;
pub const MAX_BPS: u32 = 32;

pub const TYPE_CONSTANT: u64 = 0;
pub const TYPE_VERBATIM: u64 = 1;
pub const TYPE_FIXED: u64 = 2;
pub const TYPE_LPC: u64 = 3;
pub const MAX_FIXED_ORDER: usize = 4;
pub const MAX_LPC_ORDER: usize = 32;
pub const MAX_PREC: u32 = 15;
pub const MAX_PARTITION_ORDER: u32 = 15;
pub const RICE_ESCAPE: u32 = 31;

/// How the coded integers map to samples (header byte 11, spec 3.4).
pub const FORMAT_INT: u8 = 0;
/// 32-bit float samples that are all `integer * 2^-float_exp`.
pub const FORMAT_FLOAT_SCALED: u8 = 1;
/// 32-bit float samples as their bit patterns, sign-folded (bps = 32).
pub const FORMAT_FLOAT_BITS: u8 = 2;
/// Largest `float_exp`: the exponent of the smallest subnormal.
pub const MAX_FLOAT_EXP: u8 = 149;

/// Largest metadata area between the block index and block 0.
pub const MAX_METADATA: u64 = 1 << 26;

/// The fields of the 40-byte fixed header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    pub version: u16,
    pub flags: u16,
    pub channels: u32,
    pub bits_per_sample: u32,
    pub sample_rate: u32,
    pub block_size: u32,
    pub num_blocks: u32,
    pub num_frames: u64,
    /// `FORMAT_INT`, `FORMAT_FLOAT_SCALED` or `FORMAT_FLOAT_BITS`.
    pub sample_format: u8,
    /// For `FORMAT_FLOAT_SCALED`: samples are `integer * 2^-float_exp`.
    pub float_exp: u8,
}

impl StreamInfo {
    pub fn new(
        channels: u32,
        bits_per_sample: u32,
        sample_rate: u32,
        block_size: u32,
        num_frames: u64,
    ) -> Result<Self, Error> {
        let num_blocks = num_frames.div_ceil(block_size.max(1) as u64);
        let info = StreamInfo {
            version: VERSION,
            flags: 0,
            channels,
            bits_per_sample,
            sample_rate,
            block_size,
            num_blocks: u32::try_from(num_blocks)
                .map_err(|_| Error::Invalid("more than 2^32 - 1 blocks".into()))?,
            num_frames,
            sample_format: FORMAT_INT,
            float_exp: 0,
        };
        info.validate()?;
        Ok(info)
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.flags & !(FLAG_PADDED | FLAG_STREAM) != 0 {
            return Err(Error::Invalid(format!("unknown flags {:#x}", self.flags)));
        }
        if self.flags & FLAG_STREAM != 0 && (self.version == VERSION_V1 || self.flags & FLAG_PADDED != 0) {
            return Err(Error::Invalid("invalid flags for a stream-layout entry".into()));
        }
        if !(1..=65535).contains(&self.channels) {
            return Err(Error::Invalid(format!("channels {} not in 1..65535", self.channels)));
        }
        if !(MIN_BPS..=MAX_BPS).contains(&self.bits_per_sample) {
            return Err(Error::Invalid(format!(
                "bits_per_sample {} not in {MIN_BPS}..{MAX_BPS}",
                self.bits_per_sample
            )));
        }
        if self.sample_rate == 0 {
            return Err(Error::Invalid("sample_rate is 0".into()));
        }
        if !(MIN_BLOCK..=MAX_BLOCK).contains(&self.block_size) {
            return Err(Error::Invalid(format!(
                "block_size {} not in {MIN_BLOCK}..{MAX_BLOCK}",
                self.block_size
            )));
        }
        match self.sample_format {
            FORMAT_INT if self.float_exp == 0 => {}
            FORMAT_FLOAT_SCALED if self.float_exp <= MAX_FLOAT_EXP && self.version != VERSION_V1 => {}
            FORMAT_FLOAT_BITS if self.float_exp == 0 && self.bits_per_sample == 32 && self.version != VERSION_V1 => {}
            _ => return Err(Error::Invalid("invalid sample format fields".into())),
        }
        if self.num_frames.div_ceil(self.block_size as u64) != self.num_blocks as u64 {
            return Err(Error::Invalid("num_blocks does not match num_frames".into()));
        }
        Ok(())
    }

    /// Frames in block `k`.
    pub fn block_frames(&self, k: u64) -> usize {
        let b = self.block_size as u64;
        (self.num_frames - k * b).min(b) as usize
    }

    /// Whether the entry is in the stream layout (spec 3.6).
    pub fn is_stream(&self) -> bool {
        self.flags & FLAG_STREAM != 0
    }

    /// Bytes between a block's offset and its CRC: the frame header of the
    /// stream layout, nothing otherwise.
    pub fn block_prefix(&self) -> usize {
        if self.is_stream() { FRAME_HEAD } else { 0 }
    }

    /// Offset of `block_offset[0]` in the entry.
    pub fn index_offset(&self) -> usize {
        FIXED_HEADER_SIZE + 8 * self.channels as usize
    }

    /// Size of everything before block 0.
    pub fn header_size(&self) -> usize {
        self.index_offset() + 8 * (self.num_blocks as usize + 1)
    }

    pub fn to_bytes(&self) -> [u8; FIXED_HEADER_SIZE] {
        let mut h = [0u8; FIXED_HEADER_SIZE];
        h[0..4].copy_from_slice(MAGIC);
        h[4..6].copy_from_slice(&self.version.to_le_bytes());
        h[6..8].copy_from_slice(&self.flags.to_le_bytes());
        h[8..10].copy_from_slice(&(self.channels as u16).to_le_bytes());
        h[10] = self.bits_per_sample as u8;
        h[11] = self.sample_format;
        h[36] = self.float_exp;
        h[12..16].copy_from_slice(&self.sample_rate.to_le_bytes());
        h[16..20].copy_from_slice(&self.block_size.to_le_bytes());
        h[20..24].copy_from_slice(&self.num_blocks.to_le_bytes());
        h[24..32].copy_from_slice(&self.num_frames.to_le_bytes());
        h
    }

    /// Parse and validate the fixed header (does not check `header_crc`).
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        if data.len() < FIXED_HEADER_SIZE {
            return Err(Error::Truncated);
        }
        if &data[0..4] != MAGIC {
            return Err(Error::Invalid("not an OMAC entry (bad magic)".into()));
        }
        let version = u16::from_le_bytes([data[4], data[5]]);
        if version != VERSION && version != VERSION_V1 {
            return Err(Error::Invalid(format!("unsupported OMAC version {version}")));
        }
        if data[37..40] != [0, 0, 0] {
            return Err(Error::Invalid("reserved header bytes are not zero".into()));
        }
        let info = StreamInfo {
            version,
            flags: u16::from_le_bytes([data[6], data[7]]),
            channels: u16::from_le_bytes([data[8], data[9]]) as u32,
            bits_per_sample: data[10] as u32,
            sample_rate: u32::from_le_bytes(data[12..16].try_into().unwrap()),
            block_size: u32::from_le_bytes(data[16..20].try_into().unwrap()),
            num_blocks: u32::from_le_bytes(data[20..24].try_into().unwrap()),
            num_frames: u64::from_le_bytes(data[24..32].try_into().unwrap()),
            sample_format: data[11],
            float_exp: data[36],
        };
        info.validate()?;
        Ok(info)
    }
}

/// Header CRC over bytes `[0, 32)` and `[40, header_size)` of the entry.
pub fn header_crc(fixed: &[u8], tables: &[u8]) -> u32 {
    let c = crc32c::crc32c(&fixed[..32]);
    crc32c::crc32c_append(c, tables)
}

/// Full header: fixed fields, channel lengths and block index.
#[derive(Clone, Debug)]
pub struct Header {
    pub info: StreamInfo,
    pub valid_frames: Vec<u64>,
    pub block_offsets: Vec<u64>,
    /// Tags (spec 3.5), in file order.
    pub tags: Vec<(String, String)>,
    /// MD5 of the audio (spec 6), when the entry carries one.
    pub md5: Option<[u8; 16]>,
}

impl Header {
    /// Parse everything before block 0 and check `header_crc`.
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let info = StreamInfo::parse(data)?;
        if info.is_stream() {
            return crate::stream::parse_header(data);
        }
        let hs = info.header_size();
        if data.len() < hs {
            return Err(Error::Truncated);
        }
        // Block 0 follows the index, after an optional metadata area that the
        // header CRC covers too.
        let io = info.index_offset();
        let first = u64::from_le_bytes(data[io..io + 8].try_into().unwrap());
        let meta_ok = first >= hs as u64 && first - hs as u64 <= MAX_METADATA && (first == hs as u64 || info.version != VERSION_V1);
        if !meta_ok {
            return Err(Error::Invalid("block_offset[0] does not follow the header".into()));
        }
        let first = first as usize;
        if data.len() < first {
            return Err(Error::Truncated);
        }
        let stored = u32::from_le_bytes(data[32..36].try_into().unwrap());
        if header_crc(&data[..FIXED_HEADER_SIZE], &data[FIXED_HEADER_SIZE..first]) != stored {
            return Err(Error::Corrupt("header CRC mismatch"));
        }
        let (tags, md5) = parse_metadata(&data[hs..first])?;
        let u64s = |lo: usize, n: usize| -> Vec<u64> {
            (0..n)
                .map(|i| u64::from_le_bytes(data[lo + 8 * i..lo + 8 * i + 8].try_into().unwrap()))
                .collect()
        };
        let c = info.channels as usize;
        let valid_frames = u64s(FIXED_HEADER_SIZE, c);
        let block_offsets = u64s(info.index_offset(), info.num_blocks as usize + 1);
        if valid_frames.iter().any(|&v| v > info.num_frames) {
            return Err(Error::Invalid("valid_frames exceeds num_frames".into()));
        }
        let padded = valid_frames.iter().any(|&v| v < info.num_frames);
        if padded != (info.flags & FLAG_PADDED != 0) {
            return Err(Error::Invalid("PADDED flag does not match valid_frames".into()));
        }
        let min_block = 4 + 5 * c as u64; // crc, sizes, >= 1 byte per payload
        // checked: a corrupt offset near u64::MAX must not wrap around.
        if block_offsets.windows(2).any(|w| w[0].checked_add(min_block).is_none_or(|m| w[1] < m)) {
            return Err(Error::Invalid("block offsets not increasing".into()));
        }
        Ok(Header { info, valid_frames, block_offsets, tags, md5 })
    }
}

/// Metadata chunks (spec 3.5): `type[4] length[u32] data`, back to back.
/// Unknown types are skipped.
pub fn parse_metadata(mut data: &[u8]) -> Result<(Vec<(String, String)>, Option<[u8; 16]>), Error> {
    let mut tags = Vec::new();
    let mut md5 = None;
    let bad = || Error::Corrupt("malformed metadata");
    while !data.is_empty() {
        if data.len() < 8 {
            return Err(bad());
        }
        let len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let body = data.get(8..8 + len).ok_or_else(bad)?;
        match &data[..4] {
            b"MD5 " => md5 = Some(<[u8; 16]>::try_from(body).map_err(|_| bad())?),
            b"TAGS" => {
                let mut b = body;
                let take = |n: usize, b: &mut &[u8]| -> Result<Vec<u8>, Error> {
                    let (head, rest) = b.split_at_checked(n).ok_or_else(bad)?;
                    *b = rest;
                    Ok(head.to_vec())
                };
                let count = u32::from_le_bytes(take(4, &mut b)?.try_into().unwrap());
                for _ in 0..count {
                    let klen = u16::from_le_bytes(take(2, &mut b)?.try_into().unwrap()) as usize;
                    let key = String::from_utf8(take(klen, &mut b)?).map_err(|_| bad())?;
                    let vlen = u32::from_le_bytes(take(4, &mut b)?.try_into().unwrap()) as usize;
                    let value = String::from_utf8(take(vlen, &mut b)?).map_err(|_| bad())?;
                    tags.push((key, value));
                }
                if !b.is_empty() {
                    return Err(bad());
                }
            }
            _ => {}
        }
        data = &data[8 + len..];
    }
    Ok((tags, md5))
}

/// The metadata area for the given tags and checksum.
pub fn write_metadata(tags: &[(String, String)], md5: Option<[u8; 16]>) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    if !tags.is_empty() {
        let mut body = (tags.len() as u32).to_le_bytes().to_vec();
        for (k, v) in tags {
            let klen = u16::try_from(k.len()).map_err(|_| Error::Invalid("tag key longer than 65535 bytes".into()))?;
            let vlen = u32::try_from(v.len()).map_err(|_| Error::Invalid("tag value too long".into()))?;
            body.extend_from_slice(&klen.to_le_bytes());
            body.extend_from_slice(k.as_bytes());
            body.extend_from_slice(&vlen.to_le_bytes());
            body.extend_from_slice(v.as_bytes());
        }
        out.extend_from_slice(b"TAGS");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
    }
    if let Some(d) = md5 {
        out.extend_from_slice(b"MD5 ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&d);
    }
    if out.len() as u64 > MAX_METADATA {
        return Err(Error::Invalid("metadata larger than 64 MiB".into()));
    }
    Ok(out)
}
