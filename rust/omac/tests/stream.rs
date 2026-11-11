//! The stream layout, recovery, and tag editing.

use omac::format::{FORMAT_FLOAT_BITS, FRAME_HEAD};
use omac::{
    decode_all, decode_range, encode_with, recover, retag, samples_to_f32, to_indexed, to_stream, verify,
    EncoderConfig, Extras, Header, Retagged, StreamDecoder, StreamEncoder,
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Array-like audio: one wandering source, per-channel gain, delay and noise.
fn audio(frames: usize, channels: usize, rng: &mut Rng) -> Vec<i32> {
    let mut y = 0i64;
    let src: Vec<i64> = (0..frames + 8)
        .map(|_| {
            y = (y + (rng.next() % 801) as i64 - 400).clamp(-20000, 20000);
            y
        })
        .collect();
    (0..frames * channels)
        .map(|i| {
            let (f, c) = (i / channels, i % channels);
            (src[f + c] * (4 - c as i64 % 3) / 4 + (rng.next() % 7) as i64 - 3) as i32
        })
        .collect()
}

fn tags() -> Vec<(String, String)> {
    vec![("TITLE".into(), "stream ✓".into()), ("ARTIST".into(), "x".into())]
}

/// Encode `x` as a stream, pushing pieces of random size.
fn stream(x: &[i32], channels: usize, cfg: &EncoderConfig, group: u32, padding: u32, rng: &mut Rng) -> Vec<u8> {
    let mut enc = StreamEncoder::new(channels, 16000, 16, cfg, &tags(), padding).unwrap();
    enc.set_group_blocks(group);
    let mut out = enc.head().to_vec();
    let mut at = 0;
    while at < x.len() {
        let n = ((1 + rng.below(3000)) * channels).min(x.len() - at);
        out.extend(enc.push(&x[at..at + n]).unwrap());
        at += n;
    }
    out.extend(enc.finish().unwrap());
    out
}

#[test]
fn stream_round_trip_and_conversion() {
    let mut rng = Rng(1);
    for (frames, channels, block, group) in
        [(20_000usize, 3usize, 512u32, 4u32), (4096, 1, 4096, 32), (4097, 2, 4096, 1), (1, 2, 64, 2), (0, 1, 256, 2), (9000, 7, 1024, 3)]
    {
        let x = audio(frames, channels, &mut rng);
        let cfg = EncoderConfig { block_size: block, md5: true, ..Default::default() };
        let s = stream(&x, channels, &cfg, group, 100, &mut rng);
        let what = format!("{frames} frames, {channels} ch, block {block}");

        // Read with random access: the trailer is the index.
        let (h, y) = decode_all(&s, true, 2).unwrap();
        assert!(y == x, "{what}");
        assert!(h.info.is_stream() && h.info.num_frames == frames as u64 && h.tags == tags(), "{what}");
        assert!(verify(&s, 1).unwrap().has_md5, "{what}");
        if frames > 2 {
            let (lo, hi, c) = (frames as u64 / 3, frames as u64 - 1, channels - 1);
            let b = block as u64;
            let (b0, b1) = ((lo / b) as usize, ((hi - 1) / b + 1) as usize);
            let (a, z) = (h.block_offsets[b0] as usize, h.block_offsets[b1] as usize);
            let mut out = vec![0i32; (hi - lo) as usize];
            decode_range(&h.info, &s[a..z], &h.block_offsets[b0..=b1], b0 as u64, &[c], lo, hi, true, 1, &mut out).unwrap();
            assert!(out.iter().enumerate().all(|(i, &v)| v == x[(lo as usize + i) * channels + c]), "{what}: window");
        }

        // Read without seeking, in pieces of random size.
        let mut dec = StreamDecoder::new();
        let mut y = Vec::new();
        let mut at = 0;
        while at < s.len() {
            let n = (1 + rng.below(5000)).min(s.len() - at);
            y.extend(dec.push(&s[at..at + n]).unwrap());
            at += n;
        }
        assert!(y == x && dec.finished() && dec.lost_blocks() == 0 && dec.frames() == frames as u64, "{what}: push decoder");
        assert_eq!(dec.tags(), &tags()[..]);

        // To the indexed layout and back, without recoding.
        let ix = to_indexed(&s).unwrap();
        let (hi_, y) = decode_all(&ix, true, 1).unwrap();
        assert!(y == x && !hi_.info.is_stream() && hi_.tags == tags() && hi_.md5 == h.md5, "{what}: indexed");
        assert!(verify(&ix, 1).unwrap().has_md5);
        assert!(to_stream(&ix).unwrap() == s, "{what}: stream -> indexed -> stream changes bytes");
    }
}

#[test]
fn stream_blocks_are_the_indexed_encoders_blocks() {
    // With one group spanning the entry, the streaming encoder makes the
    // same decisions as the indexed one: the entries are the same bytes.
    let mut rng = Rng(2);
    for (channels, level) in [(1usize, 5u8), (4, 5), (4, 6), (2, 8)] {
        let x = audio(30_000, channels, &mut rng);
        let cfg = EncoderConfig { block_size: 1024, level, md5: true, ..Default::default() };
        let s = stream(&x, channels, &cfg, 1 << 20, 0, &mut rng);
        let t = tags();
        let direct = encode_with(&x, channels, 16000, 16, None, &cfg, &Extras { tags: &t, ..Default::default() }).unwrap();
        assert!(to_indexed(&s).unwrap() == direct, "{channels} ch, level {level}");
        // The stream layout costs 6 bytes a block more than the index it replaces... plus the index itself in the trailer.
        let blocks = 30_000usize.div_ceil(1024);
        assert!(s.len() <= direct.len() + blocks * FRAME_HEAD + 64, "{} vs {}", s.len(), direct.len());
    }
}

#[test]
fn float_stream() {
    let x: Vec<f32> = (0..7000).map(|i| ((i as f32) * 0.01).sin() * 1.5).chain([f32::NAN, -0.0, f32::INFINITY, 1e-40]).collect();
    let cfg = EncoderConfig { block_size: 512, md5: true, ..Default::default() };
    let mut enc = StreamEncoder::new_f32(2, 48000, &cfg, &[], 0).unwrap();
    let mut s = enc.head().to_vec();
    for piece in x.chunks(1000) {
        s.extend(enc.push_f32(piece).unwrap());
    }
    s.extend(enc.finish().unwrap());
    for entry in [s.clone(), to_indexed(&s).unwrap()] {
        let (h, ints) = decode_all(&entry, true, 1).unwrap();
        assert_eq!(h.info.sample_format, FORMAT_FLOAT_BITS);
        let mut y = vec![0f32; x.len()];
        samples_to_f32(&h.info, &ints, &mut y);
        assert!(y.iter().zip(&x).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(verify(&entry, 1).unwrap().has_md5);
    }
}

#[test]
fn unfinished_and_truncated_streams() {
    let mut rng = Rng(3);
    let (frames, channels, block) = (10_000usize, 2usize, 1024usize);
    let x = audio(frames, channels, &mut rng);
    let cfg = EncoderConfig { block_size: block as u32, md5: true, ..Default::default() };
    let s = stream(&x, channels, &cfg, 2, 0, &mut rng);
    let h = Header::parse(&s).unwrap();
    let frames_end = *h.block_offsets.last().unwrap() as usize;

    // A stream still being written: whole frames, no trailer.
    for k in [0usize, 1, 5, h.block_offsets.len() - 1] {
        let cut = h.block_offsets[k] as usize;
        let (hc, y) = decode_all(&s[..cut], true, 1).unwrap();
        let n = (k * block).min(frames);
        assert!(hc.info.num_frames == n as u64 && y == x[..n * channels] && hc.md5.is_none(), "cut at block {k}");
    }
    // Cut anywhere: the reader takes the whole frames or refuses; recover
    // always returns the whole frames before the cut.
    for _ in 0..300 {
        let cut = h.block_offsets[0] as usize + rng.below(s.len() - h.block_offsets[0] as usize);
        let whole = h.block_offsets.iter().filter(|&&o| o as usize <= cut.min(frames_end)).count() - 1;
        let n = (whole * block).min(frames);
        if let Ok((hc, y)) = decode_all(&s[..cut], true, 1) {
            assert!(hc.info.num_frames == n as u64 && y == x[..n * channels], "cut at byte {cut}");
        }
        let r = recover(&s[..cut]).unwrap();
        let (hr, y) = decode_all(&r.entry, true, 1).unwrap();
        assert!(r.lost_blocks == 0 && !r.had_trailer && r.blocks as usize == whole, "cut at byte {cut}");
        assert!(hr.info.num_frames == n as u64 && y == x[..n * channels], "cut at byte {cut}: recovered audio");
    }
    // The complete stream recovers to itself, checksum included.
    let r = recover(&s).unwrap();
    assert!(r.had_trailer && r.lost_blocks == 0 && r.entry == to_indexed(&s).unwrap());
}

#[test]
fn damaged_streams_resynchronize() {
    let mut rng = Rng(4);
    let (frames, channels, block) = (16_000usize, 2usize, 1000usize);
    let x = audio(frames, channels, &mut rng);
    let cfg = EncoderConfig { block_size: block as u32, md5: true, ..Default::default() };
    let s = stream(&x, channels, &cfg, 4, 0, &mut rng);
    let h = Header::parse(&s).unwrap();
    let nb = h.block_offsets.len() - 1;
    for trial in 0..200 {
        let mut d = s.clone();
        let k = rng.below(nb);
        let (a, z) = (h.block_offsets[k] as usize, h.block_offsets[k + 1] as usize);
        match trial % 4 {
            0 => d[a + rng.below(z - a)] ^= 1 << rng.below(8),                 // a flipped bit
            1 => { let at = a + rng.below(z - a); let n = (1 + rng.below(40)).min(z - at); d.drain(at..at + n); } // bytes lost
            2 => { let at = a + rng.below(z - a); d.splice(at..at, (0..1 + rng.below(40)).map(|i| (i * 37) as u8)); } // bytes inserted
            _ => d[a..z].fill(0xff),                                           // a burst of sync-like bytes
        }
        // Expected: block k silent, everything else intact.
        let mut want = x.clone();
        let (lo, hi) = (k * block, ((k + 1) * block).min(frames));
        want[lo * channels..hi * channels].fill(0);

        let mut dec = StreamDecoder::new();
        let mut y = Vec::new();
        for piece in d.chunks(777) {
            y.extend(dec.push(piece).unwrap());
        }
        // The push decoder cannot know about a lost final block; before it, time is kept.
        if k + 1 < nb {
            assert!(dec.lost_blocks() == 1 && y == want, "trial {trial}: push decoder, block {k}");
        } else {
            assert!(y == want[..lo * channels], "trial {trial}: push decoder, last block");
        }

        let r = recover(&d).unwrap();
        let (hr, y) = decode_all(&r.entry, true, 1).unwrap();
        if k + 1 < nb {
            assert!(r.lost_blocks == 1 && r.blocks as usize == nb - 1 && y == want, "trial {trial}: recover, block {k}");
            assert!(hr.md5.is_none(), "a checksum must not survive lost audio");
        } else {
            assert!(y == want[..lo * channels], "trial {trial}: recover, last block");
        }
        // Reading it as if nothing happened must fail, not return wrong audio.
        if let Ok((_, y)) = decode_all(&d, true, 1) {
            assert!(y == x || y == x[..y.len()], "trial {trial}: damage went unnoticed");
        }
    }
}

#[test]
fn tags_are_edited_in_place_when_padding_allows() {
    let mut rng = Rng(5);
    let x = audio(9000, 2, &mut rng);
    let cfg = EncoderConfig { block_size: 1024, md5: true, ..Default::default() };
    let t = tags();
    let indexed = encode_with(&x, 2, 16000, 16, None, &cfg, &Extras { tags: &t, padding: 256, ..Default::default() }).unwrap();
    let streamed = stream(&x, 2, &cfg, 4, 256, &mut rng);
    for entry in [indexed, streamed] {
        let h0 = Header::parse(&entry).unwrap();
        let first = h0.block_offsets[0] as usize;
        let mut cur = entry.clone();
        // Edits of growing size: in place while they fit, then one rewrite.
        let mut rewrites = 0;
        for n in [0usize, 1, 3, 8, 2, 2000, 1990, 1] {
            let new: Vec<(String, String)> = (0..n).map(|i| (format!("KEY{i}"), format!("value {i} ✓"))).collect();
            match retag(&cur, &new).unwrap() {
                Retagged::InPlace { prefix } => {
                    assert_eq!(prefix.len(), Header::parse(&cur).unwrap().block_offsets[0] as usize);
                    cur[..prefix.len()].copy_from_slice(&prefix);
                }
                Retagged::Rewritten(e) => {
                    rewrites += 1;
                    cur = e;
                }
            }
            let (h, y) = decode_all(&cur, true, 1).unwrap();
            assert!(y == x && h.tags == new && h.md5 == h0.md5, "{n} tags");
            assert!(verify(&cur, 1).unwrap().has_md5);
            // Whatever happened to the header, the blocks are untouched.
            let now = h.block_offsets[0] as usize;
            assert!(cur[now..].len() == entry[first..].len());
        }
        assert_eq!(rewrites, 1, "only the 2000-tag edit outgrows the padding");
    }
    // No padding: the first growing edit rewrites.
    let bare = encode_with(&x, 2, 16000, 16, None, &cfg, &Extras::default()).unwrap();
    assert!(matches!(retag(&bare, &t).unwrap(), Retagged::Rewritten(_)));
    assert!(matches!(retag(&bare, &[]).unwrap(), Retagged::InPlace { .. }));
}
