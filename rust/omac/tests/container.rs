//! Float entries, tags, the audio MD5, verification and seeking.

use omac::format::{FORMAT_FLOAT_BITS, FORMAT_FLOAT_SCALED, FORMAT_INT};
use omac::{decode_all, decode_range, encode, encode_f32, encode_with, samples_to_f32, verify, EncoderConfig, Extras, Header};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn float_roundtrip(x: &[f32], channels: usize, level: u8, want_format: u8) -> Vec<u8> {
    let cfg = EncoderConfig { block_size: 256, level, md5: true, ..Default::default() };
    let enc = encode_f32(x, channels, 48000, None, &cfg, &[]).unwrap();
    let (h, ints) = decode_all(&enc, true, 1).unwrap();
    assert_eq!(h.info.sample_format, want_format);
    let mut out = vec![0f32; x.len()];
    samples_to_f32(&h.info, &ints, &mut out);
    for (i, (a, b)) in x.iter().zip(&out).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "sample {i}: {a} vs {b}");
    }
    let v = verify(&enc, 2).unwrap();
    assert!(v.has_md5);
    enc
}

#[test]
fn float_from_integers_is_coded_as_integers() {
    let mut rng = Rng(7);
    for (bps, div) in [(16u32, 32768.0f32), (24, 8388608.0), (8, 128.0)] {
        let hi = 1i64 << (bps - 1);
        let mut y = 0i64;
        let x: Vec<f32> = (0..5000 * 2)
            .map(|_| {
                y = (y + (rng.next() % 2001) as i64 - 1000).clamp(-hi, hi - 1);
                y as f32 / div
            })
            .collect();
        for level in [0, 5, 8] {
            let enc = float_roundtrip(&x, 2, level, FORMAT_FLOAT_SCALED);
            let h = Header::parse(&enc).unwrap();
            assert!(h.info.bits_per_sample <= bps, "{} > {bps}", h.info.bits_per_sample);
        }
    }
    // Full scale +1.0 needs one more bit than the integer depth.
    float_roundtrip(&[1.0, -1.0, 0.5, 0.0, 3.0, -1024.0], 1, 5, FORMAT_FLOAT_SCALED);
}

#[test]
fn arbitrary_floats_are_exact() {
    let mut rng = Rng(99);
    // Sines with full mantissas.
    let x: Vec<f32> = (0..9000).map(|i| ((i as f32) * 0.013).sin() * 0.7).collect();
    float_roundtrip(&x, 3, 5, FORMAT_FLOAT_BITS);
    // Every kind of bit pattern, NaN payloads included.
    let mut x: Vec<f32> = vec![
        0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN, f32::MAX, f32::MIN_POSITIVE,
        f32::from_bits(1), f32::from_bits(0x8000_0001), f32::from_bits(0x7fc0_1234), f32::from_bits(0xffff_ffff),
        f32::from_bits(0x7f80_0001), f32::EPSILON, 1.0, -1.0,
    ];
    x.extend((0..4000).map(|_| f32::from_bits(rng.next() as u32)));
    for level in [0, 3, 5, 6, 8] {
        float_roundtrip(&x, 1, level, FORMAT_FLOAT_BITS);
        float_roundtrip(&x, 4, level, FORMAT_FLOAT_BITS);
    }
    // Negative zero alone forces the bit-pattern form.
    float_roundtrip(&[0.25, -0.0, 0.5], 1, 5, FORMAT_FLOAT_BITS);
    // Subnormals fit the scaled form.
    let x: Vec<f32> = (0..300).map(|i| f32::from_bits(i * 3)).collect();
    float_roundtrip(&x, 1, 5, FORMAT_FLOAT_SCALED);
    // Silence, and nothing at all.
    float_roundtrip(&[0.0; 1000], 2, 5, FORMAT_FLOAT_SCALED);
    float_roundtrip(&[], 2, 5, FORMAT_FLOAT_SCALED);
}

#[test]
fn tags_and_md5() {
    let mut rng = Rng(3);
    let x: Vec<i32> = (0..3000 * 2).map(|_| (rng.next() % 60001) as i32 - 30000).collect();
    let tags: Vec<(String, String)> = vec![
        ("TITLE".into(), "日本語 ✓".into()),
        ("ARTIST".into(), "a".repeat(70000)),
        ("empty".into(), String::new()),
        ("TITLE".into(), "second value of a repeated key".into()),
    ];
    for bps in [16u32, 20, 24, 32] {
        let cfg = EncoderConfig { block_size: 512, md5: true, ..Default::default() };
        let enc = encode_with(&x, 2, 44100, bps, None, &cfg, &Extras { tags: &tags, ..Default::default() }).unwrap();
        let (h, got) = decode_all(&enc, true, 1).unwrap();
        assert_eq!(got, x);
        assert_eq!(h.tags, tags);
        assert_eq!(h.info.sample_format, FORMAT_INT);
        // FLAC's definition: interleaved little-endian samples of ceil(bps / 8) bytes.
        let bytes = bps.div_ceil(8) as usize;
        let mut raw = Vec::new();
        for &v in &x {
            raw.extend_from_slice(&v.to_le_bytes()[..bytes]);
        }
        let mut m = omac::md5::Md5::default();
        m.update(&raw);
        assert_eq!(h.md5, Some(m.finish()));
        assert!(verify(&enc, 1).unwrap().has_md5);

        // Without tags or MD5 the entry is exactly as before: blocks follow the index.
        let plain = encode(&x, 2, 44100, bps, None, &EncoderConfig { block_size: 512, ..Default::default() }).unwrap();
        let hp = Header::parse(&plain).unwrap();
        assert_eq!(hp.block_offsets[0] as usize, hp.info.header_size());
        assert!(hp.tags.is_empty() && hp.md5.is_none());
        assert!(!verify(&plain, 1).unwrap().has_md5);
        // The metadata area costs only its own bytes.
        assert_eq!(enc.len() - plain.len(), (h.block_offsets[0] - hp.block_offsets[0]) as usize);
    }
}

fn fix_header_crc(d: &mut [u8]) {
    let h_end = {
        let info = omac::StreamInfo::parse(d).unwrap();
        let io = info.index_offset();
        u64::from_le_bytes(d[io..io + 8].try_into().unwrap()) as usize
    };
    let crc = crc32c::crc32c_append(crc32c::crc32c(&d[..32]), &d[40..h_end]);
    d[32..36].copy_from_slice(&crc.to_le_bytes());
}

#[test]
fn verify_catches_what_crcs_cannot() {
    let x: Vec<i32> = (0..2000).map(|i| ((i * 37) % 2000) as i32 - 1000).collect();
    let cfg = EncoderConfig { block_size: 256, md5: true, ..Default::default() };
    let enc = encode(&x, 1, 16000, 16, None, &cfg).unwrap();
    let h = Header::parse(&enc).unwrap();
    let md5 = h.md5.unwrap();
    let at = enc.windows(16).position(|w| w == md5).unwrap();
    assert!(at < h.block_offsets[0] as usize);

    // A damaged checksum: the header CRC catches it.
    let mut d = enc.clone();
    d[at] ^= 1;
    assert!(Header::parse(&d).is_err());
    // A wrong checksum under a valid header CRC (an encoder that coded the
    // wrong samples): only the MD5 comparison catches it.
    fix_header_crc(&mut d);
    assert!(decode_all(&d, true, 1).is_ok());
    assert!(verify(&d, 1).is_err());
    // Damaged audio: the block CRC catches it, and verify reports it.
    let mut d = enc.clone();
    let n = d.len();
    d[n - 3] ^= 0x10;
    assert!(verify(&d, 1).is_err());
    // Damaged tags area.
    let tags = vec![("a".to_string(), "b".to_string())];
    let enc = encode_with(&x, 1, 16000, 16, None, &cfg, &Extras { tags: &tags, ..Default::default() }).unwrap();
    let h = Header::parse(&enc).unwrap();
    for i in h.info.header_size()..h.block_offsets[0] as usize {
        let mut d = enc.clone();
        d[i] ^= 0x40;
        assert!(Header::parse(&d).is_err(), "byte {i}");
        // With the CRC repaired the area must parse or be rejected, never panic.
        fix_header_crc(&mut d);
        let _ = Header::parse(&d);
        let _ = verify(&d, 1);
    }
}

#[test]
fn unknown_metadata_chunks_are_skipped() {
    let x: Vec<i32> = (0..1000).map(|i| (i % 100) as i32).collect();
    let cfg = EncoderConfig { block_size: 256, md5: true, ..Default::default() };
    let enc = encode(&x, 1, 8000, 16, None, &cfg).unwrap();
    let h = Header::parse(&enc).unwrap();
    let hs = h.info.header_size();
    // Insert a chunk of an unknown type before the MD5 chunk and shift the index.
    let extra: Vec<u8> = [b"zzzz".as_slice(), &5u32.to_le_bytes(), b"hello"].concat();
    let mut d = enc[..hs].to_vec();
    d.extend_from_slice(&extra);
    d.extend_from_slice(&enc[hs..]);
    let io = h.info.index_offset();
    for k in 0..=h.info.num_blocks as usize {
        let v = u64::from_le_bytes(d[io + 8 * k..io + 8 * k + 8].try_into().unwrap()) + extra.len() as u64;
        d[io + 8 * k..io + 8 * k + 8].copy_from_slice(&v.to_le_bytes());
    }
    fix_header_crc(&mut d);
    let (h2, got) = decode_all(&d, true, 1).unwrap();
    assert_eq!(got, x);
    assert_eq!(h2.md5, h.md5);
    assert!(verify(&d, 1).unwrap().has_md5);
}

#[test]
fn seeking_decodes_only_the_blocks_it_needs() {
    let mut rng = Rng(11);
    let (frames, ch, block) = (20_000usize, 3usize, 512u64);
    let x: Vec<i32> = (0..frames * ch).map(|_| (rng.next() % 2001) as i32 - 1000).collect();
    let tags = vec![("k".to_string(), "v".to_string())];
    let cfg = EncoderConfig { block_size: block as u32, md5: true, ..Default::default() };
    let enc = encode_with(&x, ch, 22050, 16, None, &cfg, &Extras { tags: &tags, ..Default::default() }).unwrap();
    let h = Header::parse(&enc).unwrap();
    for _ in 0..300 {
        let lo = rng.next() % frames as u64;
        let hi = lo + rng.next() % (frames as u64 - lo + 1);
        let c = (rng.next() % ch as u64) as usize;
        // Hand the decoder only the bytes of the blocks the window touches,
        // as a reader with random access would.
        let (b0, b1) = (lo / block, if hi > lo { (hi - 1) / block + 1 } else { lo / block });
        let (a, z) = (h.block_offsets[b0 as usize] as usize, h.block_offsets[b1 as usize] as usize);
        let mut out = vec![0i32; (hi - lo) as usize];
        decode_range(&h.info, &enc[a..z], &h.block_offsets[b0 as usize..=b1 as usize], b0, &[c], lo, hi, true, 1, &mut out).unwrap();
        let want: Vec<i32> = (lo..hi).map(|f| x[f as usize * ch + c]).collect();
        assert_eq!(out, want, "window {lo}..{hi} channel {c}");
    }
}
