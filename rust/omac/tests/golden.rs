//! The encoder's output for fixed inputs, by digest. The same bytes must
//! come out on every CPU and with every vector code path (x86 with and
//! without AVX2, ARM with and without NEON kernels), so a digest that
//! changes on one platform only is a portability bug. A deliberate change
//! to the encoder changes all of them: update with `OMAC_PRINT_GOLDEN=1`.

use omac::{encode_f32, encode_with, EncoderConfig, Extras, StreamEncoder};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Integer-only synthesis, so the input itself is the same everywhere.
fn audio(frames: usize, channels: usize, bps: u32, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed);
    let top = (1i64 << (bps - 1)) - 1;
    let step = (top / 40).max(2);
    let (mut y, mut z) = (0i64, 0i64);
    let src: Vec<i64> = (0..frames + 16)
        .map(|i| {
            // A wandering level with a slow resonance, and a burst now and then.
            let gain = if (i / 3000) % 3 == 2 { 6 } else { 1 };
            y = (y + (rng.next() % (2 * step as u64 + 1)) as i64 - step) * 127 / 128;
            z = (z * 15 + y * gain) / 16;
            z.clamp(-top, top)
        })
        .collect();
    (0..frames * channels)
        .map(|i| {
            let (f, c) = (i / channels, i % channels);
            let v = src[f + 2 * c] * (5 - (c as i64 % 4)) / 5 + (rng.next() % 5) as i64 - 2;
            v.clamp(-top - 1, top) as i32
        })
        .collect()
}

fn digest(bytes: &[u8]) -> String {
    let mut h = omac::md5::Md5::default();
    h.update(bytes);
    h.finish().iter().map(|b| format!("{b:02x}")).collect()
}

fn cases() -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (bps, channels, rate) in [(16u32, 1usize, 16000u32), (16, 2, 44100), (16, 7, 16000), (24, 2, 48000), (8, 1, 8000), (32, 2, 96000), (20, 3, 48000)] {
        let x = audio(40_000, channels, bps, 1000 + bps as u64 + channels as u64);
        for level in 0..=8u8 {
            let cfg = EncoderConfig { block_size: 4096, level, md5: true, ref_depth: 2, ..Default::default() };
            let e = encode_with(&x, channels, rate, bps, None, &cfg, &Extras::default()).unwrap();
            out.push((format!("{bps}b {channels}ch L{level}"), digest(&e)));
        }
    }
    // Float, both forms, and the stream layout.
    let x = audio(30_000, 2, 16, 7);
    let scaled: Vec<f32> = x.iter().map(|&v| v as f32 / 32768.0).collect();
    let bits: Vec<f32> = x.iter().map(|&v| f32::from_bits((v as u32).wrapping_mul(2654435761) >> 2 | 0x3000_0000)).collect();
    let cfg = EncoderConfig { block_size: 1024, md5: true, ..Default::default() };
    out.push(("float scaled".into(), digest(&encode_f32(&scaled, 2, 48000, None, &cfg, &[]).unwrap())));
    out.push(("float bits".into(), digest(&encode_f32(&bits, 2, 48000, None, &cfg, &[]).unwrap())));
    let mut enc = StreamEncoder::new(2, 48000, 16, &cfg, &[], 64).unwrap();
    let mut s = enc.head().to_vec();
    for piece in x.chunks(5000) {
        s.extend(enc.push(piece).unwrap());
    }
    s.extend(enc.finish().unwrap());
    out.push(("stream".into(), digest(&s)));
    out
}

const GOLDEN: &str = include_str!("golden.txt");

#[test]
fn encoder_output_is_the_same_everywhere() {
    let got: String = cases().iter().map(|(k, v)| format!("{k}: {v}\n")).collect();
    if std::env::var("OMAC_PRINT_GOLDEN").is_ok() {
        std::fs::write(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden.txt"), &got).unwrap();
        return;
    }
    for (g, w) in got.lines().zip(GOLDEN.lines()) {
        assert_eq!(g, w, "encoder output changed (see the top of tests/golden.rs)");
    }
    assert_eq!(got.lines().count(), GOLDEN.lines().count());
    // And with the vector kernels switched off.
    omac::encode::DISABLE_SIMD.store(true, std::sync::atomic::Ordering::Relaxed);
    let plain: String = cases().iter().map(|(k, v)| format!("{k}: {v}\n")).collect();
    omac::encode::DISABLE_SIMD.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(plain == got, "vector and portable encoders disagree");
}
