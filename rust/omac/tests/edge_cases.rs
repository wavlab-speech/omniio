//! Signals that stress the corners of the format: silence, clipping, extreme
//! values, odd sample rates, every bit depth, tiny and awkward lengths, and
//! the same content as 32-bit float. Every case must come back bit for bit,
//! at every level, through the whole-entry decoder, a window read, and
//! `verify` (CRCs and the MD5).

use omac::{decode_all, decode_range, encode, encode_f32, samples_to_f32, verify, EncoderConfig, Header};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % (hi - lo + 1) as u64) as i64
    }
}

const SIGNALS: usize = 16;

/// One channel of `frames` samples of `bps` bits.
fn signal(kind: usize, frames: usize, bps: u32, rng: &mut Rng) -> Vec<i32> {
    let max = ((1i64 << (bps - 1)) - 1) as i32;
    let min = -max - 1;
    let amp = max as f64;
    (0..frames)
        .map(|i| {
            let t = i as f64;
            match kind {
                0 => 0,                                             // digital silence
                1 => max,                                           // DC at positive full scale
                2 => min,                                           // DC at negative full scale
                3 => if i % 2 == 0 { max } else { min },            // Nyquist at full scale
                4 => if (i / 37) % 2 == 0 { max } else { min },     // full-scale square
                5 => ((t * 0.05).sin() * amp * 4.0).clamp(min as f64, max as f64) as i32, // hard-clipped sine
                6 => ((t * 0.3).sin() * amp) as i32,                // full-scale sine
                7 => rng.range(min as i64, max as i64) as i32,      // full-scale white noise
                8 => if i == frames / 2 { max } else { 0 },         // one impulse
                9 => rng.range(-1, 1) as i32,                       // dither-level noise
                10 => (rng.range(min as i64, max as i64) as i32) & !0xf_i32.min(max), // wasted low bits
                11 => if (i / 500) % 2 == 0 { 0 } else { rng.range(min as i64 / 2, max as i64 / 2) as i32 }, // gated bursts
                12 => (((i as i64 * 7919) % (2 * max as i64 + 2)) + min as i64) as i32, // sawtooth through both rails
                13 => if rng.next() % 97 == 0 { if rng.next() % 2 == 0 { max } else { min } } else { 0 }, // clicks
                14 => ((t * 0.01).sin() * amp * 0.5 + (t * 2.9).sin() * amp * 0.49) as i32, // low + near-Nyquist tones
                _ => ((t * 0.002).sin() * 3.0) as i32,              // a few LSBs, slowly
            }
        })
        .collect()
}

fn interleave(chs: &[Vec<i32>]) -> Vec<i32> {
    let n = chs[0].len();
    (0..n).flat_map(|i| chs.iter().map(move |c| c[i])).collect()
}

fn check(x: &[i32], channels: usize, rate: u32, bps: u32, block: u32, level: u8, what: &str) {
    let cfg = EncoderConfig { block_size: block, level, md5: true, ref_depth: 2, ..Default::default() };
    let enc = encode(x, channels, rate, bps, None, &cfg).unwrap_or_else(|e| panic!("{what}: encode: {e}"));
    let (h, y) = decode_all(&enc, true, 1).unwrap_or_else(|e| panic!("{what}: decode: {e}"));
    assert!(y == x, "{what}: samples differ");
    assert_eq!((h.info.sample_rate, h.info.bits_per_sample, h.info.channels as usize), (rate, bps, channels), "{what}");
    assert!(verify(&enc, 2).unwrap_or_else(|e| panic!("{what}: verify: {e}")).has_md5, "{what}");
    // A window that starts and ends inside blocks, one channel.
    let frames = x.len() / channels;
    if frames >= 3 {
        let (lo, hi, c) = (frames as u64 / 3, frames as u64 - 1, channels - 1);
        let b = block as u64;
        let (b0, b1) = ((lo / b) as usize, ((hi - 1) / b + 1) as usize);
        let (a, z) = (h.block_offsets[b0] as usize, h.block_offsets[b1] as usize);
        let mut out = vec![0i32; (hi - lo) as usize];
        decode_range(&h.info, &enc[a..z], &h.block_offsets[b0..=b1], b0 as u64, &[c], lo, hi, true, 1, &mut out)
            .unwrap_or_else(|e| panic!("{what}: window: {e}"));
        assert!(out.iter().enumerate().all(|(i, &v)| v == x[(lo as usize + i) * channels + c]), "{what}: window differs");
    }
}

#[test]
fn every_signal_at_every_bit_depth() {
    let mut rng = Rng(2024);
    let mut cases = 0;
    for bps in 4..=32u32 {
        for kind in 0..SIGNALS {
            let x = signal(kind, 3001, bps, &mut rng);
            for level in [0u8, 5, 6, 8] {
                check(&x, 1, 44100, bps, 1024, level, &format!("signal {kind}, {bps} bits, level {level}"));
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 29 * SIGNALS * 4);
}

#[test]
fn every_level_on_the_common_depths() {
    let mut rng = Rng(5);
    for bps in [8u32, 16, 24, 32] {
        for kind in 0..SIGNALS {
            // Stereo: the signal and a delayed, attenuated, noisy copy, so
            // inter-channel references are tried on the extreme signals too.
            let a = signal(kind, 5000, bps, &mut rng);
            let (lo, hi) = (-(1i64 << (bps - 1)), (1i64 << (bps - 1)) - 1);
            let b: Vec<i32> = (0..a.len()).map(|i| (a[i.saturating_sub(3)] as i64 / 2 + rng.range(-2, 2)).clamp(lo, hi) as i32).collect();
            let x = interleave(&[a, b]);
            for level in 0..=8u8 {
                check(&x, 2, 48000, bps, 4096, level, &format!("stereo signal {kind}, {bps} bits, level {level}"));
            }
        }
    }
}

#[test]
fn odd_sample_rates() {
    let mut rng = Rng(77);
    let x = interleave(&[signal(6, 2500, 16, &mut rng), signal(7, 2500, 16, &mut rng)]);
    for rate in [
        1u32, 2, 7, 4000, 8000, 11025, 12000, 16000, 22050, 22254, 24000, 32000, 37800, 44056, 44100, 47952, 48000,
        48048, 50000, 64000, 88200, 96000, 176400, 192000, 352800, 384000, 705600, 768000, 2822400, 5644800,
        11289600, 1 << 31, u32::MAX,
    ] {
        check(&x, 2, rate, 16, 512, 5, &format!("{rate} Hz"));
    }
    let cfg = EncoderConfig::default();
    assert!(encode(&x, 2, 0, 16, None, &cfg).is_err(), "0 Hz must be rejected");
}

#[test]
fn awkward_lengths_and_shapes() {
    let mut rng = Rng(31);
    // Lengths around every boundary the format has, for the smallest and a normal block.
    for block in [16u32, 4096] {
        let b = block as usize;
        for frames in [0usize, 1, 2, 3, 15, 16, 17, 31, 32, 33, 63, 64, 65, b - 1, b, b + 1, 2 * b - 1, 2 * b, 2 * b + 1, 3 * b + 7] {
            for channels in [1usize, 2, 3, 9] {
                for kind in [0usize, 4, 7, 14] {
                    let chs: Vec<Vec<i32>> = (0..channels).map(|_| signal(kind, frames, 16, &mut rng)).collect();
                    let x = if frames == 0 { vec![] } else { interleave(&chs) };
                    for level in [0u8, 5, 8] {
                        check(&x, channels, 16000, 16, block, level, &format!("{frames} frames, {channels} ch, block {block}, signal {kind}, level {level}"));
                    }
                }
            }
        }
    }
    // Many channels, mixed content per channel.
    let chs: Vec<Vec<i32>> = (0..300).map(|c| signal(c % SIGNALS, 700, 24, &mut rng)).collect();
    check(&interleave(&chs), 300, 48000, 24, 256, 5, "300 channels");
}

#[test]
fn float_versions_of_the_same_signals() {
    let mut rng = Rng(8);
    for kind in 0..SIGNALS {
        for (bps, div) in [(16u32, 32768.0f32), (24, 8388608.0)] {
            let ints = signal(kind, 4000, bps, &mut rng);
            // As a float reader would deliver it, then with gain, which
            // fills the mantissa, and past full scale (float clipping headroom).
            let plain: Vec<f32> = ints.iter().map(|&v| v as f32 / div).collect();
            let gained: Vec<f32> = plain.iter().map(|&v| v * 0.7071).collect();
            let hot: Vec<f32> = plain.iter().map(|&v| v * 5.5).collect();
            for (name, x) in [("plain", &plain), ("gained", &gained), ("hot", &hot)] {
                for level in [0u8, 5, 6, 8] {
                    let cfg = EncoderConfig { block_size: 1024, level, md5: true, ..Default::default() };
                    let enc = encode_f32(x, 1, 96000, None, &cfg, &[]).unwrap();
                    let (h, y) = decode_all(&enc, true, 1).unwrap();
                    let mut out = vec![0f32; x.len()];
                    samples_to_f32(&h.info, &y, &mut out);
                    assert!(out.iter().zip(x.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "float {name} signal {kind} level {level}");
                    assert!(verify(&enc, 1).unwrap().has_md5);
                    let _ = Header::parse(&enc).unwrap();
                }
            }
        }
    }
}
