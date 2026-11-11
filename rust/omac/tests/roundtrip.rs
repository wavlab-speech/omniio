use omac::{decode_all, decode_range, encode, EncoderConfig, Error, Header};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: i64, hi: i64) -> i64 {
        lo + (self.next() % ((hi - lo + 1) as u64)) as i64
    }
}

fn clamp_bps(v: i64, bps: u32) -> i32 {
    let hi = (1i64 << (bps - 1)) - 1;
    v.clamp(-hi - 1, hi) as i32
}

/// Several signal kinds, one per channel, interleaved.
fn signal(frames: usize, channels: usize, bps: u32, seed: u64) -> Vec<i32> {
    let mut rng = Rng(seed | 1);
    let amp = ((1i64 << (bps - 1)) - 1) as f64;
    let mut out = vec![0i32; frames * channels];
    for c in 0..channels {
        let mut walk = 0f64;
        for i in 0..frames {
            let v = match c % 6 {
                0 => rng.range(-(amp as i64) - 1, amp as i64), // full-scale noise
                1 => ((i as f64 * 0.01 * (c + 1) as f64).sin() * amp * 0.9) as i64,
                2 => {
                    walk = 0.999 * walk + rng.range(-1000, 1000) as f64 * amp / 32768.0;
                    walk as i64
                }
                3 => if (i / 37) % 2 == 0 { amp as i64 } else { -(amp as i64) - 1 }, // square
                4 => 0,
                _ => (rng.range(-500, 500) * 256).clamp(-(amp as i64), amp as i64), // wasted bits
            };
            out[i * channels + c] = clamp_bps(v, bps);
        }
    }
    out
}

fn roundtrip(frames: usize, channels: usize, bps: u32, block: u32, level: u8, threads: usize) {
    let x = signal(frames, channels, bps, (frames * 31 + channels) as u64 + bps as u64);
    let cfg = EncoderConfig { block_size: block, level, threads, ..Default::default() };
    let enc = encode(&x, channels, 16000, bps, None, &cfg).unwrap();
    let (h, y) = decode_all(&enc, true, threads).unwrap();
    assert_eq!(h.info.num_frames, frames as u64);
    assert_eq!(h.info.channels, channels as u32);
    assert!(x == y, "mismatch frames={frames} ch={channels} bps={bps} block={block} level={level}");
    // Same bytes whatever the thread count.
    let enc1 = encode(&x, channels, 16000, bps, None, &EncoderConfig { threads: 1, ..cfg }).unwrap();
    assert!(enc == enc1, "encoder output depends on threads");
}

#[test]
fn bit_depths_and_levels() {
    for bps in [4, 8, 16, 24, 32] {
        for level in [0, 5, 8] {
            roundtrip(10_000, 6, bps, 4096, level, 1);
        }
    }
}

#[test]
fn odd_lengths() {
    for frames in [0, 1, 2, 3, 15, 16, 17, 4095, 4096, 4097, 8191] {
        roundtrip(frames, 3, 16, 4096, 5, 1);
    }
    for block in [16, 17, 1000, 65536] {
        roundtrip(70_001, 2, 16, block, 5, 1);
    }
}

#[test]
fn many_channels_and_threads() {
    roundtrip(5000, 300, 16, 1024, 3, 4);
    roundtrip(20_000, 16, 24, 4096, 5, 8);
}

#[test]
fn windows_and_channel_subsets() {
    let (frames, c) = (50_000usize, 7usize);
    let x = signal(frames, c, 16, 7);
    let enc = encode(&x, c, 16000, 16, None, &EncoderConfig { block_size: 4096, ..Default::default() })
        .unwrap();
    let h = Header::parse(&enc).unwrap();
    let start = h.block_offsets[0] as usize;
    for (lo, hi) in [(0, 1), (0, 50_000), (4095, 4097), (12_345, 33_333), (49_999, 50_000), (100, 100)] {
        for sel in [vec![0], vec![6, 2], (0..c).collect::<Vec<_>>()] {
            for threads in [1, 3] {
                let mut out = vec![0i32; (hi - lo) * sel.len()];
                decode_range(&h.info, &enc[start..], &h.block_offsets, 0, &sel, lo as u64, hi as u64, true, threads, &mut out)
                    .unwrap();
                for i in lo..hi {
                    for (s, &ch) in sel.iter().enumerate() {
                        assert_eq!(out[(i - lo) * sel.len() + s], x[i * c + ch]);
                    }
                }
            }
        }
    }
    // Only the blocks of the window, as a range reader would fetch them.
    let (k0, k1) = (3usize, 5usize);
    let data = &enc[h.block_offsets[k0] as usize..h.block_offsets[k1 + 1] as usize];
    let (lo, hi) = (3 * 4096 + 10, 6 * 4096 - 1);
    let mut out = vec![0f32; hi - lo];
    decode_range(&h.info, data, &h.block_offsets[k0..=k1 + 1], k0 as u64, &[4], lo as u64, hi as u64, true, 1, &mut out)
        .unwrap();
    for i in lo..hi {
        assert_eq!(out[i - lo], x[i * c + 4] as f32 / 32768.0);
    }
}

#[test]
fn padded_flag() {
    let x = signal(1000, 2, 16, 3);
    let enc = encode(&x, 2, 8000, 16, Some(&[1000, 900]), &EncoderConfig::default()).unwrap();
    let h = Header::parse(&enc).unwrap();
    assert_eq!(h.valid_frames, vec![1000, 900]);
    assert_eq!(h.info.flags & 1, 1);
}

#[test]
fn rejects_bad_input_and_corruption() {
    assert!(encode(&[40000], 1, 8000, 16, None, &EncoderConfig::default()).is_err());
    let x = signal(20_000, 2, 16, 5);
    let enc = encode(&x, 2, 8000, 16, None, &EncoderConfig::default()).unwrap();
    // Flip one bit in every region of the entry: header, index, payloads.
    for pos in [2usize, 30, 50, 70, enc.len() / 2, enc.len() - 1] {
        let mut bad = enc.clone();
        bad[pos] ^= 0x10;
        assert!(decode_all(&bad, true, 1).is_err(), "corruption at {pos} not detected");
    }
    for cut in [0usize, 10, 39, 100, enc.len() - 1] {
        let r = decode_all(&enc[..cut], true, 1);
        assert!(r.is_err(), "truncation at {cut} not detected");
    }
    assert!(matches!(decode_all(b"fLaC....", true, 1), Err(Error::Truncated) | Err(Error::Invalid(_))));
}

/// The AVX2 and baseline encoder paths must produce the same bytes.
#[test]
fn simd_and_scalar_encoders_agree() {
    use std::sync::atomic::Ordering;
    for (bps, level, block) in [(16, 0, 4096), (16, 5, 4096), (24, 5, 4096), (32, 6, 4096), (8, 8, 4096), (16, 3, 1024), (16, 6, 1000), (12, 5, 2048)] {
        let x = signal(20_000, 6, bps, 11 + bps as u64);
        let cfg = EncoderConfig { block_size: block, level, threads: 1, ..Default::default() };
        let a = encode(&x, 6, 16000, bps, None, &cfg).unwrap();
        omac::encode::DISABLE_SIMD.store(true, Ordering::Relaxed);
        let b = encode(&x, 6, 16000, bps, None, &cfg).unwrap();
        omac::encode::DISABLE_SIMD.store(false, Ordering::Relaxed);
        assert!(a == b, "bps={bps} level={level} block={block}");
        assert!(decode_all(&a, true, 1).unwrap().1 == x);
    }
}

/// Reference channel of every payload of every block (None = independent).
fn references(enc: &[u8]) -> Vec<Vec<Option<usize>>> {
    let h = Header::parse(enc).unwrap();
    let c = h.info.channels as usize;
    h.block_offsets
        .windows(2)
        .map(|w| {
            let block = &enc[w[0] as usize..w[1] as usize];
            let mut at = 4 + 4 * c;
            (0..c)
                .map(|ch| {
                    let size = u32::from_le_bytes(block[4 + 4 * ch..8 + 4 * ch].try_into().unwrap()) as usize;
                    let r = omac::decode::payload_ref(&block[at..at + size]).unwrap();
                    at += size;
                    r
                })
                .collect()
        })
        .collect()
}

/// An array-like signal: every channel hears the same source through its own
/// delay and gain, plus its own noise. Channel 3 is unrelated.
fn array_signal(frames: usize, channels: usize, bps: u32) -> Vec<i32> {
    let mut rng = Rng(77);
    let amp = ((1i64 << (bps - 1)) - 1) as f64;
    let mut src = vec![0f64; frames + 64];
    let mut y = 0f64;
    for (i, s) in src.iter_mut().enumerate() {
        y = 0.97 * y + rng.range(-1000, 1000) as f64 / 1000.0;
        *s = y * (0.5 + 0.4 * (i as f64 * 0.001).sin());
    }
    let mut out = vec![0i32; frames * channels];
    for c in 0..channels {
        // delays of up to 25 frames either way relative to an earlier channel
        let (delay, gain) = ([0usize, 9, 25, 0, 2, 17][c % 6], 0.2 - 0.02 * c as f64);
        for i in 0..frames {
            let own = rng.range(-1000, 1000) as f64 / 1000.0 * 0.004;
            let v = if c == 3 { own * 30.0 } else { (src[i + 32 - delay] * gain + own) * 0.2 };
            out[i * channels + c] = clamp_bps((v * amp) as i64, bps);
        }
    }
    out
}

#[test]
fn version_1_entries_still_decode() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/v1_fixtures");
    let mut seen = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "omac") {
            let enc = std::fs::read(&path).unwrap();
            let want: Vec<i32> = std::fs::read(path.with_extension("i32"))
                .unwrap()
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let (h, got) = decode_all(&enc, true, 1).unwrap();
            assert_eq!(h.info.version, 1);
            assert!(got == want, "{}", path.display());
            let (_, got) = decode_all(&enc, true, 3).unwrap();
            assert!(got == want, "{} (threads)", path.display());
            seen += 1;
        }
    }
    assert_eq!(seen, 5);
}

#[test]
fn reference_channels() {
    let (frames, c) = (20_000usize, 6usize);
    for bps in [16u32, 24] {
        let x = array_signal(frames, c, bps);
        // the delays are found from level 7 up
        for (level, ref_depth) in [(7u8, 1u8), (7, 3), (8, 8)] {
            let cfg = EncoderConfig { block_size: 4096, level, threads: 1, ref_depth, ..Default::default() };
            let enc = encode(&x, c, 16000, bps, None, &cfg).unwrap();
            let refs = references(&enc);
            // Related channels use a reference; depth and ordering hold.
            assert!(refs.iter().all(|b| b[0].is_none()));
            assert!(refs.iter().flatten().filter(|r| r.is_some()).count() >= refs.len() * 3, "few references at level {level}");
            for b in &refs {
                for (ch, r) in b.iter().enumerate() {
                    let mut depth = 0;
                    let mut at = *r;
                    while let Some(a) = at {
                        assert!(a < ch);
                        depth += 1;
                        at = b[a];
                    }
                    assert!(depth <= ref_depth as usize, "chain of {depth} with ref_depth {ref_depth}");
                }
            }
            let independent = encode(&x, c, 16000, bps, None, &EncoderConfig { ref_depth: 0, ..cfg.clone() }).unwrap();
            assert!(references(&independent).iter().flatten().all(|r| r.is_none()));
            assert!(enc.len() < independent.len(), "references did not help");
            assert!(decode_all(&independent, true, 1).unwrap().1 == x);
            for threads in [1, 4] {
                assert!(decode_all(&enc, true, threads).unwrap().1 == x, "bps={bps} level={level} depth={ref_depth}");
            }
            // Windows and subsets: a dependent channel alone, before or after its reference.
            let h = Header::parse(&enc).unwrap();
            let start = h.block_offsets[0] as usize;
            for sel in [vec![5], vec![2, 0], vec![0, 2], vec![4, 4, 1], vec![3], (0..c).rev().collect::<Vec<_>>()] {
                for (lo, hi) in [(0usize, frames), (4000, 4200), (4095, 12_289), (19_999, 20_000)] {
                    for threads in [1, 3] {
                        let mut out = vec![0i32; (hi - lo) * sel.len()];
                        decode_range(&h.info, &enc[start..], &h.block_offsets, 0, &sel, lo as u64, hi as u64, true, threads, &mut out)
                            .unwrap();
                        for i in lo..hi {
                            for (s, &ch) in sel.iter().enumerate() {
                                assert_eq!(out[(i - lo) * sel.len() + s], x[i * c + ch]);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Sound that changes character every few hundred frames is coded in
/// sub-blocks, at every level that splits, and still round-trips.
#[test]
fn sub_blocks() {
    let frames = 30_000usize;
    let mut rng = Rng(5);
    let x: Vec<i32> = (0..frames)
        .map(|i| match (i / 700) % 4 {
            0 => 0,
            1 => rng.range(-20000, 20000) as i32,
            2 => ((i as f64 * 0.2).sin() * 15000.0) as i32,
            _ => (((i as f64 * 0.01).sin() * 3000.0) as i64 + rng.range(-3, 3)) as i32,
        })
        .collect();
    let whole = encode(&x, 1, 16000, 16, None, &EncoderConfig { block_size: 4096, level: 2, ..Default::default() }).unwrap();
    for level in [3u8, 5, 6, 7, 8] {
        for block in [4096u32, 1024, 16384, 65536, 1000] {
            let cfg = EncoderConfig { block_size: block, level, ..Default::default() };
            let enc = encode(&x, 1, 16000, 16, None, &cfg).unwrap();
            assert!(decode_all(&enc, true, 1).unwrap().1 == x, "level={level} block={block}");
            if block == 4096 {
                assert!(enc.len() < whole.len(), "sub-blocks did not help at level {level}");
            }
        }
    }
}

/// The portable decoder paths (what a CPU without AVX2, or an ARM build,
/// runs) must produce the same samples as the vector kernels.
#[test]
fn simd_and_scalar_decoders_agree() {
    use std::sync::atomic::Ordering;
    for (bps, level, channels) in [(16u32, 5u8, 6usize), (16, 6, 6), (24, 6, 3), (32, 6, 2), (8, 5, 2), (12, 7, 3)] {
        let x = if channels == 6 && bps == 16 { array_signal(20_000, 6, 16) } else { signal(20_000, channels, bps, 3 + bps as u64) };
        let cfg = EncoderConfig { block_size: 4096, level, threads: 1, ..Default::default() };
        let enc = encode(&x, channels, 16000, bps, None, &cfg).unwrap();
        let fast = decode_all(&enc, true, 1).unwrap().1;
        omac::decode::DISABLE_SIMD.store(true, Ordering::Relaxed);
        let slow = decode_all(&enc, true, 1).unwrap().1;
        omac::decode::DISABLE_SIMD.store(false, Ordering::Relaxed);
        assert!(fast == x && slow == x, "bps={bps} level={level}");
    }
}
