//! Corrupted input must give an error, never a panic (spec section 2: a
//! decoder rejects invalid data). CRCs are recomputed after mutating, so the
//! damage reaches the header, size-table and bitstream parsers instead of
//! stopping at the checksum. Run in debug mode, where integer overflow panics.

use std::panic::{catch_unwind, AssertUnwindSafe};

use omac::container::fix_crcs;
use omac::{decode_all, decode_range, encode, EncoderConfig, Header};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn entries() -> Vec<Vec<u8>> {
    let mut rng = Rng(12345);
    let mut out = vec![];
    for (frames, ch, bps, level, block) in
        [(700, 3, 16, 5, 256), (300, 1, 24, 8, 64), (513, 2, 8, 0, 128), (200, 4, 32, 6, 100)]
    {
        let hi = (1i64 << (bps - 1)) - 1;
        let mut walk = vec![0i64; ch];
        let x: Vec<i32> = (0..frames * ch)
            .map(|i| {
                let c = i % ch;
                walk[c] = (walk[c] + (rng.next() % 2001) as i64 - 1000).clamp(-hi - 1, hi);
                if c == 1 { (rng.next() as i64 % hi) as i32 } else { walk[c] as i32 }
            })
            .collect();
        let cfg = EncoderConfig { block_size: block, level, threads: 1, ..Default::default() };
        out.push(encode(&x, ch, 16000, bps, None, &cfg).unwrap());
    }
    // Float entries of both kinds, with tags and an MD5, so that the
    // metadata area and the format fields are present to be damaged.
    let tags = vec![("TITLE".to_string(), "mutation".to_string()), ("k".to_string(), String::new())];
    let cfg = EncoderConfig { block_size: 128, md5: true, ..Default::default() };
    let f: Vec<f32> = (0..500 * 2).map(|i| ((rng.next() % 4001) as f32 - 2000.0) / 32768.0 * ((i % 7) as f32)).collect();
    out.push(omac::encode_f32(&f, 2, 44100, None, &cfg, &tags).unwrap());
    let f: Vec<f32> = (0..400).map(|i| ((i as f32) * 0.37).sin() * 0.9).collect();
    out.push(omac::encode_f32(&f, 1, 48000, None, &cfg, &tags).unwrap());
    // Stream-layout entries: frame headers, a trailer, padding.
    for (ch, float) in [(2usize, false), (1, true)] {
        let cfg = EncoderConfig { block_size: 128, md5: true, ..Default::default() };
        let mut enc = if float {
            omac::StreamEncoder::new_f32(ch, 44100, &cfg, &tags, 40).unwrap()
        } else {
            omac::StreamEncoder::new(ch, 44100, 16, &cfg, &tags, 40).unwrap()
        };
        enc.set_group_blocks(2);
        let mut d = enc.head().to_vec();
        for _ in 0..5 {
            if float {
                let f: Vec<f32> = (0..300 * ch).map(|i| ((i as f32) * 0.37).sin() * 0.9).collect();
                d.extend(enc.push_f32(&f).unwrap());
            } else {
                let x: Vec<i32> = (0..300 * ch).map(|_| (rng.next() % 4001) as i32 - 2000).collect();
                d.extend(enc.push(&x).unwrap());
            }
        }
        d.extend(enc.finish().unwrap());
        out.push(d);
    }
    // Correlated channels and changing content, so that reference filters
    // and sub-block trees are present to be damaged.
    let mut y = 0i64;
    let x: Vec<i32> = (0..3000 * 3)
        .map(|i| {
            if i % 3 == 0 {
                let step = if (i / 3 / 400) % 2 == 0 { 300 } else { 4000 };
                y = (y + (rng.next() % (2 * step + 1)) as i64 - step as i64).clamp(-30000, 30000);
            }
            (y / (1 + (i % 3) as i64) + (rng.next() % 9) as i64 - 4) as i32
        })
        .collect();
    for (level, ref_depth) in [(5u8, 1u8), (7, 2)] {
        let cfg = EncoderConfig { block_size: 1024, level, threads: 1, ref_depth, ..Default::default() };
        out.push(encode(&x, 3, 16000, 16, None, &cfg).unwrap());
    }
    out
}

fn mutate(rng: &mut Rng, d: &mut Vec<u8>) {
    for _ in 0..1 + rng.below(4) {
        match rng.below(6) {
            0 => {
                let i = rng.below(d.len());
                d[i] ^= 1 << rng.below(8);
            }
            1 => {
                let i = rng.below(d.len());
                d[i] = rng.next() as u8;
            }
            2 => {
                let i = rng.below(d.len());
                d[i] = [0x00, 0xff, 0x7f, 0x80][rng.below(4)];
            }
            3 => {
                let n = rng.below(d.len());
                d.truncate(n.max(1));
            }
            4 => {
                let i = rng.below(d.len());
                d.insert(i, rng.next() as u8);
            }
            _ => {
                let i = rng.below(d.len());
                let n = rng.below(16).min(d.len() - i);
                d.drain(i..i + n);
            }
        }
        if d.is_empty() {
            d.push(0);
        }
    }
}

#[test]
fn mutated_entries_never_panic() {
    let base = entries();
    let mut rng = Rng(0x9e3779b97f4a7c15);
    let iters: usize = std::env::var("OMAC_MUTATIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let mut decoded_ok = 0;
    for it in 0..iters {
        let mut d = base[it % base.len()].clone();
        mutate(&mut rng, &mut d);
        if it % 2 == 0 {
            fix_crcs(&mut d);
        }
        let verify = it % 3 != 0;
        let r = catch_unwind(AssertUnwindSafe(|| {
            let ok = decode_all(&d, verify, 1).is_ok();
            // Also the range path with a subset, as an indexed reader calls it.
            if let Ok(h) = Header::parse(&d) {
                let n = h.info.num_frames;
                let start = h.block_offsets[0] as usize;
                if start <= d.len() && n > 0 {
                    let mut out = vec![0f32; (n as usize).min(1 << 20)];
                    let hi = (out.len() as u64).min(n);
                    let _ = decode_range(&h.info, &d[start..], &h.block_offsets, 0, &[0], 0, hi, verify, 1, &mut out[..hi as usize]);
                }
            }
            // Everything else that reads an entry.
            let _ = omac::verify(&d, 1);
            let _ = omac::recover(&d);
            let _ = omac::to_indexed(&d);
            let _ = omac::to_stream(&d);
            let _ = omac::retag(&d, &[("k".to_string(), "v".repeat(it % 300))]);
            let mut dec = omac::StreamDecoder::new();
            for piece in d.chunks(1 + it % 500) {
                if dec.push(piece).is_err() {
                    break;
                }
            }
            ok
        }));
        match r {
            Ok(true) => decoded_ok += 1,
            Ok(false) => {}
            Err(_) => panic!("decoder panicked on mutation {it}: {:02x?}", &d[..d.len().min(64)]),
        }
    }
    // Some mutations hit only padding bits or produce other valid streams.
    assert!(decoded_ok < iters, "no mutation was rejected");
}

/// Inputs that once made the decoder panic (found by `cargo fuzz`), run the
/// way the fuzz target runs them.
#[test]
fn fuzz_regressions() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fuzz_regressions");
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let mut d = std::fs::read(&path).unwrap();
        fix_crcs(&mut d);
        let r = catch_unwind(AssertUnwindSafe(|| decode_all(&d, true, 1).is_ok()));
        assert!(r.is_ok(), "decoder panicked on {}", path.display());
    }
}
