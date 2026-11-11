//! Encode/decode timing and size on raw interleaved int32 files named
//! `<name>_sr<rate>_b<bits>_c<channels>.i32`.
//!
//!     cargo run --release --example bench_file -- LEVELS BLOCK file.i32 [...]
//!
//! LEVELS is a comma list (e.g. 0,5,8). Single thread, wall clock, best of 3
//! (one run from level 7 up). Samples are in memory as interleaved int32;
//! encoding allocates its output, decoding writes into an existing buffer.
//! `~/omac_bench/flacbench.c` times libFLAC the same way.

use std::time::Instant;

fn field(name: &str, key: &str) -> u32 {
    let at = name.rfind(key).expect("file name lacks a field") + key.len();
    name[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
}

fn main() {
    // OMAC_NO_SIMD=1 times the portable code paths (no AVX2 / NEON kernels).
    if std::env::var("OMAC_NO_SIMD").is_ok() {
        omac::encode::DISABLE_SIMD.store(true, std::sync::atomic::Ordering::Relaxed);
        omac::decode::DISABLE_SIMD.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let args: Vec<String> = std::env::args().collect();
    let levels: Vec<u8> = args[1].split(',').map(|s| s.parse().unwrap()).collect();
    let block: u32 = args[2].parse().unwrap();
    println!("{:22} {:>3} {:>3} {:>7} {:>8} {:>8}", "set", "ch", "lvl", "ratio", "enc MB/s", "dec MB/s");
    for path in &args[3..] {
        let name = std::path::Path::new(path).file_name().unwrap().to_str().unwrap();
        let (sr, mut bits, c) = (field(name, "_sr"), field(name, "_b"), field(name, "_c") as usize);
        let raw = std::fs::read(path).unwrap();
        let mut x: Vec<i32> =
            raw.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        if bits == 32 {
            // 24-in-32 sources, as the FLAC comparison codes them.
            x.iter_mut().for_each(|v| *v >>= 8);
            bits = 24;
        }
        let mb = x.len() as f64 * bits as f64 / 8.0 / 1e6;
        for &level in &levels {
            let ref_depth = std::env::var("REF_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let cfg = omac::EncoderConfig { block_size: block, level, threads: 1, ref_depth, ..Default::default() };
            let reps = if level >= 7 { 1 } else { 3 };
            let mut te = f64::MAX;
            let mut enc = vec![];
            for _ in 0..reps {
                let t = Instant::now();
                enc = omac::encode(&x, c, sr, bits, None, &cfg).unwrap();
                te = te.min(t.elapsed().as_secs_f64());
            }
            // Decoded into a buffer allocated beforehand, block CRCs checked.
            let h = omac::Header::parse(&enc).unwrap();
            let sel: Vec<usize> = (0..c).collect();
            let start = h.block_offsets[0] as usize;
            let mut y = vec![0i32; x.len()];
            let mut td = f64::MAX;
            for _ in 0..3 {
                let t = Instant::now();
                omac::decode_range(&h.info, &enc[start..], &h.block_offsets, 0, &sel, 0, h.info.num_frames, true, 1, &mut y).unwrap();
                td = td.min(t.elapsed().as_secs_f64());
            }
            assert!(y == x, "round trip failed");
            println!(
                "{:22} {:3} {:3} {:7.4} {:8.1} {:8.1}",
                name.split("_sr").next().unwrap(), c, level, enc.len() as f64 / mb / 1e6, mb / te, mb / td
            );
        }
    }
}
