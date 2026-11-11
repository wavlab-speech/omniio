//! Size and speed of the stream layout against the indexed one, on raw
//! little-endian int32 files named like `name_sr16000_b16_c4.i32`.
//! Usage: bench_stream LEVEL GROUP_BLOCKS FILE...
use std::time::Instant;

fn field(name: &str, key: &str) -> u32 {
    let at = name.rfind(key).unwrap() + key.len();
    name[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let level: u8 = args[1].parse().unwrap();
    let group: u32 = args[2].parse().unwrap();
    println!("{:22} {:>3} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8}", "set", "ch", "size", "stream", "enc", "s.enc", "dec", "s.dec");
    for path in &args[3..] {
        let name = std::path::Path::new(path).file_name().unwrap().to_str().unwrap();
        let (sr, mut bits, c) = (field(name, "_sr"), field(name, "_b"), field(name, "_c") as usize);
        let raw = std::fs::read(path).unwrap();
        let mut x: Vec<i32> = raw.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
        if bits == 32 {
            x.iter_mut().for_each(|v| *v >>= 8);
            bits = 24;
        }
        let mb = x.len() as f64 * bits as f64 / 8.0 / 1e6;
        let block = if sr < 32000 { 4096 } else { 8192 };
        let cfg = omac::EncoderConfig { block_size: block, level, ..Default::default() };
        let (mut te, mut ts, mut td, mut tsd) = (f64::MAX, f64::MAX, f64::MAX, f64::MAX);
        let (mut enc, mut s) = (vec![], vec![]);
        for _ in 0..3 {
            let t = Instant::now();
            enc = omac::encode(&x, c, sr, bits, None, &cfg).unwrap();
            te = te.min(t.elapsed().as_secs_f64());
            // One second of audio per push, as a recorder would deliver it.
            let t = Instant::now();
            let mut e = omac::StreamEncoder::new(c, sr, bits, &cfg, &[], 0).unwrap();
            e.set_group_blocks(group);
            s = e.head().to_vec();
            for piece in x.chunks(sr as usize * c) {
                s.extend(e.push(piece).unwrap());
            }
            s.extend(e.finish().unwrap());
            ts = ts.min(t.elapsed().as_secs_f64());
        }
        let mut y = vec![];
        for _ in 0..3 {
            let t = Instant::now();
            y = omac::decode_all(&enc, true, 1).unwrap().1;
            td = td.min(t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut d = omac::StreamDecoder::new();
            let mut z = Vec::with_capacity(x.len());
            for piece in s.chunks(65536) {
                z.extend(d.push(piece).unwrap());
            }
            tsd = tsd.min(t.elapsed().as_secs_f64());
            assert!(z == x, "stream round trip failed");
        }
        assert!(y == x);
        println!(
            "{:22} {:3} {:9} {:+8.3}% {:8.1} {:8.1} {:8.1} {:8.1}",
            name.split("_sr").next().unwrap(), c, enc.len(), (s.len() as f64 / enc.len() as f64 - 1.0) * 100.0,
            mb / te, mb / ts, mb / td, mb / tsd
        );
    }
}
