//! Fuzz the decoder: any input must decode or return an error, never panic.
//!
//!     cargo +nightly fuzz run decode -- -max_total_time=600
//!
//! Header and block CRCs are recomputed first, so the fuzzer explores the
//! parsers behind them instead of stopping at checksum failures.
#![no_main]

use libfuzzer_sys::fuzz_target;
use omac::container::fix_crcs;
use omac::{decode_all, decode_range, Header, StreamInfo};

fuzz_target!(|data: &[u8]| {
    let mut d = data.to_vec();
    fix_crcs(&mut d);
    // A valid entry may legitimately decode to far more than its size
    // (silence costs a few bytes per block), so cap the output, not the input.
    if let Ok(info) = StreamInfo::parse(&d) {
        if info.num_frames.saturating_mul(info.channels as u64) > 1 << 22 {
            return;
        }
    }
    let _ = decode_all(&d, true, 1);
    let _ = omac::recover(&d);
    let _ = omac::to_indexed(&d);
    let _ = omac::retag(&d, &[]);
    let mut dec = omac::StreamDecoder::new();
    for piece in d.chunks(97) {
        if dec.push(piece).is_err() {
            break;
        }
    }
    if let Ok(h) = Header::parse(&d) {
        let n = h.info.num_frames.min(1 << 16);
        let start = h.block_offsets[0] as usize;
        if n > 0 && start <= d.len() {
            let sel = [h.info.channels as usize - 1];
            let mut out = vec![0i32; n as usize];
            let _ = decode_range(&h.info, &d[start..], &h.block_offsets, 0, &sel, 0, n, false, 1, &mut out);
        }
    }
});
