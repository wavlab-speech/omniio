//! Decoder (spec sections 4 and 5).

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use rayon::prelude::*;

use crate::bits::BitReader;
use crate::format::*;
use crate::Error;

/// Thread pool with `threads` workers, created once per size per process.
pub(crate) fn pool(threads: usize) -> Arc<rayon::ThreadPool> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS.get_or_init(Default::default).lock().unwrap();
    pools
        .entry(threads)
        .or_insert_with(|| {
            Arc::new(rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap())
        })
        .clone()
}

/// Output sample type. `scale` is `2^-(bps-1)`, `shift` is `16 - bps`.
pub trait Sample: Copy + Send + Sync + Default {
    fn convert(v: i32, scale: f32, shift: u32) -> Self;
}

impl Sample for i32 {
    #[inline]
    fn convert(v: i32, _: f32, _: u32) -> Self {
        v
    }
}

impl Sample for f32 {
    #[inline]
    fn convert(v: i32, scale: f32, _: u32) -> Self {
        v as f32 * scale
    }
}

/// Left-aligned to 16 bits; only for `bits_per_sample <= 16`.
impl Sample for i16 {
    #[inline]
    fn convert(v: i32, _: f32, shift: u32) -> Self {
        (v << shift) as i16
    }
}

/// Residuals of a sub-block of `n` frames; the first `skip` (0 or 1) frames
/// have none (the block's first sample is stored raw).
fn read_residual(r: &mut BitReader, n: usize, skip: usize, res: &mut Vec<i64>) -> Result<(), Error> {
    let po = r.read(4)? as u32;
    if n % (1usize << po) != 0 {
        return Err(Error::Corrupt("partition order does not divide block length"));
    }
    let part = n >> po;
    res.clear();
    res.resize(n - skip, 0);
    let mut at = 0;
    for j in 0..(1usize << po) {
        let cnt = if j == 0 { part - skip } else { part };
        let dst = &mut res[at..at + cnt];
        at += cnt;
        let k = r.read(5)? as u32;
        if k == RICE_ESCAPE {
            let width = r.read(6)? as u32;
            if width == 0 {
                dst.fill(0);
            } else {
                for d in dst.iter_mut() {
                    *d = r.read_signed(width)?;
                }
            }
        } else {
            r.read_rice_run(k, dst)?;
        }
    }
    Ok(())
}

#[inline]
fn check(x: i64, lo: i64, hi: i64) -> Result<i32, Error> {
    if x < lo || x > hi {
        return Err(Error::Corrupt("decoded sample out of range"));
    }
    Ok(x as i32)
}

/// Fixed predictor over `out[start..]`, `res[i - start]` being the residual
/// of sample `i`. Samples before `start` are history.
fn predict_fixed(p: usize, res: &[i64], out: &mut [i32], start: usize, lo: i64, hi: i64) -> Result<(), Error> {
    let n = out.len();
    // Warm-up (spec 5.2): the few samples with less than `p` of history.
    for i in start..p.min(n) {
        let guess = if i == 1 { out[0] as i64 } else { 2 * out[i - 1] as i64 - out[i - 2] as i64 };
        let v = guess.checked_add(res[i - start]).ok_or(Error::Corrupt("residual overflow"))?;
        out[i] = check(v, lo, hi)?;
    }
    let begin = start.max(p);
    if n <= begin {
        return Ok(());
    }
    let res = &res[begin - start..];
    // The history is carried in registers and range errors are collected,
    // so each order is a short chain of additions per sample. Residuals
    // beyond +-2^40 (never valid) are caught separately: sums cannot wrap.
    let mut bad = false;
    macro_rules! run {
        (|$r:ident, $($h:ident),*| $e:expr) => {{
            let hist = &out[..begin];
            let mut it = hist.iter().rev();
            $(let mut $h = *it.next().unwrap() as i64;)*
            for (o, &$r) in out[begin..].iter_mut().zip(res) {
                let v: i64 = $e;
                bad |= v < lo || v > hi || $r.unsigned_abs() >> 40 != 0;
                *o = v as i32;
                run!(@shift v, $($h),*);
            }
        }};
        (@shift $v:ident, $a:ident) => { $a = $v; };
        (@shift $v:ident, $a:ident, $b:ident) => { $b = $a; $a = $v; };
        (@shift $v:ident, $a:ident, $b:ident, $c:ident) => { $c = $b; $b = $a; $a = $v; };
        (@shift $v:ident, $a:ident, $b:ident, $c:ident, $d:ident) => { $d = $c; $c = $b; $b = $a; $a = $v; };
    }
    match p {
        0 => {
            for (o, &r) in out[begin..].iter_mut().zip(res) {
                bad |= r < lo || r > hi;
                *o = r as i32;
            }
        }
        1 => run!(|r, a| a + r),
        2 => run!(|r, a, b| 2 * a - b + r),
        3 => run!(|r, a, b, c| 3 * a - 3 * b + c + r),
        _ => run!(|r, a, b, c, d| 4 * a - 6 * b + 4 * c - d + r),
    }
    if bad {
        return Err(Error::Corrupt("decoded sample out of range"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn predict_lpc(
    coefs: &[i64],
    shift: u32,
    res: &[i64],
    out: &mut [i32],
    start: usize,
    lo: i64,
    hi: i64,
) -> Result<(), Error> {
    let n = out.len();
    let p = coefs.len();
    for i in start..p.min(n) {
        let guess = if i == 1 { out[0] as i64 } else { 2 * out[i - 1] as i64 - out[i - 2] as i64 };
        let v = guess.checked_add(res[i - start]).ok_or(Error::Corrupt("residual overflow"))?;
        out[i] = check(v, lo, hi)?;
    }
    let begin = start.max(p);
    if n <= begin {
        return Ok(());
    }
    let res = &res[begin - start..];
    // coefs reversed so that the history window out[i-p..i] lines up with it.
    let mut rev = [0i64; MAX_LPC_ORDER];
    for (r, c) in rev.iter_mut().zip(coefs.iter().rev()) {
        *r = *c;
    }
    // The dot product fits in i32 when sum|coef| * 2^(w-1) < 2^31, w being
    // the coded width (|x| <= 2^(w-1)). Checked per payload, so this is exact.
    let w_minus_1 = (hi + 1).trailing_zeros();
    let sum_abs: i64 = coefs.iter().map(|c| c.abs()).sum();
    let narrow = w_minus_1 < 31 && (sum_abs << w_minus_1) < (1i64 << 31);
    #[cfg(target_arch = "x86_64")]
    let small = narrow && w_minus_1 <= 15;
    // 16-bit samples with a 32-bit sum take the `pmaddwd` kernel. Wider ones
    // take the 64-bit kernel only for long predictors: it needs two multiplies
    // per register, and below about 16 taps the scalar loop is faster.
    #[cfg(target_arch = "x86_64")]
    if p > SCALAR_TAPS && (small || p >= WIDE_KERNEL_MIN) && have_avx2() {
        // One instance per number of history registers, so that they are registers.
        // SAFETY: AVX2 was detected.
        return unsafe {
            match ((p - SCALAR_TAPS).div_ceil(8), small) {
                (1, true) => lpc_avx2::<1, true>(coefs, shift, res, out, begin, lo, hi),
                (2, true) => lpc_avx2::<2, true>(coefs, shift, res, out, begin, lo, hi),
                (3, true) => lpc_avx2::<3, true>(coefs, shift, res, out, begin, lo, hi),
                (_, true) => lpc_avx2::<4, true>(coefs, shift, res, out, begin, lo, hi),
                (1, false) => lpc_avx2::<1, false>(coefs, shift, res, out, begin, lo, hi),
                (2, false) => lpc_avx2::<2, false>(coefs, shift, res, out, begin, lo, hi),
                (3, false) => lpc_avx2::<3, false>(coefs, shift, res, out, begin, lo, hi),
                (_, false) => lpc_avx2::<4, false>(coefs, shift, res, out, begin, lo, hi),
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if p > NEON_SCALAR_TAPS && narrow && w_minus_1 <= 15 && !DISABLE_SIMD.load(std::sync::atomic::Ordering::Relaxed) {
        // SAFETY: NEON is part of AArch64.
        return unsafe {
            match (p - NEON_SCALAR_TAPS).div_ceil(8) {
                1 => lpc_neon::<1>(coefs, shift, res, out, begin, lo, hi),
                2 => lpc_neon::<2>(coefs, shift, res, out, begin, lo, hi),
                3 => lpc_neon::<3>(coefs, shift, res, out, begin, lo, hi),
                _ => lpc_neon::<4>(coefs, shift, res, out, begin, lo, hi),
            }
        };
    }
    macro_rules! dispatch {
        ($($n:literal)*) => {
            if narrow {
                let mut rev32 = [0i32; MAX_LPC_ORDER];
                for (a, b) in rev32.iter_mut().zip(&rev) {
                    *a = *b as i32;
                }
                match p {
                    $($n => lpc_loop32::<$n>(&rev32[..$n], shift, res, out, begin, lo, hi),)*
                    _ => unreachable!(),
                }
            } else {
                match p {
                    $($n => lpc_loop::<$n>(&rev[..$n], shift, res, out, begin, lo, hi),)*
                    _ => unreachable!(),
                }
            }
        };
    }
    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

/// Shortest predictor the 64-bit vector kernel is used for.
#[cfg(target_arch = "x86_64")]
const WIDE_KERNEL_MIN: usize = 16;

/// Taps `lpc_avx2` applies in scalar code: the newest samples.
#[cfg(target_arch = "x86_64")]
const SCALAR_TAPS: usize = 4;

#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| std::is_x86_feature_detected!("avx2")) && !DISABLE_SIMD.load(std::sync::atomic::Ordering::Relaxed)
}

/// Test hook: force the portable code paths.
#[doc(hidden)]
pub static DISABLE_SIMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// LPC synthesis with vector arithmetic. One multiply per coefficient per
/// sample caps the scalar loop at about `P` cycles a sample. Here only the
/// four newest samples are multiplied in scalar code, on the path from one
/// sample to the next; all older history is kept in `NV` vector registers,
/// shifted one lane per sample, and multiplied off that path.
///
/// `NARROW`: samples and coefficients fit 16 bits and the sum fits 32, so
/// `pmaddwd` does the products; otherwise they are 32 x 32 -> 64 bit.
///
/// Same results as the scalar loops on a valid stream (all sums are exact);
/// on a corrupt one both return an error.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn lpc_avx2<const NV: usize, const NARROW: bool>(
    coefs: &[i64],
    shift: u32,
    res: &[i64],
    out: &mut [i32],
    begin: usize,
    lo: i64,
    hi: i64,
) -> Result<(), Error> {
    use std::arch::x86_64::*;
    let p = coefs.len();
    let n = out.len();
    // cv[v] lane l multiplies out[i - SCALAR_TAPS - 8 (v + 1) + l], that is tap
    // SCALAR_TAPS + 8 (v + 1) - l. Narrow: the coefficient sits in the low
    // half of the lane and zero in the high half, so `pmaddwd` yields
    // sample * coefficient.
    let mut cv = [_mm256_setzero_si256(); NV];
    for (v, c) in cv.iter_mut().enumerate() {
        let mut lanes = [0i32; 8];
        for (l, lane) in lanes.iter_mut().enumerate() {
            let tap = SCALAR_TAPS + 8 * (v + 1) - l;
            if tap <= p {
                *lane = if NARROW { coefs[tap - 1] as i16 as u16 as i32 } else { coefs[tap - 1] as i32 };
            }
        }
        // SAFETY: `lanes` is 32 bytes.
        *c = unsafe { _mm256_loadu_si256(lanes.as_ptr() as *const __m256i) };
    }
    let (c1, c2, c3, c4) = (coefs[0], coefs[1], coefs[2], coefs[3]);
    // The first samples, until the vector part has all its history.
    let first = begin.max(SCALAR_TAPS + 8 * NV).min(n);
    for i in begin..first {
        let mut s = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            s += c * out[i - 1 - j] as i64;
        }
        let v = (s >> shift).checked_add(res[i - begin]).ok_or(Error::Corrupt("residual overflow"))?;
        out[i] = check(v, lo, hi)?;
    }
    if first >= n {
        return Ok(());
    }
    let (mut x1, mut x2, mut x3, mut x4) = (out[first - 1], out[first - 2], out[first - 3], out[first - 4]);
    let mut bad = false;
    // h[v] lane l is out[i - SCALAR_TAPS - 8 (v + 1) + l], held in registers:
    // reading it back from `out` each sample would make every load wait for
    // the stores of the last few samples to leave the store buffer.
    let mut h = [_mm256_setzero_si256(); NV];
    for (v, hv) in h.iter_mut().enumerate() {
        // SAFETY: first >= SCALAR_TAPS + 8 * NV.
        *hv = unsafe { _mm256_loadu_si256(out.as_ptr().add(first - SCALAR_TAPS - 8 * (v + 1)) as *const __m256i) };
    }
    let rot = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 0);
    let res = &res[first - begin..];
    if NARROW {
        let (c1, c2, c3, c4) = (c1 as i32, c2 as i32, c3 as i32, c4 as i32);
        let (lo, hi) = (lo as i32, hi as i32);
        for (o, &r) in out[first..].iter_mut().zip(res) {
            let mut acc = _mm256_madd_epi16(h[0], cv[0]);
            for v in 1..NV {
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(h[v], cv[v]));
            }
            let q = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let q = _mm_add_epi32(q, _mm_shuffle_epi32::<0b01_00_11_10>(q));
            let q = _mm_add_epi32(q, _mm_shuffle_epi32::<0b00_00_00_01>(q));
            let old = _mm_cvtsi128_si32(q);
            // Shift every history register down one lane for the next sample;
            // lane 7 takes the sample leaving the register (or the scalar taps) above.
            let mut carry = _mm256_set1_epi32(x4);
            for hv in h.iter_mut() {
                let rotated = _mm256_permutevar8x32_epi32(*hv, rot); // lane 7 = old lane 0
                *hv = _mm256_blend_epi32::<0x80>(rotated, carry);
                carry = rotated;
            }
            let s = old
                .wrapping_add(c4.wrapping_mul(x4))
                .wrapping_add(c3.wrapping_mul(x3))
                .wrapping_add(c2.wrapping_mul(x2))
                .wrapping_add(c1.wrapping_mul(x1));
            let v = (s >> shift).wrapping_add(r as i32);
            bad |= v < lo || v > hi || r != (r as i32) as i64;
            *o = v;
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = v;
        }
    } else {
        let mut cv_odd = [_mm256_setzero_si256(); NV];
        for (o, c) in cv_odd.iter_mut().zip(&cv) {
            *o = _mm256_srli_epi64::<32>(*c);
        }
        for (o, &r) in out[first..].iter_mut().zip(res) {
            // 32 x 32 -> 64 bit products of the even lanes, then of the odd ones.
            let mut acc = _mm256_setzero_si256();
            for v in 0..NV {
                acc = _mm256_add_epi64(acc, _mm256_mul_epi32(h[v], cv[v]));
                acc = _mm256_add_epi64(acc, _mm256_mul_epi32(_mm256_srli_epi64::<32>(h[v]), cv_odd[v]));
            }
            let q = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let q = _mm_add_epi64(q, _mm_unpackhi_epi64(q, q));
            let old = _mm_cvtsi128_si64(q);
            let mut carry = _mm256_set1_epi32(x4);
            for hv in h.iter_mut() {
                let rotated = _mm256_permutevar8x32_epi32(*hv, rot);
                *hv = _mm256_blend_epi32::<0x80>(rotated, carry);
                carry = rotated;
            }
            let s = old
                .wrapping_add(c4.wrapping_mul(x4 as i64))
                .wrapping_add(c3.wrapping_mul(x3 as i64))
                .wrapping_add(c2.wrapping_mul(x2 as i64))
                .wrapping_add(c1.wrapping_mul(x1 as i64));
            // Sums stay under 2^51 and valid residuals under 2^40: no wrap.
            let v = (s >> shift).wrapping_add(r);
            bad |= v < lo || v > hi || r.unsigned_abs() >> 40 != 0;
            *o = v as i32;
            x4 = x3;
            x3 = x2;
            x2 = x1;
            x1 = v as i32;
        }
    }
    if bad {
        return Err(Error::Corrupt("decoded sample out of range"));
    }
    Ok(())
}

/// Taps `lpc_neon` applies in scalar code: the newest samples.
#[cfg(target_arch = "aarch64")]
const NEON_SCALAR_TAPS: usize = 4;

/// `lpc_avx2` for NEON, for 16-bit samples whose sums fit 32 bits. The four
/// newest samples are multiplied in scalar code; older history sits in `NV`
/// registers of eight 16-bit lanes, shifted one lane per sample with a
/// single `ext`, and reduced with a widening multiply-accumulate and an
/// across-vector add. Same results as the scalar loop on a valid stream; on
/// a corrupt one both return an error.
#[cfg(target_arch = "aarch64")]
unsafe fn lpc_neon<const NV: usize>(
    coefs: &[i64],
    shift: u32,
    res: &[i64],
    out: &mut [i32],
    begin: usize,
    lo: i64,
    hi: i64,
) -> Result<(), Error> {
    use std::arch::aarch64::*;
    const T: usize = NEON_SCALAR_TAPS;
    let p = coefs.len();
    let n = out.len();
    // cv[v] lane l multiplies out[i - T - 8 (v + 1) + l], that is tap T + 8 (v + 1) - l.
    let mut cv = [unsafe { vdupq_n_s16(0) }; NV];
    for (v, c) in cv.iter_mut().enumerate() {
        let mut lanes = [0i16; 8];
        for (l, lane) in lanes.iter_mut().enumerate() {
            let tap = T + 8 * (v + 1) - l;
            if tap <= p {
                *lane = coefs[tap - 1] as i16;
            }
        }
        *c = unsafe { vld1q_s16(lanes.as_ptr()) };
    }
    // The first samples, until the vector part has all its history.
    let first = begin.max(T + 8 * NV).min(n);
    for i in begin..first {
        let mut s = 0i64;
        for (j, &c) in coefs.iter().enumerate() {
            s += c * out[i - 1 - j] as i64;
        }
        let v = (s >> shift).checked_add(res[i - begin]).ok_or(Error::Corrupt("residual overflow"))?;
        out[i] = check(v, lo, hi)?;
    }
    if first >= n {
        return Ok(());
    }
    let (c1, c2, c3, c4) = (coefs[0] as i32, coefs[1] as i32, coefs[2] as i32, coefs[3] as i32);
    let (mut x1, mut x2, mut x3, mut x4) = (out[first - 1], out[first - 2], out[first - 3], out[first - 4]);
    // h[v] lane l is out[i - T - 8 (v + 1) + l], narrowed (the samples fit).
    let mut h = [unsafe { vdupq_n_s16(0) }; NV];
    for (v, hv) in h.iter_mut().enumerate() {
        let mut lanes = [0i16; 8];
        let at = first - T - 8 * (v + 1);
        for (lane, &x) in lanes.iter_mut().zip(&out[at..at + 8]) {
            *lane = x as i16;
        }
        *hv = unsafe { vld1q_s16(lanes.as_ptr()) };
    }
    let (lo32, hi32) = (lo as i32, hi as i32);
    let mut bad = false;
    for (o, &r) in out[first..].iter_mut().zip(&res[first - begin..]) {
        // SAFETY: register-only NEON operations.
        let old = unsafe {
            let mut acc = vmull_s16(vget_low_s16(h[0]), vget_low_s16(cv[0]));
            acc = vmlal_high_s16(acc, h[0], cv[0]);
            for v in 1..NV {
                acc = vmlal_s16(acc, vget_low_s16(h[v]), vget_low_s16(cv[v]));
                acc = vmlal_high_s16(acc, h[v], cv[v]);
            }
            // Shift every register down a lane; the top lane takes the
            // sample leaving the register above (or the scalar taps).
            let mut carry = vdupq_n_s16(x4 as i16);
            for hv in h.iter_mut() {
                let leaving = *hv;
                *hv = vextq_s16::<1>(*hv, carry);
                carry = leaving; // its lane 0 is what the next register takes
            }
            vaddvq_s32(acc)
        };
        let s = old
            .wrapping_add(c4.wrapping_mul(x4))
            .wrapping_add(c3.wrapping_mul(x3))
            .wrapping_add(c2.wrapping_mul(x2))
            .wrapping_add(c1.wrapping_mul(x1));
        let v = (s >> shift).wrapping_add(r as i32);
        bad |= v < lo32 || v > hi32 || r != (r as i32) as i64;
        *o = v;
        x4 = x3;
        x3 = x2;
        x2 = x1;
        x1 = v;
    }
    if bad {
        return Err(Error::Corrupt("decoded sample out of range"));
    }
    Ok(())
}

/// `lpc_loop` with 32-bit products, for payloads where they cannot overflow.
#[inline(always)]
fn lpc_loop32<const P: usize>(
    rev: &[i32],
    shift: u32,
    res: &[i64],
    out: &mut [i32],
    begin: usize,
    lo: i64,
    hi: i64,
) -> Result<(), Error> {
    let rev: &[i32; P] = rev.try_into().unwrap();
    let mut prev = out[begin - 1];
    for i in begin..out.len() {
        let hist: &[i32; P] = out[i - P..i].try_into().unwrap();
        let mut s = 0i32;
        for j in 0..P - 1 {
            s += hist[j] * rev[j];
        }
        s += prev * rev[P - 1];
        let v = ((s >> shift) as i64).checked_add(res[i - begin]).ok_or(Error::Corrupt("residual overflow"))?;
        prev = check(v, lo, hi)?;
        out[i] = prev;
    }
    Ok(())
}

/// LPC prediction for `i >= begin >= P`, with the order known at compile
/// time so the dot product is unrolled.
#[inline(always)]
fn lpc_loop<const P: usize>(
    rev: &[i64],
    shift: u32,
    res: &[i64],
    out: &mut [i32],
    begin: usize,
    lo: i64,
    hi: i64,
) -> Result<(), Error> {
    let rev: &[i64; P] = rev.try_into().unwrap();
    // The newest sample is kept in a register and added last, so the
    // loop-carried dependency is one multiply-add, not a store, a reload and
    // the whole dot product.
    let mut prev = out[begin - 1] as i64;
    for i in begin..out.len() {
        let hist: &[i32; P] = out[i - P..i].try_into().unwrap();
        let mut s = 0i64;
        for j in 0..P - 1 {
            s += hist[j] as i64 * rev[j];
        }
        s += prev * rev[P - 1];
        let v = (s >> shift).checked_add(res[i - begin]).ok_or(Error::Corrupt("residual overflow"))?;
        out[i] = check(v, lo, hi)?;
        prev = v;
    }
    Ok(())
}

/// Decode one sub-block `out[at..]` of type `typ`; `out[..at]` is history.
fn decode_leaf(
    r: &mut BitReader,
    typ: u64,
    w: u32,
    out: &mut [i32],
    at: usize,
    res: &mut Vec<i64>,
) -> Result<(), Error> {
    let lo = -(1i64 << (w - 1));
    let hi = (1i64 << (w - 1)) - 1;
    let m = out.len() - at;
    let skip = (at == 0) as usize;
    match typ {
        TYPE_CONSTANT => {
            let v = r.read_signed(w)? as i32;
            out[at..].fill(v);
        }
        TYPE_VERBATIM => {
            for o in out[at..].iter_mut() {
                *o = r.read_signed(w)? as i32;
            }
        }
        TYPE_FIXED => {
            let p = r.read(3)? as usize;
            if p > MAX_FIXED_ORDER {
                return Err(Error::Corrupt("fixed order > 4"));
            }
            if at == 0 {
                out[0] = r.read_signed(w)? as i32;
            }
            read_residual(r, m, skip, res)?;
            predict_fixed(p, res, out, at + skip, lo, hi)?;
        }
        _ => {
            let p = r.read(5)? as usize + 1;
            let prec = r.read(4)? as u32 + 1;
            if prec > MAX_PREC {
                return Err(Error::Corrupt("LPC precision > 15"));
            }
            let shift = r.read(5)? as u32;
            let mut coefs = [0i64; MAX_LPC_ORDER];
            for c in coefs[..p].iter_mut() {
                *c = r.read_signed(prec)?;
            }
            if at == 0 {
                out[0] = r.read_signed(w)? as i32;
            }
            read_residual(r, m, skip, res)?;
            predict_lpc(&coefs[..p], shift, res, out, at + skip, lo, hi)?;
        }
    }
    Ok(())
}

/// Decode one version-1 channel payload of `out.len()` samples.
pub fn decode_payload(
    payload: &[u8],
    bps: u32,
    out: &mut [i32],
    res: &mut Vec<i64>,
) -> Result<(), Error> {
    let mut r = BitReader::new(payload);
    let typ = r.read(2)?;
    let wasted = r.read(6)? as u32;
    if wasted >= bps {
        return Err(Error::Corrupt("wasted bits >= bits_per_sample"));
    }
    decode_leaf(&mut r, typ, bps - wasted, out, 0, res)?;
    if wasted > 0 {
        for o in out.iter_mut() {
            *o <<= wasted;
        }
    }
    Ok(())
}

/// The reference channel of a version-2 payload, if it has one (spec 5.5).
pub fn payload_ref(payload: &[u8]) -> Result<Option<usize>, Error> {
    let mut r = BitReader::new(payload);
    if r.read(1)? == 0 {
        return Ok(None);
    }
    r.read(6)?;
    Ok(Some(r.read(16)? as usize))
}

/// Sub-block tree (spec 5.4): a node of at least `MIN_SPLIT` frames above
/// the depth limit starts with a split bit.
fn decode_node(
    r: &mut BitReader,
    w: u32,
    out: &mut [i32],
    at: usize,
    depth: u32,
    res: &mut Vec<i64>,
) -> Result<(), Error> {
    let m = out.len() - at;
    if m >= MIN_SPLIT && depth < MAX_TREE_DEPTH && r.read(1)? == 1 {
        let mid = at + m / 2;
        decode_node(r, w, &mut out[..mid], at, depth + 1, res)?;
        return decode_node(r, w, out, mid, depth + 1, res);
    }
    let typ = r.read(2)?;
    decode_leaf(r, typ, w, out, at, res)
}

/// Decode one version-2 channel payload. `reference` holds the decoded
/// samples of the payload's reference channel for this block, when it has one.
pub fn decode_payload_v2(
    payload: &[u8],
    bps: u32,
    out: &mut [i32],
    res: &mut Vec<i64>,
    reference: Option<&[i32]>,
) -> Result<(), Error> {
    let mut r = BitReader::new(payload);
    let has_ref = r.read(1)? == 1;
    let wasted = r.read(6)? as u32;
    if wasted >= bps {
        return Err(Error::Corrupt("wasted bits >= bits_per_sample"));
    }
    let mut taps = [0i64; MAX_REF_TAPS];
    let (mut ntaps, mut shift, mut delay) = (0usize, 0u32, 0isize);
    if has_ref {
        r.read(16)?; // the channel, resolved by the caller
        ntaps = r.read(4)? as usize + 1;
        let prec = r.read(4)? as u32 + 1;
        if prec > MAX_PREC {
            return Err(Error::Corrupt("reference precision > 15"));
        }
        shift = r.read(5)? as u32;
        delay = r.read_signed(REF_DELAY_BITS)? as isize;
        for c in taps[..ntaps].iter_mut() {
            *c = r.read_signed(prec)?;
        }
    }
    decode_node(&mut r, bps - wasted, out, 0, 0, res)?;
    if !has_ref {
        if wasted > 0 {
            for o in out.iter_mut() {
                *o <<= wasted;
            }
        }
        return Ok(());
    }
    let rf = reference.ok_or(Error::Corrupt("reference channel missing"))?;
    let n = out.len();
    if rf.len() != n {
        return Err(Error::Corrupt("reference channel has the wrong length"));
    }
    // x[i] = (v[i] << wasted) + (sum_k taps[k] * ref[i + k - off] >> shift) with
    // off = ntaps / 2 + delay, reference samples outside the block being zero.
    let off = (ntaps / 2) as isize + delay;
    let lo = -(1i64 << (bps - 1));
    let hi = (1i64 << (bps - 1)) - 1;
    let taps = &taps[..ntaps];
    let edge = |i: usize| -> i64 {
        let mut s = 0i64;
        for (k, &t) in taps.iter().enumerate() {
            let j = i as isize + k as isize - off;
            if j >= 0 && (j as usize) < n {
                s += t * rf[j as usize] as i64;
            }
        }
        s >> shift
    };
    // Frames whose taps all fall inside the block.
    let first = off.clamp(0, n as isize) as usize;
    let last = (n as isize - ntaps as isize + 1 + off).clamp(first as isize, n as isize) as usize;
    let inner = first..last;
    let rf_inner = if inner.is_empty() { &rf[..0] } else { &rf[(first as isize - off) as usize..] };
    for i in (0..inner.start.min(n)).chain(inner.end.max(inner.start).min(n)..n) {
        out[i] = check(((out[i] as i64) << wasted) + edge(i), lo, hi)?;
    }
    let mut bad = false;
    // 32-bit products when sum|tap| * 2^(bps-1) < 2^31 (reference samples
    // are bps-bit values), as for LPC.
    let sum_abs: i64 = taps.iter().map(|t| t.abs()).sum();
    if bps <= 24 && shift >= 1 && (sum_abs << (bps - 1)) < (1i64 << 31) {
        // |prediction| < 2^30 and |v << wasted| < 2^23: all in 32 bits.
        let mut t32 = [0i32; MAX_REF_TAPS];
        for (a, b) in t32.iter_mut().zip(taps) {
            *a = *b as i32;
        }
        let (lo, hi) = (lo as i32, hi as i32);
        ref_add(&mut out[inner.clone()], rf_inner, &t32[..ntaps], wasted, shift);
        // The range check is its own pass, so that both loops vectorize.
        let (mn, mx) = out[inner.clone()].iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        bad |= !inner.is_empty() && (mn < lo || mx > hi);
    } else {
        for (o, win) in out[inner.clone()].iter_mut().zip(rf_inner.windows(ntaps)) {
            let mut s = 0i64;
            for k in 0..ntaps {
                s += taps[k] * win[k] as i64;
            }
            let x = ((*o as i64) << wasted) + (s >> shift);
            bad |= x < lo || x > hi;
            *o = x as i32;
        }
    }
    if bad {
        return Err(Error::Corrupt("decoded sample out of range"));
    }
    Ok(())
}

/// `out[i] = (out[i] << wasted) + (sum_k taps[k] * rf[i + k] >> shift)` in
/// wrapping 32-bit arithmetic (the caller has checked it cannot overflow).
#[inline(always)]
fn ref_add_impl(out: &mut [i32], rf: &[i32], taps: &[i32], wasted: u32, shift: u32) {
    macro_rules! run {
        ($($n:literal)*) => {
            match taps.len() {
                $($n => {
                    let t: &[i32; $n] = taps.try_into().unwrap();
                    for (o, win) in out.iter_mut().zip(rf.windows($n)) {
                        let win: &[i32; $n] = win.try_into().unwrap();
                        let mut s = 0i32;
                        for k in 0..$n {
                            s = s.wrapping_add(t[k].wrapping_mul(win[k]));
                        }
                        *o = (*o << wasted).wrapping_add(s >> shift);
                    }
                })*
                _ => unreachable!(),
            }
        };
    }
    run!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16);
}

/// `ref_add_impl`, compiled for AVX2 where the CPU has it: the baseline
/// instruction set has no 32-bit vector multiply.
fn ref_add(out: &mut [i32], rf: &[i32], taps: &[i32], wasted: u32, shift: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn fast(out: &mut [i32], rf: &[i32], taps: &[i32], wasted: u32, shift: u32) {
            ref_add_impl(out, rf, taps, wasted, shift)
        }
        if have_avx2() {
            // SAFETY: AVX2 was detected.
            return unsafe { fast(out, rf, taps, wasted, shift) };
        }
    }
    ref_add_impl(out, rf, taps, wasted, shift)
}

/// Start offset of every channel's payload inside a block, plus the end.
fn payload_starts(block: &[u8], channels: usize, verify: bool) -> Result<Vec<usize>, Error> {
    let table = 4 + 4 * channels;
    if block.len() < table {
        return Err(Error::Truncated);
    }
    if verify {
        let stored = u32::from_le_bytes(block[..4].try_into().unwrap());
        if crc32c::crc32c(&block[4..]) != stored {
            return Err(Error::Corrupt("block CRC mismatch"));
        }
    }
    let mut starts = Vec::with_capacity(channels + 1);
    let mut pos = table;
    for c in 0..channels {
        starts.push(pos);
        let sz = u32::from_le_bytes(block[4 + 4 * c..8 + 4 * c].try_into().unwrap()) as usize;
        if sz == 0 {
            return Err(Error::Corrupt("empty channel payload"));
        }
        pos += sz;
    }
    if pos != block.len() {
        return Err(Error::Corrupt("payload sizes do not add up to the block size"));
    }
    starts.push(pos);
    Ok(starts)
}

/// Decoded channels of one block that other channels refer to.
type RefCache = Vec<(usize, Vec<i32>)>;

/// Decode channel `c` of a block into `out`, decoding its reference chain
/// first (each reference has a lower index, so the chain ends).
#[allow(clippy::too_many_arguments)]
fn decode_channel(
    block: &[u8],
    starts: &[usize],
    info: &StreamInfo,
    c: usize,
    out: &mut [i32],
    res: &mut Vec<i64>,
    cache: &mut RefCache,
    keep: bool,
    depth: u32,
) -> Result<(), Error> {
    let n = out.len();
    let payload = &block[starts[c]..starts[c + 1]];
    if info.version == VERSION_V1 {
        return decode_payload(payload, info.bits_per_sample, out, res);
    }
    if let Some(hit) = cache.iter().find(|e| e.0 == c) {
        out.copy_from_slice(&hit.1);
        return Ok(());
    }
    match payload_ref(payload)? {
        None => decode_payload_v2(payload, info.bits_per_sample, out, res, None)?,
        Some(r) => {
            if r >= c {
                return Err(Error::Corrupt("reference channel is not an earlier channel"));
            }
            if depth >= MAX_REF_DEPTH {
                return Err(Error::Corrupt("reference chain too long"));
            }
            if !cache.iter().any(|e| e.0 == r) {
                let mut tmp = vec![0i32; n];
                decode_channel(block, starts, info, r, &mut tmp, res, cache, false, depth + 1)?;
                if !cache.iter().any(|e| e.0 == r) {
                    cache.push((r, tmp));
                }
            }
            let rf = &cache.iter().find(|e| e.0 == r).unwrap().1;
            decode_payload_v2(payload, info.bits_per_sample, out, res, Some(rf))?;
        }
    }
    if keep && !cache.iter().any(|e| e.0 == c) {
        cache.push((c, out.to_vec()));
    }
    Ok(())
}

struct Job<'a, T> {
    block: &'a [u8],
    n: usize,
    r0: usize,
    r1: usize,
    out: &'a mut [T],
}

fn run_job<T: Sample>(
    job: Job<T>,
    info: &StreamInfo,
    sel: &[usize],
    verify: bool,
    buf: &mut (Vec<i32>, Vec<i64>),
) -> Result<(), Error> {
    let (scale, shift) = conv(info.bits_per_sample);
    let nsel = sel.len();
    let starts = payload_starts(job.block, info.channels as usize, verify)?;
    let mut cache = RefCache::new();
    // Selected channels that later selected channels refer to are kept.
    let mut needed = Vec::new();
    if info.version != VERSION_V1 {
        for &c in sel {
            if let Some(r) = payload_ref(&job.block[starts[c]..starts[c + 1]])? {
                needed.push(r);
            }
        }
    }
    if nsel == 1 {
        buf.0.clear();
        buf.0.resize(job.n, 0);
        decode_channel(job.block, &starts, info, sel[0], &mut buf.0, &mut buf.1, &mut cache, false, 0)?;
        interleave(&buf.0[job.r0..job.r1], job.out, 1, 0, scale, shift);
        return Ok(());
    }
    // Every channel is decoded into its own column first, and the columns
    // are then woven into the output a few hundred frames at a time, so the
    // strided writes stay in the first-level cache.
    let stride = job.n + PLANAR_GAP;
    buf.0.clear();
    buf.0.resize(stride * nsel, 0);
    for (s, &c) in sel.iter().enumerate() {
        let keep = needed.contains(&c);
        decode_channel(job.block, &starts, info, c, &mut buf.0[s * stride..s * stride + job.n], &mut buf.1, &mut cache, keep, 0)?;
    }
    weave(&buf.0, stride, job.r0, job.r1, job.out, nsel, scale, shift);
    Ok(())
}

/// Write columns `[r0, r1)` of the planar buffer into the row-major output,
/// up to eight channels at a time: the output is then written nearly in
/// order, which the store path handles far better than one strided pass per
/// channel.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn weave_impl<T: Sample>(planar: &[i32], stride: usize, r0: usize, r1: usize, out: &mut [T], nsel: usize, scale: f32, shift: u32) {
    let mut s0 = 0;
    while s0 < nsel {
        let g = (nsel - s0).min(8);
        macro_rules! group {
            ($($n:literal)*) => {
                match g {
                    $($n => {
                        let cols: [&[i32]; $n] = std::array::from_fn(|k| &planar[(s0 + k) * stride + r0..(s0 + k) * stride + r1]);
                        for (j, row) in out.chunks_exact_mut(nsel).enumerate() {
                            let row: &mut [T; $n] = (&mut row[s0..s0 + $n]).try_into().unwrap();
                            for k in 0..$n {
                                row[k] = T::convert(cols[k][j], scale, shift);
                            }
                        }
                    })*
                    _ => unreachable!(),
                }
            };
        }
        group!(1 2 3 4 5 6 7 8);
        s0 += g;
    }
}

#[allow(clippy::too_many_arguments)]
fn weave<T: Sample>(planar: &[i32], stride: usize, r0: usize, r1: usize, out: &mut [T], nsel: usize, scale: f32, shift: u32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn fast<T: Sample>(planar: &[i32], stride: usize, r0: usize, r1: usize, out: &mut [T], nsel: usize, scale: f32, shift: u32) {
            weave_impl(planar, stride, r0, r1, out, nsel, scale, shift)
        }
        if have_avx2() {
            // SAFETY: AVX2 was detected.
            return unsafe { fast(planar, stride, r0, r1, out, nsel, scale, shift) };
        }
    }
    weave_impl(planar, stride, r0, r1, out, nsel, scale, shift)
}

/// Frames between the columns of the planar buffer: keeps columns of 4096
/// frames from sharing an offset within a page (and so a cache set).
const PLANAR_GAP: usize = 40;

/// Write one decoded channel into column `s` of the row-major output.
#[inline]
fn interleave<T: Sample>(src: &[i32], out: &mut [T], nsel: usize, s: usize, scale: f32, shift: u32) {
    if nsel == 1 {
        for (o, &v) in out.iter_mut().zip(src) {
            *o = T::convert(v, scale, shift);
        }
    } else {
        assert!(s < nsel && out.len() >= src.len() * nsel);
        // SAFETY: `dst` starts at out[s] and advances `nsel` per frame, so it
        // stays below out[src.len() * nsel].
        let mut dst = unsafe { out.as_mut_ptr().add(s) };
        for &v in src {
            unsafe {
                *dst = T::convert(v, scale, shift);
                dst = dst.add(nsel);
            }
        }
    }
}

/// The same block, channels decoded in parallel (for windows of few blocks).
fn run_job_par<T: Sample>(
    job: Job<T>,
    info: &StreamInfo,
    sel: &[usize],
    verify: bool,
) -> Result<(), Error> {
    let (scale, shift) = conv(info.bits_per_sample);
    let nsel = sel.len();
    let starts = payload_starts(job.block, info.channels as usize, verify)?;
    let decoded: Vec<Vec<i32>> = sel
        .par_iter()
        .map_init(Vec::new, |res, &c| {
            let mut out = vec![0i32; job.n];
            // Each task resolves its own references: a shared one is decoded twice.
            decode_channel(job.block, &starts, info, c, &mut out, res, &mut RefCache::new(), false, 0).map(|_| out)
        })
        .collect::<Result<_, _>>()?;
    for (s, ch) in decoded.iter().enumerate() {
        interleave(&ch[job.r0..job.r1], job.out, nsel, s, scale, shift);
    }
    Ok(())
}

fn conv(bps: u32) -> (f32, u32) {
    ((-(bps as i32 - 1) as f32).exp2(), 16u32.saturating_sub(bps))
}

/// Decode frames `[frame_lo, frame_hi)` of channels `sel` into `out`
/// (`(frame_hi - frame_lo) x sel.len()`, row-major).
///
/// `data` holds the entry bytes from `offsets[0]` on; `offsets` are the
/// entry's `block_offset[first_block ..= first_block + m]` for the `m`
/// blocks in `data`, which must cover the window.
#[allow(clippy::too_many_arguments)]
pub fn decode_range<T: Sample>(
    info: &StreamInfo,
    data: &[u8],
    offsets: &[u64],
    first_block: u64,
    sel: &[usize],
    frame_lo: u64,
    frame_hi: u64,
    verify: bool,
    threads: usize,
    out: &mut [T],
) -> Result<(), Error> {
    let nsel = sel.len();
    if frame_lo > frame_hi || frame_hi > info.num_frames {
        return Err(Error::Invalid(format!(
            "frames [{frame_lo}, {frame_hi}) outside [0, {})",
            info.num_frames
        )));
    }
    if let Some(&c) = sel.iter().find(|&&c| c >= info.channels as usize) {
        return Err(Error::Invalid(format!("channel {c} >= channels {}", info.channels)));
    }
    if std::mem::size_of::<T>() == 2 && info.bits_per_sample > 16 {
        return Err(Error::Invalid("int16 output needs bits_per_sample <= 16".into()));
    }
    if Some(out.len() as u64) != (frame_hi - frame_lo).checked_mul(nsel as u64) {
        return Err(Error::Invalid("output buffer has the wrong size".into()));
    }
    if frame_lo == frame_hi || nsel == 0 {
        return Ok(());
    }
    let b = info.block_size as u64;
    let (k0, k1) = (frame_lo / b, (frame_hi - 1) / b);
    if k0 < first_block || k1 + 1 >= first_block.saturating_add(offsets.len() as u64) {
        return Err(Error::Invalid("offsets do not cover the requested frames".into()));
    }
    let base = offsets[0];
    let mut jobs = Vec::with_capacity((k1 - k0 + 1) as usize);
    let mut rest = out;
    for k in k0..=k1 {
        let i = (k - first_block) as usize;
        // In the stream layout a frame header precedes the block.
        let (a, z) = (offsets[i].saturating_add(info.block_prefix() as u64), offsets[i + 1]);
        if a < base || z < a || z - base > data.len() as u64 {
            return Err(Error::Invalid("block offsets outside the data".into()));
        }
        let r0 = (frame_lo.max(k * b) - k * b) as usize;
        let r1 = (frame_hi.min((k + 1) * b) - k * b) as usize;
        let (mine, tail) = rest.split_at_mut((r1 - r0) * nsel);
        rest = tail;
        jobs.push(Job {
            block: &data[(a - base) as usize..(z - base) as usize],
            n: info.block_frames(k),
            r0,
            r1,
            out: mine,
        });
    }
    if threads <= 1 {
        let mut buf = (Vec::new(), Vec::new());
        jobs.into_iter().try_for_each(|j| run_job(j, info, sel, verify, &mut buf))
    } else if jobs.len() < threads && nsel > 1 {
        pool(threads).install(|| jobs.into_iter().try_for_each(|j| run_job_par(j, info, sel, verify)))
    } else {
        pool(threads).install(|| {
            jobs.into_par_iter()
                .try_for_each_init(|| (Vec::new(), Vec::new()), |buf, j| run_job(j, info, sel, verify, buf))
        })
    }
}

/// Decode a whole entry: header and every frame of every channel.
pub fn decode_all(data: &[u8], verify: bool, threads: usize) -> Result<(Header, Vec<i32>), Error> {
    let h = Header::parse(data)?;
    let info = h.info;
    let end = *h.block_offsets.last().unwrap();
    // A stream-layout entry continues after its last block (the trailer).
    if end != data.len() as u64 && !(info.is_stream() && end < data.len() as u64) {
        return Err(Error::Invalid("entry size does not match the block index".into()));
    }
    let c = info.channels as usize;
    let sel: Vec<usize> = (0..c).collect();
    let total = (info.num_frames as usize)
        .checked_mul(c)
        .ok_or(Error::Invalid("entry too large to decode in memory".into()))?;
    let mut out = vec![0i32; total];
    let start = h.block_offsets[0] as usize;
    decode_range(
        &info,
        &data[start..],
        &h.block_offsets,
        0,
        &sel,
        0,
        info.num_frames,
        verify,
        threads,
        &mut out,
    )?;
    Ok((h, out))
}


/// What `verify` found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified {
    pub frames: u64,
    pub channels: u32,
    /// Whether the entry carries an MD5 of its audio; it matched if so.
    pub has_md5: bool,
}

/// Decode a whole entry, checking every CRC and, when the entry carries one,
/// the MD5 of the decoded audio (spec 6).
pub fn verify(data: &[u8], threads: usize) -> Result<Verified, Error> {
    let (h, samples) = decode_all(data, true, threads)?;
    if let Some(want) = h.md5 {
        let got = if h.info.sample_format == FORMAT_INT {
            crate::md5::of_samples(&samples, h.info.bits_per_sample)
        } else {
            let mut f = vec![0f32; samples.len()];
            crate::float::samples_to_f32(&h.info, &samples, &mut f);
            crate::md5::of_f32(&f)
        };
        if got != want {
            return Err(Error::Corrupt("audio MD5 mismatch"));
        }
    }
    Ok(Verified { frames: h.info.num_frames, channels: h.info.channels, has_md5: h.md5.is_some() })
}
