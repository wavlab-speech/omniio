//! Encoder-side linear prediction analysis (non-normative, spec section 9).

/// Tukey(0.5) window of length n, as FLAC uses by default.
pub fn tukey(n: usize, p: f64) -> Vec<f64> {
    let mut w = vec![1.0; n];
    let np = ((p / 2.0) * n as f64) as usize;
    if np > 1 {
        for i in 0..np {
            let v = 0.5 - 0.5 * (std::f64::consts::PI * i as f64 / (np - 1) as f64).cos();
            w[i] = v;
            w[n - 1 - i] = v;
        }
    }
    w
}

/// Largest magnitude `xcorr_i16` accepts: the sum of two products then fits
/// in 29 bits, and four such sums in an `i32`.
pub const XCORR_MAX: i32 = (1 << 14) - 1;

/// Exact integer cross-correlation `out[l] = sum_{i >= l} a[i] * b[i - l]`
/// for `l` in `0..L`, of samples within `+-XCORR_MAX`. With `a == b` it is
/// the autocorrelation. `simd` selects the AVX2 kernel (the caller checked
/// the CPU); both paths compute the same integers.
pub fn xcorr_i16<const L: usize>(a: &[i16], b: &[i16], simd: bool) -> [i64; L] {
    let n = a.len().min(b.len());
    debug_assert!(a.iter().chain(b).all(|&v| (v as i32).abs() <= XCORR_MAX));
    let mut out = [0i64; L];
    let scalar = |out: &mut [i64; L], from: usize, to: usize| {
        for i in from..to {
            for l in 0..L.min(i + 1) {
                out[l] += a[i] as i64 * b[i - l] as i64;
            }
        }
    };
    let head = n.min(L - 1);
    scalar(&mut out, 0, head);
    #[allow(unused_mut)]
    let mut done = head;
    #[cfg(target_arch = "x86_64")]
    if simd && n >= head + 16 {
        // SAFETY: the caller checked for AVX2; the kernel reads a[i], b[i - l]
        // only for head <= i < done <= n and l < L <= head + 1.
        done = unsafe { xcorr_avx2::<L>(&a[..n], &b[..n], head, &mut out) };
    }
    #[cfg(target_arch = "aarch64")]
    if simd && n >= head + 16 {
        // SAFETY: NEON is part of AArch64; bounds as for the AVX2 kernel.
        done = unsafe { xcorr_neon::<L>(&a[..n], &b[..n], head, &mut out) };
    }
    let _ = simd;
    scalar(&mut out, done, n);
    out
}

/// One step of the NEON correlation kernels: `acc += a[0..16] * b[0..16]`
/// lane by lane, four 16 x 16 -> 32 bit products into each lane.
///
/// SAFETY: 16 samples must be readable at `a` and at `b`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mla16(acc: std::arch::aarch64::int32x4_t, a: *const i16, b: *const i16) -> std::arch::aarch64::int32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let (a0, a1) = (vld1q_s16(a), vld1q_s16(a.add(8)));
        let (b0, b1) = (vld1q_s16(b), vld1q_s16(b.add(8)));
        let acc = vmlal_s16(acc, vget_low_s16(a0), vget_low_s16(b0));
        let acc = vmlal_high_s16(acc, a0, b0);
        let acc = vmlal_s16(acc, vget_low_s16(a1), vget_low_s16(b1));
        vmlal_high_s16(acc, a1, b1)
    }
}

/// Steps of 16 samples a 32-bit lane can take before it must be widened:
/// four products under 2^28 each per step.
#[cfg(target_arch = "aarch64")]
const NEON_STEPS: usize = 2;

#[cfg(target_arch = "aarch64")]
unsafe fn xcorr_neon<const L: usize>(a: &[i16], b: &[i16], from: usize, out: &mut [i64; L]) -> usize {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut i = from;
    while i + 16 <= n {
        let mut acc = [unsafe { vdupq_n_s32(0) }; L];
        let mut steps = 0;
        while steps < NEON_STEPS && i + 16 <= n {
            for (l, acc) in acc.iter_mut().enumerate() {
                // SAFETY: i + 16 <= n, and l < L <= from + 1 <= i + 1.
                *acc = unsafe { mla16(*acc, a.as_ptr().add(i), b.as_ptr().add(i - l)) };
            }
            i += 16;
            steps += 1;
        }
        for (o, acc) in out.iter_mut().zip(&acc) {
            *o += unsafe { vaddlvq_s32(*acc) };
        }
    }
    i
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn xcorr_avx2<const L: usize>(a: &[i16], b: &[i16], from: usize, out: &mut [i64; L]) -> usize {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut i = from;
    while i + 16 <= n {
        // Up to four steps of 16 samples: each lane of `acc[l]` gains two
        // products (< 2^29 together) per step.
        let mut acc = [_mm256_setzero_si256(); L];
        let mut steps = 0;
        while steps < 4 && i + 16 <= n {
            // SAFETY: i + 16 <= n, and l < L <= from + 1 <= i + 1.
            let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i) };
            for (l, acc) in acc.iter_mut().enumerate() {
                let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i - l) as *const __m256i) };
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(va, vb));
            }
            i += 16;
            steps += 1;
        }
        for (l, acc) in acc.iter().enumerate() {
            let mut lanes = [0i32; 8];
            // SAFETY: `lanes` is 32 bytes.
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, *acc) };
            out[l] += lanes.iter().map(|&v| v as i64).sum::<i64>();
        }
    }
    i
}

/// Zero frames `autocorr_i16_padded` needs before the data.
pub const AUTOCORR_LEAD: usize = 32;

/// Exact integer autocorrelation, lags `0..L` (`L <= 33`), of the samples
/// `buf[AUTOCORR_LEAD..]`, which the caller has surrounded with zeros:
/// `AUTOCORR_LEAD` of them in front, and enough behind to make the data a
/// multiple of 16 frames. The padding lets every frame go through the vector
/// kernel, with no scalar start or end. Samples within `+-XCORR_MAX`.
pub fn autocorr_i16_padded<const L: usize>(buf: &[i16], simd: bool) -> [i64; L] {
    debug_assert!(L <= AUTOCORR_LEAD + 1 && (buf.len() - AUTOCORR_LEAD) % 16 == 0);
    debug_assert!(buf.iter().all(|&v| (v as i32).abs() <= XCORR_MAX));
    let mut out = [0i64; L];
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller checked for AVX2; see `autocorr_padded_avx2`.
        unsafe { autocorr_padded_avx2::<L>(buf, &mut out) };
        return out;
    }
    #[cfg(target_arch = "aarch64")]
    if simd {
        // SAFETY: NEON is part of AArch64; see `autocorr_padded_neon`.
        unsafe { autocorr_padded_neon::<L>(buf, &mut out) };
        return out;
    }
    let _ = simd;
    for i in AUTOCORR_LEAD..buf.len() {
        for (l, o) in out.iter_mut().enumerate() {
            *o += buf[i] as i64 * buf[i - l] as i64;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn autocorr_padded_avx2<const L: usize>(buf: &[i16], out: &mut [i64; L]) {
    use std::arch::x86_64::*;
    let n = buf.len();
    let mut i = AUTOCORR_LEAD;
    // 64-bit totals, four lanes for each half of the 32-bit sums.
    let mut total = [_mm256_setzero_si256(); L];
    while i < n {
        // Up to four steps of 16 samples: each lane of `acc[l]` gains two
        // products (< 2^29 together) per step.
        let mut acc = [_mm256_setzero_si256(); L];
        let mut steps = 0;
        while steps < 4 && i < n {
            // SAFETY: i + 16 <= n (the data is a multiple of 16 frames) and
            // l < L <= AUTOCORR_LEAD + 1 <= i + 1.
            let va = unsafe { _mm256_loadu_si256(buf.as_ptr().add(i) as *const __m256i) };
            for (l, acc) in acc.iter_mut().enumerate() {
                let vb = unsafe { _mm256_loadu_si256(buf.as_ptr().add(i - l) as *const __m256i) };
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(va, vb));
            }
            i += 16;
            steps += 1;
        }
        for (t, acc) in total.iter_mut().zip(&acc) {
            let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(*acc));
            let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(*acc));
            *t = _mm256_add_epi64(*t, _mm256_add_epi64(lo, hi));
        }
    }
    for (o, t) in out.iter_mut().zip(&total) {
        let mut lanes = [0i64; 4];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, *t) };
        *o = lanes.iter().sum();
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn autocorr_padded_neon<const L: usize>(buf: &[i16], out: &mut [i64; L]) {
    use std::arch::aarch64::*;
    let n = buf.len();
    let mut i = AUTOCORR_LEAD;
    // 64-bit totals, two lanes per lag.
    let mut total = [unsafe { vdupq_n_s64(0) }; L];
    while i < n {
        let mut acc = [unsafe { vdupq_n_s32(0) }; L];
        let mut steps = 0;
        while steps < NEON_STEPS && i < n {
            for (l, acc) in acc.iter_mut().enumerate() {
                // SAFETY: i + 16 <= n (the data is a multiple of 16 frames)
                // and l < L <= AUTOCORR_LEAD + 1 <= i + 1.
                *acc = unsafe { mla16(*acc, buf.as_ptr().add(i), buf.as_ptr().add(i - l)) };
            }
            i += 16;
            steps += 1;
        }
        for (t, acc) in total.iter_mut().zip(&acc) {
            *t = unsafe { vpadalq_s32(*t, *acc) };
        }
    }
    for (o, t) in out.iter_mut().zip(&total) {
        *o = unsafe { vaddvq_s64(*t) };
    }
}

/// Exact cross-correlations of a channel with a reference around lag zero,
/// and the channel's energy, in one pass:
/// `out[k] = sum_i a[i] * b[i + k]` for `k` in `0..L`, `out[L] = sum_i a[i]^2`.
/// `a.len()` is a multiple of 16 and `b.len() >= a.len() + L + 15`; the caller
/// pads both with zeros (so `b[i + k]` is the reference at frame
/// `i + k - lead` for whatever lead it gave `b`). Samples within `+-XCORR_MAX`.
pub fn cross_i16_padded<const L: usize>(a: &[i16], b: &[i16], simd: bool) -> ([i64; L], i64) {
    debug_assert!(a.len() % 16 == 0 && b.len() >= a.len() + L + 15);
    let mut out = [0i64; L];
    let mut energy = 0i64;
    #[cfg(target_arch = "x86_64")]
    if simd {
        // SAFETY: the caller checked for AVX2; see `cross_padded_avx2`.
        unsafe { cross_padded_avx2::<L>(a, b, &mut out, &mut energy) };
        return (out, energy);
    }
    #[cfg(target_arch = "aarch64")]
    if simd {
        // SAFETY: NEON is part of AArch64; see `cross_padded_neon`.
        unsafe { cross_padded_neon::<L>(a, b, &mut out, &mut energy) };
        return (out, energy);
    }
    let _ = simd;
    for (i, &v) in a.iter().enumerate() {
        energy += v as i64 * v as i64;
        for (k, o) in out.iter_mut().enumerate() {
            *o += v as i64 * b[i + k] as i64;
        }
    }
    (out, energy)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cross_padded_avx2<const L: usize>(a: &[i16], b: &[i16], out: &mut [i64; L], energy: &mut i64) {
    use std::arch::x86_64::*;
    let n = a.len();
    let widen = |v: __m256i| {
        let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(v));
        _mm256_add_epi64(lo, hi)
    };
    let mut total = [_mm256_setzero_si256(); L];
    let mut total_e = _mm256_setzero_si256();
    let mut i = 0;
    while i < n {
        let mut acc = [_mm256_setzero_si256(); L];
        let mut acc_e = _mm256_setzero_si256();
        let mut steps = 0;
        while steps < 4 && i < n {
            // SAFETY: i + 16 <= n = a.len(), and i + k + 16 <= n + L + 15 <= b.len().
            let va = unsafe { _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i) };
            acc_e = _mm256_add_epi32(acc_e, _mm256_madd_epi16(va, va));
            for (k, acc) in acc.iter_mut().enumerate() {
                let vb = unsafe { _mm256_loadu_si256(b.as_ptr().add(i + k) as *const __m256i) };
                *acc = _mm256_add_epi32(*acc, _mm256_madd_epi16(va, vb));
            }
            i += 16;
            steps += 1;
        }
        for (t, acc) in total.iter_mut().zip(&acc) {
            *t = _mm256_add_epi64(*t, widen(*acc));
        }
        total_e = _mm256_add_epi64(total_e, widen(acc_e));
    }
    let sum = |v: __m256i| {
        let mut lanes = [0i64; 4];
        // SAFETY: `lanes` is 32 bytes.
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
        lanes.iter().sum::<i64>()
    };
    for (o, t) in out.iter_mut().zip(&total) {
        *o = sum(*t);
    }
    *energy = sum(total_e);
}

#[cfg(target_arch = "aarch64")]
unsafe fn cross_padded_neon<const L: usize>(a: &[i16], b: &[i16], out: &mut [i64; L], energy: &mut i64) {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut total = [unsafe { vdupq_n_s64(0) }; L];
    let mut total_e = unsafe { vdupq_n_s64(0) };
    let mut i = 0;
    while i < n {
        let mut acc = [unsafe { vdupq_n_s32(0) }; L];
        let mut acc_e = unsafe { vdupq_n_s32(0) };
        let mut steps = 0;
        while steps < NEON_STEPS && i < n {
            // SAFETY: i + 16 <= n = a.len(), and i + k + 16 <= n + L + 15 <= b.len().
            acc_e = unsafe { mla16(acc_e, a.as_ptr().add(i), a.as_ptr().add(i)) };
            for (k, acc) in acc.iter_mut().enumerate() {
                *acc = unsafe { mla16(*acc, a.as_ptr().add(i), b.as_ptr().add(i + k)) };
            }
            i += 16;
            steps += 1;
        }
        for (t, acc) in total.iter_mut().zip(&acc) {
            *t = unsafe { vpadalq_s32(*t, *acc) };
        }
        total_e = unsafe { vpadalq_s32(total_e, acc_e) };
    }
    for (o, t) in out.iter_mut().zip(&total) {
        *o = unsafe { vaddvq_s64(*t) };
    }
    *energy = unsafe { vaddvq_s64(total_e) };
}

/// Predictors of every order from a Levinson-Durbin recursion, without
/// allocation: `coefs(p)` is the order-`p` predictor `c` with
/// `x[i] ~ sum_j c[j] * x[i-1-j]`, `err[p - 1]` its prediction error energy.
pub struct Solutions {
    /// Allocated on first use, so that a default value costs nothing.
    rows: Vec<[f64; 32]>,
    pub err: [f64; 32],
    len: usize,
}

impl Default for Solutions {
    fn default() -> Self {
        Solutions { rows: Vec::new(), err: [0.0; 32], len: 0 }
    }
}

impl Solutions {
    /// Number of orders computed (orders `1..=len()`).
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn coefs(&self, order: usize) -> &[f64] {
        &self.rows[order - 1][..order]
    }
}

/// Levinson-Durbin for orders `1..=max_order` (at most 32) into `out`.
pub fn levinson(autoc: &[f64], max_order: usize, out: &mut Solutions) {
    out.len = 0;
    if out.rows.is_empty() {
        out.rows.resize(32, [0.0; 32]);
    }
    let mut err = autoc[0];
    if err <= 0.0 {
        return;
    }
    let mut lpc = [0.0f64; 32];
    for i in 0..max_order.min(32) {
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        let mut j = 0;
        while j < (i >> 1) {
            let tmp = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
            j += 1;
        }
        if i & 1 == 1 {
            lpc[j] += lpc[j] * r;
        }
        err *= 1.0 - r * r;
        for (o, v) in out.rows[i][..=i].iter_mut().zip(&lpc) {
            *o = -v;
        }
        out.err[i] = err.max(0.0);
        out.len = i + 1;
        if err <= 0.0 || !err.is_finite() {
            break;
        }
    }
}

/// The prediction error energies of `levinson` only (`err[p - 1]` for order
/// `p`), without keeping the predictors: for callers that just estimate.
/// Returns the number of orders computed.
pub fn levinson_errors(autoc: &[f64], max_order: usize, errs: &mut [f64; 32]) -> usize {
    let mut err = autoc[0];
    if err <= 0.0 {
        return 0;
    }
    let mut lpc = [0.0f64; 32];
    let mut len = 0;
    for i in 0..max_order.min(32) {
        let mut r = -autoc[i + 1];
        for j in 0..i {
            r -= lpc[j] * autoc[i - j];
        }
        r /= err;
        lpc[i] = r;
        let mut j = 0;
        while j < (i >> 1) {
            let tmp = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * tmp;
            j += 1;
        }
        if i & 1 == 1 {
            lpc[j] += lpc[j] * r;
        }
        err *= 1.0 - r * r;
        errs[i] = err.max(0.0);
        len = i + 1;
        if err <= 0.0 || !err.is_finite() {
            break;
        }
    }
    len
}

/// Quantize to `prec`-bit signed integers with a right shift, carrying the
/// rounding error forward. Writes the coefficients to `q` and returns the
/// shift; None if the coefficients are too large to code.
pub fn quantize(c: &[f64], prec: u32, q: &mut Vec<i32>) -> Option<u32> {
    let cmax = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if cmax <= 0.0 || !cmax.is_finite() {
        return None;
    }
    // cmax < 2^e: the binary exponent, read from the bits (exact and the
    // same everywhere, unlike a library logarithm).
    let e = (((cmax.to_bits() >> 52) & 0x7ff) as i32 - 1023).max(-1022) + 1;
    let shift = prec as i32 - 1 - e;
    if shift < 0 {
        return None;
    }
    let shift = shift.min(31) as u32;
    let qmax = (1i64 << (prec - 1)) - 1;
    let qmin = -(1i64 << (prec - 1));
    let scale = (1u64 << shift) as f64;
    let mut carry = 0.0;
    q.clear();
    q.extend(c.iter().map(|&v| {
        carry += v * scale;
        // Nearest integer, halves away from zero, without a library call.
        let r = ((carry + 0.5f64.copysign(carry)) as i64).clamp(qmin, qmax);
        carry -= r as f64;
        r as i32
    }));
    Some(shift)
}

/// Solve the symmetric positive definite system `a x = b` of size `n <= N`
/// by Cholesky factorization. None if `a` is not positive definite.
pub fn solve_spd<const N: usize>(a: &[[f64; N]; N], b: &[f64; N], n: usize) -> Option<[f64; N]> {
    let mut l = [[0.0f64; N]; N];
    for p in 0..n {
        for q in 0..=p {
            let mut s = a[p][q];
            for k in 0..q {
                s -= l[p][k] * l[q][k];
            }
            if p == q {
                if !(s > 0.0) {
                    return None;
                }
                l[p][q] = s.sqrt();
            } else {
                l[p][q] = s / l[q][q];
            }
        }
    }
    let mut y = [0.0f64; N];
    for p in 0..n {
        let mut s = b[p];
        for k in 0..p {
            s -= l[p][k] * y[k];
        }
        y[p] = s / l[p][p];
    }
    let mut x = [0.0f64; N];
    for p in (0..n).rev() {
        let mut s = y[p];
        for k in p + 1..n {
            s -= l[k][p] * x[k];
        }
        x[p] = s / l[p][p];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xcorr_kernels_agree() {
        let mut s = 0x2545f4914f6cdd1du64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for n in [0usize, 1, 15, 16, 31, 32, 33, 47, 48, 49, 64, 100, 125, 250, 500, 1000, 4096] {
            for extreme in [false, true] {
                let make = |next: &mut dyn FnMut() -> u64| -> Vec<i16> {
                    (0..n)
                        .map(|_| {
                            let r = next();
                            if extreme { if r & 1 == 0 { XCORR_MAX as i16 } else { -(XCORR_MAX as i16) } } else { (r % 32767) as i16 - XCORR_MAX as i16 }
                        })
                        .collect()
                };
                let (a, b) = (make(&mut next), make(&mut next));
                assert_eq!(xcorr_i16::<16>(&a, &b, true), xcorr_i16::<16>(&a, &b, false), "L=16 n={n}");
                assert_eq!(xcorr_i16::<33>(&a, &b, true), xcorr_i16::<33>(&a, &b, false), "L=33 n={n}");
                assert_eq!(xcorr_i16::<33>(&a, &a, true), xcorr_i16::<33>(&a, &a, false), "auto L=33 n={n}");
                // the padded autocorrelation
                let mut padded = vec![0i16; AUTOCORR_LEAD];
                padded.extend_from_slice(&a);
                padded.resize(AUTOCORR_LEAD + n.div_ceil(16) * 16, 0);
                let want33 = xcorr_i16::<33>(&a, &a, false);
                assert_eq!(autocorr_i16_padded::<33>(&padded, true), want33, "padded simd n={n}");
                assert_eq!(autocorr_i16_padded::<33>(&padded, false), want33, "padded scalar n={n}");
                assert_eq!(autocorr_i16_padded::<13>(&padded, true).to_vec(), want33[..13].to_vec(), "padded 13 n={n}");
                // the padded cross-correlation
                let n16 = n.div_ceil(16) * 16;
                let mut ap = a.clone();
                ap.resize(n16, 0);
                let mut bp = vec![0i16; 4];
                bp.extend_from_slice(&b);
                bp.resize(n16 + 9 + 15 + 4, 0);
                let want: Vec<i64> = (0..9usize)
                    .map(|k| (0..n).map(|i| { let j = i as isize + k as isize - 4; if j >= 0 && (j as usize) < n { a[i] as i64 * b[j as usize] as i64 } else { 0 } }).sum())
                    .collect();
                let e: i64 = a.iter().map(|&v| v as i64 * v as i64).sum();
                for simd in [true, false] {
                    let (c, en) = cross_i16_padded::<9>(&ap, &bp, simd);
                    assert_eq!((c.to_vec(), en), (want.clone(), e), "cross simd={simd} n={n}");
                }
                // against the definition
                let want: Vec<i64> = (0..16).map(|l| (l..n).map(|i| a[i] as i64 * b[i - l] as i64).sum()).collect();
                assert_eq!(xcorr_i16::<16>(&a, &b, true).to_vec(), want, "definition n={n}");
            }
        }
    }
}
