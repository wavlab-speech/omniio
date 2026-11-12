//! Reference encoder. Bitstream choices follow spec section 5; the search
//! (sub-block tree, predictor, order, precision, partitioning, reference
//! channel) is non-normative.
//!
//! Per payload the encoder decides how to split the block into sub-blocks
//! from cheap estimates (or by exact rate at the top levels). Per sub-block it
//! makes one pass to rank the fixed predictors, one autocorrelation pass and
//! a Levinson recursion to rank the LPC orders, and then computes the
//! residual and a partition plan only for the few candidates the level asks
//! for.

use rayon::prelude::*;

use crate::bits::BitWriter;
use crate::format::*;
use crate::lpc;
use crate::Error;

#[derive(Clone, Debug)]
pub struct EncoderConfig {
    /// Frames per block: the unit of random access.
    pub block_size: u32,
    /// 0 (fastest) ..= 8 (smallest).
    pub level: u8,
    /// Encoder threads; 1 encodes on the calling thread. Output does not
    /// depend on it.
    pub threads: usize,
    /// Longest chain of reference channels a channel may depend on.
    /// 0: every channel is coded independently. 1 (default): a channel may
    /// be predicted from an independently coded one, so reading one channel
    /// decodes at most two. Larger values allow chains (up to 8).
    pub ref_depth: u8,
    /// Store an MD5 of the audio (spec 6), as FLAC does. Costs about a third
    /// of the encoding time at the default level.
    pub md5: bool,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        EncoderConfig { block_size: 4096, level: 5, threads: 1, ref_depth: 1, md5: false }
    }
}

struct Params {
    max_lpc: usize,
    /// How many LPC orders, best by estimate, to code exactly; 0 = all.
    orders_tried: usize,
    /// Estimated bits per frame an order may trail the best by and still be coded.
    order_slack: f64,
    /// How many fixed orders, best by estimate, to code exactly.
    fixed_tried: usize,
    /// Coefficient precisions to try, as offsets from the size-based default.
    prec_offsets: &'static [i32],
    max_po: u32,
    /// Smallest Rice partition, in frames.
    min_part: usize,
    /// Refine each partition's Rice parameter by exact bit count.
    exact_k: bool,
    /// Sub-block tree: deepest split and smallest sub-block.
    max_depth: u32,
    min_leaf: usize,
    /// Decide splits by coding both alternatives instead of estimating.
    exact_tree: bool,
    /// Predictor order of the analysis that decides the sub-block splits.
    tree_order: usize,
    /// Reference channels tried per channel.
    ref_candidates: usize,
    /// Search for a delay between a channel and its reference.
    ref_delay: bool,
}

fn params(level: u8) -> Params {
    let base = Params {
        max_lpc: 12,
        orders_tried: 2,
        order_slack: 0.005,
        fixed_tried: 1,
        prec_offsets: &[0],
        max_po: 6,
        min_part: 128,
        exact_k: false,
        max_depth: 5,
        min_leaf: 512,
        exact_tree: false,
        tree_order: 12,
        ref_candidates: 2,
        ref_delay: false,
    };
    match level {
        0 => Params { max_lpc: 0, orders_tried: 0, max_po: 4, max_depth: 0, ..base },
        1 | 2 => Params { max_lpc: 8, orders_tried: 1, max_depth: 0, ..base },
        3..=5 => base,
        6 => Params {
            max_lpc: 32, orders_tried: 3, order_slack: 0.02, max_po: 7, min_part: 64, exact_k: true, max_depth: 6,
            tree_order: 16, ref_candidates: 3, ..base
        },
        7 => Params {
            max_lpc: 32, orders_tried: 4, order_slack: f64::INFINITY, fixed_tried: 5, max_po: 8, min_part: 16, exact_k: true, max_depth: 4,
            min_leaf: 256, exact_tree: true, ref_candidates: 4, ref_delay: true, ..base
        },
        _ => Params {
            max_lpc: 32, orders_tried: 0, order_slack: f64::INFINITY, fixed_tried: 5, prec_offsets: &[-1, 0, 1], max_po: 8, min_part: 8,
            exact_k: true, max_depth: 4, min_leaf: 256, exact_tree: true, ref_candidates: 6, ref_delay: true, ..base
        },
    }
}

/// Coefficient precision by sub-block length: short sub-blocks cannot pay
/// for long coefficients.
fn default_prec(m: usize, wbits: u32) -> i32 {
    let p = match m {
        0..=256 => 10,
        257..=512 => 11,
        513..=1024 => 12,
        1025..=2048 => 13,
        _ => 14,
    };
    if wbits > 16 { p + 1 } else { p }
}

/// Residual storage: `i32` when every candidate residual of the payload is
/// known to fit (coded width <= 24 bits), `i64` otherwise.
trait Res: Copy + Default + Send {
    const WIDE: bool;
    fn zz(self) -> u64;
    /// Low 32 bits of `zz`: all of it for `i32` residuals.
    fn zz32(self) -> u32;
    /// The slice as `i32`, when that is what it holds.
    fn as_i32(out: &mut [Self]) -> Option<&mut [i32]>;
    fn to_i64(self) -> i64;
    fn from_i64(v: i64) -> Self;
}

impl Res for i32 {
    const WIDE: bool = false;
    #[inline(always)]
    fn zz(self) -> u64 {
        ((self << 1) ^ (self >> 31)) as u32 as u64
    }
    #[inline(always)]
    fn zz32(self) -> u32 {
        ((self << 1) ^ (self >> 31)) as u32
    }
    #[inline(always)]
    fn as_i32(out: &mut [Self]) -> Option<&mut [i32]> {
        Some(out)
    }
    #[inline(always)]
    fn to_i64(self) -> i64 {
        self as i64
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v as i32
    }
}

impl Res for i64 {
    const WIDE: bool = true;
    #[inline(always)]
    fn zz(self) -> u64 {
        crate::zigzag(self)
    }
    #[inline(always)]
    fn zz32(self) -> u32 {
        crate::zigzag(self) as u32
    }
    #[inline(always)]
    fn as_i32(_: &mut [Self]) -> Option<&mut [i32]> {
        None
    }
    #[inline(always)]
    fn to_i64(self) -> i64 {
        self
    }
    #[inline(always)]
    fn from_i64(v: i64) -> Self {
        v
    }
}

#[derive(Clone, Copy)]
enum Predictor {
    Constant,
    Verbatim,
    Fixed(usize),
    Lpc { order: usize, prec: u32, shift: u32 },
}

/// Residuals of the sub-block `[lo, hi)` under the fixed predictor of order
/// `p`: `out[i - start] = v[i] - pred(i)` for `i >= start = max(lo, 1)`.
/// Samples before `lo` are history; `i < p` uses the warm-up rule (spec 5.2).
#[inline(always)]
fn fixed_residual<R: Res>(v: &[i32], lo: usize, hi: usize, p: usize, out: &mut Vec<R>) {
    let start = lo.max(1);
    // Every element is written below; no need to clear first.
    if out.len() != hi - start {
        out.resize(hi - start, R::default());
    }
    for i in start..p.min(hi) {
        let guess = if i == 1 { v[0] as i64 } else { 2 * v[i - 1] as i64 - v[i - 2] as i64 };
        out[i - start] = R::from_i64(v[i] as i64 - guess);
    }
    let begin = start.max(p);
    if hi <= begin {
        return;
    }
    let dst = &mut out[begin - start..];
    let src = &v[begin - p..hi];
    macro_rules! run {
        ($p:literal, |$w:ident| $e:expr) => {
            for (o, $w) in dst.iter_mut().zip(src.windows($p + 1)) {
                *o = R::from_i64($e);
            }
        };
    }
    match p {
        0 => run!(0, |w| w[0] as i64),
        1 => run!(1, |w| w[1] as i64 - w[0] as i64),
        2 => run!(2, |w| w[2] as i64 - 2 * w[1] as i64 + w[0] as i64),
        3 => run!(3, |w| w[3] as i64 - 3 * w[2] as i64 + 3 * w[1] as i64 - w[0] as i64),
        _ => run!(4, |w| w[4] as i64 - 4 * w[3] as i64 + 6 * w[2] as i64 - 4 * w[1] as i64
            + w[0] as i64),
    }
}

/// Sum of |residual| of each fixed order over `i >= 4`: a cheap ranking.
/// `narrow`: coded width <= 27, so every difference fits in 32 bits.
#[inline(always)]
fn fixed_abs_sums(v: &[i32], narrow: bool) -> [u64; 5] {
    let mut s = [0u64; 5];
    if narrow {
        for w in v.windows(5) {
            let (a, b, c, d, e) = (w[4], w[3], w[2], w[1], w[0]);
            s[0] += a.unsigned_abs() as u64;
            s[1] += (a - b).unsigned_abs() as u64;
            s[2] += (a - 2 * b + c).unsigned_abs() as u64;
            s[3] += (a - 3 * b + 3 * c - d).unsigned_abs() as u64;
            s[4] += (a - 4 * b + 6 * c - 4 * d + e).unsigned_abs() as u64;
        }
    } else {
        for w in v.windows(5) {
            let (a, b, c, d, e) = (w[4] as i64, w[3] as i64, w[2] as i64, w[1] as i64, w[0] as i64);
            s[0] += a.unsigned_abs();
            s[1] += (a - b).unsigned_abs();
            s[2] += (a - 2 * b + c).unsigned_abs();
            s[3] += (a - 3 * b + 3 * c - d).unsigned_abs();
            s[4] += (a - 4 * b + 6 * c - 4 * d + e).unsigned_abs();
        }
    }
    s
}

/// LPC residual of `src[P..]` given the history `src[..P]`, order known at
/// compile time. `rev` is the coefficient vector reversed, so it lines up
/// with the history window. `narrow`: the dot product fits in 32 bits.
#[inline(always)]
fn lpc_loop<R: Res, const P: usize>(src: &[i32], rev: &[i32], shift: u32, narrow: bool, dst: &mut [R]) {
    let rev: &[i32; P] = rev.try_into().unwrap();
    if narrow {
        for (o, w) in dst.iter_mut().zip(src.windows(P + 1)) {
            let (h, x) = w.split_at(P);
            let h: &[i32; P] = h.try_into().unwrap();
            let mut s = 0i32;
            for j in 0..P {
                s = s.wrapping_add(h[j].wrapping_mul(rev[j]));
            }
            *o = R::from_i64(x[0] as i64 - (s >> shift) as i64);
        }
    } else {
        for (o, w) in dst.iter_mut().zip(src.windows(P + 1)) {
            let (h, x) = w.split_at(P);
            let h: &[i32; P] = h.try_into().unwrap();
            let mut s = 0i64;
            for j in 0..P {
                s += h[j] as i64 * rev[j] as i64;
            }
            *o = R::from_i64(x[0] as i64 - (s >> shift));
        }
    }
}

/// As `fixed_residual`, for LPC coefficients `coefs` (`coefs[j]` applies to
/// `v[i - 1 - j]`).
#[inline(always)]
fn lpc_residual<R: Res>(v: &[i32], v16: &[i16], lo: usize, hi: usize, coefs: &[i32], shift: u32, narrow: bool, out: &mut Vec<R>) {
    let p = coefs.len();
    let start = lo.max(1);
    // Every element is written below; no need to clear first.
    if out.len() != hi - start {
        out.resize(hi - start, R::default());
    }
    for i in start..p.min(hi) {
        let guess = if i == 1 { v[0] as i64 } else { 2 * v[i - 1] as i64 - v[i - 2] as i64 };
        out[i - start] = R::from_i64(v[i] as i64 - guess);
    }
    let begin = start.max(p);
    if hi <= begin {
        return;
    }
    // 16-bit samples whose sums fit 32 bits: two coefficients per `pmaddwd`.
    #[cfg(target_arch = "x86_64")]
    if narrow && v16.len() == v.len() && use_simd() {
        if let Some(dst) = R::as_i32(&mut out[begin - start..]) {
            // SAFETY: `use_simd` checked for AVX2.
            unsafe { lpc_residual16_avx2(v, v16, begin, hi, coefs, shift, dst) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if narrow && v16.len() == v.len() && use_simd() {
        if let Some(dst) = R::as_i32(&mut out[begin - start..]) {
            // SAFETY: NEON is part of AArch64; the kernel checks its own bounds.
            unsafe { lpc_residual16_neon(v, v16, begin, hi, coefs, shift, dst) };
            return;
        }
    }
    let _ = v16;
    let mut rev = [0i32; MAX_LPC_ORDER];
    for (r, c) in rev.iter_mut().zip(coefs.iter().rev()) {
        *r = *c;
    }
    let (src, dst) = (&v[begin - p..hi], &mut out[begin - start..]);
    macro_rules! dispatch {
        ($($n:literal)*) => {
            match p {
                $($n => lpc_loop::<R, $n>(src, &rev[..$n], shift, narrow, dst),)*
                _ => unreachable!(),
            }
        };
    }
    dispatch!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32)
}

/// LPC residuals `dst[t] = v[begin + t] - pred(begin + t)` for 16-bit samples
/// (`v16` is `v` narrowed) when no sum can leave 32 bits.
///
/// `pmaddwd` multiplies two adjacent samples by two coefficients and adds
/// them, so one instruction applies a pair of taps to eight outputs: those
/// at even offsets from one load, those at odd offsets from the next. The
/// two halves are then interleaved. About a quarter of the instructions of
/// the 32-bit multiply loop; the same integers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn lpc_residual16_avx2(v: &[i32], v16: &[i16], begin: usize, hi: usize, coefs: &[i32], shift: u32, dst: &mut [i32]) {
    use std::arch::x86_64::*;
    let p = coefs.len();
    let pairs = p.div_ceil(2);
    let scalar = |i: usize| -> i32 {
        let mut s = 0i32;
        for (j, &c) in coefs.iter().enumerate() {
            s = s.wrapping_add(c.wrapping_mul(v[i - 1 - j]));
        }
        v[i] - (s >> shift)
    };
    // Pair q holds taps 2q + 1 and 2q + 2: lanes (v[i - 2q - 2], v[i - 2q - 1])
    // times (c[2q + 2], c[2q + 1]), the higher tap in the low half.
    let mut cv = [_mm256_setzero_si256(); MAX_LPC_ORDER / 2];
    for (q, c) in cv.iter_mut().enumerate().take(pairs) {
        let near = coefs[2 * q] as u16 as u32;
        let far = coefs.get(2 * q + 1).map_or(0, |&c| c as u16 as u32);
        *c = _mm256_set1_epi32(((near << 16) | far) as i32);
    }
    // The vector loop needs 2 * pairs samples of history (one more than `p`
    // when `p` is odd).
    let mut i = begin;
    while i < hi && i < 2 * pairs {
        dst[i - begin] = scalar(i);
        i += 1;
    }
    let count = _mm_cvtsi32_si128(shift as i32);
    while i + 16 <= hi {
        let mut even = _mm256_setzero_si256();
        let mut odd = _mm256_setzero_si256();
        for (q, c) in cv.iter().enumerate().take(pairs) {
            // SAFETY: i - 2q - 2 >= 0 as i >= 2 * pairs, and the odd load ends
            // at v16[i - 2q - 1 + 15] <= v16[i + 14] < v16[hi].
            let a = unsafe { _mm256_loadu_si256(v16.as_ptr().add(i - 2 * q - 2) as *const __m256i) };
            let b = unsafe { _mm256_loadu_si256(v16.as_ptr().add(i - 2 * q - 1) as *const __m256i) };
            even = _mm256_add_epi32(even, _mm256_madd_epi16(a, *c));
            odd = _mm256_add_epi32(odd, _mm256_madd_epi16(b, *c));
        }
        // even = predictions for i, i + 2, ..., odd = for i + 1, i + 3, ...
        let lo = _mm256_unpacklo_epi32(even, odd);
        let hi2 = _mm256_unpackhi_epi32(even, odd);
        let p0 = _mm256_sra_epi32(_mm256_permute2x128_si256::<0x20>(lo, hi2), count);
        let p1 = _mm256_sra_epi32(_mm256_permute2x128_si256::<0x31>(lo, hi2), count);
        // SAFETY: i + 16 <= hi <= v.len(), and dst has hi - begin elements.
        unsafe {
            let x0 = _mm256_loadu_si256(v.as_ptr().add(i) as *const __m256i);
            let x1 = _mm256_loadu_si256(v.as_ptr().add(i + 8) as *const __m256i);
            let d = dst.as_mut_ptr().add(i - begin);
            _mm256_storeu_si256(d as *mut __m256i, _mm256_sub_epi32(x0, p0));
            _mm256_storeu_si256(d.add(8) as *mut __m256i, _mm256_sub_epi32(x1, p1));
        }
        i += 16;
    }
    while i < hi {
        dst[i - begin] = scalar(i);
        i += 1;
    }
}

/// `lpc_residual16_avx2` for NEON. A widening multiply-accumulate applies
/// one tap to eight outputs, so no pairing of taps is needed: per tap one
/// load and two instructions. The same integers.
#[cfg(target_arch = "aarch64")]
unsafe fn lpc_residual16_neon(v: &[i32], v16: &[i16], begin: usize, hi: usize, coefs: &[i32], shift: u32, dst: &mut [i32]) {
    use std::arch::aarch64::*;
    let p = coefs.len();
    assert!(begin >= p && hi <= v.len() && v16.len() == v.len() && dst.len() >= hi - begin);
    let scalar = |i: usize| -> i32 {
        let mut s = 0i32;
        for (j, &c) in coefs.iter().enumerate() {
            s = s.wrapping_add(c.wrapping_mul(v[i - 1 - j]));
        }
        v[i] - (s >> shift)
    };
    let mut c16 = [0i16; MAX_LPC_ORDER];
    for (a, &b) in c16.iter_mut().zip(coefs) {
        *a = b as i16;
    }
    let down = unsafe { vdupq_n_s32(-(shift as i32)) };
    let mut i = begin;
    while i + 8 <= hi {
        // SAFETY: tap j reads v16[i - 1 - j .. i + 7 - j]: from at least
        // i - p >= 0 up to at most i + 6 < hi. The loads of `v` and the
        // stores to `dst` cover [i, i + 8), inside [begin, hi).
        unsafe {
            let mut lo = vdupq_n_s32(0);
            let mut up = vdupq_n_s32(0);
            for (j, &c) in c16[..p].iter().enumerate() {
                let x = vld1q_s16(v16.as_ptr().add(i - 1 - j));
                lo = vmlal_n_s16(lo, vget_low_s16(x), c);
                up = vmlal_high_n_s16(up, x, c);
            }
            let x0 = vld1q_s32(v.as_ptr().add(i));
            let x1 = vld1q_s32(v.as_ptr().add(i + 4));
            let d = dst.as_mut_ptr().add(i - begin);
            vst1q_s32(d, vsubq_s32(x0, vshlq_s32(lo, down)));
            vst1q_s32(d.add(4), vsubq_s32(x1, vshlq_s32(up, down)));
        }
        i += 8;
    }
    while i < hi {
        dst[i - begin] = scalar(i);
        i += 1;
    }
}

/// Estimated bits and parameter for one partition (31 = escape).
///
/// Branch-free: which parameter wins is close to random from one partition
/// to the next, so each candidate is packed as `bits << 5 | k` and the
/// smallest taken (ties go to the smaller parameter, never to the escape).
#[inline(always)]
fn best_k(sum: u64, cnt: u64, maxu: u64) -> (u64, u32) {
    if cnt == 0 {
        return (5, 0);
    }
    let width = 64 - maxu.leading_zeros() as u64;
    // k0 = floor(log2(sum / cnt)) without the division.
    let d = cnt.leading_zeros().saturating_sub(sum.leading_zeros());
    let k0 = if sum < cnt { 0 } else { d - ((cnt << d) > sum) as u32 };
    let rice = |k: u32| -> u64 {
        // sum(u >> k) is about sum >> k less half a count per sample (less
        // at k = 1, where the residuals are far from uniform within a bucket).
        let q = sum >> k;
        let slack = [0, cnt / 4, cnt / 2][k.min(2) as usize].min(q);
        ((5 + cnt * (k as u64 + 1) + q - slack) << 5) | k as u64
    };
    let escape = ((5 + 6 + cnt * width) << 5) | RICE_ESCAPE as u64;
    let best = escape
        .min(rice(k0.saturating_sub(1).min(30)))
        .min(rice(k0.min(30)))
        .min(rice((k0 + 1).min(30)));
    (best >> 5, (best & 31) as u32)
}

#[derive(Default)]
struct PlanScratch {
    sums: Vec<u64>,
    ors: Vec<u64>,
    ks: Vec<u32>,
}

/// Partitioned Rice plan for the residuals of a sub-block of `m` frames, the
/// first `skip` of which have no residual: returns (bits, po) and leaves the
/// per-partition parameters in `ks`.
#[inline(always)]
fn plan_rice<R: Res>(res: &[R], m: usize, skip: usize, max_po: u32, min_part: usize, sc: &mut PlanScratch, ks: &mut Vec<u32>) -> (u64, u32) {
    let mut top = 0;
    while top < max_po.min(MAX_PARTITION_ORDER) && m % (1usize << (top + 1)) == 0 && (m >> (top + 1)) >= min_part {
        top += 1;
    }
    let part = m >> top;
    #[inline(always)]
    fn acc<R: Res>(c: &[R]) -> (u64, u64) {
        if !R::WIDE && c.len() <= 1 << 16 {
            // 32-bit lanes. The OR is exact; the sum is exact unless it could
            // have wrapped, which the OR tells (every value is <= it).
            let (mut s, mut o) = (0u32, 0u32);
            for &r in c {
                let u = r.zz32();
                s = s.wrapping_add(u);
                o |= u;
            }
            if (o as u64) * (c.len() as u64) <= u32::MAX as u64 {
                return (s as u64, o as u64);
            }
        }
        let (mut s, mut o) = (0u64, 0u64);
        for &r in c {
            let u = r.zz();
            s += u;
            o |= u;
        }
        (s, o)
    }
    sc.sums.clear();
    sc.ors.clear();
    // Sums and ORs of 32 residuals at a time, in loops of fixed length that
    // compile to straight vector code, then gathered into partitions. For
    // 32-bit residuals whose sums cannot wrap (the OR bounds every value),
    // which is nearly always; anything else takes the general loop below.
    let mut done = false;
    if !R::WIDE && part % 32 == 0 && skip <= 1 {
        let per = part / 32;
        let (mut s, mut o, mut left) = (0u64, 0u64, per);
        let mut all = 0u32;
        let (head, body) = res.split_at(32 - skip);
        let mut unit = |us: u32, uo: u32, sums: &mut Vec<u64>, ors: &mut Vec<u64>| {
            all |= uo;
            s += us as u64;
            o |= uo as u64;
            left -= 1;
            if left == 0 {
                sums.push(s);
                ors.push(o);
                (s, o, left) = (0, 0, per);
            }
        };
        let (mut us, mut uo) = (0u32, 0u32);
        for &r in head {
            let u = r.zz32();
            us = us.wrapping_add(u);
            uo |= u;
        }
        unit(us, uo, &mut sc.sums, &mut sc.ors);
        for c in body.chunks_exact(32) {
            let c: &[R; 32] = c.try_into().unwrap();
            let (mut us, mut uo) = (0u32, 0u32);
            for &r in c {
                let u = r.zz32();
                us = us.wrapping_add(u);
                uo |= u;
            }
            unit(us, uo, &mut sc.sums, &mut sc.ors);
        }
        // 32 values below 2^27 sum to less than 2^32.
        done = all < 1 << 27;
        if !done {
            sc.sums.clear();
            sc.ors.clear();
        }
    }
    if !done {
        let (first, rest) = res.split_at(part - skip);
        let (s, o) = acc(first);
        sc.sums.push(s);
        sc.ors.push(o);
        for c in rest.chunks_exact(part) {
            let (s, o) = acc(c);
            sc.sums.push(s);
            sc.ors.push(o);
        }
    }
    let mut best = (u64::MAX, 0u32);
    let mut po = top;
    let mut parts = 1usize << top;
    loop {
        let cnt = (m >> po) as u64;
        let mut bits = 4u64;
        sc.ks.clear();
        for j in 0..parts {
            let (b, k) = best_k(sc.sums[j], cnt - if j == 0 { skip as u64 } else { 0 }, sc.ors[j]);
            bits += b;
            sc.ks.push(k);
        }
        if bits < best.0 {
            best = (bits, po);
            std::mem::swap(ks, &mut sc.ks);
        }
        if po == 0 {
            break;
        }
        po -= 1;
        parts >>= 1;
        for j in 0..parts {
            sc.sums[j] = sc.sums[2 * j] + sc.sums[2 * j + 1];
            sc.ors[j] = sc.ors[2 * j] | sc.ors[2 * j + 1];
        }
    }
    best
}

/// The best of `k - 1`, `k`, `k + 1` by exact bit count.
#[inline(always)]
fn refine_k<R: Res>(chunk: &[R], k: u32) -> u32 {
    let (ka, kc) = (k.saturating_sub(1), (k + 1).min(30));
    let (mut a, mut b, mut c) = (0u64, 0u64, 0u64);
    for &r in chunk {
        let u = r.zz();
        a += u >> ka;
        b += u >> k;
        c += u >> kc;
    }
    let n = chunk.len() as u64;
    let (a, b, c) = (a + n * ka as u64, b + n * k as u64, c + n * kc as u64);
    if a < b && a <= c {
        ka
    } else if c < b {
        kc
    } else {
        k
    }
}

#[inline(always)]
fn write_residual_impl<R: Res>(w: &mut BitWriter, res: &[R], m: usize, skip: usize, po: u32, ks: &[u32], exact_k: bool) {
    w.write(po as u64, 4);
    let part = m >> po;
    let mut idx = 0;
    for (j, &k) in ks.iter().enumerate() {
        let cnt = if j == 0 { part - skip } else { part };
        let chunk = &res[idx..idx + cnt];
        idx += cnt;
        let k = if !exact_k || k == RICE_ESCAPE || cnt == 0 { k } else { refine_k(chunk, k) };
        w.write(k as u64, 5);
        if k == RICE_ESCAPE {
            let maxu = chunk.iter().fold(0u64, |m, &r| m | r.zz());
            let width = 64 - maxu.leading_zeros();
            w.write(width as u64, 6);
            for &r in chunk {
                w.write_signed(r.to_i64(), width);
            }
        } else {
            w.write_rice_run(chunk.iter().map(|r| r.zz()), k);
        }
    }
}

#[derive(Default)]
struct ResScratch<R> {
    cur: Vec<R>,
    best: Vec<R>,
}

/// Scratch shared by the sub-blocks of a payload.
#[derive(Default)]
struct Work {
    plan: PlanScratch,
    ks_cur: Vec<u32>,
    ks_best: Vec<u32>,
    coefs_cur: Vec<i32>,
    coefs_best: Vec<i32>,
    /// Autocorrelation of the whole payload, if already known.
    root: Option<[f64; AC_LAGS]>,
    /// Tukey windows by length.
    wins: Vec<(usize, Vec<f64>, Vec<i16>)>,
    xw16: Vec<i16>,
    /// The halves of wide samples and their sum (`wide_autocorrelation`).
    wide: [Vec<i16>; 3],
    wide_xw: Vec<i32>,
    /// The payload's coded values as 16-bit integers, when they fit; empty otherwise.
    v16: Vec<i16>,
    rs16: Vec<i16>,
    ys: Vec<i32>,
    sols: lpc::Solutions,
    /// Sub-blocks of the payload: (lo, hi, tree node or 0). A non-zero node
    /// indexes `acs`, the autocorrelations the tree planner computed.
    leaves: Vec<(usize, usize, usize)>,
    est: Vec<f64>,
    acs: Vec<[f64; AC_LAGS]>,
}

struct Scratch {
    planar: Vec<i32>,
    v: Vec<i32>,
    refs: Vec<RefData>,
    ref_next: usize,
    ac_x: [f64; AC_LAGS],
    ac_d: [f64; AC_LAGS],
    have_ac_d: bool,
    d: Vec<i32>,
    dbest: Vec<i32>,
    r32: ResScratch<i32>,
    r64: ResScratch<i64>,
    wk: Work,
    pay: Vec<u8>,
    pay_best: Vec<u8>,
    depth: Vec<u8>,
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch {
            planar: vec![], v: vec![], refs: vec![], ref_next: 0, ac_x: [0.0; AC_LAGS], ac_d: [0.0; AC_LAGS], have_ac_d: false, d: vec![], dbest: vec![],
            r32: Default::default(), r64: Default::default(), wk: Default::default(), pay: vec![], pay_best: vec![], depth: vec![],
        }
    }
}

/// Search state of one sub-block.
struct Search<'a, R> {
    v: &'a [i32],
    lo: usize,
    hi: usize,
    wbits: u32,
    max_po: u32,
    min_part: usize,
    rs: &'a mut ResScratch<R>,
    wk: &'a mut Work,
    /// (bits, predictor, partition order)
    best: (u64, Predictor, u32),
    /// Header bits of the best candidate, and the cost of storing raw samples.
    best_header: u64,
    verbatim: u64,
    /// Candidates seen so far.
    candidates: u32,
}

impl<R: Res> Search<'_, R> {
    /// Compare the candidate whose residual is in `rs.cur` with the best so
    /// far. Candidates are compared on a coarse partition plan (at most
    /// `QUICK_PO` splits); the full search is run once, for the winner, by
    /// `finish`.
    #[inline(always)]
    fn rate(&mut self, pred: Predictor, header_bits: u64, lpc: bool) {
        let (m, skip) = (self.hi - self.lo, (self.lo == 0) as usize);
        let header = header_bits + if skip == 1 { self.wbits as u64 } else { 0 };
        if self.candidates == 0 {
            // A lone candidate needs no comparison: it is rated by `finish`.
            // Its coarse plan is made only if a second one turns up.
            self.candidates = 1;
            self.best = (u64::MAX, pred, 0);
            self.best_header = header;
            std::mem::swap(&mut self.rs.cur, &mut self.rs.best);
            if lpc {
                std::mem::swap(&mut self.wk.coefs_cur, &mut self.wk.coefs_best);
            }
            return;
        }
        if self.best.0 == u64::MAX {
            let (rb, _) = plan_rice(&self.rs.best, m, skip, self.max_po.min(QUICK_PO), self.min_part, &mut self.wk.plan, &mut self.wk.ks_cur);
            self.best.0 = self.best_header + rb;
        }
        self.candidates += 1;
        let (rb, _) = plan_rice(&self.rs.cur, m, skip, self.max_po.min(QUICK_PO), self.min_part, &mut self.wk.plan, &mut self.wk.ks_cur);
        let bits = header + rb;
        if bits < self.best.0 {
            self.best = (bits, pred, 0);
            self.best_header = header;
            std::mem::swap(&mut self.rs.cur, &mut self.rs.best);
            if lpc {
                std::mem::swap(&mut self.wk.coefs_cur, &mut self.wk.coefs_best);
            }
        }
    }

    /// Full partition plan for the winner; falls back to verbatim if that
    /// turns out no larger.
    #[inline(always)]
    fn finish(&mut self) -> (u64, Predictor, u32) {
        if self.candidates == 0 {
            return (self.verbatim, Predictor::Verbatim, 0);
        }
        let (m, skip) = (self.hi - self.lo, (self.lo == 0) as usize);
        let (rb, po) = plan_rice(&self.rs.best, m, skip, self.max_po, self.min_part, &mut self.wk.plan, &mut self.wk.ks_best);
        let bits = self.best_header + rb;
        if bits >= self.verbatim {
            return (self.verbatim, Predictor::Verbatim, 0);
        }
        (bits, self.best.1, po)
    }

    #[inline(always)]
    fn fixed(&mut self, p: usize) {
        fixed_residual(self.v, self.lo, self.hi, p, &mut self.rs.cur);
        self.rate(Predictor::Fixed(p), 2 + 3, false);
    }

    /// Rates the coefficients in `wk.coefs_cur`.
    #[inline(always)]
    fn lpc(&mut self, prec: u32, shift: u32) {
        let order = self.wk.coefs_cur.len();
        let sum_abs: i64 = self.wk.coefs_cur.iter().map(|&c| (c as i64).abs()).sum();
        let scaled = sum_abs << (self.wbits - 1); // <= 2^19 * 2^31
        if !R::WIDE && (1i64 << (self.wbits - 1)) + (scaled >> shift) + 1 >= (1i64 << 31) {
            return; // residual might not fit in 32 bits; never the best choice anyway
        }
        let narrow = scaled < (1i64 << 31);
        lpc_residual(self.v, &self.wk.v16, self.lo, self.hi, &self.wk.coefs_cur, shift, narrow, &mut self.rs.cur);
        self.rate(Predictor::Lpc { order, prec, shift }, 2 + 14 + order as u64 * prec as u64, true);
    }
}

/// Partition order up to which candidate predictors are compared.
const QUICK_PO: u32 = 2;

/// A fixed predictor is coded when its estimate is within this factor of the
/// best LPC estimate.
const FIXED_REACH: f64 = 1.05;
/// ... plus this many bits per frame: in near-silence the estimates are too
/// coarse to rule a fixed predictor out.
const FIXED_SLACK: f64 = 0.6;

/// Best coding of the sub-block `[lo, hi)` of `v`: (bits, predictor,
/// partition order). The residual, Rice parameters and coefficients of the
/// winner are left in `rs.best`, `wk.ks_best` and `wk.coefs_best`.
#[inline(always)]
fn leaf_search_impl<R: Res>(
    v: &[i32],
    lo: usize,
    hi: usize,
    node: usize,
    wbits: u32,
    prm: &Params,
    rs: &mut ResScratch<R>,
    wk: &mut Work,
) -> (u64, Predictor, u32) {
    let m = hi - lo;
    let x = &v[lo..hi];
    if x.iter().all(|&s| s == x[0]) {
        return (2 + wbits as u64, Predictor::Constant, 0);
    }
    let mut s = Search {
        v, lo, hi, wbits, max_po: prm.max_po, min_part: prm.min_part, rs, wk,
        best: (2 + m as u64 * wbits as u64, Predictor::Verbatim, 0),
        best_header: 0,
        verbatim: 2 + m as u64 * wbits as u64,
        candidates: 0,
    };

    let max_order = prm.max_lpc.min(m.saturating_sub(1));
    let mut ac = [0.0f64; AC_LAGS];
    let mut sols = std::mem::take(&mut s.wk.sols);
    let mut lpc_est = f64::INFINITY;
    let mut order_est = [0.0f64; 32];
    if max_order > 0 {
        if node != 0 {
            ac = s.wk.acs[node];
        } else {
            let v16 = std::mem::take(&mut s.wk.v16);
            windowed_autocorrelation(x, v16.get(lo..hi), max_order, s.wk, &mut ac);
            s.wk.v16 = v16;
        }
        lpc::levinson(&ac[..=max_order], max_order, &mut sols);
        let prec0 = default_prec(m, wbits);
        for p in 1..=sols.len() {
            order_est[p - 1] = order_estimate(sols.err[p - 1], m, p, prec0);
            lpc_est = lpc_est.min(order_est[p - 1] + 14.0);
        }
    }

    // Fixed predictors: all of them for short sub-blocks or without LPC.
    // Otherwise they are ranked by the error energy the autocorrelation
    // gives for their coefficients, and coded only if that comes within
    // reach of the LPC estimate.
    if m <= 64 || prm.fixed_tried >= 5 {
        for p in 0..=MAX_FIXED_ORDER {
            s.fixed(p);
        }
    } else if max_order < 4 {
        let sums = fixed_abs_sums(&v[lo.saturating_sub(4)..hi], wbits <= 27);
        let mut order = [0usize, 1, 2, 3, 4];
        order.sort_by_key(|&p| sums[p]);
        for &p in &order[..prm.fixed_tried] {
            s.fixed(p);
        }
    } else {
        const TAPS: [&[f64]; 5] = [&[1.0], &[1.0, -1.0], &[1.0, -2.0, 1.0], &[1.0, -3.0, 3.0, -1.0], &[1.0, -4.0, 6.0, -4.0, 1.0]];
        let mut ranked = [(0.0f64, 0usize); 5];
        for (p, h) in TAPS.iter().enumerate() {
            let mut e = 0.0;
            for (a, &ha) in h.iter().enumerate() {
                for (b, &hb) in h.iter().enumerate() {
                    e += ha * hb * ac[a.abs_diff(b)];
                }
            }
            ranked[p] = (order_estimate(e.max(0.0), m, 0, 0), p);
        }
        ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
        for &(est, p) in &ranked[..prm.fixed_tried] {
            if est <= lpc_est * FIXED_REACH + FIXED_SLACK * m as f64 {
                s.fixed(p);
            }
        }
    }

    if max_order > 0 {
        let prec0 = default_prec(m, wbits);
        // Orders ranked by estimated size; the level says how many to code.
        let mut orders = [0usize; 32];
        let nsol = sols.len();
        for (i, o) in orders[..nsol].iter_mut().enumerate() {
            *o = i + 1;
        }
        let mut tried = nsol;
        if prm.orders_tried > 0 && nsol > prm.orders_tried {
            let mut ranked = [(0.0f64, 0usize); 32];
            for (r, (&p, &e)) in ranked[..nsol].iter_mut().zip(orders[..nsol].iter().zip(&order_est[..nsol])) {
                *r = (e, p);
            }
            ranked[..nsol].sort_by(|a, b| a.0.total_cmp(&b.0));
            // Beyond the best estimate, only orders close enough to it that
            // coding them could change the outcome.
            tried = 1;
            while tried < prm.orders_tried && ranked[tried].0 <= ranked[0].0 + prm.order_slack * m as f64 {
                tried += 1;
            }
            for (o, r) in orders[..tried].iter_mut().zip(&ranked) {
                *o = r.1;
            }
        }
        for &p in &orders[..tried] {
            for &off in prm.prec_offsets {
                let mut prec = (prec0 + off).clamp(2, MAX_PREC as i32) as u32;
                let mut q = std::mem::take(&mut s.wk.coefs_cur);
                let mut shift = lpc::quantize(sols.coefs(p), prec, &mut q);
                // For samples of up to 16 bits, keep sum|coef| * 2^(w-1) under
                // 2^31 by giving up a little precision where needed (long
                // predictors): encoder and decoder then stay on their 16-bit
                // vector paths, which is worth far more time than the bits.
                if wbits <= 16 {
                    let fits = |q: &[i32]| q.iter().map(|&c| (c as i64).abs()).sum::<i64>() << (wbits - 1) < 1i64 << 31;
                    while shift.is_some() && !fits(&q) && prec > prec0 as u32 - 3 && prec > 2 {
                        prec -= 1;
                        shift = lpc::quantize(sols.coefs(p), prec, &mut q);
                    }
                }
                s.wk.coefs_cur = q;
                if let Some(shift) = shift {
                    s.lpc(prec, shift);
                }
            }
        }
    }
    s.wk.sols = sols;
    s.finish()
}

/// Whether the vector kernels (AVX2, or NEON on AArch64) are used. Only integer and lane-wise float
/// operations differ, so the output is the same either way.
fn use_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAVE.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("bmi2")
                && std::is_x86_feature_detected!("lzcnt")
        }) && !DISABLE_SIMD.load(std::sync::atomic::Ordering::Relaxed)
    }
    // NEON is part of AArch64: nothing to detect.
    #[cfg(target_arch = "aarch64")]
    {
        !DISABLE_SIMD.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    false
}

/// Test hook: force the baseline code path.
#[doc(hidden)]
pub static DISABLE_SIMD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Defines `$name`, which runs `$imp` compiled for AVX2 when the CPU has it.
macro_rules! dispatch_simd {
    ($(#[$doc:meta])* fn $name:ident $(<$g:ident: $b:ident>)? ($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)? => $imp:ident) => {
        $(#[$doc])*
        #[allow(clippy::too_many_arguments)]
        fn $name $(<$g: $b>)? ($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
                unsafe fn simd $(<$g: $b>)? ($($arg: $ty),*) $(-> $ret)? {
                    $imp($($arg),*)
                }
                if use_simd() {
                    // SAFETY: `use_simd` checked the CPU features.
                    return unsafe { simd($($arg),*) };
                }
            }
            $imp($($arg),*)
        }
    };
}

dispatch_simd! {
    /// Best coding of the sub-block `[lo, hi)` of `v`; see `leaf_search_impl`.
    fn leaf_search<R: Res>(v: &[i32], lo: usize, hi: usize, node: usize, wbits: u32, prm: &Params, rs: &mut ResScratch<R>, wk: &mut Work) -> (u64, Predictor, u32) => leaf_search_impl
}

dispatch_simd! {
    fn write_residual<R: Res>(w: &mut BitWriter, res: &[R], m: usize, skip: usize, po: u32, ks: &[u32], exact_k: bool) => write_residual_impl
}

dispatch_simd! {
    fn plan_tree_estimated(v: &[i32], wbits: u32, prm: &Params, wk: &mut Work) => plan_tree_estimated_impl
}

dispatch_simd! {
    fn fit_reference(x: &[i32], rd: &RefData, bps: u32, find_delay: bool, wk: &mut Work, d: &mut Vec<i32>) -> Option<RefFilter> => fit_reference_impl
}

/// Autocorrelation lags kept per tree node (order 32 needs 33).
const AC_LAGS: usize = 33;
/// Share of the signal power a Tukey(0.5) window keeps.
const WINDOW_POWER: f64 = 0.6875;

/// Windowed autocorrelation of `x` (lags `0..=max_order`) into `ac`.
/// Computed in exact integer arithmetic: on the windowed samples scaled to
/// 15 bits when the sub-block's peak fits 16 bits, and to 26 bits otherwise
/// (`wide_autocorrelation`).
#[inline(always)]
fn windowed_autocorrelation(x: &[i32], x16: Option<&[i16]>, max_order: usize, wk: &mut Work, ac: &mut [f64; AC_LAGS]) {
    let m = x.len();
    let wi = match wk.wins.iter().position(|w| w.0 == m) {
        Some(i) => i,
        None => {
            if wk.wins.len() >= 12 {
                wk.wins.remove(0);
            }
            let w = lpc::tukey(m, 0.5);
            let q15 = w.iter().map(|&v| (v * 32767.0).round() as i16).collect();
            wk.wins.push((m, w, q15));
            wk.wins.len() - 1
        }
    };
    // Windowed samples as 15-bit integers scaled by the sub-block's peak,
    // so the autocorrelation is exact integer arithmetic. The rounding
    // acts as white noise at least 84 dB under the peak: the result is the
    // autocorrelation of a real (very slightly noisier) signal, which
    // rounding the sums themselves would not be.
    let peak = match x16 {
        Some(x16) => x16.iter().fold(0u16, |m, &v| m.max(v.unsigned_abs())) as u32,
        None => x.iter().fold(0u32, |m, &v| m.max(v.unsigned_abs())),
    };
    if peak == 0 {
        *ac = [0.0; AC_LAGS];
        return;
    }
    let bits = 32 - peak.leading_zeros() as i32;
    if bits - 14 > WIDE_ANALYSIS_DOWN {
        let Work { wins, wide, wide_xw, .. } = wk;
        return wide_autocorrelation(x, &wins[wi].1, peak, max_order, wide, wide_xw, ac);
    }
    // Shift so that the peak has 14 magnitude bits, then apply the
    // window as a Q15 integer, rounding to nearest.
    let up = (14 - bits).max(0) as u32;
    let mut down = (bits - 14).max(0) as u32;
    if (peak as i64 + ((1i64 << down) >> 1)) >> down > lpc::XCORR_MAX as i64 {
        down += 1; // rounding would carry the peak past the kernel's range
    }
    let scale = (1u64 << up) as f64 / (1u64 << down) as f64;
    let win = &wk.wins[wi].2;
    // Zeros around the samples so that the kernel needs no edge cases.
    wk.xw16.clear();
    wk.xw16.resize(lpc::AUTOCORR_LEAD, 0);
    if let (Some(x16), 0) = (x16, down) {
        // 16-bit in, 16-bit out: (a * w + 2^14) >> 15 in the form compilers
        // turn into one rounding multiply.
        wk.xw16.extend(x16.iter().zip(win.iter()).map(|(&v, &w)| (((((v << up) as i32 * w as i32) >> 14) + 1) >> 1) as i16));
    } else if down == 0 {
        wk.xw16.extend(x.iter().zip(win.iter()).map(|(&v, &w)| (((v << up) * w as i32 + (1 << 14)) >> 15) as i16));
    } else {
        if peak < 1 << 30 {
            let half = (1i32 << down) >> 1;
            wk.xw16.extend(x.iter().zip(win.iter()).map(|(&v, &w)| ((((v + half) >> down) * w as i32 + (1 << 14)) >> 15) as i16));
        } else {
            // 64-bit: a 32-bit sample plus the rounding term can exceed i32.
            let half = (1i64 << down) >> 1;
            wk.xw16.extend(x.iter().zip(win.iter()).map(|(&v, &w)| {
                let xs = (((v as i64) + half) >> down) as i32;
                ((xs * w as i32 + (1 << 14)) >> 15) as i16
            }));
        }
    }
    wk.xw16.resize(lpc::AUTOCORR_LEAD + m.div_ceil(16) * 16, 0);
    let scale = scale * (32767.0 / 32768.0);
    let unscale = 1.0 / (scale * scale);
    macro_rules! kernel {
        ($l:literal) => {{
            let r = lpc::autocorr_i16_padded::<$l>(&wk.xw16, use_simd());
            for (o, &v) in ac[..$l].iter_mut().zip(&r) {
                *o = v as f64 * unscale;
            }
        }};
    }
    match max_order {
        0..=12 => kernel!(13),
        13..=16 => kernel!(17),
        _ => kernel!(33),
    }
}

/// Bits the 15-bit kernel may drop from a sub-block's samples (16-bit audio
/// at full scale drops two). Wider sub-blocks take `wide_autocorrelation`.
const WIDE_ANALYSIS_DOWN: i32 = 2;

dispatch_simd! {
    /// `windowed_autocorrelation` for samples of more than 16 bits, exact to
    /// 26 bits.
    ///
    /// Rounding such samples to 15 bits acts as white noise 84 dB under the
    /// peak, and a clean 24-bit recording has a floor far below that: a
    /// predictor fitted to the rounded samples does not reach it (entries 10
    /// to 19% larger on 24-bit/96 kHz microphone tracks). Here the windowed
    /// sample is kept to 26 bits and split as `hi * 2^13 + lo`, both halves
    /// small enough for the 16-bit kernel, and
    /// `ac(x) = 2^26 ac(hi) + 2^13 (ac(hi + lo) - ac(hi) - ac(lo)) + ac(lo)`:
    /// three runs of that kernel, all exact integers.
    fn wide_autocorrelation(x: &[i32], win: &[f64], peak: u32, max_order: usize, bufs: &mut [Vec<i16>; 3], xw: &mut Vec<i32>, ac: &mut [f64; AC_LAGS]) => wide_autocorrelation_impl
}

#[inline(always)]
fn wide_autocorrelation_impl(x: &[i32], win: &[f64], peak: u32, max_order: usize, bufs: &mut [Vec<i16>; 3], xw: &mut Vec<i32>, ac: &mut [f64; AC_LAGS]) {
    let m = x.len();
    // The peak to 25 magnitude bits: after rounding, |xw| <= 2^25 + 1, so
    // |hi| <= 2^12 + 1, |lo| <= 2^12 and |hi + lo| < 2^14.
    let bits = 32 - peak.leading_zeros() as i32;
    let up = (25 - bits).max(0) as u32;
    let down = (bits - 25).max(0) as u32;
    let half = (1i64 << down) >> 1;
    let padded = lpc::AUTOCORR_LEAD + m.div_ceil(16) * 16;
    let [hi, lo, sum] = bufs;
    for b in [&mut *hi, &mut *lo, &mut *sum] {
        b.clear();
        b.resize(padded, 0);
    }
    let at = lpc::AUTOCORR_LEAD;
    // The window is applied in double precision (exact for 26-bit samples
    // up to the final rounding, and the same on every CPU): a 15-bit window
    // would itself add an error 90 dB under the signal. Two plain loops, so
    // that each is vectorized: the windowed samples, then their halves.
    xw.clear();
    xw.extend(x.iter().zip(win.iter()).map(|(&v, &w)| {
        let xs = if down == 0 { v << up } else { ((v as i64 + half) >> down) as i32 };
        // SAFETY: |xs * w| <= 2^25 + 1, far inside i32.
        unsafe { (xs as f64 * w + 0.5).floor().to_int_unchecked::<i32>() }
    }));
    let (hi_s, lo_s, sum_s) = (&mut hi[at..at + m], &mut lo[at..at + m], &mut sum[at..at + m]);
    for i in 0..m {
        let v = xw[i];
        let h = (v + (1 << 12)) >> 13;
        let l = v - (h << 13);
        hi_s[i] = h as i16;
        lo_s[i] = l as i16;
        sum_s[i] = (h + l) as i16;
    }
    let scale = (1u64 << up) as f64 / (1u64 << down) as f64;
    let unscale = 1.0 / (scale * scale);
    macro_rules! kernel {
        ($l:literal) => {{
            let hh = lpc::autocorr_i16_padded::<$l>(hi, use_simd());
            let ll = lpc::autocorr_i16_padded::<$l>(lo, use_simd());
            let ss = lpc::autocorr_i16_padded::<$l>(sum, use_simd());
            for k in 0..$l {
                let cross = ss[k] - hh[k] - ll[k];
                ac[k] = (hh[k] as f64 * 67108864.0 + cross as f64 * 8192.0 + ll[k] as f64) * unscale;
            }
        }};
    }
    match max_order {
        0..=12 => kernel!(13),
        13..=16 => kernel!(17),
        _ => kernel!(33),
    }
}

/// log2 for estimates: exact exponent plus a cubic in the mantissa (error
/// below 0.01). Plain arithmetic, so the same on every platform, unlike libm.
#[inline(always)]
fn log2_approx(x: f64) -> f64 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) - 1.0; // [0, 1)
    e as f64 + m * (1.4192 + m * (-0.5765 + m * 0.1573))
}

/// Estimated bits per order from Levinson error energies: `m` frames of a
/// Laplacian residual plus the coefficients.
#[inline(always)]
fn order_estimate(err: f64, m: usize, order: usize, prec: i32) -> f64 {
    // Entropy of a Laplacian of the given variance, floored for near-silence.
    let per = (0.5 * log2_approx(err / (m as f64 * WINDOW_POWER) + 0.08) + 1.94).max(0.05);
    per * m as f64 + (order as f64) * prec as f64
}

/// Largest sub-block, in smallest units, coded from summed statistics.
const SUMMED_UNITS: usize = 4;

/// A sub-block is split when its parts are estimated at under this share of
/// its own estimate: the sum of the parts' statistics slightly understates
/// what one predictor fitted to the whole can do.
const SPLIT_BIAS: f64 = 0.99;

/// Choose the sub-blocks of a payload from estimates: the smallest
/// sub-blocks get the analysis they would get when coded (windowed
/// autocorrelation, Levinson), larger ones are estimated from sums of those,
/// and a node is split when its children are estimated cheaper.
#[inline(always)]
fn plan_tree_estimated_impl(v: &[i32], wbits: u32, prm: &Params, wk: &mut Work) {
    let n = v.len();
    wk.leaves.clear();
    let mut depth = 0u32;
    while depth < prm.max_depth.min(MAX_TREE_DEPTH)
        && n % (1usize << (depth + 1)) == 0
        && (n >> (depth + 1)) >= prm.min_leaf.max(MIN_SPLIT / 2)
    {
        depth += 1;
    }
    if depth == 0 {
        wk.leaves.push((0, n, 0));
        return;
    }
    // Heap-ordered tree: node 1 is the block, node k has children 2k, 2k + 1.
    let nodes = 2usize << depth;
    let finest = 1usize << depth;
    let mut acs = std::mem::take(&mut wk.acs);
    // Every entry read below is written first: no clearing.
    if acs.len() < nodes {
        acs.resize(nodes, [0.0; AC_LAGS]);
    }
    if wk.est.len() < nodes {
        wk.est.resize(nodes, 0.0);
    }
    // Only the smallest sub-blocks are analysed. A larger one is estimated
    // from the sum of its parts' autocorrelations: what a single predictor
    // would do over all of them. Splits are decided on a short analysis
    // (`tree_order`); sub-blocks that are kept larger than the smallest, or
    // coded with longer predictors, get their own analysis when coded.
    let unit = n >> depth;
    let max_order = prm.max_lpc.min(prm.tree_order).min(unit - 1);
    let v16 = std::mem::take(&mut wk.v16);
    for node in finest..nodes {
        let lo = (node - finest) * unit;
        windowed_autocorrelation(&v[lo..lo + unit], v16.get(lo..lo + unit), max_order, wk, &mut acs[node]);
    }
    for node in (1..finest).rev() {
        let (a, b) = (acs[2 * node], acs[2 * node + 1]);
        for (o, (x, y)) in acs[node][..=max_order].iter_mut().zip(a.iter().zip(&b)) {
            *o = x + y;
        }
    }
    wk.v16 = v16;
    let mut errs = [0.0f64; 32];
    for node in 1..nodes {
        let level = usize::BITS - 1 - node.leading_zeros(); // 0 at the root
        let m = n >> level;
        let prec = default_prec(m, wbits);
        let mut best = order_estimate(acs[node][0], m, 0, prec);
        // A predictor of order 8, at its even orders, is enough to decide a split.
        let est_order = max_order.min(8);
        let orders = lpc::levinson_errors(&acs[node][..=est_order], est_order, &mut errs);
        for p in (2..=orders).step_by(2).chain((orders % 2 == 1).then_some(orders)) {
            best = best.min(order_estimate(errs[p - 1], m, p, prec) + 14.0);
        }
        wk.est[node] = best + 12.0;
    }
    let mut split = [false; 1 << MAX_TREE_DEPTH];
    let leaves_from = finest;
    for node in (1..leaves_from).rev() {
        let kids = 1.0 + wk.est[2 * node] + wk.est[2 * node + 1];
        if kids < wk.est[node] * SPLIT_BIAS {
            split[node] = true;
            wk.est[node] = kids;
        }
    }
    // The whole block's own analysis, if the caller has one, serves when the
    // block is not split.
    let root = wk.root.take();
    if let Some(r) = root {
        acs[1] = r;
    }
    // Sub-blocks of up to `SUMMED_UNITS` units are coded from the summed
    // statistics (an average over their units: as good a predictor as a
    // fresh analysis, measured); larger ones get their own analysis.
    let exact = |node: usize| (node * SUMMED_UNITS >= finest || (node == 1 && root.is_some())) && prm.max_lpc <= prm.tree_order;
    let mut stack = [(0usize, 0usize, 0usize); 2 * MAX_TREE_DEPTH as usize + 2];
    stack[0] = (1, 0, n);
    let mut top = 1;
    while top > 0 {
        top -= 1;
        let (node, lo, hi) = stack[top];
        if node < leaves_from && split[node] {
            let mid = lo + (hi - lo) / 2;
            stack[top] = (2 * node + 1, mid, hi);
            stack[top + 1] = (2 * node, lo, mid);
            top += 2;
        } else {
            wk.leaves.push((lo, hi, if exact(node) { node } else { 0 }));
        }
    }
    wk.acs = acs;
}

/// Choose the sub-blocks by coding every alternative: returns the bits of
/// `[lo, hi)` and appends its sub-blocks to `leaves`.
#[allow(clippy::too_many_arguments)]
fn plan_tree_exact<R: Res>(
    v: &[i32],
    lo: usize,
    hi: usize,
    depth: u32,
    wbits: u32,
    prm: &Params,
    rs: &mut ResScratch<R>,
    wk: &mut Work,
    leaves: &mut Vec<(usize, usize, usize)>,
) -> u64 {
    // Explicit stack: the function is inlined into the AVX2 entry point and
    // cannot recurse. Each frame is (lo, hi, depth, state, bits so far, mark).
    struct Frame {
        lo: usize,
        hi: usize,
        depth: u32,
        whole: u64,
        left: u64,
        mark: usize,
        stage: u8,
    }
    let mut stack = vec![Frame { lo, hi, depth, whole: 0, left: 0, mark: 0, stage: 0 }];
    let mut ret = 0u64;
    while let Some(f) = stack.last_mut() {
        let m = f.hi - f.lo;
        let can_split = m >= MIN_SPLIT && f.depth < MAX_TREE_DEPTH;
        let try_split = can_split && f.depth < prm.max_depth && m / 2 >= prm.min_leaf && m % 2 == 0;
        match f.stage {
            0 => {
                f.whole = leaf_search(v, f.lo, f.hi, 0, wbits, prm, rs, wk).0 + can_split as u64;
                if !try_split {
                    leaves.push((f.lo, f.hi, 0));
                    ret = f.whole;
                    stack.pop();
                    continue;
                }
                f.mark = leaves.len();
                f.stage = 1;
                let (lo, mid, d) = (f.lo, f.lo + m / 2, f.depth + 1);
                stack.push(Frame { lo, hi: mid, depth: d, whole: 0, left: 0, mark: 0, stage: 0 });
            }
            1 => {
                f.left = ret;
                f.stage = 2;
                let (mid, hi, d) = (f.lo + m / 2, f.hi, f.depth + 1);
                stack.push(Frame { lo: mid, hi, depth: d, whole: 0, left: 0, mark: 0, stage: 0 });
            }
            _ => {
                let kids = 1 + f.left + ret;
                if kids < f.whole {
                    ret = kids;
                } else {
                    leaves.truncate(f.mark);
                    leaves.push((f.lo, f.hi, 0));
                    ret = f.whole;
                }
                stack.pop();
            }
        }
    }
    ret
}

/// Search and write the sub-block `[lo, hi)`.
fn write_leaf<R: Res>(
    v: &[i32],
    lo: usize,
    hi: usize,
    node: usize,
    wbits: u32,
    prm: &Params,
    rs: &mut ResScratch<R>,
    wk: &mut Work,
    w: &mut BitWriter,
) {
    let (_, pred, po) = leaf_search(v, lo, hi, node, wbits, prm, rs, wk);
    let (m, skip) = (hi - lo, (lo == 0) as usize);
    match pred {
        Predictor::Constant => {
            w.write(TYPE_CONSTANT, 2);
            w.write_signed(v[lo] as i64, wbits);
            return;
        }
        Predictor::Verbatim => {
            w.write(TYPE_VERBATIM, 2);
            for &x in &v[lo..hi] {
                w.write_signed(x as i64, wbits);
            }
            return;
        }
        Predictor::Fixed(p) => {
            w.write(TYPE_FIXED, 2);
            w.write(p as u64, 3);
        }
        Predictor::Lpc { order, prec, shift } => {
            w.write(TYPE_LPC, 2);
            w.write(order as u64 - 1, 5);
            w.write(prec as u64 - 1, 4);
            w.write(shift as u64, 5);
            for &c in &wk.coefs_best[..order] {
                w.write_signed(c as i64, prec);
            }
        }
    }
    if skip == 1 {
        w.write_signed(v[0] as i64, wbits);
    }
    write_residual(w, &rs.best, m, skip, po, &wk.ks_best, prm.exact_k);
}

/// Write the split bits and sub-blocks for the given sub-block list.
fn write_leaves<R: Res>(
    v: &[i32],
    leaves: &[(usize, usize, usize)],
    wbits: u32,
    prm: &Params,
    rs: &mut ResScratch<R>,
    wk: &mut Work,
    w: &mut BitWriter,
) {
    // Depth-first: the nodes above each sub-block carry a split bit.
    let mut stack = [(0usize, 0usize, 0u32); 2 * MAX_TREE_DEPTH as usize + 2];
    stack[0] = (0, v.len(), 0);
    let mut top = 1;
    let mut next = 0;
    while top > 0 {
        top -= 1;
        let (lo, hi, depth) = stack[top];
        let is_leaf = (leaves[next].0, leaves[next].1) == (lo, hi);
        if hi - lo >= MIN_SPLIT && depth < MAX_TREE_DEPTH {
            w.write(!is_leaf as u64, 1);
        }
        if is_leaf {
            write_leaf(v, lo, hi, leaves[next].2, wbits, prm, rs, wk, w);
            next += 1;
        } else {
            let mid = lo + (hi - lo) / 2;
            stack[top] = (mid, hi, depth + 1);
            stack[top + 1] = (lo, mid, depth + 1);
            top += 2;
        }
    }
}

/// Sub-block tree and sub-blocks of a payload whose coded values are `v`.
fn write_tree<R: Res>(v: &[i32], wbits: u32, prm: &Params, rs: &mut ResScratch<R>, wk: &mut Work, w: &mut BitWriter) {
    let n = v.len();
    let mut leaves = std::mem::take(&mut wk.leaves);
    if prm.max_depth == 0 || n < 2 * prm.min_leaf {
        leaves.clear();
        leaves.push((0, n, 0));
    } else if prm.exact_tree {
        leaves.clear();
        plan_tree_exact(v, 0, n, 0, wbits, prm, rs, wk, &mut leaves);
    } else {
        wk.leaves = leaves;
        plan_tree_estimated(v, wbits, prm, wk);
        leaves = std::mem::take(&mut wk.leaves);
    }
    wk.root = None;
    write_leaves(v, &leaves, wbits, prm, rs, wk, w);
    wk.leaves = leaves;
}

/// Reference-channel filter of a payload (spec 5.5).
struct RefFilter {
    channel: usize,
    taps: [i32; MAX_REF_TAPS],
    ntaps: usize,
    prec: u32,
    shift: u32,
    /// The channel hears what the reference hears this many frames later.
    delay: i32,
}

/// Code one channel of one block: `vals` are its samples, or its samples
/// less the reference prediction when `rf` is given.
fn encode_payload(vals: &[i32], bps: u32, rf: Option<&RefFilter>, root: Option<&[f64; AC_LAGS]>, prm: &Params, s: &mut Scratch, w: &mut BitWriter) {
    let or = vals.iter().fold(0i32, |a, &v| a | v);
    let wasted = if or == 0 { 0 } else { or.trailing_zeros().min(bps - 1) };
    let wbits = bps - wasted;
    w.write(rf.is_some() as u64, 1);
    w.write(wasted as u64, 6);
    if let Some(f) = rf {
        w.write(f.channel as u64, 16);
        w.write(f.ntaps as u64 - 1, 4);
        w.write(f.prec as u64 - 1, 4);
        w.write(f.shift as u64, 5);
        w.write_signed(f.delay as i64, REF_DELAY_BITS);
        for &t in &f.taps[..f.ntaps] {
            w.write_signed(t as i64, f.prec);
        }
    }
    // The coded values: the samples themselves unless low bits are stripped.
    let mut vbuf = std::mem::take(&mut s.v);
    let v: &[i32] = if wasted == 0 {
        vals
    } else {
        vbuf.clear();
        vbuf.extend(vals.iter().map(|&v| v >> wasted));
        &vbuf
    };
    // An analysis of the whole block made while choosing the reference is
    // the planner's root, if it was made on the same values.
    s.wk.root = if wasted == 0 { root.copied() } else { None };
    // Width <= 24: fixed (<= 16 * 2^23) and warm-up residuals fit in i32, and
    // `Search::lpc` checks each LPC candidate.
    s.wk.v16.clear();
    if wbits <= 16 {
        s.wk.v16.extend(v.iter().map(|&x| x as i16));
    }
    if wbits <= 24 {
        write_tree(v, wbits, prm, &mut s.r32, &mut s.wk, w);
    } else {
        write_tree(v, wbits, prm, &mut s.r64, &mut s.wk, w);
    }
    s.v = vbuf;
    s.wk.v16.clear();
}

/// Estimates within this share of each other are settled by coding both.
const REF_MARGIN: f64 = 0.005;

/// Estimated size in bits of a block of values coded as one sub-block.
#[inline(always)]
fn quick_estimate_impl(vals: &[i32], bps: u32, prm: &Params, wk: &mut Work, ac: &mut [f64; AC_LAGS]) -> f64 {
    let m = vals.len();
    let max_order = prm.max_lpc.clamp(1, prm.tree_order).min(m - 1);
    // The same analysis the sub-block planner gives the whole block, which
    // can then take it over (`Work::root`).
    windowed_autocorrelation(vals, None, max_order, wk, ac);
    let prec = default_prec(m, bps);
    let mut best = order_estimate(ac[0], m, 0, prec);
    let mut sols = std::mem::take(&mut wk.sols);
    lpc::levinson(&ac[..=max_order], max_order, &mut sols);
    for p in 1..=sols.len() {
        best = best.min(order_estimate(sols.err[p - 1], m, p, prec) + 14.0);
    }
    wk.sols = sols;
    best
}

dispatch_simd! {
    fn quick_estimate(vals: &[i32], bps: u32, prm: &Params, wk: &mut Work, ac: &mut [f64; AC_LAGS]) -> f64 => quick_estimate_impl
}

/// `src` as 15-bit integers for `lpc::xcorr_i16`, scaled by a power of two
/// (rounded to nearest when that drops bits). Returns the scale, 0 for silence.
#[inline(always)]
fn scale_i16(src: &[i32], dst: &mut Vec<i16>) -> f64 {
    let peak = src.iter().fold(0u32, |m, &v| m.max(v.unsigned_abs()));
    dst.clear();
    if peak == 0 {
        dst.resize(src.len(), 0);
        return 0.0;
    }
    let bits = 32 - peak.leading_zeros() as i32;
    let up = (14 - bits).max(0) as u32;
    let mut down = (bits - 14).max(0) as u32;
    if (peak as i64 + ((1i64 << down) >> 1)) >> down > lpc::XCORR_MAX as i64 {
        down += 1;
    }
    if down == 0 {
        dst.extend(src.iter().map(|&v| (v << up) as i16));
    } else if peak < 1 << 30 {
        let half = (1i32 << down) >> 1;
        dst.extend(src.iter().map(|&v| ((v + half) >> down) as i16));
    } else {
        // 64-bit: a 32-bit sample plus the rounding term can exceed i32.
        let half = (1i64 << down) >> 1;
        dst.extend(src.iter().map(|&v| ((v as i64 + half) >> down) as i16));
    }
    (1u64 << up) as f64 / (1u64 << down) as f64
}

/// A reference is considered when its filter removes at least this share of
/// the channel's energy; less cannot repay the filter and the lost independence.
const MIN_EXPLAINED: f64 = 0.15;
/// Prepared references kept per block.
const REF_SLOTS: usize = 3;

/// One reference channel of the current block, prepared once for all the
/// channels that try it.
struct RefData {
    channel: usize,
    rf: Vec<i32>,
    /// `rf` with `REF_TAPS / 2` zeros before and after.
    padded: Vec<i32>,
    r16: Vec<i16>,
    /// `r16` with `REF_TAPS / 2` zeros before and a block of zeros after.
    r16pad: Vec<i16>,
    scale: f64,
    /// Autocorrelation of `r16`.
    rr: [i64; 16],
}

impl Default for RefData {
    fn default() -> Self {
        RefData { channel: usize::MAX, rf: vec![], padded: vec![], r16: vec![], r16pad: vec![], scale: 0.0, rr: [0; 16] }
    }
}

#[inline(always)]
fn load_reference_impl(rd: &mut RefData, rf: &[i32], r: usize) {
    rd.load(rf, r)
}

dispatch_simd! {
    fn load_reference(rd: &mut RefData, rf: &[i32], r: usize) => load_reference_impl
}

impl RefData {
    #[inline(always)]
    fn load(&mut self, rf: &[i32], r: usize) {
        if self.channel == r {
            return;
        }
        self.channel = r;
        self.rf.clear();
        self.rf.extend_from_slice(rf);
        self.padded.clear();
        self.padded.resize(REF_TAPS / 2, 0);
        self.padded.extend_from_slice(&self.rf);
        self.padded.resize(self.rf.len() + REF_TAPS - 1, 0);
        self.scale = scale_i16(&self.rf, &mut self.r16);
        self.r16pad.clear();
        self.r16pad.resize(REF_TAPS / 2, 0);
        self.r16pad.extend_from_slice(&self.r16);
        self.r16pad.resize(self.r16.len() + REF_TAPS + 48, 0);
        self.rr = if self.scale > 0.0 { lpc::xcorr_i16::<16>(&self.r16, &self.r16, use_simd()) } else { [0; 16] };
    }
}

const REF_TAPS: usize = 9;
const REF_PREC: u32 = 13;

/// Largest reference delay the encoder looks for, in frames either way.
const MAX_DELAY: usize = 32;
/// Frames used to find the delay.
const DELAY_SEARCH: usize = 1024;
/// Squared correlation at the best delay below which a reference is dropped
/// without fitting a filter.
const MIN_CORRELATION: f64 = 0.02;

/// Fit a short FIR that predicts `x` from the reference channel `rf`: find
/// the delay between them, centre the taps there, solve for the taps, and
/// leave `x - prediction` in `d`. None when the reference explains too
/// little, or the difference does not fit.
#[inline(always)]
fn fit_reference_impl(x: &[i32], rd: &RefData, bps: u32, find_delay: bool, wk: &mut Work, d: &mut Vec<i32>) -> Option<RefFilter> {
    let n = x.len();
    let half = REF_TAPS / 2;
    let (rf, r16, sr, channel) = (&rd.rf[..], &rd.r16[..], rd.scale, rd.channel);
    if n < 4 * REF_TAPS {
        return None;
    }
    // All statistics are exact integer sums on samples scaled to 15 bits.
    let mut a16 = std::mem::take(&mut wk.xw16);
    let mut r = [0.0f64; 16];
    let mut c = [0.0f64; 16];
    let mut energy = 0.0f64;
    let mut delay = 0isize;
    let sa = scale_i16(x, &mut a16);
    let mut usable = sa > 0.0 && sr > 0.0;
    let simd = use_simd();
    if usable && find_delay && n > 2 * MAX_DELAY {
        // Delay: the lag of the largest cross-correlation, on a stretch from
        // the middle of the block.
        let seg = if n > 2 * DELAY_SEARCH { (n - DELAY_SEARCH) / 2..(n + DELAY_SEARCH) / 2 } else { 0..n };
        let (sa16, sr16) = (&a16[seg.clone()], &r16[seg]);
        let pos = lpc::xcorr_i16::<33>(sa16, sr16, simd); // x[i] * rf[i - l]
        let neg = lpc::xcorr_i16::<33>(sr16, sa16, simd); // x[i] * rf[i + l]
        let mut peak = 0i64;
        for l in 0..=MAX_DELAY {
            if pos[l].abs() > peak {
                peak = pos[l].abs();
                delay = l as isize;
            }
            if neg[l].abs() > peak {
                peak = neg[l].abs();
                delay = -(l as isize);
            }
        }
        let ea: i64 = sa16.iter().map(|&v| v as i64 * v as i64).sum();
        let er: i64 = sr16.iter().map(|&v| v as i64 * v as i64).sum();
        usable = ea > 0 && er > 0 && (peak as f64) * (peak as f64) >= MIN_CORRELATION * ea as f64 * er as f64;
    }
    if usable && delay == 0 {
        // One pass: cross-correlation at the nine tap positions, and the energy.
        a16.resize(n.div_ceil(16) * 16, 0);
        let (cross, e) = lpc::cross_i16_padded::<REF_TAPS>(&a16, &rd.r16pad, simd);
        energy = e as f64 / (sa * sa);
        for l in 0..REF_TAPS {
            r[l] = rd.rr[l] as f64 / (sr * sr);
            c[l] = cross[l] as f64 / (sa * sr);
        }
    } else if usable {
        // Cross-correlation with the reference moved by the delay (zero
        // outside the block); its autocorrelation is taken unmoved.
        let mut rs16 = std::mem::take(&mut wk.rs16);
        rs16.clear();
        rs16.extend((0..n).map(|i| {
            let j = i as isize - delay;
            if j >= 0 && (j as usize) < n { r16[j as usize] } else { 0 }
        }));
        let ar = lpc::xcorr_i16::<8>(&a16, &rs16, simd);
        let ra = lpc::xcorr_i16::<8>(&rs16, &a16, simd);
        energy = a16.iter().map(|&v| v as i64 * v as i64).sum::<i64>() as f64 / (sa * sa);
        for l in 0..REF_TAPS {
            r[l] = rd.rr[l] as f64 / (sr * sr);
        }
        for k in 0..REF_TAPS {
            let v = if k <= half { ar[half - k] } else { ra[k - half] };
            c[k] = v as f64 / (sa * sr);
        }
        wk.rs16 = rs16;
    }
    wk.xw16 = a16;
    if !usable || !(energy > 0.0) || !(r[0] > 0.0) {
        return None;
    }
    let mut a = [[0.0f64; 16]; 16];
    for p in 0..REF_TAPS {
        for q in 0..REF_TAPS {
            a[p][q] = r[p.abs_diff(q)];
        }
        a[p][p] += 1e-9 * r[0] + 1e-6;
    }
    let b = lpc::solve_spd(&a, &c, REF_TAPS)?;
    let explained: f64 = (0..REF_TAPS).map(|k| b[k] * c[k]).sum::<f64>() / energy;
    if !(explained > MIN_EXPLAINED) {
        return None;
    }
    let mut q = std::mem::take(&mut wk.coefs_cur);
    let shift = lpc::quantize(&b[..REF_TAPS], REF_PREC, &mut q);
    let mut f = RefFilter { channel, taps: [0; MAX_REF_TAPS], ntaps: REF_TAPS, prec: REF_PREC, shift: 0, delay: delay as i32 };
    if shift.is_some() {
        f.taps[..REF_TAPS].copy_from_slice(&q[..REF_TAPS]);
    }
    wk.coefs_cur = q;
    f.shift = shift?;
    // d[i] = x[i] - (sum_k tap[k] * y[i + k] >> shift), with
    // y[m] = rf[m - half - delay], zero only where that is outside the block.
    let mut ybuf = std::mem::take(&mut wk.ys);
    let y: &[i32] = if delay == 0 {
        &rd.padded
    } else {
        ybuf.clear();
        ybuf.extend((0..n + REF_TAPS - 1).map(|m| {
            let j = m as isize - half as isize - delay;
            if j >= 0 && (j as usize) < n { rf[j as usize] } else { 0 }
        }));
        &ybuf
    };
    let (lo, hi) = (-(1i64 << (bps - 1)), (1i64 << (bps - 1)) - 1);
    d.clear();
    d.resize(n, 0);
    let mut fits = true;
    let sum_abs: i64 = f.taps[..REF_TAPS].iter().map(|&t| (t as i64).abs()).sum();
    if bps <= 24 && f.shift >= 1 && (sum_abs << (bps - 1)) < (1i64 << 31) {
        // 32-bit products and differences cannot overflow. The range check
        // is a separate pass so that both loops vectorize.
        let t32: [i32; REF_TAPS] = std::array::from_fn(|k| f.taps[k]);
        let shift = f.shift;
        for (o, (win, &xi)) in d.iter_mut().zip(y.windows(REF_TAPS).zip(x)) {
            let win: &[i32; REF_TAPS] = win.try_into().unwrap();
            let mut s = 0i32;
            for k in 0..REF_TAPS {
                s = s.wrapping_add(t32[k].wrapping_mul(win[k]));
            }
            *o = xi - (s >> shift);
        }
        let (mn, mx) = d.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        fits = mn as i64 >= lo && mx as i64 <= hi;
    } else {
        let taps: [i64; REF_TAPS] = std::array::from_fn(|k| f.taps[k] as i64);
        for ((o, win), &xi) in d.iter_mut().zip(y.windows(REF_TAPS)).zip(x) {
            let mut s = 0i64;
            for k in 0..REF_TAPS {
                s += taps[k] * win[k] as i64;
            }
            let v = xi as i64 - (s >> f.shift);
            fits &= v >= lo && v <= hi;
            *o = v as i32;
        }
    }
    wk.ys = ybuf;
    fits.then_some(f)
}

/// Choose a reference for channel `c` (samples `x`) of a block: the best
/// candidate by estimated size, with that estimate and the estimate for
/// coding `x` on its own. The difference signal is left in `s.dbest`.
fn choose_reference(
    planar: &[i32],
    n: usize,
    c: usize,
    x: &[i32],
    bps: u32,
    prm: &Params,
    ref_depth: u8,
    sure: bool,
    known: Option<&[u16]>,
    s: &mut Scratch,
) -> Option<(RefFilter, f64, f64)> {
    let mut pick: Option<(RefFilter, f64)> = None;
    let mut est_x = 0.0;
    let mut tried = 0;
    let mut refs = std::mem::take(&mut s.refs);
    let mut d = std::mem::take(&mut s.d);
    let mut dbest = std::mem::take(&mut s.dbest);
    let mut ac = [0.0f64; AC_LAGS];
    // Candidates: the references the probe saw win for this channel, or,
    // while probing, the nearest earlier channels. Either way only channels
    // whose own chain is short enough.
    let limit = match known {
        Some(k) => k.len(),
        None => c,
    };
    for at in 0..limit {
        let r = match known {
            Some(k) => k[at] as usize,
            None => c - 1 - at,
        };
        if tried >= prm.ref_candidates {
            break;
        }
        if r >= c || s.depth[r] >= ref_depth.min(MAX_REF_DEPTH as u8) {
            continue;
        }
        tried += 1;
        // A few prepared references are kept: channels of a device usually
        // share one, and a rejected candidate is often asked for again.
        let slot = match refs.iter().position(|e| e.channel == r) {
            Some(i) => i,
            None => {
                let i = if refs.len() < REF_SLOTS { refs.push(RefData::default()); refs.len() - 1 } else { s.ref_next % REF_SLOTS };
                s.ref_next = s.ref_next.wrapping_add(1);
                load_reference(&mut refs[i], column(planar, n, r), r);
                i
            }
        };
        let rd = &refs[slot];
        if let Some(f) = fit_reference(x, rd, bps, prm.ref_delay, &mut s.wk, &mut d) {
            if sure {
                // The probe found the reference far ahead in every block it
                // looked at: taken without estimating either alternative.
                pick = Some((f, 0.0));
                s.have_ac_d = false;
                std::mem::swap(&mut d, &mut dbest);
                est_x = f64::INFINITY;
                break;
            }
            let est = quick_estimate(&d, bps, prm, &mut s.wk, &mut ac);
            s.have_ac_d = true;
            if pick.is_none() {
                est_x = quick_estimate(x, bps, prm, &mut s.wk, &mut s.ac_x);
            }
            if pick.as_ref().is_none_or(|p| est < p.1) {
                pick = Some((f, est));
                s.ac_d = ac;
                std::mem::swap(&mut d, &mut dbest);
            }
        }
    }
    s.refs = refs;
    s.d = d;
    s.dbest = dbest;
    pick.map(|(f, est)| (f, est, est_x))
}

/// Frames between the channels of the planar buffer. Without it, blocks of
/// 4096 frames would put every channel at the same offset within a page,
/// and the channels' write positions would compete for the same cache set.
const COLUMN_GAP: usize = 40;

/// Channel `c` of a planar block of `n` frames.
#[inline]
fn column(planar: &[i32], n: usize, c: usize) -> &[i32] {
    &planar[c * (n + COLUMN_GAP)..c * (n + COLUMN_GAP) + n]
}

/// Fills `planar` so that `column` returns each channel. Transposed in
/// tiles of 256 frames, so every pass stays in cache however many channels.
#[inline(always)]
fn deinterleave_impl(samples: &[i32], channels: usize, planar: &mut Vec<i32>) {
    let n = samples.len() / channels;
    planar.clear();
    let stride = n + COLUMN_GAP;
    planar.resize(stride * channels, 0);
    // Up to eight channels at a time, frame by frame: the input is then read
    // nearly in order, and each group writes to a handful of columns.
    let mut c0 = 0;
    while c0 < channels {
        let g = (channels - c0).min(8);
        macro_rules! group {
            ($($k:literal)*) => {
                match g {
                    $($k => {
                        let (_, rest) = planar.split_at_mut(c0 * stride);
                        let cols: [&mut [i32]; $k] = {
                            let mut it = rest.chunks_mut(stride);
                            std::array::from_fn(|_| &mut it.next().unwrap()[..n])
                        };
                        for (j, frame) in samples.chunks_exact(channels).enumerate() {
                            let frame: &[i32; $k] = frame[c0..c0 + $k].try_into().unwrap();
                            for q in 0..$k {
                                // SAFETY: every column has n elements and j < n.
                                unsafe { *cols[q].get_unchecked_mut(j) = frame[q] };
                            }
                        }
                    })*
                    _ => unreachable!(),
                }
            };
        }
        group!(1 2 3 4 5 6 7 8);
        c0 += g;
    }
}

dispatch_simd! {
    fn deinterleave(samples: &[i32], channels: usize, planar: &mut Vec<i32>) => deinterleave_impl
}

/// Smallest and largest sample.
#[inline(always)]
fn sample_range_impl(samples: &[i32]) -> (i32, i32) {
    samples.iter().fold((i32::MAX, i32::MIN), |(a, b), &v| (a.min(v), b.max(v)))
}

dispatch_simd! {
    fn sample_range(samples: &[i32]) -> (i32, i32) => sample_range_impl
}

/// Which channels would take a reference in this block, judged by estimate.
fn probe_references(samples: &[i32], channels: usize, bps: u32, prm: &Params, ref_depth: u8, s: &mut Scratch, votes: &mut [Votes]) {
    let n = samples.len() / channels;
    let mut planar = std::mem::take(&mut s.planar);
    deinterleave(samples, channels, &mut planar);
    s.depth.clear();
    s.depth.push(0);
    s.refs.iter_mut().for_each(|e| e.channel = usize::MAX);
    for c in 1..channels.min(u16::MAX as usize + 1) {
        let pick = choose_reference(&planar, n, c, column(&planar, n, c), bps, prm, ref_depth, false, None, s);
        let depth = match pick {
            Some((f, est, est_x)) if est < est_x * (1.0 - REF_MARGIN) => {
                let v = &mut votes[c];
                v.wins += 1;
                v.far += (est < est_x * REF_FAR) as u32;
                match v.refs.iter_mut().find(|e| e.0 == f.channel as u16) {
                    Some(e) => e.1 += 1,
                    None => v.refs.push((f.channel as u16, 1)),
                }
                s.depth[f.channel] + 1
            }
            _ => 0,
        };
        s.depth.push(depth);
    }
    s.planar = planar;
}

/// What the probe saw for one channel.
#[derive(Default, Clone)]
struct Votes {
    /// Blocks where a reference clearly won, and where it won by far.
    wins: u32,
    far: u32,
    /// The references that won, with their counts.
    refs: Vec<(u16, u32)>,
}

/// How a channel looks for a reference, decided once per entry.
#[derive(Clone)]
struct RefPlan {
    mode: RefUse,
    /// The references tried, most successful first.
    candidates: Vec<u16>,
}

/// Per-channel outcome of the probe.
#[derive(Clone, Copy, PartialEq)]
enum RefUse {
    /// No probed block wanted a reference: never searched.
    Never,
    /// Estimates compared in every block.
    Compare,
    /// Far ahead in every probed block: taken wherever a filter fits.
    Always,
}

/// "By far": the estimate with a reference is under this share of the estimate without.
const REF_FAR: f64 = 0.97;

/// `use_ref[c]`: whether channel `c` may take a reference (see `encode`).
fn encode_block(samples: &[i32], channels: usize, bps: u32, prm: &Params, ref_depth: u8, use_ref: &[RefPlan], s: &mut Scratch, out: &mut Vec<u8>) {
    // The block is appended to `out`: CRC, size table, payloads.
    let base = out.len();
    let table = 4 + 4 * channels;
    out.resize(base + table, 0);
    let n = samples.len() / channels;
    let mut planar = std::mem::take(&mut s.planar);
    if channels > 1 {
        deinterleave(samples, channels, &mut planar);
    }
    s.depth.clear();
    s.refs.iter_mut().for_each(|e| e.channel = usize::MAX);
    for c in 0..channels {
        // One channel's samples: the input itself for mono.
        let x: &[i32] = if channels == 1 { samples } else { column(&planar, n, c) };
        // A reference is judged by an estimate of the size of what would be
        // coded; only close calls are coded both ways.
        let plan = use_ref.get(c).filter(|p| p.mode != RefUse::Never);
        let pick = if let (true, Some(plan)) = (ref_depth > 0 && c > 0, plan) {
            choose_reference(&planar, n, c, x, bps, prm, ref_depth, plan.mode == RefUse::Always, Some(&plan.candidates), s)
        } else {
            None
        };
        let (code_plain, code_ref) = match &pick {
            None => (true, false),
            Some((_, est, est_x)) => (*est > est_x * (1.0 - REF_MARGIN), *est < est_x * (1.0 + REF_MARGIN)),
        };
        let mut best = std::mem::take(&mut s.pay_best);
        best.clear();
        let mut depth = 0u8;
        if code_plain {
            let mut w = BitWriter::from_vec(best);
            let root = pick.is_some().then_some(s.ac_x);
            encode_payload(x, bps, None, root.as_ref(), prm, s, &mut w);
            best = w.finish();
        }
        if code_ref {
            let (f, _, _) = pick.as_ref().unwrap();
            let d = std::mem::take(&mut s.dbest);
            let mut pay = std::mem::take(&mut s.pay);
            pay.clear();
            let mut w = BitWriter::from_vec(pay);
            let root = s.have_ac_d.then_some(s.ac_d);
            encode_payload(&d, bps, Some(f), root.as_ref(), prm, s, &mut w);
            pay = w.finish();
            if !code_plain || pay.len() < best.len() {
                std::mem::swap(&mut pay, &mut best);
                depth = s.depth[f.channel] + 1;
            }
            s.pay = pay;
            s.dbest = d;
        }
        s.depth.push(depth);
        out[base + 4 + 4 * c..base + 8 + 4 * c].copy_from_slice(&(best.len() as u32).to_le_bytes());
        out.extend_from_slice(&best);
        s.pay_best = best;
    }
    s.planar = planar;
    let crc = crc32c::crc32c(&out[base + 4..]);
    out[base..base + 4].copy_from_slice(&crc.to_le_bytes());
}

/// Blocks sampled to decide which channels look for a reference at all.
const PROBE_BLOCKS: usize = 8;

/// Encode interleaved samples (`frames x channels`, row-major) as one entry.
///
/// `valid_frames[c]` (default: all frames) marks zero padding at the end of
/// channel `c` (spec 3.2); the caller pads, this only records it.
pub fn encode(
    samples: &[i32],
    channels: usize,
    sample_rate: u32,
    bits_per_sample: u32,
    valid_frames: Option<&[u64]>,
    cfg: &EncoderConfig,
) -> Result<Vec<u8>, Error> {
    encode_with(samples, channels, sample_rate, bits_per_sample, valid_frames, cfg, &Extras::default())
}

/// What an entry carries besides integer samples.
#[derive(Default)]
pub struct Extras<'a> {
    /// Tags, written in this order (spec 3.5).
    pub tags: &'a [(String, String)],
    /// `(sample_format, float_exp)` when the integers stand for float samples
    /// (spec 3.4); set by `float::encode_f32`.
    pub float: Option<(u8, u8)>,
    /// The checksum to store instead of the MD5 of `samples` (float entries
    /// hash the float bytes).
    pub md5: Option<[u8; 16]>,
    /// Bytes of padding to reserve after the tags (spec 3.5), so that they
    /// can later be edited without rewriting the entry.
    pub padding: u32,
}

/// The per-channel reference plan of one entry, kept by the streaming
/// encoder so that later groups of blocks do not probe again.
#[derive(Default)]
pub(crate) struct Plan(Option<Vec<RefPlan>>, Scratch);

/// `encode`, with tags and the fields float entries need.
#[allow(clippy::too_many_arguments)]
pub fn encode_with(
    samples: &[i32],
    channels: usize,
    sample_rate: u32,
    bits_per_sample: u32,
    valid_frames: Option<&[u64]>,
    cfg: &EncoderConfig,
    extras: &Extras,
) -> Result<Vec<u8>, Error> {
    encode_planned(samples, channels, sample_rate, bits_per_sample, valid_frames, cfg, extras, None)
}

/// `encode_with`; with `plan`, the reference probe is skipped when the plan
/// already holds one, and its outcome is stored there otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_planned(
    samples: &[i32],
    channels: usize,
    sample_rate: u32,
    bits_per_sample: u32,
    valid_frames: Option<&[u64]>,
    cfg: &EncoderConfig,
    extras: &Extras,
    plan: Option<&mut Plan>,
) -> Result<Vec<u8>, Error> {
    if channels == 0 || samples.len() % channels != 0 {
        return Err(Error::Invalid("samples length is not a multiple of channels".into()));
    }
    let frames = (samples.len() / channels) as u64;
    let mut info =
        StreamInfo::new(channels as u32, bits_per_sample, sample_rate, cfg.block_size, frames)?;
    if let Some((format, exp)) = extras.float {
        info.sample_format = format;
        info.float_exp = exp;
        info.validate()?;
    }
    let lo = -(1i64 << (bits_per_sample - 1));
    let hi = (1i64 << (bits_per_sample - 1)) - 1;
    // Smallest and largest sample in one vectorizable pass.
    let (mn, mx) = sample_range(samples);
    if !samples.is_empty() && ((mn as i64) < lo || (mx as i64) > hi) {
        let bad = if (mn as i64) < lo { mn } else { mx };
        return Err(Error::Invalid(format!(
            "sample {bad} does not fit in {bits_per_sample} bits"
        )));
    }
    let valid: Vec<u64> = match valid_frames {
        None => vec![frames; channels],
        Some(v) => {
            if v.len() != channels || v.iter().any(|&f| f > frames) {
                return Err(Error::Invalid(
                    "valid_frames needs one value <= num_frames per channel".into(),
                ));
            }
            v.to_vec()
        }
    };
    if valid.iter().any(|&v| v < frames) {
        info.flags |= FLAG_PADDED;
    }

    let prm = params(cfg.level);
    let b = cfg.block_size as usize * channels;
    let chunks: Vec<&[i32]> = samples.chunks(b).collect();
    // A few blocks spread over the entry decide, per channel, whether to look
    // for a reference at all and among which channels. Channels that want
    // none in any probed block (headsets, the first microphone of a device)
    // skip the search everywhere, and the others try only the references
    // that won, not every nearby channel. Decided from the samples alone, so
    // the output still does not depend on threads.
    let mut use_ref: Vec<RefPlan> = Vec::new();
    // The caller's work buffers, when it keeps them between calls.
    let mut own = Plan::default();
    let keep = plan.is_some();
    let plan = plan.unwrap_or(&mut own);
    let known = if keep { plan.0.clone() } else { None };
    let probe = known.is_none();
    if let Some(k) = known {
        use_ref = k;
    } else if cfg.ref_depth > 0 && channels > 1 && !chunks.is_empty() {
        let s = &mut plan.1;
        let mut votes = vec![Votes::default(); channels];
        let step = chunks.len().div_ceil(PROBE_BLOCKS).max(1);
        let mut probed = 0;
        for chunk in chunks.iter().step_by(step) {
            probe_references(chunk, channels, bits_per_sample, &prm, cfg.ref_depth, s, &mut votes);
            probed += 1;
        }
        use_ref = votes
            .into_iter()
            .map(|mut v| {
                let mode = match (v.wins, v.far) {
                    (0, _) => RefUse::Never,
                    (w, _) if w == probed && probed >= 4 => RefUse::Always,
                    _ => RefUse::Compare,
                };
                // Most wins first; the nearer channel on a tie.
                v.refs.sort_by(|a, b| b.1.cmp(&a.1).then(b.0.cmp(&a.0)));
                RefPlan { mode, candidates: v.refs.iter().map(|e| e.0).collect() }
            })
            .collect();
    }
    if probe && keep {
        plan.0 = Some(use_ref.clone());
    }
    let use_ref = &use_ref[..];
    // Header, channel lengths and index, then the metadata area, then blocks.
    let md5 = match (extras.md5, cfg.md5) {
        (Some(d), _) => Some(d),
        (None, true) => Some(crate::md5::of_samples(samples, bits_per_sample)),
        (None, false) => None,
    };
    let mut meta = write_metadata(extras.tags, md5)?;
    crate::container::push_padding(&mut meta, extras.padding as usize);
    let hs = info.header_size() + meta.len();
    let mut out;
    let mut sizes = Vec::with_capacity(chunks.len());
    if cfg.threads <= 1 {
        // Blocks are appended straight to the entry, after room for the header.
        out = Vec::with_capacity(hs + samples.len() * bits_per_sample as usize / 14 + 4096);
        out.resize(hs, 0);
        let s = &mut plan.1;
        for c in &chunks {
            let before = out.len();
            encode_block(c, channels, bits_per_sample, &prm, cfg.ref_depth, use_ref, s, &mut out);
            sizes.push(out.len() - before);
        }
    } else {
        let blocks: Vec<Vec<u8>> = crate::decode::pool(cfg.threads).install(|| {
            chunks
                .par_iter()
                .map_init(Scratch::default, |s, c| {
                    let mut blk = Vec::new();
                    encode_block(c, channels, bits_per_sample, &prm, cfg.ref_depth, use_ref, s, &mut blk);
                    blk
                })
                .collect()
        });
        out = Vec::with_capacity(hs + blocks.iter().map(Vec::len).sum::<usize>());
        out.resize(hs, 0);
        for blk in &blocks {
            out.extend_from_slice(blk);
            sizes.push(blk.len());
        }
    }

    let mut tables = Vec::with_capacity(hs - FIXED_HEADER_SIZE);
    for v in &valid {
        tables.extend_from_slice(&v.to_le_bytes());
    }
    let mut off = hs as u64;
    tables.extend_from_slice(&off.to_le_bytes());
    for &size in &sizes {
        off += size as u64;
        tables.extend_from_slice(&off.to_le_bytes());
    }
    tables.extend_from_slice(&meta);
    let mut fixed = info.to_bytes();
    let crc = header_crc(&fixed, &tables);
    fixed[32..36].copy_from_slice(&crc.to_le_bytes());
    out[..FIXED_HEADER_SIZE].copy_from_slice(&fixed);
    out[FIXED_HEADER_SIZE..hs].copy_from_slice(&tables);
    Ok(out)
}
