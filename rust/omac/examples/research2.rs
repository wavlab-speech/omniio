//! Research harness 2 (not part of the codec): code-length estimates for
//! techniques whose decode cost stays close to plain LPC + Rice.
//!
//!     cargo run --release --example research2 -- SECONDS file.i32 ...
//!
//! Every number is `bits / raw PCM bits` over the first SECONDS of up to 8
//! channels. Residuals are costed with exact partitioned Rice ("pR") unless a
//! column says otherwise, so predictor columns isolate the predictor.

use rayon::prelude::*;

const BLK: usize = 4096;

fn field(name: &str, key: &str) -> u32 {
    let at = name.rfind(key).unwrap() + key.len();
    name[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
}

fn zz(r: i64) -> u64 {
    ((r << 1) ^ (r >> 63)) as u64
}

// ---------------------------------------------------------------- coders

fn rice_exact(c: &[i64]) -> u64 {
    let sum: u64 = c.iter().map(|&v| zz(v)).sum();
    let mean = sum / c.len().max(1) as u64;
    let k0 = if mean == 0 { 0 } else { 63 - mean.leading_zeros() as i64 };
    let mut b = u64::MAX;
    for k in (k0 - 1).max(0)..=(k0 + 1).min(30) {
        b = b.min(c.iter().map(|&v| (zz(v) >> k) + 1 + k as u64).sum());
    }
    b
}

/// Zero-run alternative for one partition: Elias-gamma run lengths of zeros,
/// then sign + Rice(|r| - 1) for each non-zero value.
fn zero_run(c: &[i64]) -> u64 {
    let nz: Vec<u64> = c.iter().filter(|&&v| v != 0).map(|&v| v.unsigned_abs() - 1).collect();
    let mut bits = 0u64;
    let mut run = 0u64;
    for &v in c {
        if v == 0 {
            run += 1;
        } else {
            bits += 2 * (64 - (run + 1).leading_zeros() as u64) - 1;
            run = 0;
        }
    }
    bits += 2 * (64 - (run + 1).leading_zeros() as u64) - 1;
    if !nz.is_empty() {
        let mean = nz.iter().sum::<u64>() / nz.len() as u64;
        let k0 = if mean == 0 { 0 } else { 63 - mean.leading_zeros() as i64 };
        let mut b = u64::MAX;
        for k in (k0 - 1).max(0)..=(k0 + 1).min(30) {
            b = b.min(nz.iter().map(|&u| (u >> k) + 1 + k as u64 + 1).sum());
        }
        bits += b;
    }
    bits
}

/// Ideal static code for a geometric distribution fitted to the partition
/// (what a table-driven ANS coder with parametric tables approaches).
fn geometric(c: &[i64]) -> f64 {
    let n = c.len() as f64;
    let sum: f64 = c.iter().map(|&v| zz(v) as f64).sum();
    if sum == 0.0 {
        return 0.0;
    }
    let mu = sum / n;
    n * ((1.0 + mu) * (1.0 + mu).log2() - mu * mu.log2())
}

/// Partitioned coding of one block; `per` gives the cost of a partition.
fn partitioned(r: &[i64], per: &dyn Fn(&[i64]) -> f64, side: f64) -> f64 {
    let n = r.len();
    let mut best = f64::MAX;
    let mut po = 0;
    while po <= 8 && n % (1 << po) == 0 && (n >> po) >= 8 {
        let bits: f64 = 4.0 + r.chunks(n >> po).map(|c| side + per(c)).sum::<f64>();
        best = best.min(bits);
        po += 1;
    }
    if best == f64::MAX { 4.0 + side + per(r) } else { best }
}

fn cost_pr(r: &[i64]) -> f64 {
    partitioned(r, &|c| rice_exact(c) as f64, 5.0)
}
fn cost_pr_zr(r: &[i64]) -> f64 {
    partitioned(r, &|c| rice_exact(c).min(zero_run(c)) as f64, 6.0)
}
fn cost_geo(r: &[i64]) -> f64 {
    partitioned(r, &geometric, 8.0)
}

/// Rice with the parameter adapted per sample from a running mean.
fn cost_arice(r: &[i64]) -> f64 {
    let mut best = f64::MAX;
    for rate in [3u32, 4, 5] {
        let init = (r.iter().take(32).map(|&v| zz(v)).sum::<u64>() / r.len().min(32).max(1) as u64).max(1);
        let mut acc = init << rate;
        let mut bits = 7.0;
        for &v in r {
            let u = zz(v);
            let m = acc >> rate;
            let k = if m < 2 { 0 } else { 63 - m.leading_zeros() as u64 - if m.is_power_of_two() { 1 } else { 0 } };
            bits += ((u >> k) + 1 + k) as f64;
            acc = acc - (acc >> rate) + u;
        }
        best = best.min(bits);
    }
    best
}

// ------------------------------------------------------------ predictors

fn tukey(i: usize, n: usize) -> f64 {
    let t = (i as f64 + 0.5) / n as f64;
    let c = |u: f64| 0.5 - 0.5 * (std::f64::consts::PI * u * 4.0).cos();
    if t < 0.25 { c(t) } else if t > 0.75 { c(1.0 - t) } else { 1.0 }
}

/// Levinson-Durbin; predictor of every order 1..=order that exists.
fn levinson(ac: &[f64], order: usize) -> Vec<Vec<f64>> {
    let mut out = vec![];
    let mut lpc = vec![0.0; order];
    let mut err = ac[0];
    if err <= 0.0 {
        return out;
    }
    for i in 0..order {
        let mut r = -ac[i + 1];
        for j in 0..i {
            r -= lpc[j] * ac[i - j];
        }
        r /= err;
        lpc[i] = r;
        for j in 0..i / 2 {
            let t = lpc[j];
            lpc[j] += r * lpc[i - 1 - j];
            lpc[i - 1 - j] += r * t;
        }
        if i & 1 == 1 {
            lpc[i / 2] += lpc[i / 2] * r;
        }
        err *= 1.0 - r * r;
        if err <= 0.0 || !err.is_finite() {
            break;
        }
        out.push(lpc[..=i].iter().map(|v| -v).collect());
    }
    out
}

fn quant(c: &[f64]) -> (Vec<i64>, i32) {
    let cmax = c.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-12);
    let shift = (14 - (cmax.log2().floor() as i32 + 1)).clamp(0, 31);
    (c.iter().map(|v| (v * (1u64 << shift) as f64).round().clamp(-16384.0, 16383.0) as i64).collect(), shift)
}

/// Solve the symmetric positive system `a c = b` (lower triangle of `a` filled).
fn solve(a: &mut [f64], b: &[f64], d: usize) -> Vec<f64> {
    let tr: f64 = (0..d).map(|p| a[p * d + p]).sum::<f64>() / d as f64;
    for p in 0..d {
        a[p * d + p] += 1e-9 * tr + 1e-6;
    }
    let mut l = vec![0.0f64; d * d];
    for p in 0..d {
        for q in 0..=p {
            let mut s = a[p * d + q];
            for k in 0..q {
                s -= l[p * d + k] * l[q * d + k];
            }
            l[p * d + q] = if p == q { s.max(1e-12).sqrt() } else { s / l[q * d + q] };
        }
    }
    let mut y = vec![0.0; d];
    for p in 0..d {
        let mut s = b[p];
        for k in 0..p {
            s -= l[p * d + k] * y[k];
        }
        y[p] = s / l[p * d + p];
    }
    let mut c = vec![0.0; d];
    for p in (0..d).rev() {
        let mut s = y[p];
        for k in p + 1..d {
            s -= l[k * d + p] * c[k];
        }
        c[p] = s / l[p * d + p];
    }
    c
}

/// Weighted least squares over rows `feat(i)` for `i` in `idx`.
fn wls(idx: &[usize], d: usize, feat: &dyn Fn(usize, &mut [f64]), y: &dyn Fn(usize) -> f64, w: Option<&[f64]>) -> Vec<f64> {
    let mut a = vec![0.0f64; d * d];
    let mut b = vec![0.0f64; d];
    let mut f = vec![0.0f64; d];
    for (n, &i) in idx.iter().enumerate() {
        feat(i, &mut f);
        let wi = w.map_or(1.0, |w| w[n]);
        let yi = y(i) * wi;
        for p in 0..d {
            let fp = f[p] * wi;
            b[p] += f[p] * yi;
            for q in 0..=p {
                a[p * d + q] += fp * f[q];
            }
        }
    }
    solve(&mut a, &b, d)
}

fn own_feat(x: &[i32], i: usize, p: usize, f: &mut [f64]) {
    for j in 0..p {
        f[j] = if i > j { x[i - 1 - j] as f64 } else { 0.0 };
    }
}

fn causal_residual(x: &[i32], lo: usize, hi: usize, q: &[i64], shift: i32) -> Vec<i64> {
    (lo..hi)
        .map(|i| {
            let mut s = 0i64;
            for (j, &qj) in q.iter().enumerate() {
                if i > j {
                    s += qj * x[i - 1 - j] as i64;
                }
            }
            x[i] as i64 - (s >> shift)
        })
        .collect()
}

const ORDERS: [usize; 17] = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 48, 64, 96, 128];

struct Fit {
    bits: f64,
    res: Vec<i64>,
    order: usize,
}

/// Best of the fixed predictors and autocorrelation LPC up to `maxp`,
/// optionally refined by iteratively reweighted least squares (L1 fit).
fn best_lpc(x: &[i32], lo: usize, hi: usize, maxp: usize, irls: bool, cost: &dyn Fn(&[i64]) -> f64) -> Fit {
    let n = hi - lo;
    let mut best = Fit { bits: f64::MAX, res: vec![], order: 0 };
    for (p, q) in [vec![], vec![1], vec![2, -1], vec![3, -3, 1], vec![4, -6, 4, -1]].iter().enumerate() {
        let r = causal_residual(x, lo, hi, q, 0);
        let bits = 11.0 + cost(&r);
        if bits < best.bits {
            best = Fit { bits, res: r, order: p };
        }
    }
    let maxp = maxp.min(n / 4);
    if maxp == 0 {
        return best;
    }
    let xw: Vec<f64> = (0..n).map(|i| x[lo + i] as f64 * tukey(i, n)).collect();
    let ac: Vec<f64> = (0..=maxp).map(|l| xw[..n - l].iter().zip(&xw[l..]).map(|(a, b)| a * b).sum()).collect();
    let sols = levinson(&ac, maxp);
    let mut best_lpc: Option<usize> = None;
    for &p in ORDERS.iter().filter(|&&p| p <= sols.len()) {
        let (q, shift) = quant(&sols[p - 1]);
        let r = causal_residual(x, lo, hi, &q, shift);
        let bits = 22.0 + 15.0 * p as f64 + cost(&r);
        if bits < best.bits {
            best = Fit { bits, res: r, order: p };
            best_lpc = Some(p);
        }
    }
    if irls {
        if let Some(p) = best_lpc {
            let idx: Vec<usize> = (lo..hi).collect();
            let mut res = best.res.clone();
            for _ in 0..4 {
                let scale = res.iter().map(|v| v.abs() as f64).sum::<f64>() / n as f64;
                let w: Vec<f64> = res.iter().map(|&e| 1.0 / (e.abs() as f64).max(0.25 * scale + 0.5)).collect();
                let c = wls(&idx, p, &|i, f| own_feat(x, i, p, f), &|i| x[i] as f64, Some(&w));
                let (q, shift) = quant(&c);
                res = causal_residual(x, lo, hi, &q, shift);
                let bits = 22.0 + 15.0 * p as f64 + cost(&res);
                if bits < best.bits {
                    best = Fit { bits, res: res.clone(), order: p };
                }
            }
        }
    }
    best
}

/// Block switching: best binary subdivision of `[lo, hi)` down to 512 frames.
fn switched(x: &[i32], lo: usize, hi: usize, irls: bool, cost: &dyn Fn(&[i64]) -> f64) -> f64 {
    let whole = best_lpc(x, lo, hi, 32, irls, cost).bits;
    if hi - lo <= 512 || (hi - lo) % 2 != 0 {
        return whole + 1.0;
    }
    let mid = lo + (hi - lo) / 2;
    1.0 + whole.min(switched(x, lo, mid, irls, cost) + switched(x, mid, hi, irls, cost))
}

/// Long-term prediction on a residual: per 1024-frame sub-block, 3 taps
/// around the best lag, used only where it pays.
fn ltp(e: &[i64], min_lag: usize, max_lag: usize) -> f64 {
    let mut out: Vec<i64> = e.to_vec();
    let mut side = 0.0;
    let sub = 1024;
    let mut lo = 0;
    while lo < e.len() {
        let hi = (lo + sub).min(e.len());
        side += 1.0;
        let mut best = (0.0f64, 0usize);
        for lag in min_lag..=max_lag.min(lo.max(1) + sub) {
            let (mut c, mut en) = (0.0f64, 1e-9f64);
            for i in lo.max(lag + 1)..hi {
                let d = e[i - lag] as f64;
                c += e[i] as f64 * d;
                en += d * d;
            }
            let score = if c > 0.0 { c * c / en } else { 0.0 };
            if score > best.0 {
                best = (score, lag);
            }
        }
        let lag = best.1;
        if lag > 1 {
            let idx: Vec<usize> = (lo.max(lag + 1)..hi).collect();
            if idx.len() > 16 {
                let g = wls(&idx, 3, &|i, f| { for j in 0..3 { f[j] = e[i - lag + j - 1] as f64; } }, &|i| e[i] as f64, None);
                let q: Vec<i64> = g.iter().map(|v| (v * 64.0).round().clamp(-64.0, 63.0) as i64).collect();
                let cand: Vec<i64> = (lo..hi)
                    .map(|i| if i > lag { e[i] - ((0..3).map(|j| q[j] * e[i - lag + j - 1]).sum::<i64>() >> 6) } else { e[i] })
                    .collect();
                let (a, b) = (cost_pr(&cand) + 11.0 + 21.0, cost_pr(&e[lo..hi]));
                if a < b {
                    out[lo..hi].copy_from_slice(&cand);
                    side += 32.0;
                }
            }
        }
        lo = hi;
    }
    side + out.chunks(BLK).map(cost_pr).sum::<f64>()
}

/// Joint predictor: `own` past samples of this channel plus, for each
/// reference `(channel, delay)`, `taps` samples centred on `i - delay`.
fn joint(x: &[i32], refs: &[(&[i32], isize)], taps: usize, own: usize, lo: usize, hi: usize) -> f64 {
    let d = own + taps * refs.len();
    let feat = |i: usize, f: &mut [f64]| {
        own_feat(x, i, own, f);
        for (r, &(rf, delay)) in refs.iter().enumerate() {
            for j in 0..taps {
                let t = i as isize - delay + j as isize - (taps / 2) as isize;
                f[own + r * taps + j] = if t >= 0 && (t as usize) < rf.len() { rf[t as usize] as f64 } else { 0.0 };
            }
        }
    };
    let idx: Vec<usize> = (lo..hi).collect();
    let c = wls(&idx, d, &feat, &|i| x[i] as f64, None);
    let (q, shift) = quant(&c);
    let mut f = vec![0.0; d];
    let r: Vec<i64> = (lo..hi)
        .map(|i| {
            feat(i, &mut f);
            x[i] as i64 - ((0..d).map(|p| q[p] * f[p] as i64).sum::<i64>() >> shift)
        })
        .collect();
    24.0 + 15.0 * d as f64 + 8.0 * refs.len() as f64 + cost_pr(&r)
}

/// Delay (in frames, |d| <= 64) at which `rf` best matches `x` on `[lo, hi)`.
fn best_delay(x: &[i32], rf: &[i32], lo: usize, hi: usize) -> isize {
    let mut best = (f64::MIN, 0isize);
    for d in -64isize..=64 {
        let mut c = 0.0f64;
        for i in (lo..hi).step_by(2) {
            let t = i as isize - d;
            if t >= 0 && (t as usize) < rf.len() {
                c += x[i] as f64 * rf[t as usize] as f64;
            }
        }
        if c.abs() > best.0 {
            best = (c.abs(), d);
        }
    }
    best.1
}

/// Half-band hierarchy: even samples by causal LPC on the even stream, odd
/// samples interpolated from `k` even neighbours on each side plus `l` past
/// odd samples.
fn hierarchical(x: &[i32], lo: usize, hi: usize, k: usize, l: usize) -> f64 {
    let ev: Vec<i32> = (lo..hi).step_by(2).map(|i| x[i]).collect();
    // history for the even stream: even samples before the block
    let hist = 64.min(lo / 2);
    let mut evh: Vec<i32> = (0..hist).map(|j| x[lo - 2 * (hist - j)]).collect();
    evh.extend_from_slice(&ev);
    let even_bits = best_lpc(&evh, hist, evh.len(), 32, false, &cost_pr).bits;
    let d = 2 * k + l;
    let feat = |i: usize, f: &mut [f64]| {
        // i is odd-position index; even neighbours i-1, i+1, i-3, i+3, ...
        for j in 0..k {
            let (a, b) = (i as isize - 1 - 2 * j as isize, i + 1 + 2 * j);
            f[2 * j] = if a >= 0 { x[a as usize] as f64 } else { 0.0 };
            f[2 * j + 1] = if b < hi { x[b] as f64 } else { 0.0 };
        }
        for j in 0..l {
            let a = i as isize - 2 - 2 * j as isize;
            f[2 * k + j] = if a >= 0 { x[a as usize] as f64 } else { 0.0 };
        }
    };
    let idx: Vec<usize> = (lo + 1..hi).step_by(2).collect();
    let c = wls(&idx, d, &feat, &|i| x[i] as f64, None);
    let (q, shift) = quant(&c);
    let mut f = vec![0.0; d];
    let r: Vec<i64> = idx
        .iter()
        .map(|&i| {
            feat(i, &mut f);
            x[i] as i64 - ((0..d).map(|p| q[p] * f[p] as i64).sum::<i64>() >> shift)
        })
        .collect();
    even_bits + 22.0 + 15.0 * d as f64 + cost_pr(&r)
}

const NCOL: usize = 32;
const COLS: [&str; NCOL] = [
    "p12", "p32", "p64", "p128", // 0-3 order sweep, 4096 blocks
    "irls12", "irls32", // 4-5
    "b1024", "b2048", "b8192", "b16384", "switch", "sw+irls", // 6-11 (order <= 32)
    "ltp", // 12 on p32
    "aRice", "pR+zr", "geo", "bias", // 13-16 coders on the p32 residual
    "hier", "min(h)", // 17-18
    "ic9", "ic21", "ic33", "icBest", "icAnch", "icDly1", "icDly9", "ic2ref", // 19-26
    "res9", "seq1", "seq9", "seq21", "seqAn9", // 27-31
];

fn run_channel(chans: &[Vec<i32>], k: usize, group: usize, sr: usize) -> Vec<f64> {
    let x = &chans[k][..];
    let n = x.len();
    let mut t = vec![0.0f64; NCOL];
    for (c, p) in [12usize, 32, 64, 128].iter().enumerate() {
        t[c] = (0..n).step_by(BLK).map(|lo| best_lpc(x, lo, (lo + BLK).min(n), *p, false, &cost_pr).bits).sum();
    }
    for (c, p) in [(4usize, 12usize), (5, 32)] {
        t[c] = (0..n).step_by(BLK).map(|lo| best_lpc(x, lo, (lo + BLK).min(n), p, true, &cost_pr).bits).sum();
    }
    for (c, b) in [(6usize, 1024usize), (7, 2048), (8, 8192), (9, 16384)] {
        t[c] = (0..n).step_by(b).map(|lo| best_lpc(x, lo, (lo + b).min(n), 32, false, &cost_pr).bits).sum();
    }
    t[10] = (0..n).step_by(16384).map(|lo| switched(x, lo, (lo + 16384).min(n), false, &cost_pr)).sum();
    t[11] = (0..n).step_by(16384).map(|lo| switched(x, lo, (lo + 16384).min(n), true, &cost_pr)).sum();
    // channel 0 of a group has no reference; inter-channel columns then cost plain p32
    let first = k % group == 0;
    for lo in (0..n).step_by(BLK) {
        let hi = (lo + BLK).min(n);
        let fit = best_lpc(x, lo, hi, 32, false, &cost_pr);
        let side = fit.bits - cost_pr(&fit.res);
        t[12] += side + ltp(&fit.res, fit.order.max(2) + 2, sr / 50);
        t[13] += side + cost_arice(&fit.res);
        t[14] += side + cost_pr_zr(&fit.res);
        t[15] += side + cost_geo(&fit.res);
        let mean = (fit.res.iter().sum::<i64>() as f64 / fit.res.len() as f64).round() as i64;
        let rb: Vec<i64> = fit.res.iter().map(|v| v - mean).collect();
        t[16] += side + cost_pr(&rb).min(cost_pr(&fit.res) - 8.0) + 8.0;
        let h = if hi - lo >= 256 { hierarchical(x, lo, hi, 8, 8) } else { f64::MAX };
        t[17] += h.min(1e18);
        t[18] += 1.0 + h.min(fit.bits);
        if first {
            for c in 19..NCOL {
                t[c] += fit.bits;
            }
            continue;
        }
        let g0 = k - k % group;
        let prev = &chans[k - 1][..];
        let pick = |v: f64| 1.0 + v.min(fit.bits);
        t[19] += pick(joint(x, &[(prev, 0)], 9, 24, lo, hi));
        t[20] += pick(joint(x, &[(prev, 0)], 21, 24, lo, hi));
        t[21] += pick(joint(x, &[(prev, 0)], 33, 24, lo, hi));
        t[22] += pick((g0..k).map(|r| joint(x, &[(&chans[r][..], 0)], 21, 24, lo, hi)).fold(f64::MAX, f64::min)) + 3.0;
        let anchor = &chans[g0][..];
        t[23] += pick(joint(x, &[(anchor, 0)], 21, 24, lo, hi));
        let dl = best_delay(x, anchor, lo, hi);
        t[24] += pick(joint(x, &[(anchor, dl)], 1, 24, lo, hi));
        t[25] += pick(joint(x, &[(anchor, dl)], 9, 24, lo, hi));
        // residual-domain prediction (MPEG-4 ALS style)
        {
            let rfit = best_lpc(prev, lo, hi, 32, false, &cost_pr);
            let (e, er) = (&fit.res, &rfit.res);
            let idx: Vec<usize> = (0..e.len()).collect();
            let ft = |i: usize, f: &mut [f64]| {
                for j in 0..9 {
                    let t = i as isize + j as isize - 4;
                    f[j] = if t >= 0 && (t as usize) < er.len() { er[t as usize] as f64 } else { 0.0 };
                }
            };
            let c = wls(&idx, 9, &ft, &|i| e[i] as f64, None);
            let (q, shift) = quant(&c);
            let mut f = vec![0.0; 9];
            let r: Vec<i64> = idx.iter().map(|&i| { ft(i, &mut f); e[i] - ((0..9).map(|p| q[p] * f[p] as i64).sum::<i64>() >> shift) }).collect();
            t[27] += pick(side + 16.0 + 135.0 + cost_pr(&r));
        }
        // sequential: subtract a short FIR of the reference, then plain LPC on the difference
        let seq = |rf: &[i32], taps: usize| -> f64 {
            let h0 = lo.saturating_sub(64);
            let ft = |i: usize, f: &mut [f64]| {
                for j in 0..taps {
                    let t = i as isize + j as isize - (taps / 2) as isize;
                    f[j] = if t >= 0 && (t as usize) < rf.len() { rf[t as usize] as f64 } else { 0.0 };
                }
            };
            let idx: Vec<usize> = (lo..hi).collect();
            let c = wls(&idx, taps, &ft, &|i| x[i] as f64, None);
            let (q, shift) = quant(&c);
            let mut f = vec![0.0; taps];
            let mut dv = vec![0i32; hi];
            for i in h0..hi {
                ft(i, &mut f);
                dv[i] = (x[i] as i64 - ((0..taps).map(|p| q[p] * f[p] as i64).sum::<i64>() >> shift)) as i32;
            }
            16.0 + 15.0 * taps as f64 + best_lpc(&dv, lo, hi, 32, false, &cost_pr).bits
        };
        t[28] += pick(seq(prev, 1));
        t[29] += pick(seq(prev, 9));
        t[30] += pick(seq(prev, 21));
        t[31] += pick(seq(anchor, 9));
        t[26] += if k - g0 >= 2 {
            pick(joint(x, &[(prev, 0), (&chans[k - 2][..], 0)], 9, 24, lo, hi))
        } else {
            pick(joint(x, &[(prev, 0)], 9, 24, lo, hi))
        };
    }
    t
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let secs: usize = args[1].parse().unwrap();
    let rows: Vec<(String, f64, Vec<f64>)> = args[2..]
        .par_iter()
        .map(|path| {
            let name = std::path::Path::new(path).file_name().unwrap().to_str().unwrap();
            let (sr, mut bits, c) = (field(name, "_sr") as usize, field(name, "_b"), field(name, "_c") as usize);
            let raw = std::fs::read(path).unwrap();
            let mut x: Vec<i32> = raw.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            if bits == 32 {
                x.iter_mut().for_each(|v| *v >>= 8);
                bits = 24;
            }
            let tz = x.iter().fold(0i32, |a, &v| a | v).trailing_zeros().min(bits - 1);
            x.iter_mut().for_each(|v| *v >>= tz);
            let short = name.split("_sr").next().unwrap().to_string();
            // microphones per device: references never cross devices
            let group = match short.as_str() {
                "chime6_6kinects" => 4,
                "dipco_5arrays" => 7,
                _ => c,
            };
            let frames = (x.len() / c).min(secs * sr);
            let nch = c.min(8);
            let chans: Vec<Vec<i32>> = (0..nch).map(|k| (0..frames).map(|i| x[i * c + k]).collect()).collect();
            let inter: Vec<i32> = (0..frames).flat_map(|i| (0..nch).map(move |k| (i, k))).map(|(i, k)| x[i * c + k]).collect();
            let cfg = omac::EncoderConfig { block_size: 4096, level: 6, threads: 1, ..Default::default() };
            let raw_bits = inter.len() as f64 * bits as f64;
            let o6 = omac::encode(&inter, nch, sr as u32, bits, None, &cfg).unwrap().len() as f64 * 8.0 / raw_bits;
            let tots: Vec<Vec<f64>> = (0..nch).into_par_iter().map(|k| run_channel(&chans, k, group, sr)).collect();
            let sum: Vec<f64> = (0..NCOL).map(|c| tots.iter().map(|t| t[c]).sum::<f64>() / raw_bits).collect();
            (short, o6, sum)
        })
        .collect();
    let groups: [(&str, std::ops::Range<usize>); 5] = [
        ("LPC order, 4096-frame blocks (decode cost grows with order)", 0..6),
        ("block size and block switching, order <= 32 (encoder-only cost)", 6..12),
        ("long-term prediction and coders, on the p32 residual", 12..17),
        ("half-band hierarchy (hier = always, min(h) = per-block choice vs p32)", 17..19),
        ("inter-channel (own 24 taps + reference taps; per-block choice vs p32)", 19..32),
    ];
    for (title, range) in groups {
        println!("\n== {title}");
        print!("{:20} {:>7} {:>7}", "set", "OMAC6", "p32");
        for c in range.clone() {
            print!(" {:>7}", COLS[c]);
        }
        println!();
        for (name, o6, s) in &rows {
            print!("{:20} {:7.4} {:7.4}", name, o6, s[1]);
            for c in range.clone() {
                print!(" {:+6.2}%", 100.0 * (s[c] / s[1] - 1.0));
            }
            println!();
        }
    }
}
