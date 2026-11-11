//! Research harness (not part of the codec): what would a different entropy
//! coder, an adaptive second prediction stage or inter-channel prediction buy
//! on real audio? Sizes are ideal code lengths, not a bitstream.
//!
//!     cargo run --release --example research -- SECONDS SUPERBLOCK file.i32 ...
//!
//! Adaptive state (coder statistics, NLMS weights) is reset every SUPERBLOCK
//! frames, the unit of random access such a format would have. LPC is refit
//! every 4096 frames.

use rayon::prelude::*;

const SUB: usize = 4096;
const ORDER: usize = 32;

fn field(name: &str, key: &str) -> u32 {
    let at = name.rfind(key).unwrap() + key.len();
    name[at..].chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().unwrap()
}

fn zz(r: i64) -> u64 {
    ((r << 1) ^ (r >> 63)) as u64
}

fn levinson(ac: &[f64], order: usize) -> Vec<f64> {
    let mut lpc = vec![0.0; order];
    let mut err = ac[0];
    let mut best = vec![];
    if err <= 0.0 {
        return best;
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
        best = lpc[..=i].iter().map(|v| -v).collect();
    }
    best
}

/// Integer LPC prediction of every sample of `x[lo..hi]` (history may reach
/// before `lo`, down to `base`), coefficients fit on the windowed subframe.
fn lpc_pred(x: &[i32], base: usize, lo: usize, hi: usize, pred: &mut [i64]) -> u64 {
    let n = hi - lo;
    let xw: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64 + 0.5) / n as f64;
            let w = if t < 0.25 { 0.5 - 0.5 * (std::f64::consts::PI * t * 4.0).cos() } else if t > 0.75 { 0.5 - 0.5 * (std::f64::consts::PI * (1.0 - t) * 4.0).cos() } else { 1.0 };
            x[lo + i] as f64 * w
        })
        .collect();
    let order = ORDER.min(n.saturating_sub(1));
    let ac: Vec<f64> = (0..=order).map(|l| xw[..n - l].iter().zip(&xw[l..]).map(|(a, b)| a * b).sum()).collect();
    let c = levinson(&ac, order);
    let cmax = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if c.is_empty() || cmax == 0.0 {
        for i in lo..hi {
            pred[i] = if i > base { x[i - 1] as i64 } else { 0 };
        }
        return 8;
    }
    let shift = (14 - (cmax.log2().floor() as i32 + 1)).clamp(0, 31);
    let q: Vec<i64> = c.iter().map(|v| (v * (1u64 << shift) as f64).round() as i64).collect();
    for i in lo..hi {
        let mut s = 0i64;
        for (j, &qj) in q.iter().enumerate() {
            if i >= base + j + 1 {
                s += qj * x[i - 1 - j] as i64;
            }
        }
        pred[i] = s >> shift;
    }
    16 + 15 * q.len() as u64
}

/// Partitioned Rice, as the format has it, with exact parameter choice.
fn cost_price(r: &[i64]) -> u64 {
    let n = r.len();
    let mut best = u64::MAX;
    let mut po = 0;
    while po <= 8 && n % (1 << po) == 0 && (n >> po) >= 8 {
        let part = n >> po;
        let mut bits = 4;
        for c in r.chunks(part) {
            let sum: u64 = c.iter().map(|&v| zz(v)).sum();
            let mean = sum / c.len() as u64;
            let k0 = if mean == 0 { 0 } else { 63 - mean.leading_zeros() as i64 };
            let mut b = u64::MAX;
            for k in (k0 - 1).max(0)..=(k0 + 1).min(30) {
                b = b.min(c.iter().map(|&v| (zz(v) >> k) + 1 + k as u64).sum());
            }
            bits += 5 + b;
        }
        best = best.min(bits);
        po += 1;
    }
    if best == u64::MAX { r.iter().map(|&v| zz(v) + 1).sum::<u64>() + 9 } else { best }
}

/// Rice with the parameter adapted per sample from a running mean.
fn cost_arice(r: &[i64], rate: u32) -> f64 {
    let init = (r.iter().take(64).map(|&v| zz(v)).sum::<u64>() / r.len().min(64).max(1) as u64).max(1);
    let mut acc = init << rate;
    let mut bits = 5.0;
    for &v in r {
        let u = zz(v);
        let m = acc >> rate;
        let k = if m < 2 { 0 } else { 63 - m.leading_zeros() as u64 - if m.is_power_of_two() { 1 } else { 0 } };
        bits += ((u >> k) + 1 + k) as f64;
        acc = acc - (acc >> rate) + u;
    }
    bits
}

/// Adaptive arithmetic coding (ideal code length): the low bits raw, the
/// quotient from adaptive frequency tables selected by the running mean and
/// the previous quotient.
fn cost_arith(r: &[i64], rate: u32) -> f64 {
    const NSYM: usize = 24;
    let init = (r.iter().take(64).map(|&v| zz(v)).sum::<u64>() / r.len().min(64).max(1) as u64).max(1);
    let mut acc = init << rate;
    // context: fractional position of the mean within its octave (4) x previous symbol class (3)
    let mut cnt = vec![[0u32; NSYM]; 12];
    let mut tot = vec![0u32; 12];
    for (c, t) in cnt.iter_mut().zip(tot.iter_mut()) {
        for (s, v) in c.iter_mut().enumerate() {
            *v = (512.0 * 0.75f64.powi(s as i32)).max(2.0) as u32;
            *t += *v;
        }
    }
    let mut bits = 5.0;
    let mut prev = 1usize;
    for &v in r {
        let u = zz(v);
        let m = (acc >> rate).max(1);
        let lg = 63 - m.leading_zeros() as u64;
        let k = lg.saturating_sub(2);
        let frac = if lg >= 2 { ((m >> (lg - 2)) & 3) as usize } else { 0 };
        let ctx = frac * 3 + prev;
        let q = (u >> k) as usize;
        let s = q.min(NSYM - 1);
        bits += k as f64 - ((cnt[ctx][s] as f64) / (tot[ctx] as f64)).log2();
        if s == NSYM - 1 {
            bits += 2.0 * ((q - s + 1) as f64).log2().floor() + 1.0;
        }
        cnt[ctx][s] += 24;
        tot[ctx] += 24;
        if tot[ctx] > 1 << 13 {
            tot[ctx] = 0;
            for c in cnt[ctx].iter_mut() {
                *c = (*c + 1) >> 1;
                tot[ctx] += *c;
            }
        }
        prev = if s < 3 { 0 } else if s < 7 { 1 } else { 2 };
        acc = acc - (acc >> rate) + u;
    }
    bits
}

struct Nlms {
    w: Vec<f32>,
    h: Vec<f32>, // double-length history, newest at pos + n - 1
    pos: usize,
    mu: f32,
    energy: f32,
}

impl Nlms {
    fn new(n: usize, mu: f32) -> Self {
        Nlms { w: vec![0.0; n], h: vec![0.0; 2 * n], pos: 0, mu, energy: 0.0 }
    }
    fn hist(&self) -> &[f32] {
        &self.h[self.pos..self.pos + self.w.len()]
    }
    fn predict(&self) -> f32 {
        let h = self.hist();
        let mut a = [0.0f32; 16];
        for (wc, hc) in self.w.chunks_exact(16).zip(h.chunks_exact(16)) {
            for i in 0..16 {
                a[i] += wc[i] * hc[i];
            }
        }
        a.iter().sum()
    }
    fn update(&mut self, err: f32, x: f32) {
        let n = self.w.len();
        let g = self.mu * err / (self.energy + 1e-3 * n as f32 + 1.0);
        let (w, h) = (&mut self.w, &self.h[self.pos..self.pos + n]);
        for (wc, hc) in w.chunks_exact_mut(16).zip(h.chunks_exact(16)) {
            for i in 0..16 {
                wc[i] += g * hc[i];
            }
        }
        let old = self.h[self.pos];
        self.energy += x * x - old * old;
        if self.energy < 0.0 {
            self.energy = 0.0;
        }
        self.h[self.pos] = x;
        self.h[self.pos + n] = x;
        self.pos = (self.pos + 1) % n;
    }
}

#[derive(Default, Clone)]
struct Tot {
    price: f64,
    arice: f64,
    arith: f64,
    n16_price: f64,
    n16_arith: f64,
    n256_price: f64,
    n256_arith: f64,
    ic_price: f64,
    ic_arith: f64,
    samples: f64,
}

/// Least squares: predict `x[i]` of this channel from its own past (`own`
/// taps) and `refs` taps of an already-decoded channel centred on `i`.
fn interchannel_pred(x: &[i32], rf: &[i32], base: usize, lo: usize, hi: usize, pred: &mut [i64]) -> u64 {
    const OWN: usize = 16;
    const REF: usize = 9;
    const D: usize = OWN + REF;
    let end = rf.len();
    let feat = |i: usize, f: &mut [f64; D]| {
        for j in 0..OWN {
            f[j] = if i >= base + j + 1 { x[i - 1 - j] as f64 } else { 0.0 };
        }
        for j in 0..REF {
            let t = i as isize + j as isize - (REF / 2) as isize;
            f[OWN + j] = if t >= base as isize && (t as usize) < end { rf[t as usize] as f64 } else { 0.0 };
        }
    };
    let mut a = [[0.0f64; D]; D];
    let mut b = [0.0f64; D];
    let mut f = [0.0f64; D];
    for i in lo..hi {
        feat(i, &mut f);
        let y = x[i] as f64;
        for p in 0..D {
            b[p] += f[p] * y;
            for q in 0..=p {
                a[p][q] += f[p] * f[q];
            }
        }
    }
    let tr: f64 = (0..D).map(|p| a[p][p]).sum::<f64>() / D as f64;
    for p in 0..D {
        a[p][p] += 1e-6 * tr + 1e-3;
    }
    // Cholesky
    let mut l = [[0.0f64; D]; D];
    for p in 0..D {
        for q in 0..=p {
            let mut s = a[p][q];
            for k in 0..q {
                s -= l[p][k] * l[q][k];
            }
            l[p][q] = if p == q { s.max(1e-12).sqrt() } else { s / l[q][q] };
        }
    }
    let mut y = [0.0f64; D];
    for p in 0..D {
        let mut s = b[p];
        for k in 0..p {
            s -= l[p][k] * y[k];
        }
        y[p] = s / l[p][p];
    }
    let mut c = [0.0f64; D];
    for p in (0..D).rev() {
        let mut s = y[p];
        for k in p + 1..D {
            s -= l[k][p] * c[k];
        }
        c[p] = s / l[p][p];
    }
    // 15-bit coefficients with a common shift, as for LPC
    let cmax = c.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-9);
    let shift = (14 - (cmax.log2().floor() as i32 + 1)).clamp(0, 31);
    let q: Vec<i64> = c.iter().map(|v| (v * (1u64 << shift) as f64).round() as i64).collect();
    for i in lo..hi {
        feat(i, &mut f);
        let s: i64 = (0..D).map(|p| q[p] * f[p] as i64).sum();
        pred[i] = s >> shift;
    }
    16 + 15 * D as u64
}

fn run_channel(x: &[i32], rf: Option<&[i32]>, sb: usize) -> Tot {
    let mut t = Tot::default();
    let n = x.len();
    t.samples = n as f64;
    let mut pred = vec![0i64; n];
    let mut ipred = vec![0i64; n];
    let mut base = 0;
    while base < n {
        let end = (base + sb).min(n);
        let mut side = 0u64;
        let mut iside = 0u64;
        let mut lo = base;
        while lo < end {
            let hi = (lo + SUB).min(end);
            side += lpc_pred(x, base, lo, hi, &mut pred);
            if let Some(rf) = rf {
                iside += interchannel_pred(x, &rf[..end], base, lo, hi, &mut ipred);
            }
            lo = hi;
        }
        let r: Vec<i64> = (base..end).map(|i| x[i] as i64 - pred[i]).collect();
        let pr = |r: &[i64]| r.chunks(SUB).map(cost_price).sum::<u64>() as f64;
        let ar = |r: &[i64]| cost_arice(r, 4).min(cost_arice(r, 5)).min(cost_arice(r, 6)) + 2.0;
        let ac = |r: &[i64]| cost_arith(r, 4).min(cost_arith(r, 5)).min(cost_arith(r, 6)) + 2.0;
        t.price += side as f64 + pr(&r);
        t.arice += side as f64 + ar(&r);
        t.arith += side as f64 + ac(&r);
        if rf.is_some() {
            let ri: Vec<i64> = (base..end).map(|i| x[i] as i64 - ipred[i]).collect();
            t.ic_price += iside as f64 + pr(&ri);
            t.ic_arith += iside as f64 + ac(&ri);
        }
        // Second stage: NLMS on the LPC residual, then a short fast one.
        for (big, mu) in [(16usize, 0.008f32), (256, 0.004)] {
            let mut a = Nlms::new(big, mu);
            let mut b = Nlms::new(16, 0.01);
            let mut r2 = Vec::with_capacity(end - base);
            for &e1 in &r {
                let pa = if big > 16 { a.predict() } else { 0.0 };
                let pb = b.predict();
                let p = (pa + pb).round() as i64;
                r2.push(e1 - p);
                let e1f = e1 as f32;
                if big > 16 {
                    a.update(e1f - pa, e1f);
                }
                let e2 = e1f - pa;
                b.update(e2 - pb, e2);
            }
            let (p, c) = (side as f64 + pr(&r2), side as f64 + ac(&r2));
            if big == 16 {
                t.n16_price += p;
                t.n16_arith += c;
            } else {
                t.n256_price += p;
                t.n256_arith += c;
            }
        }
        base = end;
    }
    t
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let secs: usize = args[1].parse().unwrap();
    let sb: usize = args[2].parse().unwrap();
    println!("superblock {sb}; ratios = bits / raw PCM bits; LPC order {ORDER} refit every {SUB}");
    println!(
        "{:20} {:>7} {:>7} | {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7}",
        "set", "OMAC5", "OMAC7", "LPC+pR", "aRice", "arith", "n16+pR", "n16+ar", "n256+pR", "n256+ar", "ic+pR", "ic+ar"
    );
    let rows: Vec<String> = args[3..]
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
            // Wasted bits (e.g. 16-bit audio in a 24-bit file), which the codec strips.
            let tz = x.iter().fold(0i32, |a, &v| a | v).trailing_zeros().min(bits - 1);
            x.iter_mut().for_each(|v| *v >>= tz);
            let frames = (x.len() / c).min(secs * sr);
            let nch = c.min(8);
            let chans: Vec<Vec<i32>> = (0..nch).map(|k| (0..frames).map(|i| x[i * c + k]).collect()).collect();
            let inter: Vec<i32> = (0..frames).flat_map(|i| (0..nch).map(move |k| (i, k))).map(|(i, k)| x[i * c + k]).collect();
            let actual = |level| {
                let cfg = omac::EncoderConfig { block_size: 4096, level, threads: 1, ..Default::default() };
                omac::encode(&inter, nch, sr as u32, bits, None, &cfg).unwrap().len() as f64 * 8.0 / (inter.len() as f64 * bits as f64)
            };
            let (o5, o7) = (actual(5), actual(7));
            let tots: Vec<Tot> = (0..nch)
                .into_par_iter()
                .map(|k| run_channel(&chans[k], if k > 0 { Some(&chans[k - 1]) } else { None }, sb))
                .collect();
            let raw_bits: f64 = tots.iter().map(|t| t.samples).sum::<f64>() * bits as f64;
            let s = |f: fn(&Tot) -> f64| tots.iter().map(f).sum::<f64>() / raw_bits;
            // inter-channel: channel 0 has no reference, so it keeps the plain LPC cost
            let ic = |f: fn(&Tot) -> f64, g: fn(&Tot) -> f64| (g(&tots[0]) + tots[1..].iter().map(f).sum::<f64>()) / raw_bits;
            let (icp, ica) = if nch > 1 {
                (format!("{:7.4}", ic(|t| t.ic_price, |t| t.price)), format!("{:7.4}", ic(|t| t.ic_arith, |t| t.arith)))
            } else {
                ("      -".into(), "      -".into())
            };
            format!(
                "{:20} {:7.4} {:7.4} | {:7.4} | {:7.4} {:7.4} | {:7.4} {:7.4} | {:7.4} {:7.4} | {} {}",
                name.split("_sr").next().unwrap(), o5, o7,
                s(|t| t.price), s(|t| t.arice), s(|t| t.arith), s(|t| t.n16_price), s(|t| t.n16_arith),
                s(|t| t.n256_price), s(|t| t.n256_arith), icp, ica
            )
        })
        .collect();
    for r in rows {
        println!("{r}");
    }
}
