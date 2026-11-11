//! 32-bit float samples (spec 3.4), coded without loss.
//!
//! Most float audio is integer audio that was divided by a power of two (a
//! 16-bit file read as float, say). Then every sample is `integer * 2^-e`
//! for one small `e`, and the integers are coded exactly as integer audio
//! would be (`FORMAT_FLOAT_SCALED`). Anything else (samples with more
//! significant bits than fit, negative zero, infinities, NaNs) is coded as
//! the samples' bit patterns, folded so that their order is the samples'
//! order (`FORMAT_FLOAT_BITS`): exact for every bit pattern, and compresses
//! only moderately.

use crate::encode::{encode_with, EncoderConfig, Extras};
use crate::format::*;
use crate::Error;

/// Fractional bits `x` needs: the smallest `e` with `x * 2^e` an integer.
/// None for infinities and NaNs.
fn fraction_bits(x: f32) -> Option<u32> {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    match exp {
        0xff => None,
        0 if man == 0 => Some(0),
        // subnormal: man * 2^-149
        0 => Some(149 - man.trailing_zeros()),
        // (2^23 + man) * 2^(exp - 150)
        _ => Some((150 - exp as i32 - (man | 0x80_0000).trailing_zeros() as i32).max(0) as u32),
    }
}

/// The bit pattern as a signed integer whose order is the float's order
/// (negative floats become negative integers). Its own inverse.
#[inline]
pub fn fold_bits(v: i32) -> i32 {
    v ^ ((v >> 31) & 0x7fff_ffff)
}

/// `samples` as integers: `(integers, bits_per_sample, sample_format, float_exp)`.
fn to_integers(samples: &[f32]) -> (Vec<i32>, u32, u8, u8) {
    // Scaled integers, if one exponent serves every sample exactly.
    let mut exp = Some(0u32);
    for &x in samples {
        // Negative zero has no integer that maps back to it.
        if x.to_bits() == 0x8000_0000 {
            exp = None;
            break;
        }
        match (exp, fraction_bits(x)) {
            (Some(e), Some(f)) => exp = Some(e.max(f)),
            _ => {
                exp = None;
                break;
            }
        }
    }
    if let Some(e) = exp.filter(|&e| e <= MAX_FLOAT_EXP as u32) {
        let scale = 2f64.powi(e as i32);
        let limit = 2f64.powi(31);
        if samples.iter().all(|&x| (x as f64 * scale).abs() < limit) {
            let ints: Vec<i32> = samples.iter().map(|&x| (x as f64 * scale) as i32).collect();
            let peak = ints.iter().fold(0u32, |m, &v| m.max(if v < 0 { !(v as u32) } else { v as u32 }));
            let bps = (33 - peak.leading_zeros()).max(MIN_BPS);
            return (ints, bps, FORMAT_FLOAT_SCALED, e as u8);
        }
    }
    (samples.iter().map(|&x| fold_bits(x.to_bits() as i32)).collect(), 32, FORMAT_FLOAT_BITS, 0)
}

/// The float samples that the coded integers of an entry stand for.
pub fn samples_to_f32(info: &StreamInfo, ints: &[i32], out: &mut [f32]) {
    match info.sample_format {
        FORMAT_FLOAT_SCALED => {
            let scale = 2f64.powi(-(info.float_exp as i32));
            for (o, &v) in out.iter_mut().zip(ints) {
                *o = (v as f64 * scale) as f32;
            }
        }
        FORMAT_FLOAT_BITS => {
            for (o, &v) in out.iter_mut().zip(ints) {
                *o = f32::from_bits(fold_bits(v) as u32);
            }
        }
        // Integer audio as floats in [-1, 1).
        _ => {
            let scale = (-(info.bits_per_sample as i32 - 1) as f32).exp2();
            for (o, &v) in out.iter_mut().zip(ints) {
                *o = v as f32 * scale;
            }
        }
    }
}

/// Encode interleaved 32-bit float samples as one entry, bit for bit.
pub fn encode_f32(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    valid_frames: Option<&[u64]>,
    cfg: &EncoderConfig,
    tags: &[(String, String)],
) -> Result<Vec<u8>, Error> {
    encode_f32_with(samples, channels, sample_rate, valid_frames, cfg, tags, 0)
}

/// `encode_f32`, reserving `padding` bytes after the tags.
pub fn encode_f32_with(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    valid_frames: Option<&[u64]>,
    cfg: &EncoderConfig,
    tags: &[(String, String)],
    padding: u32,
) -> Result<Vec<u8>, Error> {
    let (ints, bps, format, exp) = to_integers(samples);
    let md5 = cfg.md5.then(|| crate::md5::of_f32(samples));
    let extras = Extras { tags, float: Some((format, exp)), md5, padding };
    encode_with(&ints, channels, sample_rate, bps, valid_frames, cfg, &extras)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fraction_bits_and_folding() {
        assert_eq!(fraction_bits(0.0), Some(0));
        assert_eq!(fraction_bits(1.0), Some(0));
        assert_eq!(fraction_bits(0.5), Some(1));
        assert_eq!(fraction_bits(-3.0 / 32768.0), Some(15));
        assert_eq!(fraction_bits(f32::from_bits(1)), Some(149));
        assert_eq!(fraction_bits(f32::INFINITY), None);
        assert_eq!(fraction_bits(f32::NAN), None);
        let mut prev = i32::MIN;
        for x in [f32::NEG_INFINITY, -1e30, -1.0, -1e-40, -0.0, 0.0, 1e-40, 1.0, 1e30, f32::INFINITY] {
            let v = fold_bits(x.to_bits() as i32);
            assert!(v > prev || x == f32::NEG_INFINITY, "{x}");
            assert_eq!(fold_bits(v) as u32, x.to_bits());
            prev = v;
        }
    }
}
