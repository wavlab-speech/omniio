//! MD5 (RFC 1321), for the audio checksum of spec section 6. It is there to
//! catch mistakes, as in FLAC, not to resist an attacker.

const K: [u32; 64] = [
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
];

pub struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    fill: usize,
    len: u64,
}

impl Default for Md5 {
    fn default() -> Self {
        Md5 { state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: [0; 64], fill: 0, len: 0 }
    }
}

impl Md5 {
    #[inline(always)]
    fn block(state: &mut [u32; 4], chunk: &[u8; 64]) {
        let mut m = [0u32; 16];
        for (w, b) in m.iter_mut().zip(chunk.chunks_exact(4)) {
            *w = u32::from_le_bytes(b.try_into().unwrap());
        }
        let [mut a, mut b, mut c, mut d] = *state;
        // One step: a = b + rotl(a + f(b, c, d) + K + m, s). The four words
        // rotate roles from step to step, which the caller spells out so that
        // nothing is moved between registers.
        macro_rules! step {
            ($f:expr, $a:ident, $b:ident, $c:ident, $d:ident, $g:expr, $s:expr, $i:expr) => {
                $a = $b.wrapping_add($a.wrapping_add($f($b, $c, $d)).wrapping_add(K[$i]).wrapping_add(m[$g]).rotate_left($s));
            };
        }
        macro_rules! round {
            ($f:expr, $g:expr, $s:expr, $base:expr) => {
                let mut i = 0;
                while i < 16 {
                    let g = $g;
                    step!($f, a, b, c, d, g(i), $s[0], $base + i);
                    step!($f, d, a, b, c, g(i + 1), $s[1], $base + i + 1);
                    step!($f, c, d, a, b, g(i + 2), $s[2], $base + i + 2);
                    step!($f, b, c, d, a, g(i + 3), $s[3], $base + i + 3);
                    i += 4;
                }
            };
        }
        round!(|b: u32, c: u32, d: u32| d ^ (b & (c ^ d)), |i: usize| i, [7, 12, 17, 22], 0);
        round!(|b: u32, c: u32, d: u32| c ^ (d & (b ^ c)), |i: usize| (5 * i + 1) % 16, [5, 9, 14, 20], 16);
        round!(|b: u32, c: u32, d: u32| b ^ c ^ d, |i: usize| (3 * i + 5) % 16, [4, 11, 16, 23], 32);
        round!(|b: u32, c: u32, d: u32| c ^ (b | !d), |i: usize| (7 * i) % 16, [6, 10, 15, 21], 48);
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.fill > 0 {
            let take = (64 - self.fill).min(data.len());
            self.buf[self.fill..self.fill + take].copy_from_slice(&data[..take]);
            self.fill += take;
            data = &data[take..];
            if self.fill < 64 {
                return;
            }
            let buf = self.buf;
            Self::block(&mut self.state, &buf);
            self.fill = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for c in &mut chunks {
            Self::block(&mut self.state, c.try_into().unwrap());
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.fill = rest.len();
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bits = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.fill != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_le_bytes());
        let mut out = [0u8; 16];
        for (o, s) in out.chunks_exact_mut(4).zip(&self.state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }
}

impl Md5 {
    /// Add integer samples the way FLAC hashes them: interleaved, each
    /// little-endian in `ceil(bits_per_sample / 8)` bytes.
    pub fn update_samples(&mut self, samples: &[i32], bits_per_sample: u32) {
        let width = bits_per_sample.div_ceil(8) as usize;
        let mut buf = [0u8; 4 * 1024];
        for chunk in samples.chunks(1024) {
            let n = chunk.len() * width;
            // Fixed widths, so each loop is a plain narrowing copy.
            match width {
                1 => buf.iter_mut().zip(chunk).for_each(|(b, &v)| *b = v as u8),
                2 => buf.chunks_exact_mut(2).zip(chunk).for_each(|(b, &v)| b.copy_from_slice(&(v as i16).to_le_bytes())),
                3 => buf.chunks_exact_mut(3).zip(chunk).for_each(|(b, &v)| b.copy_from_slice(&v.to_le_bytes()[..3])),
                _ => buf.chunks_exact_mut(4).zip(chunk).for_each(|(b, &v)| b.copy_from_slice(&v.to_le_bytes())),
            }
            self.update(&buf[..n]);
        }
    }

    /// Add 32-bit float samples: their little-endian bytes.
    pub fn update_f32(&mut self, samples: &[f32]) {
        let mut buf = [0u8; 4 * 1024];
        for chunk in samples.chunks(1024) {
            for (b, v) in buf.chunks_exact_mut(4).zip(chunk) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            self.update(&buf[..4 * chunk.len()]);
        }
    }
}

/// MD5 of integer samples the way FLAC defines it: interleaved, each sample
/// little-endian in `ceil(bits_per_sample / 8)` bytes.
pub fn of_samples(samples: &[i32], bits_per_sample: u32) -> [u8; 16] {
    let mut h = Md5::default();
    h.update_samples(samples, bits_per_sample);
    h.finish()
}

/// MD5 of 32-bit float samples: their little-endian bytes, interleaved.
pub fn of_f32(samples: &[f32]) -> [u8; 16] {
    let mut h = Md5::default();
    h.update_f32(samples);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(d: [u8; 16]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc1321_vectors() {
        for (msg, want) in [
            ("", "d41d8cd98f00b204e9800998ecf8427e"),
            ("a", "0cc175b9c0f1b6a831c399e269772661"),
            ("abc", "900150983cd24fb0d6963f7d28e17f72"),
            ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
            ("12345678901234567890123456789012345678901234567890123456789012345678901234567890", "57edf4a22be3c955ac49da2e2107b67a"),
        ] {
            let mut h = Md5::default();
            // in pieces, to exercise the buffering
            for piece in msg.as_bytes().chunks(7) {
                h.update(piece);
            }
            assert_eq!(hex(h.finish()), want, "{msg:?}");
        }
    }
}
