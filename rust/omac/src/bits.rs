//! MSB-first bit writer and reader (spec section 2).

use crate::Error;

pub struct BitWriter {
    /// Output. Bytes `[0, pos)` are written; the vector's own length is only
    /// brought up to `pos` when it grows and in `finish`. In between, bytes
    /// go straight into its spare capacity, which is never zero-filled first.
    buf: Vec<u8>,
    pos: usize,
    /// Pending bits in the low `nbits` bits; `nbits < 8` between calls.
    acc: u64,
    nbits: u32,
}

impl BitWriter {
    pub fn with_capacity(bytes: usize) -> Self {
        Self::from_vec(Vec::with_capacity(bytes))
    }

    /// Append to `buf` (which ends on a byte boundary, as it always does).
    pub fn from_vec(buf: Vec<u8>) -> Self {
        let pos = buf.len();
        BitWriter { buf, pos, acc: 0, nbits: 0 }
    }

    /// Make room for `extra` more bytes after `pos`.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, extra: usize) {
        // SAFETY: bytes [0, pos) are initialized and pos <= capacity.
        unsafe { self.buf.set_len(self.pos) };
        self.buf.reserve(extra + (self.pos / 4).max(4096));
    }

    /// Store 8 bytes at `pos`. The caller has checked `pos + 8 <= capacity`.
    #[inline(always)]
    unsafe fn store(&mut self, pos: usize, w: u64) {
        // SAFETY: within the allocation, per the caller.
        unsafe { std::ptr::copy_nonoverlapping(w.to_be_bytes().as_ptr(), self.buf.as_mut_ptr().add(pos), 8) };
    }

    /// Write the low `n` bits of `value`, `n <= 32`.
    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        debug_assert!(n <= 32);
        self.acc = (self.acc << n) | (value & ((1u64 << n) - 1));
        self.nbits += n; // <= 39
        if self.pos + 8 > self.buf.capacity() {
            self.grow(8);
        }
        // Store the pending bits left-aligned (the bits past `nbits` are
        // rewritten by the next call), then keep the incomplete byte.
        let w = (self.acc << (63 - self.nbits)) << 1;
        // SAFETY: pos + 8 <= capacity was just ensured.
        unsafe { self.store(self.pos, w) };
        self.pos += (self.nbits >> 3) as usize;
        self.nbits &= 7;
    }

    /// Write the low `n` bits of `value`, `n <= 64`.
    #[inline]
    pub fn write(&mut self, value: u64, n: u32) {
        if n > 32 {
            self.put(value >> 32, n - 32);
            self.put(value, 32);
        } else {
            self.put(value, n);
        }
    }

    /// Write `v` as an `n`-bit two's complement field.
    #[inline]
    pub fn write_signed(&mut self, v: i64, n: u32) {
        self.write(v as u64, n);
    }

    #[inline(always)]
    pub fn write_rice(&mut self, u: u64, k: u32) {
        let q = u >> k;
        let low = u & ((1u64 << k) - 1);
        if q + 1 + k as u64 <= 32 {
            // q zeros, a one, then the low k bits, as one field.
            self.put((1u64 << k) | low, q as u32 + 1 + k);
        } else {
            self.write_rice_long(q, low, k);
        }
    }

    /// Rice-code the zigzag values `us` with parameter `k`, with the writer
    /// state in locals and one capacity check for the whole run.
    #[inline(always)]
    pub fn write_rice_run<I: ExactSizeIterator<Item = u64> + Clone>(&mut self, us: I, k: u32) {
        // Codes written here take at most 56 bits a pair: under 4 bytes each.
        let need = 4 * us.len() + 16;
        if self.pos + need > self.buf.capacity() {
            self.grow(need);
        }
        let (mut acc, mut nbits, mut pos) = (self.acc, self.nbits, self.pos);
        let mask = (1u64 << k) - 1;
        let top = 1u64 << k;
        let mut us = us;
        // Four codes in one store while they fit beside the pending bits.
        while us.len() >= 4 && pos + 8 <= self.buf.capacity() {
            let mut peek = us.clone();
            let (a, b, c, d) = (peek.next().unwrap(), peek.next().unwrap(), peek.next().unwrap(), peek.next().unwrap());
            let (qa, qb, qc, qd) = (a >> k, b >> k, c >> k, d >> k);
            let total = qa + qb + qc + qd + 4 * (k as u64 + 1);
            if total > 56 {
                break;
            }
            let (lb, lc, ld) = (qb as u32 + 1 + k, qc as u32 + 1 + k, qd as u32 + 1 + k);
            let word = ((((((top | (a & mask)) << lb) | top | (b & mask)) << lc) | top | (c & mask)) << ld) | top | (d & mask);
            acc = (acc << total) | word;
            nbits += total as u32;
            let w = (acc << (63 - nbits)) << 1;
            // SAFETY: pos + 8 <= capacity, checked in the loop condition.
            unsafe { self.store(pos, w) };
            pos += (nbits >> 3) as usize;
            nbits &= 7;
            us = peek;
        }
        while let Some(u1) = us.next() {
            let q1 = u1 >> k;
            // Two codes in one store when together they fit beside the (at
            // most 7) pending bits: half the stores and position updates.
            if let Some(u2) = us.next() {
                let q2 = u2 >> k;
                let total = q1 + q2 + 2 * (k as u64 + 1);
                if total <= 56 && pos + 8 <= self.buf.capacity() {
                    let len2 = q2 as u32 + 1 + k;
                    acc = (acc << total) | ((top | (u1 & mask)) << len2) | top | (u2 & mask);
                    nbits += total as u32;
                    let w = (acc << (63 - nbits)) << 1;
                    // SAFETY: pos + 8 <= capacity, checked in the condition.
                    unsafe { self.store(pos, w) };
                    pos += (nbits >> 3) as usize;
                    nbits &= 7;
                    continue;
                }
                (self.acc, self.nbits, self.pos) = (acc, nbits, pos);
                self.write_rice(u1, k);
                self.write_rice(u2, k);
                (acc, nbits, pos) = (self.acc, self.nbits, self.pos);
            } else {
                (self.acc, self.nbits, self.pos) = (acc, nbits, pos);
                self.write_rice(u1, k);
                (acc, nbits, pos) = (self.acc, self.nbits, self.pos);
            }
        }
        (self.acc, self.nbits, self.pos) = (acc, nbits, pos);
    }

    #[cold]
    fn write_rice_long(&mut self, mut q: u64, low: u64, k: u32) {
        while q >= 32 {
            self.put(0, 32);
            q -= 32;
        }
        self.put(1, q as u32 + 1);
        self.put(low, k);
    }

    /// Pad with zero bits to a byte boundary and return the buffer.
    pub fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            let pad = 8 - self.nbits;
            self.put(0, pad);
        }
        // SAFETY: bytes [0, pos) are initialized and pos <= capacity.
        unsafe { self.buf.set_len(self.pos) };
        self.buf
    }
}

pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// Left-aligned bit buffer; the top `bits` bits are valid, `bits <= 63`.
    acc: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, pos: 0, acc: 0, bits: 0 }
    }

    #[inline]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let w = u64::from_be_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
            // Bits below `bits + 8 * nbytes` are later bytes, so OR-ing them
            // in again on the next refill writes the same values.
            self.acc |= w >> self.bits;
            let nbytes = (63 - self.bits) >> 3;
            self.pos += nbytes as usize;
            self.bits += nbytes * 8;
        } else {
            // Stop below 64 valid bits: callers shift by up to `bits`, and a
            // shift by 64 overflows (a panic in debug, a no-op in release).
            while self.bits < 56 && self.pos < self.data.len() {
                self.acc |= (self.data[self.pos] as u64) << (56 - self.bits);
                self.pos += 1;
                self.bits += 8;
            }
        }
    }

    /// Read `n <= 56` bits.
    #[inline]
    fn get(&mut self, n: u32) -> Result<u64, Error> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err(Error::Truncated);
            }
        }
        let v = self.acc >> (64 - n);
        self.acc <<= n;
        self.bits -= n;
        Ok(v)
    }

    /// Read `n <= 64` bits.
    #[inline]
    pub fn read(&mut self, n: u32) -> Result<u64, Error> {
        if n > 32 {
            let hi = self.get(n - 32)?;
            let lo = self.get(32)?;
            Ok((hi << 32) | lo)
        } else {
            self.get(n)
        }
    }

    /// Read an `n`-bit two's complement field, `1 <= n <= 64`.
    #[inline]
    pub fn read_signed(&mut self, n: u32) -> Result<i64, Error> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read(n)?;
        let s = 64 - n;
        Ok(((v << s) as i64) >> s)
    }

    /// Count zero bits up to and including the terminating one bit.
    #[inline]
    pub fn read_unary(&mut self) -> Result<u64, Error> {
        let mut q = 0u64;
        loop {
            if self.bits == 0 {
                self.refill();
                if self.bits == 0 {
                    return Err(Error::Truncated);
                }
            }
            let lz = self.acc.leading_zeros();
            if lz < self.bits {
                q += lz as u64;
                self.acc <<= lz + 1;
                self.bits -= lz + 1;
                return Ok(q);
            }
            q += self.bits as u64;
            self.acc = 0;
            self.bits = 0;
        }
    }

    /// Rice code with parameter `k <= 30`.
    #[inline(always)]
    pub fn read_rice(&mut self, k: u32) -> Result<u64, Error> {
        if self.bits < 32 {
            self.refill();
        }
        // Fast path: the whole code is in the buffer. `lz < bits` also rules
        // out reading the not-yet-counted lookahead bits.
        let lz = self.acc.leading_zeros();
        let len = lz + 1 + k;
        if len <= self.bits {
            let a = (self.acc << lz) << 1;
            let low = if k == 0 { 0 } else { a >> (64 - k) };
            self.acc = a << k;
            self.bits -= len;
            return Ok(((lz as u64) << k) | low);
        }
        self.read_rice_slow(k)
    }

    /// Decode `out.len()` Rice codes with parameter `k <= 30`, unzigzagged.
    /// Same result as calling `read_rice` in a loop, with the bit buffer
    /// kept in locals.
    pub fn read_rice_run(&mut self, k: u32, out: &mut [i64]) -> Result<(), Error> {
        #[cfg(target_arch = "x86_64")]
        {
            // The same loop compiled for BMI2 and LZCNT: flag-free variable
            // shifts and a count-leading-zeros without the zero test.
            #[target_feature(enable = "bmi1,bmi2,lzcnt")]
            unsafe fn fast(r: &mut BitReader, k: u32, out: &mut [i64]) -> Result<(), Error> {
                r.read_rice_run_impl(k, out)
            }
            static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *HAVE.get_or_init(|| {
                std::is_x86_feature_detected!("bmi2") && std::is_x86_feature_detected!("lzcnt")
            }) {
                // SAFETY: the CPU features were just checked.
                return unsafe { fast(self, k, out) };
            }
        }
        self.read_rice_run_impl(k, out)
    }

    #[inline(always)]
    fn read_rice_run_impl(&mut self, k: u32, out: &mut [i64]) -> Result<(), Error> {
        let data = self.data;
        let (mut acc, mut bits, mut pos) = (self.acc, self.bits, self.pos);
        let n = out.len();
        let mut i = 0;
        while i < n {
            // Top the buffer up to 56..63 bits, then take up to eight codes
            // from it. Refilling for every code would put a memory load (its
            // address depends on the previous code's length) on the path
            // from one code to the next; this way most codes follow each
            // other through a count-leading-zeros and three shifts.
            if pos + 8 <= data.len() {
                let w = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                acc |= w >> bits;
                pos += ((63 - bits) >> 3) as usize;
                bits |= 56;
            } else if bits < 32 {
                self.acc = acc;
                self.bits = bits;
                self.pos = pos;
                self.refill();
                acc = self.acc;
                bits = self.bits;
                pos = self.pos;
            }
            // Several codes in a straight line, checked once: if together
            // they stay within the valid bits, each of them did. A code that
            // runs past them makes the total too large (an empty buffer
            // counts 64 zeros), and the next attempt, or the careful loop
            // below, redoes them. Eight at a time while the parameter is
            // small enough that eight usually fit in the buffer, else four.
            macro_rules! straight {
                ($count:literal) => {
                    if n - i >= $count {
                        let (mut a, mut total) = (acc, 0u32);
                        let mut vals = [0u64; $count];
                        for v in vals.iter_mut() {
                            let lz = a.leading_zeros();
                            let rest = a.wrapping_shl(lz) << 1;
                            *v = ((lz as u64) << k) | ((rest >> 1) >> (63 - k));
                            a = rest << k;
                            total += lz + 1 + k;
                        }
                        if total <= bits {
                            for (o, &v) in out[i..i + $count].iter_mut().zip(&vals) {
                                *o = crate::unzigzag(v);
                            }
                            acc = a;
                            bits -= total;
                            i += $count;
                            continue;
                        }
                    }
                };
            }
            if k <= 3 {
                straight!(8);
            }
            straight!(4);
            let batch = (n - i).min(4);
            let mut taken = 0;
            while taken < batch {
                let lz = acc.leading_zeros();
                let len = lz + 1 + k;
                if len > bits {
                    break;
                }
                // The low k bits sit right after the unary part. Taken from
                // a copy, so that the buffer itself moves on with one shift
                // by the whole length (len <= bits <= 63).
                let a = (acc << lz) << 1;
                // (a >> 1) >> (63 - k) is a >> (64 - k) for k > 0, and 0 for k = 0.
                let low = (a >> 1) >> (63 - k);
                acc = a << k;
                bits -= len;
                out[i + taken] = crate::unzigzag(((lz as u64) << k) | low);
                taken += 1;
            }
            i += taken;
            if taken == 0 {
                // Not even one code fits in a full buffer: a long code, or
                // the end of the data. One code the slow way.
                self.acc = acc;
                self.bits = bits;
                self.pos = pos;
                out[i] = crate::unzigzag(self.read_rice_slow(k)?);
                i += 1;
                acc = self.acc;
                bits = self.bits;
                pos = self.pos;
            }
        }
        self.acc = acc;
        self.bits = bits;
        self.pos = pos;
        Ok(())
    }

    #[cold]
    fn read_rice_slow(&mut self, k: u32) -> Result<u64, Error> {
        let q = self.read_unary()?;
        if k == 0 {
            return Ok(q);
        }
        if q >= (1u64 << (64 - k)) {
            return Err(Error::Corrupt("rice quotient overflows 64 bits"));
        }
        let low = self.get(k)?;
        Ok((q << k) | low)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_fields() {
        let mut w = BitWriter::with_capacity(16);
        w.write(0b101, 3);
        w.write_signed(-5, 7);
        w.write(u64::MAX >> 1, 63);
        w.write_rice(1000, 3);
        w.write_rice(0, 0);
        w.write_rice(77, 30);
        w.write_signed(i32::MIN as i64, 32);
        let buf = w.finish();
        let mut r = BitReader::new(&buf);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read_signed(7).unwrap(), -5);
        assert_eq!(r.read(63).unwrap(), u64::MAX >> 1);
        assert_eq!(r.read_rice(3).unwrap(), 1000);
        assert_eq!(r.read_rice(0).unwrap(), 0);
        assert_eq!(r.read_rice(30).unwrap(), 77);
        assert_eq!(r.read_signed(32).unwrap(), i32::MIN as i64);
    }
}
