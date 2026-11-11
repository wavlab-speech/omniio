//! The C API declared in `include/omac.h`.
//!
//! Every entry point catches panics, so that a bug here cannot unwind into
//! C, and reports failures as a code plus a per-thread message.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::format::FORMAT_INT;
use crate::{EncoderConfig, Error, Extras, Header};

const OK: c_int = 0;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static TAG: RefCell<(CString, CString)> = RefCell::new(Default::default());
}

fn code(e: &Error) -> c_int {
    match e {
        Error::Truncated => -1,
        Error::Corrupt(_) => -2,
        Error::Invalid(_) => -3,
    }
}

fn set_error(m: String) {
    let c = CString::new(m.replace('\0', " ")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

/// Run `f`, turning errors and panics into codes.
fn guard(f: impl FnOnce() -> Result<(), Error>) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => {
            set_error(e.to_string());
            code(&e)
        }
        Err(_) => {
            set_error("internal error (panic) in omac".into());
            -3
        }
    }
}

fn invalid<T>(m: &str) -> Result<T, Error> {
    Err(Error::Invalid(m.into()))
}

#[repr(C)]
pub struct OmacBuffer {
    data: *mut u8,
    len: usize,
    cap: usize,
}

fn give(out: *mut OmacBuffer, v: Vec<u8>) -> Result<(), Error> {
    if out.is_null() {
        return invalid("out is NULL");
    }
    let mut v = std::mem::ManuallyDrop::new(v);
    unsafe { *out = OmacBuffer { data: v.as_mut_ptr(), len: v.len(), cap: v.capacity() } };
    Ok(())
}

#[repr(C)]
pub struct OmacOptions {
    block_size: u32,
    level: u32,
    threads: u32,
    ref_depth: u32,
    md5: u32,
    padding: u32,
    tags: *const *const c_char,
    tag_count: usize,
}

#[repr(C)]
pub struct OmacInfo {
    version: u32,
    channels: u32,
    bits_per_sample: u32,
    sample_rate: u32,
    block_size: u32,
    num_blocks: u32,
    num_frames: u64,
    sample_format: u32,
    is_stream: u32,
    has_md5: u32,
    md5: [u8; 16],
    tag_count: u32,
}

unsafe fn slice<'a, T>(p: *const T, n: usize, what: &str) -> Result<&'a [T], Error> {
    if n == 0 {
        Ok(&[])
    } else if p.is_null() {
        invalid(&format!("{what} is NULL"))
    } else {
        Ok(unsafe { std::slice::from_raw_parts(p, n) })
    }
}

unsafe fn tag_pairs(tags: *const *const c_char, count: usize) -> Result<Vec<(String, String)>, Error> {
    let ptrs = unsafe { slice(tags, count.checked_mul(2).ok_or(Error::Invalid("tag_count overflows".into()))?, "tags")? };
    let text = |p: *const c_char| -> Result<String, Error> {
        if p.is_null() {
            return invalid("a tag string is NULL");
        }
        unsafe { CStr::from_ptr(p) }.to_str().map(str::to_owned).map_err(|_| Error::Invalid("a tag is not UTF-8".into()))
    };
    ptrs.chunks_exact(2).map(|kv| Ok((text(kv[0])?, text(kv[1])?))).collect()
}

/// (config, tags, padding) from options that may be NULL.
unsafe fn options(opt: *const OmacOptions, sample_rate: u32) -> Result<(EncoderConfig, Vec<(String, String)>, u32), Error> {
    let auto = if sample_rate < 32000 { 4096 } else { 8192 };
    let Some(o) = (unsafe { opt.as_ref() }) else {
        return Ok((EncoderConfig { block_size: auto, ..Default::default() }, Vec::new(), 0));
    };
    let cfg = EncoderConfig {
        block_size: if o.block_size == 0 { auto } else { o.block_size },
        level: u8::try_from(o.level).map_err(|_| Error::Invalid("level out of range".into()))?,
        threads: o.threads.max(1) as usize,
        ref_depth: o.ref_depth.min(255) as u8,
        md5: o.md5 != 0,
    };
    Ok((cfg, unsafe { tag_pairs(o.tags, o.tag_count)? }, o.padding))
}

fn sample_count(frames: u64, channels: u32) -> Result<usize, Error> {
    frames
        .checked_mul(channels as u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or(Error::Invalid("frames * channels overflows".into()))
}

#[unsafe(no_mangle)]
pub extern "C" fn omac_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub extern "C" fn omac_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_options_default(opt: *mut OmacOptions) {
    if let Some(o) = unsafe { opt.as_mut() } {
        let d = EncoderConfig::default();
        *o = OmacOptions {
            block_size: 0,
            level: d.level as u32,
            threads: 1,
            ref_depth: d.ref_depth as u32,
            md5: 0,
            padding: 0,
            tags: std::ptr::null(),
            tag_count: 0,
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_buffer_free(buf: *mut OmacBuffer) {
    if let Some(b) = unsafe { buf.as_mut() } {
        if !b.data.is_null() {
            drop(unsafe { Vec::from_raw_parts(b.data, b.len, b.cap) });
        }
        *b = OmacBuffer { data: std::ptr::null_mut(), len: 0, cap: 0 };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_encode_i32(
    samples: *const i32,
    frames: u64,
    channels: u32,
    sample_rate: u32,
    bits_per_sample: u32,
    opt: *const OmacOptions,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let x = unsafe { slice(samples, sample_count(frames, channels)?, "samples")? };
        let (cfg, tags, padding) = unsafe { options(opt, sample_rate)? };
        let extras = Extras { tags: &tags, padding, ..Default::default() };
        give(out, crate::encode_with(x, channels as usize, sample_rate, bits_per_sample, None, &cfg, &extras)?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_encode_f32(
    samples: *const f32,
    frames: u64,
    channels: u32,
    sample_rate: u32,
    opt: *const OmacOptions,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let x = unsafe { slice(samples, sample_count(frames, channels)?, "samples")? };
        let (cfg, tags, padding) = unsafe { options(opt, sample_rate)? };
        give(out, crate::encode_f32_with(x, channels as usize, sample_rate, None, &cfg, &tags, padding)?)
    })
}

fn fill_info(h: &Header) -> OmacInfo {
    let i = &h.info;
    OmacInfo {
        version: i.version as u32,
        channels: i.channels,
        bits_per_sample: i.bits_per_sample,
        sample_rate: i.sample_rate,
        block_size: i.block_size,
        num_blocks: i.num_blocks,
        num_frames: i.num_frames,
        sample_format: (i.sample_format != FORMAT_INT) as u32,
        is_stream: i.is_stream() as u32,
        has_md5: h.md5.is_some() as u32,
        md5: h.md5.unwrap_or_default(),
        tag_count: h.tags.len() as u32,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_read_info(data: *const u8, len: usize, info: *mut OmacInfo) -> c_int {
    guard(|| {
        let h = Header::parse(unsafe { slice(data, len, "data")? })?;
        match unsafe { info.as_mut() } {
            Some(o) => *o = fill_info(&h),
            None => return invalid("info is NULL"),
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_tag(
    data: *const u8,
    len: usize,
    index: u32,
    key: *mut *const c_char,
    value: *mut *const c_char,
) -> c_int {
    guard(|| {
        let h = Header::parse(unsafe { slice(data, len, "data")? })?;
        let Some((k, v)) = h.tags.get(index as usize) else { return invalid("tag index out of range") };
        if key.is_null() || value.is_null() {
            return invalid("key or value is NULL");
        }
        let c = |s: &str| CString::new(s.replace('\0', " ")).unwrap_or_default();
        TAG.with(|t| {
            *t.borrow_mut() = (c(k), c(v));
            let t = t.borrow();
            unsafe {
                *key = t.0.as_ptr();
                *value = t.1.as_ptr();
            }
        });
        Ok(())
    })
}

/// The window's header, channel selection and the slice of blocks it needs.
unsafe fn window<'a>(
    data: *const u8,
    len: usize,
    lo: u64,
    hi: u64,
    channels: *const u32,
    num_channels: u32,
) -> Result<(Header, &'a [u8], Vec<usize>), Error> {
    let d = unsafe { slice(data, len, "data")? };
    let h = Header::parse(d)?;
    if lo > hi || hi > h.info.num_frames {
        return invalid("frame range outside the entry");
    }
    let sel: Vec<usize> = if channels.is_null() {
        (0..h.info.channels as usize).collect()
    } else {
        unsafe { slice(channels, num_channels as usize, "channels")? }.iter().map(|&c| c as usize).collect()
    };
    let end = *h.block_offsets.last().unwrap() as usize;
    if end > d.len() {
        return Err(Error::Truncated);
    }
    Ok((h, d, sel))
}

fn decode_window<T: crate::Sample>(h: &Header, d: &[u8], sel: &[usize], lo: u64, hi: u64, threads: u32, out: &mut [T]) -> Result<(), Error> {
    let start = h.block_offsets[0] as usize;
    crate::decode_range(&h.info, &d[start..], &h.block_offsets, 0, sel, lo, hi, true, threads.max(1) as usize, out)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_decode_i32(
    data: *const u8,
    len: usize,
    frame_lo: u64,
    frame_hi: u64,
    channels: *const u32,
    num_channels: u32,
    threads: u32,
    out: *mut i32,
) -> c_int {
    guard(|| {
        let (h, d, sel) = unsafe { window(data, len, frame_lo, frame_hi, channels, num_channels)? };
        if h.info.sample_format != FORMAT_INT {
            return invalid("a float entry decodes to float only");
        }
        let n = sample_count(frame_hi - frame_lo, sel.len() as u32)?;
        if n == 0 {
            return Ok(());
        }
        if out.is_null() {
            return invalid("out is NULL");
        }
        let o = unsafe { std::slice::from_raw_parts_mut(out, n) };
        decode_window(&h, d, &sel, frame_lo, frame_hi, threads, o)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_decode_f32(
    data: *const u8,
    len: usize,
    frame_lo: u64,
    frame_hi: u64,
    channels: *const u32,
    num_channels: u32,
    threads: u32,
    out: *mut f32,
) -> c_int {
    guard(|| {
        let (h, d, sel) = unsafe { window(data, len, frame_lo, frame_hi, channels, num_channels)? };
        let n = sample_count(frame_hi - frame_lo, sel.len() as u32)?;
        if n == 0 {
            return Ok(());
        }
        if out.is_null() {
            return invalid("out is NULL");
        }
        let o = unsafe { std::slice::from_raw_parts_mut(out, n) };
        if h.info.sample_format == FORMAT_INT {
            return decode_window(&h, d, &sel, frame_lo, frame_hi, threads, o);
        }
        let mut ints = vec![0i32; n];
        decode_window(&h, d, &sel, frame_lo, frame_hi, threads, &mut ints)?;
        crate::samples_to_f32(&h.info, &ints, o);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_verify(data: *const u8, len: usize, threads: u32) -> c_int {
    guard(|| crate::verify(unsafe { slice(data, len, "data")? }, threads.max(1) as usize).map(|_| ()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_retag(
    data: *const u8,
    len: usize,
    tags: *const *const c_char,
    tag_count: usize,
    in_place: *mut c_int,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let tags = unsafe { tag_pairs(tags, tag_count)? };
        let (flag, bytes) = match crate::retag(unsafe { slice(data, len, "data")? }, &tags)? {
            crate::Retagged::InPlace { prefix } => (1, prefix),
            crate::Retagged::Rewritten(e) => (0, e),
        };
        if let Some(p) = unsafe { in_place.as_mut() } {
            *p = flag;
        }
        give(out, bytes)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_to_indexed(data: *const u8, len: usize, out: *mut OmacBuffer) -> c_int {
    guard(|| give(out, crate::to_indexed(unsafe { slice(data, len, "data")? })?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_to_stream(data: *const u8, len: usize, out: *mut OmacBuffer) -> c_int {
    guard(|| give(out, crate::to_stream(unsafe { slice(data, len, "data")? })?))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_recover(data: *const u8, len: usize, lost_blocks: *mut u32, out: *mut OmacBuffer) -> c_int {
    guard(|| {
        let r = crate::recover(unsafe { slice(data, len, "data")? })?;
        if let Some(l) = unsafe { lost_blocks.as_mut() } {
            *l = r.lost_blocks;
        }
        give(out, r.entry)
    })
}

// ---- streaming ----

pub struct OmacStreamEncoder {
    inner: Option<crate::StreamEncoder>,
    head: Vec<u8>,
    channels: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_encoder_new(
    channels: u32,
    sample_rate: u32,
    bits_per_sample: u32,
    is_float: c_int,
    opt: *const OmacOptions,
) -> *mut OmacStreamEncoder {
    let mut made = std::ptr::null_mut();
    guard(|| {
        let (cfg, tags, padding) = unsafe { options(opt, sample_rate)? };
        let inner = if is_float != 0 {
            crate::StreamEncoder::new_f32(channels as usize, sample_rate, &cfg, &tags, padding)?
        } else {
            crate::StreamEncoder::new(channels as usize, sample_rate, bits_per_sample, &cfg, &tags, padding)?
        };
        let head = inner.head().to_vec();
        made = Box::into_raw(Box::new(OmacStreamEncoder { inner: Some(inner), head, channels }));
        Ok(())
    });
    made
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_head(enc: *const OmacStreamEncoder, data: *mut *const u8, len: *mut usize) -> c_int {
    guard(|| {
        let (Some(e), false, false) = (unsafe { enc.as_ref() }, data.is_null(), len.is_null()) else {
            return invalid("NULL argument");
        };
        unsafe {
            *data = e.head.as_ptr();
            *len = e.head.len();
        }
        Ok(())
    })
}

fn live(enc: *mut OmacStreamEncoder) -> Result<(&'static mut crate::StreamEncoder, u32), Error> {
    let Some(e) = (unsafe { enc.as_mut() }) else { return invalid("encoder is NULL") };
    let c = e.channels;
    match e.inner.as_mut() {
        Some(i) => Ok((i, c)),
        None => invalid("the stream is finished"),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_push_i32(
    enc: *mut OmacStreamEncoder,
    samples: *const i32,
    frames: u64,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let (e, c) = live(enc)?;
        give(out, e.push(unsafe { slice(samples, sample_count(frames, c)?, "samples")? })?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_push_f32(
    enc: *mut OmacStreamEncoder,
    samples: *const f32,
    frames: u64,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let (e, c) = live(enc)?;
        give(out, e.push_f32(unsafe { slice(samples, sample_count(frames, c)?, "samples")? })?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_finish(enc: *mut OmacStreamEncoder, out: *mut OmacBuffer) -> c_int {
    guard(|| {
        let Some(e) = (unsafe { enc.as_mut() }) else { return invalid("encoder is NULL") };
        let Some(inner) = e.inner.take() else { return invalid("the stream is finished") };
        give(out, inner.finish()?)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_encoder_free(enc: *mut OmacStreamEncoder) {
    if !enc.is_null() {
        drop(unsafe { Box::from_raw(enc) });
    }
}

pub struct OmacStreamDecoder(crate::StreamDecoder);

#[unsafe(no_mangle)]
pub extern "C" fn omac_stream_decoder_new() -> *mut OmacStreamDecoder {
    Box::into_raw(Box::new(OmacStreamDecoder(crate::StreamDecoder::new())))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_decode(
    dec: *mut OmacStreamDecoder,
    data: *const u8,
    len: usize,
    as_float: c_int,
    out: *mut OmacBuffer,
) -> c_int {
    guard(|| {
        let Some(d) = (unsafe { dec.as_mut() }) else { return invalid("decoder is NULL") };
        let ints = d.0.push(unsafe { slice(data, len, "data")? })?;
        let mut bytes = Vec::with_capacity(ints.len() * 4);
        match (d.0.info(), as_float != 0) {
            (Some(info), true) => {
                let mut f = vec![0f32; ints.len()];
                crate::samples_to_f32(info, &ints, &mut f);
                f.iter().for_each(|v| bytes.extend_from_slice(&v.to_ne_bytes()));
            }
            (Some(info), false) if info.sample_format != FORMAT_INT => {
                return invalid("a float stream decodes to float only");
            }
            _ => ints.iter().for_each(|v| bytes.extend_from_slice(&v.to_ne_bytes())),
        }
        give(out, bytes)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_decoder_info(dec: *const OmacStreamDecoder, info: *mut OmacInfo) -> c_int {
    guard(|| {
        let (Some(d), Some(o)) = (unsafe { dec.as_ref() }, unsafe { info.as_mut() }) else {
            return invalid("NULL argument");
        };
        let Some(i) = d.0.info() else { return invalid("the head of the stream has not arrived") };
        let h = Header { info: *i, valid_frames: Vec::new(), block_offsets: Vec::new(), tags: d.0.tags().to_vec(), md5: None };
        *o = fill_info(&h);
        o.num_frames = d.0.frames();
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_decoder_lost_blocks(dec: *const OmacStreamDecoder) -> u32 {
    unsafe { dec.as_ref() }.map_or(0, |d| d.0.lost_blocks())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_decoder_finished(dec: *const OmacStreamDecoder) -> c_int {
    unsafe { dec.as_ref() }.map_or(0, |d| d.0.finished() as c_int)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn omac_stream_decoder_free(dec: *mut OmacStreamDecoder) {
    if !dec.is_null() {
        drop(unsafe { Box::from_raw(dec) });
    }
}
