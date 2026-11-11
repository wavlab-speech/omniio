//! Python bindings (module `omac`).

use numpy::{IntoPyArray, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use crate::{Error, Header, Sample, StreamInfo};

fn err(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn config(sample_rate: u32, block_size: u32, level: u8, threads: usize, ref_depth: u8, md5: bool) -> crate::EncoderConfig {
    // 0: by sample rate. Speech rates do best with 4096-frame blocks, higher
    // rates with 8192; sub-blocks adapt within either.
    let block_size = match block_size {
        0 if sample_rate < 32000 => 4096,
        0 => 8192,
        b => b,
    };
    crate::EncoderConfig { block_size, level, threads, ref_depth, md5 }
}

fn tag_list(tags: Option<Vec<(String, String)>>) -> Vec<(String, String)> {
    tags.unwrap_or_default()
}

/// Encode an int32 array of shape (frames, channels) to an OMAC entry.
///
/// `block_size` 0 picks one from the sample rate. `ref_depth` is the longest
/// chain of reference channels a channel may depend on (0: channels are
/// independent; 1: reading one channel decodes at most two). `md5` stores an
/// MD5 of the audio, defined as FLAC's; `tags` is a list of (key, value).
#[pyfunction]
#[pyo3(signature = (samples, sample_rate, bits_per_sample, block_size=0, level=5, valid_frames=None, threads=1, ref_depth=1, md5=false, tags=None))]
#[allow(clippy::too_many_arguments)]
fn encode<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray2<'py, i32>,
    sample_rate: u32,
    bits_per_sample: u32,
    block_size: u32,
    level: u8,
    valid_frames: Option<Vec<u64>>,
    threads: usize,
    ref_depth: u8,
    md5: bool,
    tags: Option<Vec<(String, String)>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let channels = samples.shape()[1];
    let owned;
    let data: &[i32] = match samples.as_slice() {
        Ok(s) => s,
        Err(_) => {
            owned = samples.as_array().iter().copied().collect::<Vec<_>>();
            &owned
        }
    };
    let cfg = config(sample_rate, block_size, level, threads, ref_depth, md5);
    let tags = tag_list(tags);
    let extras = crate::Extras { tags: &tags, ..Default::default() };
    let out = py
        .detach(|| crate::encode_with(data, channels, sample_rate, bits_per_sample, valid_frames.as_deref(), &cfg, &extras))
        .map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Encode a float32 array of shape (frames, channels), bit for bit.
#[pyfunction]
#[pyo3(signature = (samples, sample_rate, block_size=0, level=5, valid_frames=None, threads=1, ref_depth=1, md5=false, tags=None))]
#[allow(clippy::too_many_arguments)]
fn encode_float<'py>(
    py: Python<'py>,
    samples: PyReadonlyArray2<'py, f32>,
    sample_rate: u32,
    block_size: u32,
    level: u8,
    valid_frames: Option<Vec<u64>>,
    threads: usize,
    ref_depth: u8,
    md5: bool,
    tags: Option<Vec<(String, String)>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let channels = samples.shape()[1];
    let owned;
    let data: &[f32] = match samples.as_slice() {
        Ok(s) => s,
        Err(_) => {
            owned = samples.as_array().iter().copied().collect::<Vec<_>>();
            &owned
        }
    };
    let cfg = config(sample_rate, block_size, level, threads, ref_depth, md5);
    let tags = tag_list(tags);
    let out = py
        .detach(|| crate::encode_f32(data, channels, sample_rate, valid_frames.as_deref(), &cfg, &tags))
        .map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

fn header_dict<'py>(py: Python<'py>, info: &StreamInfo) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", info.version)?;
    d.set_item("channels", info.channels)?;
    d.set_item("bits_per_sample", info.bits_per_sample)?;
    d.set_item("sample_rate", info.sample_rate)?;
    d.set_item("block_size", info.block_size)?;
    d.set_item("num_blocks", info.num_blocks)?;
    d.set_item("num_frames", info.num_frames)?;
    d.set_item("padded", info.flags & crate::format::FLAG_PADDED != 0)?;
    d.set_item("sample_format", if info.sample_format == crate::format::FORMAT_INT { "int" } else { "float" })?;
    Ok(d)
}

/// Parse the 40-byte fixed header.
#[pyfunction]
fn read_info<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    header_dict(py, &StreamInfo::parse(data).map_err(err)?)
}

/// Parse the full header (fixed fields, valid_frames, block index), checking its CRC.
#[pyfunction]
fn read_header<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyDict>> {
    let h = Header::parse(data).map_err(err)?;
    let d = header_dict(py, &h.info)?;
    header_extras(py, &d, &h)?;
    Ok(d)
}

fn header_extras<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, h: &Header) -> PyResult<()> {
    d.set_item("valid_frames", h.valid_frames.clone())?;
    d.set_item("block_offsets", h.block_offsets.clone())?;
    let tags = PyDict::new(py);
    for (k, v) in &h.tags {
        tags.set_item(k, v)?;
    }
    d.set_item("tags", tags)?;
    d.set_item("md5", h.md5.map(|m| m.iter().map(|b| format!("{b:02x}")).collect::<String>()))?;
    Ok(())
}

/// Decode a whole entry and check every CRC and, when present, the MD5 of
/// the audio. Returns the header dict; raises ValueError on any mismatch.
#[pyfunction]
#[pyo3(signature = (data, threads=1))]
fn verify<'py>(py: Python<'py>, data: &[u8], threads: usize) -> PyResult<Bound<'py, PyDict>> {
    let v = py.detach(|| crate::verify(data, threads)).map_err(err)?;
    let h = Header::parse(data).map_err(err)?;
    let d = header_dict(py, &h.info)?;
    header_extras(py, &d, &h)?;
    d.set_item("md5_checked", v.has_md5)?;
    Ok(d)
}

fn run<'py, T: Sample + numpy::Element>(
    py: Python<'py>,
    info: &StreamInfo,
    data: &[u8],
    offsets: &[u64],
    first_block: u64,
    sel: &[usize],
    lo: u64,
    hi: u64,
    verify: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let rows = (hi.saturating_sub(lo)) as usize;
    let mut out = vec![T::default(); rows * sel.len()];
    py.detach(|| crate::decode_range(info, data, offsets, first_block, sel, lo, hi, verify, threads, &mut out))
        .map_err(err)?;
    let arr: Bound<'py, PyArray2<T>> = out.into_pyarray(py).reshape([rows, sel.len()])?;
    Ok(arr.into_any())
}

/// Float entries: the coded integers, mapped back to the original floats.
#[allow(clippy::too_many_arguments)]
fn run_float<'py>(
    py: Python<'py>,
    info: &StreamInfo,
    data: &[u8],
    offsets: &[u64],
    first_block: u64,
    sel: &[usize],
    lo: u64,
    hi: u64,
    verify: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let rows = (hi.saturating_sub(lo)) as usize;
    let mut ints = vec![0i32; rows * sel.len()];
    let mut out = vec![0f32; rows * sel.len()];
    py.detach(|| {
        crate::decode_range(info, data, offsets, first_block, sel, lo, hi, verify, threads, &mut ints)?;
        crate::samples_to_f32(info, &ints, &mut out);
        Ok(())
    })
    .map_err(err)?;
    let arr: Bound<'py, PyArray2<f32>> = out.into_pyarray(py).reshape([rows, sel.len()])?;
    Ok(arr.into_any())
}

/// Decode frames [frame_lo, frame_hi) of the selected channels.
///
/// `info` is the entry's 40-byte fixed header; `data` holds the entry from
/// `offsets[0]` on, and `offsets` are `block_offset[first_block ..= first_block + m]`.
/// Returns (frames, channels) as float32 (in [-1, 1)), int32 or int16.
#[pyfunction]
#[pyo3(signature = (info, data, offsets, first_block, frame_lo, frame_hi, channels=None, dtype="float32", verify=true, threads=1))]
fn decode_range<'py>(
    py: Python<'py>,
    info: &[u8],
    data: &[u8],
    offsets: Vec<u64>,
    first_block: u64,
    frame_lo: u64,
    frame_hi: u64,
    channels: Option<Vec<usize>>,
    dtype: &str,
    verify: bool,
    threads: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let info = StreamInfo::parse(info).map_err(err)?;
    let sel = channels.unwrap_or_else(|| (0..info.channels as usize).collect());
    let args = (&info, data, &offsets[..], first_block, &sel[..], frame_lo, frame_hi, verify, threads);
    if info.sample_format != crate::format::FORMAT_INT {
        if dtype != "float32" {
            return Err(PyValueError::new_err("a float entry decodes to float32 only"));
        }
        return run_float(py, args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8);
    }
    match dtype {
        "float32" => run::<f32>(py, args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8),
        "int32" => run::<i32>(py, args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8),
        "int16" => run::<i16>(py, args.0, args.1, args.2, args.3, args.4, args.5, args.6, args.7, args.8),
        _ => Err(PyValueError::new_err(format!("dtype must be float32, int32 or int16, not {dtype}"))),
    }
}

/// Decode a whole entry. Returns (array, header dict).
#[pyfunction]
#[pyo3(signature = (data, channels=None, dtype="float32", verify=true, threads=1))]
fn decode<'py>(
    py: Python<'py>,
    data: &[u8],
    channels: Option<Vec<usize>>,
    dtype: &str,
    verify: bool,
    threads: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let h = Header::parse(data).map_err(err)?;
    if *h.block_offsets.last().unwrap() != data.len() as u64 {
        return Err(err(Error::Invalid("entry size does not match the block index".into())));
    }
    let start = h.block_offsets[0] as usize;
    let arr = decode_range(
        py, &data[..40], &data[start..], h.block_offsets.clone(), 0, 0, h.info.num_frames, channels, dtype, verify, threads,
    )?;
    let d = header_dict(py, &h.info)?;
    header_extras(py, &d, &h)?;
    Ok((arr, d))
}

#[pymodule]
fn omac(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(encode_float, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(decode, m)?)?;
    m.add_function(wrap_pyfunction!(decode_range, m)?)?;
    m.add_function(wrap_pyfunction!(read_info, m)?)?;
    m.add_function(wrap_pyfunction!(read_header, m)?)?;
    Ok(())
}
