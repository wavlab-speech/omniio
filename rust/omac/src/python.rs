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
#[pyo3(signature = (samples, sample_rate, bits_per_sample, block_size=0, level=5, valid_frames=None, threads=1, ref_depth=1, md5=false, tags=None, padding=0))]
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
    padding: u32,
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
    let extras = crate::Extras { tags: &tags, padding, ..Default::default() };
    let out = py
        .detach(|| crate::encode_with(data, channels, sample_rate, bits_per_sample, valid_frames.as_deref(), &cfg, &extras))
        .map_err(err)?;
    Ok(PyBytes::new(py, &out))
}

/// Encode a float32 array of shape (frames, channels), bit for bit.
#[pyfunction]
#[pyo3(signature = (samples, sample_rate, block_size=0, level=5, valid_frames=None, threads=1, ref_depth=1, md5=false, tags=None, padding=0))]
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
    padding: u32,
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
        .detach(|| crate::encode_f32_with(data, channels, sample_rate, valid_frames.as_deref(), &cfg, &tags, padding))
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
    d.set_item("stream", info.is_stream())?;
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
    // The fixed header with the counts filled in, which a stream-layout
    // entry only has in its trailer: what `decode_range` takes as `info`.
    d.set_item("fixed", PyBytes::new(py, &h.info.to_bytes()))?;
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
        py, &h.info.to_bytes(), &data[start..], h.block_offsets.clone(), 0, 0, h.info.num_frames, channels, dtype, verify, threads,
    )?;
    let d = header_dict(py, &h.info)?;
    header_extras(py, &d, &h)?;
    Ok((arr, d))
}

/// A complete stream-layout entry as an indexed one, without recoding.
#[pyfunction]
fn to_indexed<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(py, &py.detach(|| crate::to_indexed(data)).map_err(err)?))
}

/// An indexed entry in the stream layout, without recoding.
#[pyfunction]
fn to_stream<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    Ok(PyBytes::new(py, &py.detach(|| crate::to_stream(data)).map_err(err)?))
}

/// Salvage a cut or damaged stream-layout entry. Returns (indexed entry,
/// {"blocks", "lost_blocks", "had_trailer"}); lost blocks are silence.
#[pyfunction]
fn recover<'py>(py: Python<'py>, data: &[u8]) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyDict>)> {
    let r = py.detach(|| crate::recover(data)).map_err(err)?;
    let d = PyDict::new(py);
    d.set_item("blocks", r.blocks)?;
    d.set_item("lost_blocks", r.lost_blocks)?;
    d.set_item("had_trailer", r.had_trailer)?;
    Ok((PyBytes::new(py, &r.entry), d))
}

/// Replace the tags of an entry. Returns (in_place, bytes): when `in_place`,
/// `bytes` replaces the first `len(bytes)` bytes of the entry and the rest
/// is untouched; otherwise `bytes` is the whole rewritten entry.
#[pyfunction]
fn retag<'py>(py: Python<'py>, data: &[u8], tags: Vec<(String, String)>) -> PyResult<(bool, Bound<'py, PyBytes>)> {
    match py.detach(|| crate::retag(data, &tags)).map_err(err)? {
        crate::Retagged::InPlace { prefix } => Ok((true, PyBytes::new(py, &prefix))),
        crate::Retagged::Rewritten(e) => Ok((false, PyBytes::new(py, &e))),
    }
}

/// Writes a stream-layout entry piece by piece: `head()`, then the bytes
/// each `push` returns, then `finish()`.
#[pyclass]
struct StreamEncoder {
    inner: Option<crate::StreamEncoder>,
    float: bool,
}

#[pymethods]
impl StreamEncoder {
    #[new]
    #[pyo3(signature = (channels, sample_rate, bits_per_sample=16, float=false, block_size=0, level=5, ref_depth=1, md5=false, tags=None, padding=0, group_blocks=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        channels: usize,
        sample_rate: u32,
        bits_per_sample: u32,
        float: bool,
        block_size: u32,
        level: u8,
        ref_depth: u8,
        md5: bool,
        tags: Option<Vec<(String, String)>>,
        padding: u32,
        group_blocks: Option<u32>,
    ) -> PyResult<Self> {
        let cfg = config(sample_rate, block_size, level, 1, ref_depth, md5);
        let tags = tag_list(tags);
        let mut inner = if float {
            crate::StreamEncoder::new_f32(channels, sample_rate, &cfg, &tags, padding)
        } else {
            crate::StreamEncoder::new(channels, sample_rate, bits_per_sample, &cfg, &tags, padding)
        }
        .map_err(err)?;
        if let Some(g) = group_blocks {
            inner.set_group_blocks(g);
        }
        Ok(StreamEncoder { inner: Some(inner), float })
    }

    /// The bytes that open the entry.
    fn head<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let e = self.inner.as_ref().ok_or_else(|| PyValueError::new_err("the stream is finished"))?;
        Ok(PyBytes::new(py, e.head()))
    }

    /// Add a (frames, channels) array (int32, or float32 for a float
    /// stream); returns the frames that are complete, possibly none.
    fn push<'py>(&mut self, py: Python<'py>, samples: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
        let e = self.inner.as_mut().ok_or_else(|| PyValueError::new_err("the stream is finished"))?;
        let out = if self.float {
            let a: PyReadonlyArray2<'py, f32> = samples.extract()?;
            let v: Vec<f32> = a.as_array().iter().copied().collect();
            py.detach(|| e.push_f32(&v))
        } else {
            let a: PyReadonlyArray2<'py, i32> = samples.extract()?;
            let v: Vec<i32> = a.as_array().iter().copied().collect();
            py.detach(|| e.push(&v))
        }
        .map_err(err)?;
        Ok(PyBytes::new(py, &out))
    }

    /// The last frames and the trailer.
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let e = self.inner.take().ok_or_else(|| PyValueError::new_err("the stream is finished"))?;
        Ok(PyBytes::new(py, &py.detach(|| e.finish()).map_err(err)?))
    }
}

/// Decodes a stream-layout entry as its bytes arrive.
#[pyclass]
struct StreamDecoder {
    inner: crate::StreamDecoder,
}

#[pymethods]
impl StreamDecoder {
    #[new]
    fn new() -> Self {
        StreamDecoder { inner: crate::StreamDecoder::new() }
    }

    /// Add bytes; returns the (frames, channels) array they completed:
    /// float32 (the exact samples of a float stream, [-1, 1) otherwise), or
    /// int32 with `dtype="int32"` for an integer stream. Before the head has
    /// arrived the array has no columns.
    #[pyo3(signature = (data, dtype="float32"))]
    fn push<'py>(&mut self, py: Python<'py>, data: &[u8], dtype: &str) -> PyResult<Bound<'py, PyAny>> {
        let inner = &mut self.inner;
        let ints = py.detach(|| inner.push(data)).map_err(err)?;
        let Some(info) = self.inner.info().copied() else {
            return Ok(Vec::<f32>::new().into_pyarray(py).reshape([0, 0])?.into_any());
        };
        let c = info.channels as usize;
        let rows = ints.len() / c;
        match (dtype, info.sample_format == crate::format::FORMAT_INT) {
            ("int32", true) => Ok(ints.into_pyarray(py).reshape([rows, c])?.into_any()),
            ("float32", _) => {
                let mut out = vec![0f32; ints.len()];
                crate::samples_to_f32(&info, &ints, &mut out);
                Ok(out.into_pyarray(py).reshape([rows, c])?.into_any())
            }
            _ => Err(PyValueError::new_err("dtype must be float32, or int32 for an integer stream")),
        }
    }

    /// Header fields once the head has arrived, else None.
    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(info) = self.inner.info() else { return Ok(None) };
        let d = header_dict(py, info)?;
        let tags = PyDict::new(py);
        for (k, v) in self.inner.tags() {
            tags.set_item(k, v)?;
        }
        d.set_item("tags", tags)?;
        Ok(Some(d))
    }

    #[getter]
    fn finished(&self) -> bool {
        self.inner.finished()
    }

    #[getter]
    fn lost_blocks(&self) -> u32 {
        self.inner.lost_blocks()
    }

    #[getter]
    fn frames(&self) -> u64 {
        self.inner.frames()
    }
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
    m.add_function(wrap_pyfunction!(to_indexed, m)?)?;
    m.add_function(wrap_pyfunction!(to_stream, m)?)?;
    m.add_function(wrap_pyfunction!(recover, m)?)?;
    m.add_function(wrap_pyfunction!(retag, m)?)?;
    m.add_class::<StreamEncoder>()?;
    m.add_class::<StreamDecoder>()?;
    Ok(())
}
