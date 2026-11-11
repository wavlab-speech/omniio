"""OMAC entries: writing (with ``length_mismatch``) and indexed reading.

OMAC (Omniio Multichannel Audio Codec, ``docs/omac.md``) is a lossless codec
for any number of channels whose block index lets a reader fetch just the
bytes of a time window, and decode just the channels it asks for. The codec
itself is the ``omac`` extension module, built from ``rust/omac`` (distribution
``omniio-omac``) and imported lazily, so the rest of omniio works without it.
"""
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf

from omniio.definitions import AudioRead

MAGIC = b"OMAC"
FIXED_HEADER = 40

# Bytes fetched first when reading an entry: the fixed header, the channel
# lengths and the block index of entries up to 65536 blocks (8 bytes each),
# i.e. about 4.6 h at 16 kHz or 1.5 h at 48 kHz with 4096-frame blocks. Paid
# once per entry and process; the index is cached after that.
HEAD_FETCH = 512 * 1024

# Per-process cache of entry headers and block indexes, so later windows of
# the same entry cost one read. Index arrays are 8 bytes per block, so 256
# two-hour 16 kHz entries are about 60 MB.
_CACHE_ENTRIES = 256
_MAX_CACHED_INDEX = 4 * 1024 * 1024

LENGTH_MISMATCH = ("error", "truncate", "pad")

_SUBTYPE_BITS = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32}


def _omac():
    try:
        import omac
    except ImportError as e:  # pragma: no cover - exercised without the extension
        raise ImportError(
            "OMAC needs the omac extension: pip install ./rust/omac "
            "(Rust toolchain required), or the omniio-omac wheel"
        ) from e
    return omac


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

Source = Union[str, Path, Tuple[np.ndarray, int]]


_FLOAT_SUBTYPES = ("FLOAT", "DOUBLE")


def _quantize(data: np.ndarray, bits: int) -> np.ndarray:
    scale = 2 ** (bits - 1)
    # NaN has no level: it becomes silence. Infinities clip.
    q = np.clip(np.round(np.nan_to_num(data.astype(np.float64), nan=0.0, posinf=2.0, neginf=-2.0) * scale), -scale, scale - 1)
    return q.astype(np.int32)


def _load_source(src: Source, bit_depth: Optional[int]) -> Tuple[np.ndarray, int, int, str]:
    """(samples (frames, channels), sample_rate, bits, label).

    ``samples`` is int32 holding ``bits``-bit values, or float32 (``bits`` 0)
    for float sources that are to be stored as they are.
    """
    if isinstance(src, tuple):
        data, sr = src
        data = np.asarray(data)
        if data.ndim == 1:
            data = data[:, None]
        if data.ndim != 2:
            raise ValueError(f"array must be (frames,) or (frames, channels), not {data.shape}")
        if np.issubdtype(data.dtype, np.integer):
            # An integer array holds samples of its dtype's width; with a
            # narrower target_bit_depth its values are taken to be of that
            # depth already (16-bit audio in an int32 array).
            bits = min(8 * data.dtype.itemsize, 32)
            if bit_depth is not None and bit_depth < bits:
                bits = bit_depth
            lim = 1 << (bits - 1)
            if data.size and (int(data.min()) < -lim or int(data.max()) >= lim):
                raise ValueError(
                    f"integer array has values outside the {bits}-bit range "
                    f"[{-lim}, {lim - 1}] (min {data.min()}, max {data.max()})"
                )
            return data.astype(np.int32, copy=False), int(sr), bits, "array"
        if not np.issubdtype(data.dtype, np.floating):
            raise ValueError(f"unsupported array dtype {data.dtype}")
        if bit_depth is not None:
            return _quantize(data, bit_depth), int(sr), bit_depth, "array"
        return data.astype(np.float32, copy=False), int(sr), 0, "array"
    path = str(src)
    info = sf.info(path)
    if info.subtype in _FLOAT_SUBTYPES:
        if bit_depth is not None:
            x, sr = sf.read(path, dtype="float64", always_2d=True)
            return _quantize(x, bit_depth), sr, bit_depth, path
        if info.subtype == "DOUBLE":
            raise ValueError(
                f"{path}: 64-bit float cannot be stored exactly; pass target_bit_depth to "
                "quantize it, or convert it to 32-bit float"
            )
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return x, sr, 0, path
    bits = _SUBTYPE_BITS.get(info.subtype)
    if bits is None:
        raise ValueError(
            f"{path}: OMAC stores integer PCM and 32-bit float; subtype {info.subtype} is not supported"
        )
    # soundfile left-justifies samples in the requested dtype.
    x, sr = sf.read(path, dtype="int32", always_2d=True)
    if bits < 32:
        np.right_shift(x, 32 - bits, out=x)
    return x, sr, bits, path


def _seconds(frames: int, sr: int) -> str:
    return f"{frames:,} frames ({frames / sr:.2f} s)"


def _tag_list(tags) -> Optional[list]:
    if not tags:
        return None
    items = tags.items() if hasattr(tags, "items") else tags
    return [(str(k), str(v)) for k, v in items]


def omac_write(
    sources: Union[Source, Sequence[Source]],
    item_id: str,
    target_bit_depth: Optional[int] = None,
    length_mismatch: str = "error",
    level: int = 5,
    block_size: Optional[int] = None,
    threads: int = 1,
    ref_depth: int = 1,
    tags=None,
    checksum: bool = False,
    padding: int = 0,
) -> Tuple[bytes, dict]:
    """Encode one or more sources as a single OMAC entry.

    Args:
        sources:          A path, an ``(array, sample_rate)`` tuple, or a list
                          of them. Their channels are concatenated in order:
                          four mono WAVs make one 4-channel entry.
        item_id:          Archive id (unused here; part of the writer interface).
        target_bit_depth: Coded bit depth. Default: the largest of the sources.
                          Narrower integer sources are shifted up, which the
                          codec stores at no cost (wasted bits). Float sources
                          (float arrays, 32-bit float files) are stored bit
                          for bit as float32 unless this is given, in which
                          case they are quantized to it.
        length_mismatch:  What to do when the sources differ in length:
                          ``"error"`` (default) raises and lists every source;
                          ``"truncate"`` cuts to the shortest; ``"pad"``
                          zero-fills to the longest and records each
                          channel's real length (``valid_frames``).
        level:            Compression level, 0 (fastest) to 8 (smallest).
        block_size:       Frames per block (the unit of random access).
                          Default: 4096 below 32 kHz, 8192 from there up.
        threads:          Encoder threads; the output does not depend on it.
        ref_depth:        Inter-channel prediction. 0 codes every channel on
                          its own. 1 (default) lets a channel be predicted
                          from one independently coded channel of the entry,
                          which makes microphone arrays several percent
                          smaller; reading a single channel then decodes at
                          most two. Larger values allow chains of that length.
        tags:             A dict (or list of pairs) of text tags stored in
                          the entry's header.
        checksum:         Store an MD5 of the audio (FLAC's definition), which
                          ``omac_verify`` checks after decoding.
        padding:          Bytes to reserve after the tags, so that
                          ``omac_retag`` can change them without rewriting
                          the entry.

    Returns:
        (raw_bytes, metadata). ``source_frames`` lists the original length of
        each source.
    """
    if length_mismatch not in LENGTH_MISMATCH:
        raise ValueError(f"length_mismatch must be one of {LENGTH_MISMATCH}, not {length_mismatch!r}")
    if isinstance(sources, (str, Path, tuple)):
        sources = [sources]
    if not sources:
        raise ValueError("no audio sources given")
    loaded = [_load_source(s, target_bit_depth) for s in sources]

    rates = {sr for _, sr, _, _ in loaded}
    if len(rates) > 1:
        detail = ", ".join(f"{label}: {sr} Hz" for _, sr, _, label in loaded)
        raise ValueError(f"sources have different sample rates: {detail}")
    sr = rates.pop()
    is_float = [b == 0 for _, _, b, _ in loaded]
    if any(is_float) and not all(is_float):
        detail = ", ".join(f"{label}: {'float' if f else 'integer'}" for (_, _, _, label), f in zip(loaded, is_float))
        raise ValueError(
            "sources mix float and integer samples; pass target_bit_depth to store "
            f"them all as integers ({detail})"
        )
    as_float = all(is_float)
    bits = 32 if as_float else (target_bit_depth or max(b for _, _, b, _ in loaded))
    if not as_float:
        for x, _, b, label in loaded:
            if b > bits:
                raise ValueError(f"{label} is {b}-bit, more than target_bit_depth={bits}")

    lengths = [len(x) for x, _, _, _ in loaded]
    mismatch = len(set(lengths)) > 1
    if mismatch and length_mismatch == "error":
        detail = "\n".join(f"  {label}: {_seconds(len(x), sr)}" for x, _, _, label in loaded)
        raise ValueError(
            "audio sources differ in length; pass length_mismatch='truncate' or "
            f"'pad' to combine them anyway:\n{detail}"
        )
    frames = min(lengths) if length_mismatch == "truncate" else max(lengths)

    # One (frames, channels) array, filled source by source.
    samples = np.zeros((frames, sum(x.shape[1] for x, _, _, _ in loaded)), np.float32 if as_float else np.int32)
    valid: List[int] = []
    c = 0
    for i, (x, _, b, _) in enumerate(loaded):
        n, k = min(len(x), frames), x.shape[1]
        if as_float or b == bits:
            samples[:n, c : c + k] = x[:n]
        else:
            np.left_shift(x[:n], bits - b, out=samples[:n, c : c + k])
        valid += [n] * k
        c += k
        loaded[i] = (None, None, None, None)  # release the source

    kwargs = dict(
        block_size=block_size or 0, level=level, valid_frames=valid, threads=threads,
        ref_depth=ref_depth, md5=checksum, tags=_tag_list(tags), padding=padding,
    )
    if as_float:
        raw = _omac().encode_float(samples, sr, **kwargs)
    else:
        raw = _omac().encode(samples, sr, bits, **kwargs)
    block_size = _omac().read_info(raw[:FIXED_HEADER])["block_size"]
    metadata = {
        "sample_rate": sr,
        "channels": samples.shape[1],
        "samples": frames,
        "format": "omac",
        "bit_depth": bits,
        "sample_format": "float" if as_float else "int",
        "duration": frames / sr,
        "block_size": block_size,
        # Always present: Blob builds the parquet schema from the first row.
        "source_frames": lengths,
    }
    return raw, metadata


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

Fetch = Callable[[int, int], bytes]  # entry-relative [lo, hi) -> bytes


class _Index:
    """Header fields and (part of) the block index of one entry."""

    def __init__(self, fixed: bytes, info: dict, valid: np.ndarray,
                 offsets: Optional[np.ndarray]):
        self.fixed = fixed
        self.info = info
        self.valid_frames = valid
        self.offsets = offsets  # full block index, or None if not cached

    def index_pos(self, k: int) -> int:
        return FIXED_HEADER + 8 * self.info["channels"] + 8 * k


_index_cache: "OrderedDict[tuple, _Index]" = OrderedDict()
_cache_lock = threading.Lock()  # readers may share a process across threads


def is_cached(key: tuple) -> bool:
    """Whether the header and index of the entry ``key`` are cached."""
    with _cache_lock:
        return key in _index_cache


def _load_index(fetch: Fetch, entry_size: int, key: Optional[tuple]) -> _Index:
    if key is not None:
        with _cache_lock:
            if key in _index_cache:
                _index_cache.move_to_end(key)
                return _index_cache[key]
    head = fetch(0, min(entry_size, HEAD_FETCH))
    info = _omac().read_info(head[:FIXED_HEADER])
    if info["stream"]:
        # Stream layout: the index is a trailer (or, for an entry that was
        # never finished, has to be rebuilt from the frames), so the entry
        # is read whole once; its index is cached like any other.
        whole = head if len(head) >= entry_size else fetch(0, entry_size)
        h = _omac().read_header(whole)
        entry = _Index(
            bytes(h["fixed"]), _omac().read_info(h["fixed"]),
            np.asarray(h["valid_frames"], dtype="<u8"), np.asarray(h["block_offsets"], dtype="<u8"),
        )
        if key is not None:
            with _cache_lock:
                _index_cache[key] = entry
                while len(_index_cache) > _CACHE_ENTRIES:
                    _index_cache.popitem(last=False)
        return entry
    c, nb = info["channels"], info["num_blocks"]
    idx_lo = FIXED_HEADER + 8 * c
    idx_hi = idx_lo + 8 * (nb + 1)
    if len(head) < idx_lo:
        head += fetch(len(head), idx_lo)
    valid = np.frombuffer(head, "<u8", c, FIXED_HEADER).copy()
    offsets = None
    if idx_hi <= len(head):
        offsets = np.frombuffer(head, "<u8", nb + 1, idx_lo).copy()
    elif 8 * (nb + 1) <= _MAX_CACHED_INDEX:
        offsets = np.frombuffer(fetch(idx_lo, idx_hi), "<u8").copy()
    if offsets is not None:
        if int(offsets[-1]) != entry_size:
            raise ValueError("OMAC entry size does not match its block index")
        if int(offsets[0]) <= len(head):
            # The whole header is here (the usual case): check its CRC, which
            # covers the lengths, the index, the tags and the checksum.
            _omac().read_header(head[: int(offsets[0])])
    entry = _Index(bytes(head[:FIXED_HEADER]), info, valid, offsets)
    if key is not None:
        with _cache_lock:
            _index_cache[key] = entry
            while len(_index_cache) > _CACHE_ENTRIES:
                _index_cache.popitem(last=False)
    return entry


def omac_read(
    fetch: Fetch,
    entry_size: int,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    channels: Optional[Sequence[int]] = None,
    cache_key: Optional[tuple] = None,
    threads: int = 1,
    _frames: Optional[Tuple[int, int]] = None,
    _index: Optional["_Index"] = None,
) -> AudioRead:
    """Read a window of an OMAC entry through ``fetch``.

    ``fetch(lo, hi)`` returns bytes ``[lo, hi)`` of the entry (a local seek or
    an HTTP range request). A cold read costs a header read and a data read
    (plus an index read for very long entries); with ``cache_key`` the header
    and index are kept, and later windows of the entry cost the data read only.
    """
    idx = _index or _load_index(fetch, entry_size, cache_key)
    info = idx.info
    sr, b, n = info["sample_rate"], info["block_size"], info["num_frames"]
    if _frames is not None:
        lo, hi = _frames
    else:
        lo = 0 if start_time is None else round(start_time * sr)
        hi = n if end_time is None else round(end_time * sr)
    lo, hi = max(0, min(lo, n)), max(0, min(hi, n))
    hi = max(hi, lo)
    sel = list(range(info["channels"])) if channels is None else [int(c) for c in channels]
    if lo == hi:
        array = np.zeros((0, len(sel)), dtype=np.float32)
    else:
        k0, k1 = lo // b, (hi - 1) // b
        if idx.offsets is not None:
            offs = idx.offsets[k0 : k1 + 2]
        else:
            offs = np.frombuffer(fetch(idx.index_pos(k0), idx.index_pos(k1 + 2)), "<u8")
        offs = [int(o) for o in offs]
        data = fetch(offs[0], offs[-1])
        array = _omac().decode_range(
            idx.fixed, data, offs, k0, lo, hi, sel, "float32", True, threads
        )
    return AudioRead(
        file_type="omac",
        modality="audio",
        sample_rate=sr,
        array=array,
        valid_frames=[int(idx.valid_frames[c]) for c in sel],
    )


def omac_info(raw: bytes) -> dict:
    """Header fields of an entry, with ``tags`` (dict) and ``md5`` (hex or None).

    ``raw`` needs to hold the entry up to its first block only; the header
    CRC, which also covers the tags and the checksum, is checked.
    """
    return _omac().read_header(raw)


def omac_passthrough(path: str) -> Tuple[bytes, dict]:
    """An existing ``.omac`` file as an archive entry: its bytes, unchanged,
    and the row ``omac_write`` would have returned for it."""
    with open(path, "rb") as f:
        raw = f.read()
    h = _omac().read_header(raw)  # checks the header CRC
    return raw, {
        "sample_rate": h["sample_rate"],
        "channels": h["channels"],
        "samples": h["num_frames"],
        "format": "omac",
        "bit_depth": h["bits_per_sample"],
        "sample_format": h["sample_format"],
        "duration": h["num_frames"] / h["sample_rate"],
        "block_size": h["block_size"],
        "source_frames": [int(v) for v in h["valid_frames"]],
    }


def omac_retag(raw: bytes, tags) -> Tuple[bool, bytes]:
    """Replace the tags of an entry; audio and checksum are kept.

    Returns ``(in_place, data)``. When the new tags fit in the room the old
    ones and the padding had, ``in_place`` is True and ``data`` is only the
    new start of the entry: write it over the first ``len(data)`` bytes and
    leave the rest alone. Otherwise ``data`` is the whole rewritten entry.
    """
    return _omac().retag(raw, _tag_list(tags) or [])


def omac_verify(raw: bytes, threads: int = 1) -> dict:
    """Decode a whole entry and check it.

    Every block CRC is checked, and the MD5 of the decoded audio when the
    entry was written with ``checksum=True`` (``md5_checked`` in the result).
    Raises ``ValueError`` on any mismatch; returns the header fields.
    """
    return _omac().verify(raw, threads)


def omac_stream(
    fetch: Fetch,
    entry_size: int,
    chunk_frames: int = 1 << 16,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    channels: Optional[Sequence[int]] = None,
    cache_key: Optional[tuple] = None,
    threads: int = 1,
):
    """Iterate over an entry as float32 arrays of about ``chunk_frames`` frames.

    Memory stays bounded by the chunk, whatever the entry's length: each step
    fetches and decodes only the blocks of its chunk (rounded to whole
    blocks). Yields ``(sample_rate, array)`` in order, covering
    ``[start_time, end_time)`` exactly once.
    """
    idx = _load_index(fetch, entry_size, cache_key)
    info = idx.info
    sr, b, n = info["sample_rate"], info["block_size"], info["num_frames"]
    lo = 0 if start_time is None else round(start_time * sr)
    hi = n if end_time is None else round(end_time * sr)
    lo, hi = max(0, min(lo, n)), max(0, min(hi, n))
    step = max(1, chunk_frames // b) * b
    while lo < hi:
        nxt = min(hi, (lo // b) * b + step)
        yield sr, omac_read(
            fetch, entry_size, lo / sr, nxt / sr, channels, cache_key, threads, _frames=(lo, nxt), _index=idx
        ).array
        lo = nxt
