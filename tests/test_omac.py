"""OMAC entries through omniio: Blob writing, length_mismatch, indexed reads.

Skips unless the ``omac`` extension (rust/omac) is installed.
"""
import http.server
import threading

import numpy as np
import pytest
import soundfile as sf

omac = pytest.importorskip("omac")

from omniio.audio.omac import omac_write  # noqa: E402
from omniio.audio.read import audio_read_remote  # noqa: E402
from omniio.audio.write import audio_write  # noqa: E402
from omniio.blob.blob import Blob  # noqa: E402
from omniio.interface import audio_read  # noqa: E402

SR = 16000


def _speechlike(n, seed):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n)) * 40
    x = x - np.convolve(x, np.ones(201) / 201, "same")
    return np.clip(x, -32768, 32767).astype(np.int16)


@pytest.fixture
def mono_wavs(tmp_path):
    """Four 16-bit mono WAVs of 3 s and one of 2.5 s, like an array plus a short mic."""
    paths = []
    for c in range(4):
        p = tmp_path / f"U01.CH{c + 1}.wav"
        sf.write(p, _speechlike(3 * SR, c), SR, subtype="PCM_16")
        paths.append(str(p))
    short = tmp_path / "U02.CH1.wav"
    sf.write(short, _speechlike(int(2.5 * SR), 9), SR, subtype="PCM_16")
    return paths, str(short)


def _stack(paths):
    return np.stack([sf.read(p, dtype="int16")[0] for p in paths], 1)


def _row(blob, i=0):
    return blob.get_metadata().to_pylist()[i]


def _read(row, **kw):
    return audio_read(row["path"], row["start_byte"], row["end_byte"] - row["start_byte"], **kw)


def test_blob_roundtrip_window_and_channels(tmp_path, mono_wavs):
    paths, _ = mono_wavs
    blob = Blob(archive_dir=str(tmp_path / "arch"), modality="audio")
    blob.append(items=[paths], ids=["U01"], num_workers=0, target_format="omac", progress=False)
    row = _row(blob)
    assert row["format"] == "omac" and row["channels"] == 4 and row["samples"] == 3 * SR
    assert row["source_frames"] == [3 * SR] * 4
    ref = _stack(paths).astype(np.float32) / 32768

    full = _read(row)
    assert full.file_type == "omac" and full.sample_rate == SR
    assert np.array_equal(full.array, ref)

    part = _read(row, start_time=0.7, end_time=2.25, channels=[3, 1])
    assert np.array_equal(part.array, ref[round(0.7 * SR):round(2.25 * SR)][:, [3, 1]])
    assert part.valid_frames == [3 * SR, 3 * SR]


def test_length_mismatch(mono_wavs):
    paths, short = mono_wavs
    srcs = paths + [short]
    with pytest.raises(ValueError) as e:
        omac_write(srcs, "x")
    msg = str(e.value)
    assert "length_mismatch" in msg and "U02.CH1.wav: 40,000 frames (2.50 s)" in msg
    assert "U01.CH1.wav: 48,000 frames (3.00 s)" in msg

    raw, meta = omac_write(srcs, "x", length_mismatch="truncate")
    assert meta["samples"] == 40000 and meta["source_frames"] == [48000] * 4 + [40000]
    y, h = omac.decode(raw, dtype="int16")
    assert np.array_equal(y, np.concatenate([_stack(paths)[:40000], _stack([short])], 1))
    assert not h["padded"]

    raw, meta = omac_write(srcs, "x", length_mismatch="pad")
    y, h = omac.decode(raw, dtype="int16")
    assert y.shape == (48000, 5) and h["padded"]
    assert h["valid_frames"] == [48000] * 4 + [40000]
    assert np.array_equal(y[:40000, 4], _stack([short])[:, 0]) and not y[40000:, 4].any()


def test_mixed_bit_depths_and_arrays(tmp_path):
    x16 = _speechlike(5000, 1)
    x24 = (_speechlike(5000, 2).astype(np.int32) << 8) + 77
    p16, p24 = tmp_path / "a.flac", tmp_path / "b.wav"
    sf.write(p16, x16, SR, subtype="PCM_16")
    sf.write(p24, x24.astype(np.int32) << 8, SR, subtype="PCM_24")  # soundfile left-justifies
    raw, meta = omac_write([str(p16), str(p24)], "x")
    assert meta["bit_depth"] == 24
    y, _ = omac.decode(raw, dtype="int32")
    assert np.array_equal(y[:, 0], x16.astype(np.int32) << 8)
    assert np.array_equal(y[:, 1], x24)

    f = np.sin(np.arange(4000) / 30.0)[:, None] * [0.5, -0.25]
    raw, meta = audio_write((f, 8000), "arr", target_format="omac")
    y, _ = omac.decode(raw)
    assert meta["channels"] == 2 and np.abs(y - f).max() <= 0.5 / 32768

    with pytest.raises(ValueError, match="sample rates"):
        omac_write([(f, 8000), (f, 16000)], "x")
    with pytest.raises(ValueError, match="needs target_format='omac'"):
        audio_write([str(p16)], "x", target_format="flac")


def test_more_than_eight_channels(tmp_path):
    x = np.stack([_speechlike(20000, s) for s in range(24)], 1)
    raw, meta = audio_write((x, SR), "kinects", target_format="omac")
    assert meta["channels"] == 24
    y, _ = omac.decode(raw, dtype="int16")
    assert np.array_equal(y, x)


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Serves byte ranges and counts requests."""

    requests = []

    def do_GET(self):
        path = self.translate_path(self.path)
        data = open(path, "rb").read()
        lo, hi = 0, len(data) - 1
        rng = self.headers.get("Range")
        if rng:
            a, b = rng.split("=")[1].split("-")
            lo, hi = int(a), min(int(b), len(data) - 1)
        type(self).requests.append((lo, hi))
        body = data[lo:hi + 1]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    handler = lambda *a, **k: _RangeHandler(*a, directory=str(root), **k)  # noqa: E731
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _RangeHandler.requests = []
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_remote_reads_only_the_window(server, mono_wavs):
    root, url = server
    paths, _ = mono_wavs
    x = np.concatenate([_stack(paths)] * 20)  # 60 s, 4 channels
    raw, _ = audio_write((x, SR), "long", target_format="omac")
    pad = b"\0" * 1234  # the entry sits inside a larger bin
    (root / "blob_0.bin").write_bytes(pad + raw + pad)
    entry = (f"{url}/blob_0.bin", len(pad), len(raw))

    r = audio_read_remote(*entry, start_time=31.0, end_time=33.0, channels=[2])
    assert np.array_equal(r.array[:, 0], x[31 * SR:33 * SR, 2].astype(np.float32) / 32768)
    cold = list(_RangeHandler.requests)
    assert len(cold) == 2  # header + index, then the window's blocks
    # Cold: the first HEAD_FETCH bytes (header and index), then ~2 s of blocks.
    from omniio.audio.omac import HEAD_FETCH
    assert sum(hi - lo + 1 for lo, hi in cold) < HEAD_FETCH + len(raw) / 20

    _RangeHandler.requests = []
    r = audio_read_remote(*entry, start_time=50.0, end_time=50.5)
    assert np.array_equal(r.array, x[50 * SR:round(50.5 * SR)].astype(np.float32) / 32768)
    assert len(_RangeHandler.requests) == 1  # header and index cached
    lo, hi = _RangeHandler.requests[0]
    assert hi - lo + 1 < len(raw) / 20  # just the window's blocks


def test_remote_long_index(server):
    """An index larger than the first read costs one more request when cold."""
    root, url = server
    x = _speechlike(70_000 * 16, 3)  # 70k blocks of 16 frames: a 560 KB index
    raw, meta = audio_write((x, SR), "long", target_format="omac", omac_block_size=16)
    (root / "blob_0.bin").write_bytes(raw)
    entry = (f"{url}/blob_0.bin", 0, len(raw))
    r = audio_read_remote(*entry, start_time=60.0, end_time=61.0)
    assert np.array_equal(r.array[:, 0], x[60 * SR:61 * SR].astype(np.float32) / 32768)
    assert len(_RangeHandler.requests) == 3  # head, rest of the index, data
    _RangeHandler.requests = []
    audio_read_remote(*entry, start_time=10.0, end_time=10.1)
    assert len(_RangeHandler.requests) == 1


def test_local_reads_are_cached_and_small(tmp_path, monkeypatch):
    x = np.stack([_speechlike(SR * 30, s) for s in range(3)], 1)
    raw, _ = audio_write((x, SR), "a", target_format="omac")
    p = tmp_path / "blob_0.bin"
    p.write_bytes(raw)
    seen = []
    real_open = open

    class Counting:
        def __init__(self, f):
            self.f = f
        def __enter__(self):
            return self
        def __exit__(self, *a):
            self.f.close()
        def read(self, n=-1):
            seen.append(n)
            return self.f.read(n)
        def __getattr__(self, name):
            return getattr(self.f, name)

    import omniio.modalities.audio.read as rd
    monkeypatch.setattr(rd, "open", lambda *a, **k: Counting(real_open(*a, **k)), raising=False)
    audio_read(str(p), 0, len(raw), start_time=1.0, end_time=2.0)
    seen.clear()
    r = audio_read(str(p), 0, len(raw), start_time=20.0, end_time=22.0, channels=[1])
    assert np.array_equal(r.array[:, 0], x[20 * SR:22 * SR, 1].astype(np.float32) / 32768)
    assert sum(seen) < len(raw) / 10  # magic sniff + the window's blocks only


def test_server_without_range_support(server, monkeypatch):
    """A 200 with the whole file must not be taken for the requested range."""
    root, url = server
    x = np.stack([_speechlike(SR * 5, s) for s in range(2)], 1)
    raw, _ = audio_write((x, SR), "a", target_format="omac")
    pad = b"\0" * 777
    (root / "blob_0.bin").write_bytes(pad + raw)
    monkeypatch.setattr(_RangeHandler, "do_GET", _no_range_get)
    r = audio_read_remote(f"{url}/blob_0.bin", len(pad), len(raw), start_time=1.0, end_time=2.0)
    assert np.array_equal(r.array, x[SR:2 * SR].astype(np.float32) / 32768)


def _no_range_get(self):
    data = open(self.translate_path(self.path), "rb").read()
    self.send_response(200)
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)


def test_remote_non_omac_unchanged(server, tmp_path):
    root, url = server
    x = (np.random.default_rng(0).standard_normal((SR * 40, 2)) * 3000).astype(np.int16)
    src = tmp_path / "big.flac"
    sf.write(src, x, SR, subtype="PCM_16")
    raw, _ = audio_write(str(src), "big")
    small, _ = audio_write((x[:1000].astype(np.float32) / 32768, SR), "small")
    (root / "blob_0.bin").write_bytes(raw + small)
    assert len(raw) > (1 << 20)

    r = audio_read_remote(f"{url}/blob_0.bin", 0, len(raw), channels=[1])
    assert r.file_type == "flac" and np.array_equal(r.array[:, 0], x[:, 1].astype(np.float32) / 32768)
    assert len(_RangeHandler.requests) == 2  # large entry: first chunk, then the rest

    _RangeHandler.requests = []
    r = audio_read_remote(f"{url}/blob_0.bin", len(raw), len(small))
    assert r.array.shape == (1000, 2) and len(_RangeHandler.requests) == 1  # small: one request


def test_audio_read_bytes(tmp_path):
    """Bytes the caller read decode like an archive read, window and channels included."""
    from omniio.audio.read import audio_read_bytes

    x = np.stack([_speechlike(SR * 4, s) for s in range(3)], 1)
    raw, _ = audio_write((x, SR), "a", target_format="omac")
    r = audio_read_bytes(raw, 1.0, 2.5, channels=[2, 0])
    assert r.file_type == "omac"
    assert np.array_equal(r.array, x[SR:round(2.5 * SR)][:, [2, 0]].astype(np.float32) / 32768)


def test_inter_channel_prediction(tmp_path):
    """Channels predicted from another channel read back exactly, alone or together."""
    rng = np.random.default_rng(0)
    src = _speechlike(SR * 6, 3).astype(np.float64)
    # four microphones hearing one source through small delays, plus own noise
    x = np.stack([np.roll(src, d) * g + rng.normal(0, 3, len(src)) for d, g in [(0, 1.0), (1, 0.8), (3, 0.6), (2, 0.9)]], 1)
    x = np.clip(np.round(x), -32768, 32767).astype(np.int16)
    raw, meta = audio_write((x, SR), "arr", target_format="omac")
    independent, _ = audio_write((x, SR), "arr", target_format="omac", omac_ref_depth=0)
    assert len(raw) < 0.97 * len(independent)
    assert omac.read_info(raw[:40])["version"] == 2 and meta["block_size"] == 4096
    y, _ = omac.decode(raw, dtype="int16")
    assert np.array_equal(y, x)
    p = tmp_path / "blob_0.bin"
    p.write_bytes(raw)
    ref = x.astype(np.float32) / 32768
    for channels in ([3], [2, 0], [1, 1, 3], None):
        r = audio_read(str(p), 0, len(raw), start_time=1.3, end_time=4.1, channels=channels)
        want = ref[round(1.3 * SR):round(4.1 * SR)]
        assert np.array_equal(r.array, want if channels is None else want[:, channels])
    raw48, meta48 = audio_write((x, 48000), "arr", target_format="omac")
    assert meta48["block_size"] == 8192


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


def test_float_is_stored_bit_for_bit(tmp_path):
    from omniio.audio.read import audio_read_bytes

    rng = np.random.default_rng(0)
    # 16-bit audio as float (what a reader hands back): coded as integers.
    scaled = np.stack([_speechlike(SR, s) for s in range(2)], 1).astype(np.float32) / 32768
    # Full-mantissa floats, beyond [-1, 1], with every special value.
    wild = (rng.standard_normal((SR, 2)) * 3).astype(np.float32)
    wild[:8, 0] = [np.nan, np.inf, -np.inf, -0.0, 0.0, 1e-42, -3.4e38, 1.0]
    wild[100:108, 1] = np.array([0x7FC01234, 0xFFFFFFFF, 1, 0x80000001, 0x7F800001, 0, 0x80000000, 0x3F800000],
                               np.uint32).view(np.float32)
    for x in (scaled, wild):
        raw, meta = audio_write((x, SR), "f", target_format="omac", omac_checksum=True)
        assert meta["sample_format"] == "float" and meta["bit_depth"] == 32
        r = audio_read_bytes(raw)
        assert r.array.dtype == np.float32 and np.array_equal(_bits(r.array), _bits(x))
        w = audio_read_bytes(raw, 0.25, 0.75, channels=[1])
        assert np.array_equal(_bits(w.array), _bits(x[SR // 4 : 3 * SR // 4, 1:2]))
        with pytest.raises(ValueError, match="float32 only"):
            omac.decode(raw, dtype="int16")
        import hashlib

        h = omac.verify(raw)
        assert h["md5_checked"] and h["md5"] == hashlib.md5(np.ascontiguousarray(x, "<f4").tobytes()).hexdigest()
    small = audio_write((scaled, SR), "f", target_format="omac")[0]
    as_int = audio_write(((scaled * 32768).astype(np.int16), SR), "i", target_format="omac")[0]
    assert abs(len(small) - len(as_int)) < 64  # the float form costs nothing extra

    # A 32-bit float WAV, and float mixed with integer sources.
    p = tmp_path / "f.wav"
    sf.write(p, wild, SR, subtype="FLOAT")
    raw, meta = omac_write(str(p), "f")
    assert np.array_equal(_bits(audio_read_bytes(raw).array), _bits(wild))
    with pytest.raises(ValueError, match="mix float and integer"):
        omac_write([str(p), (_speechlike(SR, 1), SR)], "x")
    raw, meta = omac_write([str(p), (_speechlike(SR, 1), SR)], "x", target_bit_depth=16)
    assert meta["sample_format"] == "int" and meta["bit_depth"] == 16
    d = tmp_path / "d.wav"
    sf.write(d, wild, SR, subtype="DOUBLE")
    with pytest.raises(ValueError, match="64-bit float"):
        omac_write(str(d), "x")


def test_integer_arrays_keep_their_level():
    """An integer array's dtype is its depth; target_bit_depth must not attenuate it."""
    from omniio.audio.read import audio_read_bytes

    x = _speechlike(4000, 3)
    want = x.astype(np.float32)[:, None] / 32768
    for depth in (None, 16, 24, 32):
        raw, meta = audio_write((x, SR), "a", target_format="omac", target_bit_depth=depth)
        assert meta["bit_depth"] == (depth or 16)
        assert np.array_equal(audio_read_bytes(raw).array, want)
    # 16-bit values held in a wider array.
    raw, meta = audio_write((x.astype(np.int64), SR), "a", target_format="omac", target_bit_depth=16)
    assert meta["bit_depth"] == 16 and np.array_equal(audio_read_bytes(raw).array, want)
    with pytest.raises(ValueError, match="outside the 32-bit range"):
        audio_write((np.array([0, 3_000_000_000], np.int64), SR), "a", target_format="omac")
    with pytest.raises(ValueError, match="outside the 16-bit range"):
        audio_write((np.array([0, 40000], np.int32), SR), "a", target_format="omac", target_bit_depth=16)


def test_tags_checksum_and_verify(tmp_path):
    import hashlib

    from omniio.audio.omac import omac_info, omac_verify
    from omniio.audio.read import audio_read_bytes

    x = np.stack([_speechlike(SR * 2, s) for s in range(3)], 1)
    tags = {"TITLE": "テスト ✓", "session": "S01", "empty": ""}
    raw, _ = audio_write((x, SR), "a", target_format="omac", omac_tags=tags, omac_checksum=True)
    info = omac_info(raw)
    assert info["tags"] == tags
    assert info["md5"] == hashlib.md5(x.astype("<i2").tobytes()).hexdigest()
    assert omac_verify(raw, threads=2)["md5_checked"]
    assert np.array_equal(audio_read_bytes(raw, 0.5, 1.0, channels=[1]).array[:, 0],
                          x[SR // 2 : SR, 1].astype(np.float32) / 32768)
    plain, _ = audio_write((x, SR), "a", target_format="omac")
    assert omac_info(plain)["md5"] is None and not omac_verify(plain)["md5_checked"]

    # 24-bit: three bytes per sample, as FLAC hashes them.
    x24 = (x.astype(np.int32) << 8) + 5
    raw24, _ = audio_write((x24, SR), "a", target_format="omac", target_bit_depth=24, omac_checksum=True)
    assert omac_info(raw24)["md5"] == hashlib.md5(x24.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()).hexdigest()

    # Damage anywhere is reported: in the tags, the checksum, or the audio.
    first = info["block_offsets"][0]
    for at in (41, first - 5, first + 9, len(raw) - 2):
        bad = bytearray(raw)
        bad[at] ^= 0x04
        with pytest.raises(ValueError):
            omac_verify(bytes(bad))
        if at < first:
            with pytest.raises(ValueError):  # the header CRC, on an ordinary read
                audio_read_bytes(bytes(bad), 0.0, 0.1)


def test_checksum_is_flacs(tmp_path):
    """The stored MD5 is the one FLAC stores for the same audio."""
    import shutil
    import subprocess
    from pathlib import Path

    metaflac = shutil.which("metaflac") or str(Path.home() / "omac_bench/ext/prefix/bin/metaflac")
    if not Path(metaflac).exists():
        pytest.skip("metaflac not available")
    from omniio.audio.omac import omac_info

    x = np.stack([_speechlike(SR, s) for s in range(2)], 1)
    for subtype, data in (("PCM_16", x), ("PCM_24", (x.astype(np.int32) << 16) + (7 << 8))):
        p = tmp_path / f"{subtype}.flac"
        sf.write(p, data, SR, subtype=subtype)
        want = subprocess.run([metaflac, "--show-md5sum", str(p)], capture_output=True, text=True, check=True).stdout.strip()
        if set(want) == {"0"}:
            pytest.skip("libsndfile wrote no MD5")
        raw, _ = omac_write(str(p), "a", checksum=True)
        assert omac_info(raw)["md5"] == want


def test_stream_reads_in_bounded_chunks():
    from omniio.audio.omac import omac_stream

    x = np.stack([_speechlike(SR * 5, s) for s in range(2)], 1)
    raw, _ = audio_write((x, SR), "a", target_format="omac", omac_block_size=1024)
    want = x.astype(np.float32) / 32768
    spans = []

    def fetch(lo, hi):
        spans.append(hi - lo)
        return raw[lo:hi]

    parts = [a for _, a in omac_stream(fetch, len(raw), chunk_frames=4096)]
    assert np.array_equal(np.concatenate(parts), want)
    assert max(len(a) for a in parts) <= 4096 and len(parts) == -(-len(x) // 4096)
    assert max(spans[1:]) < len(raw) // 10  # after the header, only a chunk's blocks at a time
    parts = [a for _, a in omac_stream(fetch, len(raw), 3000, start_time=0.7, end_time=3.1, channels=[1])]
    assert np.array_equal(np.concatenate(parts)[:, 0], want[round(0.7 * SR) : round(3.1 * SR), 1])
    assert list(omac_stream(fetch, len(raw), start_time=2.0, end_time=2.0)) == []


def test_stream_layout_and_recovery(tmp_path):
    """Written piece by piece, read back by omniio, pushed through, cut, and converted."""
    from omniio.audio.omac import omac_info, omac_verify
    from omniio.audio.read import audio_read_bytes

    x = np.stack([_speechlike(SR * 6, s) for s in range(3)], 1).astype(np.int32)
    want = x.astype(np.float32) / 32768
    enc = omac.StreamEncoder(3, SR, 16, block_size=1024, md5=True, tags=[("TITLE", "live")], group_blocks=2)
    parts = [enc.head()] + [enc.push(x[i : i + 3777]) for i in range(0, len(x), 3777)] + [enc.finish()]
    s = b"".join(parts)
    with pytest.raises(ValueError, match="finished"):
        enc.push(x[:10])

    info = omac_info(s)
    assert info["stream"] and info["num_frames"] == len(x) and info["tags"] == {"TITLE": "live"}
    assert omac_verify(s)["md5_checked"]
    assert np.array_equal(audio_read_bytes(s).array, want)
    w = audio_read_bytes(s, 1.25, 4.5, channels=[2, 0])
    assert np.array_equal(w.array, want[round(1.25 * SR) : round(4.5 * SR)][:, [2, 0]])

    # Through a Blob, like any other audio file.
    p = tmp_path / "live.omac"
    p.write_bytes(s)
    blob = Blob(archive_dir=str(tmp_path / "arch"), modality="audio")
    blob.append(items=[str(p)], ids=["live"], num_workers=0, progress=False)
    assert np.array_equal(_read(_row(blob), start_time=2.0, end_time=3.0).array, want[2 * SR : 3 * SR])

    # Without seeking, in arbitrary pieces.
    dec, got = omac.StreamDecoder(), []
    assert dec.info is None
    for i in range(0, len(s), 5000):
        got.append(dec.push(s[i : i + 5000], dtype="int32"))
    assert dec.finished and dec.lost_blocks == 0 and dec.info["channels"] == 3
    assert np.array_equal(np.concatenate([g for g in got if g.shape[1]]), x)

    # The indexed form is the same blocks with the index in front.
    ix = omac.to_indexed(s)
    assert not omac_info(ix)["stream"] and omac_info(ix)["md5"] == info["md5"]
    assert np.array_equal(audio_read_bytes(ix).array, want) and omac.to_stream(ix) == s

    # A recording that was cut off: whole blocks survive.
    cut = s[: len(s) * 2 // 3]
    fixed, report = omac.recover(cut)
    n = omac_info(fixed)["num_frames"]
    assert 0 < n < len(x) and n % 1024 == 0 and report == {"blocks": n // 1024, "lost_blocks": 0, "had_trailer": False}
    assert np.array_equal(audio_read_bytes(fixed).array, want[:n])
    # ...and one damaged in the middle: that block is silence, the rest intact.
    bad = bytearray(s)
    offs = info["block_offsets"]
    bad[offs[5] + 40] ^= 0xFF
    fixed, report = omac.recover(bytes(bad))
    y = audio_read_bytes(fixed).array
    assert report["lost_blocks"] == 1 and not y[5 * 1024 : 6 * 1024].any()
    assert np.array_equal(y[: 5 * 1024], want[: 5 * 1024]) and np.array_equal(y[6 * 1024 :], want[6 * 1024 :])
    with pytest.raises(ValueError):
        audio_read_bytes(bytes(bad))


def test_retag_in_place(tmp_path):
    from omniio.audio.omac import omac_info, omac_retag, omac_verify
    from omniio.audio.read import audio_read_bytes

    x = np.stack([_speechlike(SR * 2, s) for s in range(2)], 1)
    raw, _ = audio_write((x, SR), "a", target_format="omac", omac_tags={"TITLE": "old"}, omac_checksum=True)
    in_place, new = omac_retag(raw, {"TITLE": "a much longer title than before", "ARTIST": "someone"})
    assert not in_place  # no padding was reserved

    from omniio.audio.omac import omac_write
    raw, _ = omac_write((x, SR), "a", tags={"TITLE": "old"}, checksum=True, padding=512)
    first = omac_info(raw)["block_offsets"][0]
    in_place, head = omac_retag(raw, {"TITLE": "a much longer title than before", "ARTIST": "someone"})
    assert in_place and len(head) == first
    # Only the start of the file is written.
    p = tmp_path / "a.omac"
    p.write_bytes(raw)
    with open(p, "r+b") as f:
        f.write(head)
    new = p.read_bytes()
    assert new[first:] == raw[first:]
    info = omac_verify(new)
    assert info["md5_checked"] and info["tags"] == {"TITLE": "a much longer title than before", "ARTIST": "someone"}
    assert np.array_equal(audio_read_bytes(new).array, x.astype(np.float32) / 32768)
