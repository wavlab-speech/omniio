# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

`omniio` is a Python library for reading and writing multimedia data (audio, video, text, images, MIDI) from binary archive blobs. It supports both local file access and remote HTTP range requests, enabling efficient random access to large multimedia archives.

## Architecture

### Modality-Based Structure

The library is organized by data modality, with each supporting read and write operations:

- **modalities/**: the per-modality packages below; imported through the short public paths (`omniio.audio`, `omniio.midi`, ...) via the aliases in `omniio/__init__.py`. New code and docs import from `omniio.<modality>`, never from `omniio.modalities.<modality>`
- **modalities/audio/**: Audio file I/O (FLAC, WAV, WebM/Opus, OMAC)
- **modalities/video/**: Video file I/O (MP4 with audio streams)
- **modalities/text/**: Text file I/O (zstandard compressed)
- **modalities/image/**: PNG/JPEG I/O
- **modalities/midi/**: Standard MIDI File I/O, seconds-based time slicing, FluidSynth/sine synthesis
- **blob/**: Binary archive management with PyArrow metadata
- **tools/**: Format-specific helpers that are not omniio's own archive layout;
  currently **tools/kaldi/**, a `ark`/`scp` compatibility layer (drop-in for `kaldiio`)

### Core Components

**definitions.py**: Dataclass definitions for read operations
- `ArchiveRead`: Base class with file_type and modality
- `AudioRead`: Extends with sample_rate and numpy array
- `VideoRead`: Extends with fps, dimensions, and separate audio/video arrays
- `TextRead`: Extends with text string
- `MidiRead`: pretty_midi object + structured `notes` table for the window read, `duration`, and `sample_rate`/`array` when synthesized; `to_bytes()` / `write()` emit the window as a .mid

**__init__.py**: Public import aliases. The source tree groups modules by what
they are, but the stable import paths are the short ones (`omniio.kaldi`, not
`omniio.tools.kaldi`). A meta path finder built from the `_ALIASES` dict maps
public names -- and their submodules -- onto the real ones, lazily, so
`import omniio` pulls in nothing extra. To relocate a subpackage, move it and
add a line to `_ALIASES`; importers do not change. `_ALIASES` is append-only:
downstream code (ESPnet's SpeechLM loaders, for one) imports through these
names inside `try/except ImportError` blocks, so dropping an entry is a
breaking change that would not even fail at import time there. The finder is *prepended* to
`sys.meta_path` on purpose: left to the normal path finder, a submodule such as
`omniio.kaldi.compression` would be loaded a second time under the alias, with
duplicate module state, because the aliased parent's `__path__` still points at
the real directory.

**interface.py**: Main entry points that route to local or remote readers
- `audio_read()`: Checks if path exists, routes to local or remote implementation
- `text_read()`: Same pattern for text data
- `midi_read()`: Same pattern, plus `start_time`/`end_time`, `include_partial`, and `synthesize` (+ `sample_rate`, `channels`, `soundfont`, `backend`)

**blob/blob.py**: Main `Blob` class for managing binary archives
- Archive structure: `archive_dir/blob_0.bin`, `blob_1.bin`, ..., `metadata.parquet`
- Uses PyArrow tables for efficient metadata operations
- Supports parallel append operations with ProcessPoolExecutor
- Manages multiple bin files with configurable max size (default 320MB)

**blob/write.py**: Registry mapping modalities to their write functions
- `modality_writer` dict: {'audio': audio_write, 'text': text_write, 'video': video_write, 'image': image_write, 'midi': midi_write}

### Key Design Patterns

**Local vs Remote Reading**: All read functions check `os.path.exists()` and route to either:
- Local: Direct file seek/read operations
- Remote: HTTP range requests via `requests.get()` with `Range: bytes=start-end` headers

**Format Detection**: Uses magic bytes for audio format detection:
- `b"fLaC"` → FLAC
- `b"RIFF"` → WAV
- `b"\x1aE\xdf\xa3"` → WebM/Matroska
- `b"OggS"` → OGG

**Time-Based Slicing**: Audio, video and MIDI readers support optional time-based extraction:
- `start_time`, `end_time` parameters in seconds
- Video also supports frame-based slicing with `start_frame`, `end_frame`
- Frame indices take priority over time when both provided
- MIDI keeps notes that sound inside the window, clips them to it, shifts times by `-start_time`, and carries controller/pitch-bend state at `start_time` in as `t=0` events (`omniio/modalities/midi/common.py:slice_midi`)

**MIDI format detection**: `b"MThd"` → raw SMF, `b"\x28\xb5\x2f\xfd"` → zstd-wrapped SMF (`compress=True` at write time).

**MIDI synthesis** (`omniio/modalities/midi/synth.py`): one cached `fluidsynth.Synth` per (soundfont, sample rate, gain, effects) per process; every instrument rendered through its own channel (drums on 9) in a single pass; reverb/chorus off by default; after each render voices are killed and the buffer drained to a 64-sample block boundary so output does not depend on prior renders. Waveform length is exactly `duration` seconds so it lines up with a paired audio slice.

**Streaming Operations**: Archive operations avoid loading entire files into memory:
- Blob append uses `shutil.copyfileobj()` for streaming concatenation
- Only file sizes are read to calculate byte offset shifts
- Metadata operations use PyArrow for efficient columnar operations

## Reading from Archives

### Audio Reading

```python
from omniio.interface import audio_read

# archive_path: path or URL to .bin file
# start_offset: byte offset where entry begins
# file_size: number of bytes for this entry
# start_time/end_time: optional time slicing in seconds
result = audio_read(archive_path, start_offset, file_size, start_time=5.0, end_time=10.0)
# Returns AudioRead with sample_rate and array (frames, channels) as float32
```

### Video Reading

```python
from omniio.video.read import video_read_local, video_read_remote

# Supports frame-based or time-based slicing
result = video_read_local(archive_path, start_offset, file_size,
                          start_frame=100, end_frame=200)
# Returns VideoRead with:
#   - video_array: (frames, height, width, 3) uint8
#   - audio_array: (samples, channels) float32
#   - fps, sample_rate, height, width
```

### MIDI Reading

```python
from omniio.interface import midi_read

result = midi_read(archive_path, start_offset, file_size,
                   start_time=5.0, end_time=10.0,          # optional window (seconds)
                   include_partial=True,                   # keep notes held across start_time
                   synthesize=True, sample_rate=24000)     # optional waveform
# result.midi   -> pretty_midi.PrettyMIDI (times relative to start_time)
# result.notes  -> np.ndarray[NOTE_DTYPE]: onset, offset, pitch, velocity, program, is_drum, instrument
#                  sorted by (onset, is_drum, program, pitch) — deterministic chord order
# result.array  -> (frames, channels) float32 of exactly result.duration seconds
# result.to_bytes() / result.write(path) -> the window as a Standard MIDI File
```

### Text Reading

```python
from omniio.text.read import text_read_local, text_read_remote

result = text_read_local(archive_path, start_offset, file_size)
# Returns TextRead with decompressed text string (zstandard)
```

## Writing to Archives

### Using the Blob Class

```python
from omniio.blob.blob import Blob

# Initialize or open existing archive
blob = Blob(archive_dir="./my_archive", modality="audio", max_bin_size=320*1024*1024)

# Append items (parallelized)
blob.append(
    items=[audio_path1, audio_path2, ...],
    ids=["id1", "id2", ...],  # optional, defaults to sequential integers
    num_workers=4,  # 0 for single-process
    overwrite=False,  # True to skip duplicates
    skip_errors=False,  # True: skip items whose writer raises (returned as [(id, error)], also blob.last_failed)
    target_format="flac",  # modality-specific kwargs
    target_bit_depth=16
)

blob.summary()  # Print archive statistics
blob.clear(confirm=True)  # Delete all bin files and metadata
```

### Audio Writing

```python
from omniio.audio.write import audio_write

raw_bytes, metadata = audio_write(
    audio_path="input.wav",
    item_id="sample_001",
    target_format="flac",  # 'flac', 'wav', 'webm'
    target_bit_depth=16    # 8, 16, 24, 32 (ignored for webm)
)
# Returns raw bytes and metadata dict with sample_rate, channels, samples, format, bit_depth
```

### MIDI Writing

```python
from omniio.midi.write import midi_write
from omniio.midi.common import midi_from_notes, notes_from_midi

raw_bytes, metadata = midi_write(
    "song.mid",          # or raw SMF bytes, a file-like, or a pretty_midi.PrettyMIDI
    "midi_001",
    compress=False,      # True -> zstd-wrapped; reader auto-detects
)
# metadata: duration, n_notes, n_instruments, programs, has_drums, resolution,
#           min_pitch, max_pitch, format ('midi' | 'midi.zst'), original_size, stored_size

# Build MIDI from a note table (e.g. a transcription model's output):
pm = midi_from_notes([(onset, offset, pitch, velocity, program, is_drum), ...])
```

### Text Writing

```python
from omniio.text.write import text_write

raw_bytes, metadata = text_write(
    path_or_string="/path/to/file.txt",  # or raw string
    item_id="text_001",
    is_path=True,  # False to treat first arg as string
    compression_level=3  # zstandard level 1-22
)
# Returns compressed bytes and metadata with original_size, compressed_size
```

## Kaldi Compatibility Layer

The code lives in `omniio/tools/kaldi/` and is imported as `omniio.kaldi`
(see the alias note above). It is independent of the blob machinery -- it
depends only on numpy and, for audio payloads, soundfile.

- **compression.py**: the `CompressedMatrix` codec (`CM`/`CM2`/`CM3`). Encode
  and decode formulas are float32 with a specific operation ordering; changing
  the grouping changes the last bit and breaks byte-compatibility.
- **matio.py**: object codec plus `load_ark`/`load_scp`/`load_mat`/`save_ark`/
  `save_mat` and the `LazyLoader` mapping.
- **highlevel.py**: `ReadHelper`/`WriteHelper` and `segments` support.
- **specifier.py**, **stream.py**: rspecifier/wspecifier parsing and Kaldi
  extended filenames (pipes, `-`, `.gz`).

`tests/test_kaldi.py` runs without `kaldiio`. `tests/test_kaldi_interop.py`
skips unless `kaldiio` happens to be installed, and then asserts byte-identical
output in both directions. `kaldiio` must never become a dependency: its
license forbids redistribution, which is the reason this module exists.

## OMAC Multichannel Codec

OMAC (Omniio Multichannel Audio Codec; unrelated to the cryptographic One-Key
MAC) is omniio's own lossless codec for any number of channels. The bitstream
is specified in `docs/omac.md`; the codec is a Rust crate in `rust/omac/`
(Python module `omac`, PyPI distribution `omniio-omac`), and
`omniio/modalities/audio/omac.py` is the omniio side.

- Write: `audio_write(sources, id, target_format="omac", length_mismatch=...)`.
  `sources` may be a list of paths or `(array, sr)` tuples; their channels are
  concatenated into one entry. Sources of different lengths raise unless
  `length_mismatch="truncate"` or `"pad"`; `pad` records each channel's real
  length (`valid_frames`). Rows always carry `source_frames`.
- Read: `audio_read(..., channels=[...])`. An OMAC entry reads the header and
  block index, then only the window's blocks, and decodes only the requested
  channels. Remote: two requests cold, one once the index is cached
  (`_index_cache`, keyed by URL/offset/size; local keys include mtime).
- `audio_read_remote` fetches entries up to 1 MiB whole (one request, as
  before) and the first 512 KiB (`HEAD_FETCH`) of larger ones, so large
  non-OMAC entries cost two requests. 512 KiB holds the OMAC index of entries
  up to about 4.6 h at 16 kHz; longer ones cost one more request when cold.
- Format version 2 (version 1 entries still decode). A block's channel
  payload is split into sub-blocks, each with its own predictor, and may be
  coded as the difference from a short filter of one earlier channel
  (`omac_ref_depth`, default 1: reading one channel decodes at most two;
  0 keeps every channel independent). The encoder uses a reference only where
  it estimates a saving: several percent on compact arrays (DiPCo), nothing
  on headsets.
- Default block size is chosen from the sample rate (4096 frames below
  32 kHz, 8192 above); `block_size` in the archive row is what was used.
- Float sources (float arrays, 32-bit float files) are stored bit for bit as
  float32 (`sample_format` in the row is `"float"`); pass `target_bit_depth`
  to quantize instead. An integer array's dtype is its bit depth, and with
  `target_bit_depth` it is shifted up, never reinterpreted (a narrower
  target means "the values already fit", and is range-checked).
- `omac_tags={...}` stores text tags and `omac_checksum=True` an MD5 of the
  audio (FLAC's definition) in a metadata area between the block index and
  block 0, covered by the header CRC. `omac_info(raw)` returns them,
  `omac_verify(raw)` decodes everything and checks CRCs and MD5, and
  `omac_stream(fetch, size, chunk_frames)` iterates an entry in bounded
  memory. Reads check the header CRC whenever the header is in the first
  fetch.
- Stream layout (spec 3.6, `rust/omac/src/stream.rs`): `omac.StreamEncoder`
  writes an entry piece by piece (frame headers with sync codes, index as a
  trailer), `omac.StreamDecoder` reads one without seeking, `omac.recover`
  salvages a cut or damaged one, `omac.to_indexed` / `to_stream` convert
  without recoding. omniio reads stream entries (whole entry on first
  access) and `Blob.append` stores an existing `.omac` file unchanged.
  `padding=` on `omac_write` reserves room so `omac_retag` can change tags
  by rewriting only the start of the entry.
- Outside Python: the `omac` command-line tool (`rust/omac/src/bin/omac.rs`,
  feature `cli`; FLAC input through the `claxon` crate) and a C API
  (`rust/omac/include/omac.h`, `src/capi.rs`, feature `capi`). Their tests
  need the features: `cargo test --release --features cli,capi` (the C test
  links `target/<profile>/libomac.a`, so `cargo build --features capi` in
  the same profile first; set `OMAC_TEST_FLAC=/path/to/flac` to run the FLAC
  conversion test when `flac` is not on PATH).
- ARM: NEON kernels live next to the AVX2 ones (`lpc.rs`, `encode.rs`
  `lpc_residual16_neon`, `decode.rs` `lpc_neon`). To test without ARM
  hardware: `rustup target add aarch64-unknown-linux-musl`, then
  `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=/path/to/qemu-aarch64-static
  cargo test --release --target aarch64-unknown-linux-musl` (the linker is
  set to `rust-lld` in `rust/omac/.cargo/config.toml`, so no cross gcc is
  needed). `tests/golden.rs` pins the encoder's output bytes across CPUs;
  regenerate `tests/golden.txt` with `OMAC_PRINT_GOLDEN=1` only for a
  deliberate encoder change.
- `omac` is imported lazily; `tests/test_omac.py` skips without it. Build it
  with `pip install ./rust/omac` (needs a Rust toolchain >= 1.85).
- Rust tests: `cargo test --release` in `rust/omac`, and `cargo test` in
  debug, where integer overflow panics (`mutate`: corrupt input must error,
  never panic; `edge_cases`: silence, clipping, every bit depth, odd rates,
  float; `container`: tags, MD5, verify, seeking). `tests/fuzz_regressions/`
  holds inputs `cargo +nightly fuzz run decode` once crashed on.

## Dependencies

Key libraries used throughout the codebase:
- **av (PyAV)**: Video/audio codec operations, supports WebM/Opus
- **soundfile**: Audio I/O for FLAC, WAV, OGG formats
- **numpy**: Array operations for audio/video data
- **requests**: HTTP range requests for remote reading
- **zstandard**: Text compression/decompression
- **pyarrow/parquet**: Efficient metadata storage and operations
- **pretty_midi** (+ mido; optional, `omniio[midi]`): MIDI parsing/serialization; ships the TimGM6mb GM SoundFont
- **pyfluidsynth** (optional, `omniio[synth]`, needs libfluidsynth): MIDI synthesis backend
- **omac** (optional, `pip install ./rust/omac`, PyPI `omniio-omac`): the OMAC codec extension; imported lazily

## Common Implementation Notes

- Audio data is normalized to float32 in range [-1.0, 1.0] with shape (frames, channels)
- Video frames are RGB24 format with shape (frames, height, width, 3) as uint8
- WebM/Opus always uses 48kHz sample rate internally (PyAV handles resampling)
- WebM/Opus windowed reads seek 0.25 s early and anchor the decoded run on the landing *packet's* pts measured from the pts of the stream's first packet that carries output (leading packets that end at or before pts 0 are priming -- AAC in MP4 opens with one at pts -1024 -- and anchoring on those puts a window a whole codec frame early; the origin is also taken from the packet after the first, so a head packet a muxer clamped to pts 0 does not shift the window, and a seek that falls back to the start of the file -- which is what happens when a Matroska file's Cues index only its video track, leaving the audio stream unindexed -- is recognised by the packet's byte position rather than by the timestamp it comes back with, because such a seek can restamp that packet with the seek target: believing it put a window asked for at 5 s at 0.253 s on a 40 s clip muxed by ffmpeg 5.1), because the other two candidates move between builds (the head frame's pts on every build, `stream.start_time` from PyAV 17). Details, the fallbacks and the validated PyAV/ffmpeg range are in the README section "Windowed reads of WebM/Opus"; `tests/tools/sweep_pyav_webm.sh` re-validates it across wheels, and the reader warns once (`PyAVCompatibilityWarning`) on the first windowed read on a build outside `_TESTED_PYAV` / `_TESTED_LIBAVCODEC` (widen only after rerunning the sweep).
- The video reader decodes its audio track through that same machinery (`_webm_frames` / `_gather_window`, imported from `omniio/modalities/audio/read.py`); it used to keep the first `end - start` samples from wherever its seek landed, which put the audio seconds away from the requested time on WebM. The audio window is cut on the video frame grid (`start_frame / fps`), not at the raw `start_time`, so `audio_array` and `video_array` cover the same span -- `tests/test_video_audio_windows.py` asserts the landing time by cross-correlation
- Blob workers check for duplicate IDs before writing; set `overwrite=True` to skip
- Archive byte offsets use [start_byte, end_byte) convention (end is exclusive)
- Remote reads use HTTP 206 Partial Content with `Range` headers
- `pretty_midi` is an optional extra (`omniio[midi]`) imported lazily inside `omniio/modalities/midi/`, so the rest of the library works without it; the MIDI entry points raise an `ImportError` naming the extra
- `Blob.append(skip_errors=True)` reports dropped items with `SkippedItemsWarning` (`omniio/blob/blob.py`), so callers can filter or escalate exactly that event
- Run tests with `python -m pytest tests -o addopts=""` when `pytest-cov` is not installed (pyproject's addopts require it)
