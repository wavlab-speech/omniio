# OMAC: omniio multichannel audio codec

Status: draft, version 2. Version 1 entries remain decodable (section 5.6).

**Name.** OMAC stands for **O**mniio **M**ultichannel **A**udio **C**odec. It is
unrelated to OMAC, the One-Key MAC (NIST CMAC) used in cryptography. Entries
start with the magic bytes `b"OMAC"`, the Rust crate and the Python module are
both `omac`, and the archive `format` column is `"omac"`.

OMAC is a lossless codec for integer PCM with any number of channels, built for
reading time windows and channel subsets of long multi-microphone recordings
out of omniio archives, locally or over HTTP range requests. The prediction and
residual coding follow FLAC; the container does not.

## 1. Goals and non-goals

Goals:

- 1 to 65535 channels, 4 to 32 bits per sample, any sample rate.
- Random access in time: finding the bytes of block `k` is arithmetic plus one
  index lookup; no bisection search, no sync-code scan.
- Random access in channels: each channel of each block is a separate,
  byte-aligned, length-prefixed payload, so a reader skips channels without
  parsing them. A payload is either self-contained or names one reference
  channel (section 5.5); with the encoder's default, reading one channel of
  16 decodes at most two.
- All channels of a block are adjacent, so a time window of every channel is
  one contiguous byte range (one HTTP request).
- Compressed size within about 1% of FLAC on speech arrays.
- Corruption is detected (CRC-32C per block and over the header).
- The reference encoder is deterministic: the same samples and settings give
  the same bytes.

Non-goals:

- Joint coding that ties every channel to every other (matrixing, KLT). The
  only inter-channel tool is the optional reference filter of section 5.5,
  which an encoder can switch off (`ref_depth = 0`). Measured against
  independent channels at the default level it saves 4.3% on DiPCo arrays
  (7 microphones each) and 0.9% on CHiME-6 Kinects, and nothing on headsets,
  close-talk microphones or the EasyCom glasses array, where the encoder
  does not use it.
- Lossy coding, 64-bit float samples.
- Structured container metadata (channel names, geometry, cue sheets,
  pictures). Free-form text tags are supported (3.5); anything richer lives
  in the archive's `metadata.parquet`.

## 2. Conventions

- Header fields are little-endian unsigned integers unless stated otherwise.
- Payloads (section 5) are bitstreams read MSB-first; signed `n`-bit fields
  are two's complement.
- `B` = `block_size`, `C` = `channels`, `NB` = `num_blocks`,
  `bps` = `bits_per_sample`.
- Offsets are relative to the first byte of the entry (the `O` of `OMAC`).
- A decoder MUST reject any field value this document does not allow,
  including non-zero reserved fields and unknown flag bits.

## 3. Entry layout

```
+-------------------------------+  0
| fixed header (40 bytes)       |
+-------------------------------+  40
| valid_frames: u64 x C         |
+-------------------------------+  40 + 8C
| block_offset: u64 x (NB + 1)  |
+-------------------------------+  40 + 8C + 8(NB + 1)
| metadata chunks (3.5; may be  |
| empty)                        |
+-------------------------------+  block_offset[0]
| block 0                       |
| block 1                       |
| ...                           |
| block NB-1                    |
+-------------------------------+  block_offset[NB] = entry size
```

### 3.1 Fixed header

| Offset | Size | Field             | Constraint                                     |
|-------:|-----:|-------------------|------------------------------------------------|
| 0      | 4    | `magic`           | `b"OMAC"`                                      |
| 4      | 2    | `version`         | `2` (or `1`, section 5.6)                      |
| 6      | 2    | `flags`           | bit 0 `PADDED` (3.2), bit 1 `STREAM` (3.6); other bits 0 |
| 8      | 2    | `channels`        | 1..65535                                       |
| 10     | 1    | `bits_per_sample` | 4..32                                          |
| 11     | 1    | `sample_format`   | 0 integer, 1 or 2 float (3.4); 0 in version 1  |
| 12     | 4    | `sample_rate`     | > 0, Hz                                        |
| 16     | 4    | `block_size`      | 16..65536 frames                               |
| 20     | 4    | `num_blocks`      | `ceil(num_frames / B)`; 0 iff `num_frames` = 0 |
| 24     | 8    | `num_frames`      | frames per channel                             |
| 32     | 4    | `header_crc`      | CRC-32C of bytes `[0, 32)` and `[40, block_offset[0])` |
| 36     | 1    | `float_exp`       | 0..149 if `sample_format` = 1, else 0 (3.4)    |
| 37     | 3    | reserved          | 0                                              |

### 3.2 Channel lengths

`valid_frames[c]` is the number of real samples in channel `c`;
`valid_frames[c] <= num_frames`. Samples past it are zero padding (section 7).
`PADDED` is set iff some `valid_frames[c] < num_frames`. Decoders return
`num_frames` frames for every channel and expose `valid_frames`.

### 3.3 Block index

`block_offset[k]` is the offset of block `k`; `block_offset[NB]` is the entry
size, so block `k` occupies `[block_offset[k], block_offset[k+1])`. Offsets
are strictly increasing. `block_offset[0]` is at least `40 + 8C + 8(NB + 1)`
(exactly that in version 1) and at most 2^26 bytes more; the bytes between
the index and block 0 are the metadata chunks of section 3.5.

Block `k` holds frames `[k*B, min((k+1)*B, num_frames))`; only the last block
may be shorter. Every quantity needed to locate a block is either in the
header or arithmetic on it, so a reader that knows `C` and `B` (they are also
written to `metadata.parquet`) can fetch exactly the index entries of a
window without reading the rest of the header.

### 3.4 Sample format

The codec proper codes integers. `sample_format` says what they stand for:

| Value | Samples                  | A coded integer `v` stands for                    |
|------:|--------------------------|---------------------------------------------------|
| 0     | integer PCM              | `v`                                               |
| 1     | 32-bit float, scaled     | the float `v * 2^-float_exp` (exact)              |
| 2     | 32-bit float, bit pattern| the float with bits `v ^ ((v >> 31) & 0x7fffffff)` |

Both float forms are lossless: decoding gives back the bits of every input
sample.

- **Scaled** covers float audio that is integer audio divided by a power of
  two, which is what reading a 16- or 24-bit file as float gives. The
  encoder uses it when one exponent `e <= 149` makes every sample
  `integer * 2^-e` with the integers in 32 bits, and no sample is negative
  zero, infinite or NaN. `bits_per_sample` is the width the integers need, so
  such an entry costs what the integer file would.
- **Bit pattern** covers everything else, NaN payloads included, with
  `bits_per_sample` = 32. The fold above (its own inverse) maps the IEEE-754
  bits to a signed integer whose order is the order of the floats, so the
  predictors still see a waveform. It compresses less well than integer
  audio: the low mantissa bits of processed float audio are close to noise.

A decoder asked for floats from an integer entry returns `v / 2^(bps-1)`;
asked for integers from a float entry it MUST refuse rather than convert.

### 3.5 Metadata chunks

The bytes `[40 + 8C + 8(NB + 1), block_offset[0])` are a sequence of chunks,
each `type: 4 bytes`, `length: u32`, then `length` bytes. They are covered by
`header_crc`. A reader that only wants audio never looks at them: blocks are
located through the index alone. Readers MUST skip chunk types they do not
know. A type appears at most once.

| Type     | Content                                                                 |
|----------|-------------------------------------------------------------------------|
| `"TAGS"` | `count: u32`, then per tag `key_len: u16, key, value_len: u32, value`; keys and values are UTF-8. Keys may repeat; order is kept. |
| `"MD5 "` | 16 bytes: the MD5 of the entry's audio (section 6).                      |
| `"PAD "` | Any bytes, written as zeros: room for the tags to grow.                  |

**Editing tags.** Tags are replaced without touching the audio. When the
new `TAGS` chunk fits in the room the old one and `PAD ` had, only the bytes
before block 0 are rewritten (with `PAD ` resized and `header_crc`
recomputed) and no offset changes. Otherwise the area changes size, every
block offset moves by the difference, and the entry is rewritten once; the
padding keeps its size so the next edit is in place. A remainder of 1 to 7
bytes cannot hold a chunk, so such an edit also rewrites.

An entry without tags or checksum has no metadata bytes and is byte-identical
to what an encoder without this section writes.

### 3.6 Stream layout

An indexed entry (3.1 to 3.5) needs its length and every block's size before
its first byte can be written. The stream layout is for writers that have
neither, such as a recorder or a pipe, and for readers that cannot seek. It
holds the same blocks, bit for bit, in a different frame:

```
+--------------------------------+  0
| fixed header (40 bytes)        |  STREAM set; num_blocks = num_frames = 0
+--------------------------------+  40
| meta_len: u32                  |
| metadata chunks (meta_len)     |  as 3.5
+--------------------------------+  44 + meta_len
| frame 0: frame header, block 0 |
| frame 1: frame header, block 1 |
| ...                            |
+--------------------------------+
| trailer                        |
+--------------------------------+
```

`header_crc` covers bytes `[0, 32)` and `[40, 44 + meta_len)`. `PADDED`
is not allowed with `STREAM`: every channel has `num_frames` frames.

**Frame header**, 14 bytes before each block:

| Offset | Size | Field    |                                                         |
|-------:|-----:|----------|---------------------------------------------------------|
| 0      | 2    | `sync`   | `FF 4D`                                                 |
| 2      | 2    | `check`  | low 16 bits of the CRC-32C of bytes `[4, 14)`           |
| 4      | 4    | `size`   | bytes of the block that follows                         |
| 8      | 4    | `number` | block number, from 0                                    |
| 12     | 2    | `frames` | frames in the block, minus 1                            |

Every block has `B` frames except the last. The block is exactly a block of
section 4, CRC first.

**Trailer**:

| Size        | Field          |                                                    |
|------------:|----------------|----------------------------------------------------|
| 4           | magic          | `"OMtr"`                                           |
| 8           | `num_frames`   |                                                    |
| 4           | `num_blocks`   | `ceil(num_frames / B)`                             |
| 8 x (NB+1)  | `block_offset` | offset of each frame header; the last is the trailer's own offset |
| 4           | `meta_len`     |                                                    |
| `meta_len`  | chunks         | as 3.5; the encoder puts `"MD5 "` here             |
| 4           | `trailer_crc`  | CRC-32C of the trailer up to here                  |
| 4           | `trailer_size` | bytes of the whole trailer                         |
| 4           | end magic      | `"OMen"`                                           |

Reading:

- **With random access**: the last 8 bytes give the trailer; from there the
  entry is read like an indexed one (block `k` is at `block_offset[k] + 14`).
- **Without**: frames are decoded as they arrive. A frame is accepted when
  its `check`, its block CRC and its `number` (not lower than expected) hold.
- **Unfinished entries** (the writer is still running, or died): there is no
  trailer. A reader walks the frames; the entry ends at the last whole one.
- **Damage**: a reader that finds something other than a valid frame where
  one should start searches forward for `sync` and accepts the first
  candidate that passes the three checks. Blocks skipped that way are known
  from `number` and are output as silence, so later audio keeps its time. A
  jump of more than 4096 blocks is treated as damage, not as a gap.

The two layouts convert into each other by moving bytes, with no recoding
(`to_indexed`, `to_stream`), and converting there and back gives the
original bytes. The stream layout costs 14 bytes per block where the indexed
one costs 8, and keeps the index as well: 0.01% (wide entries) to 0.35%
(mono at 16 kHz) larger on real audio.

A streaming encoder cannot know whether float input is scaled integers
(3.4), so float streams use the bit-pattern form.

## 4. Block layout

```
u32  block_crc              CRC-32C of the rest of the block
u32  payload_size[C]        bytes, each >= 1
     payload[0] ... payload[C-1]
```

Channel `c` starts at `4 + 4C + sum(payload_size[0:c])` from the block start,
and `4 + 4C + sum(payload_size)` equals the block's size from the index. A reader that wants a subset of
channels reads the size table and seeks; it MAY skip `block_crc` verification
when it does not read the whole block, and MUST verify it otherwise unless the
caller disabled checking.

## 5. Channel payload

One payload codes `n` samples (`n` = the block's frame count) of one channel.
It starts and ends on a byte boundary; bits after the last field up to the
boundary are zero. This section describes version 2; version 1 payloads are
in 5.6.

```
1 bit    has_ref
6 bits   wasted       0..bps-1 (5.1)
if has_ref:           reference filter (5.5)
  16 bits  ref        channel index, less than this channel's
  4 bits   ntaps-1    ntaps = 1..16
  4 bits   rprec-1    rprec = 1..15
  5 bits   rshift     0..31
  9 bits   delay      signed, -256..255 frames
  ntaps x rprec bits signed  tap[0..ntaps-1]
sub-block tree (5.4)
```

Let `w = bps - wasted`, the width of the coded values `v[0..n-1]`.

### 5.1 Wasted bits

Coded values are stored shifted right by `wasted`: it removes trailing zero
bits shared by every coded value of the payload (for example 16-bit audio in
a 24-bit file). Without a reference the samples are `x[i] = v[i] << wasted`;
with one, see 5.5.

### 5.2 Sub-blocks and prediction

The tree (5.4) cuts the payload into sub-blocks `[lo, hi)`. Each is coded as:

```
2 bits   type        0 CONSTANT, 1 VERBATIM, 2 FIXED, 3 LPC
...      type body
```

| Type     | Body                                                                              |
|----------|-----------------------------------------------------------------------------------|
| CONSTANT | `w` bits signed: the value of every sample of the sub-block                       |
| VERBATIM | `hi - lo` x `w` bits signed                                                       |
| FIXED    | 3 bits order `p` (0..4); if `lo = 0`: `w` bits signed `v[0]`; residual (5.3)      |
| LPC      | 5 bits `p-1` (`p` = 1..32); 4 bits `prec-1` (`prec` = 1..15); 5 bits `shift` (0..31); `p` x `prec` bits signed `coef[1..p]`; if `lo = 0`: `w` bits signed `v[0]`; residual (5.3) |

Prediction runs over the whole payload: indices are positions in the block,
and a sub-block's predictor reads the samples of earlier sub-blocks as
history. Only `v[0]` of the block is stored raw. For every `i` in the
sub-block except `i = 0`, `v[i] = pred(i) + r[i]` where:

| `i`              | `pred(i)`                                  |
|------------------|--------------------------------------------|
| `i = 1 < p`      | `v[0]`                                     |
| `2 <= i < p`     | `2v[i-1] - v[i-2]`                         |
| `i >= p`         | FIXED: the order-`p` polynomial predictor below; LPC: `(sum_{j=1..p} coef[j] * v[i-j]) >> shift` |

The first two rows (warm-up) apply only while `i < p`, that is, near the
start of the block; a sub-block that starts at `lo >= p` never uses them.

Fixed polynomial predictors (FLAC's):
`p=0: 0`, `p=1: v[i-1]`, `p=2: 2v[i-1] - v[i-2]`,
`p=3: 3v[i-1] - 3v[i-2] + v[i-3]`,
`p=4: 4v[i-1] - 6v[i-2] + 4v[i-3] - v[i-4]`.

Arithmetic is on 64-bit signed integers; `>>` is an arithmetic shift (floor).
For `bps <= 32`, `prec <= 15` and `p <= 32` the LPC sum fits in 51 bits.
Every reconstructed `v[i]` MUST lie in `[-2^(w-1), 2^(w-1))`; a decoder
rejects the block otherwise.

### 5.3 Residual

A sub-block of `m = hi - lo` frames has one residual per frame, except that
the first sub-block (`lo = 0`) has none for frame 0. Partitioned Rice codes:

```
4 bits   po             partition order 0..15; m must be divisible by 2^po
for each of the 2^po partitions:
  5 bits   k            Rice parameter 0..30; 31 = escape
  if escape: 6 bits  e  raw width 0..63, then each residual as e bits signed
                        (e = 0: every residual of the partition is 0)
  else:     each residual Rice-coded with parameter k
```

Partition `j` holds `m >> po` residuals, except partition 0 of the first
sub-block, which holds one fewer.

Rice code of a residual `r`: map it to `u = (r << 1) ^ (r >> 63)` (zigzag),
write `u >> k` zero bits, a one bit, then the low `k` bits of `u`.

Reading past the end of the payload is an error.

### 5.4 Sub-block tree

The payload is a binary tree written depth-first. A node covering `m` frames
at depth `d` (the root is the whole payload at depth 0):

```
if m >= 32 and d < 8:  1 bit  split
if split:  the node for the first floor(m / 2) frames, then the node for the rest
else:      one sub-block (5.2)
```

Short or deep nodes carry no split bit and are always a sub-block. Sub-blocks
let the predictor follow sound that changes within a block (speech at 16 kHz
is not stationary over 4096 frames) without making blocks, the unit of random
access and of per-block overhead, smaller.

### 5.5 Reference channel

A payload with `has_ref` codes the difference between its channel and a short
FIR filter of another channel of the same block. With `y` the decoded samples
of channel `ref` in this block (`y[j] = 0` for `j` outside `[0, n)`):

```
x[i] = (v[i] << wasted) + ((sum_{k=0..ntaps-1} tap[k] * y[i + k - floor(ntaps / 2) - delay]) >> rshift)
```

`delay` moves the filter: a positive value means this channel hears the
sound that many frames after the reference does. The taps straddle that
point, so the filter also covers fractional delays and the gain and tone
difference between two microphones. Every `x[i]` MUST lie in
`[-2^(bps-1), 2^(bps-1))`.

`ref` MUST be less than the payload's own channel index, and a chain of
references (a channel whose reference has a reference, and so on) MUST NOT be
longer than 8; a decoder rejects the block otherwise. Blocks stay independent
of each other. A reader that wants channel `c` decodes its chain first; the
reference encoder limits chains to `ref_depth` (default 1), so by default
that is one extra channel.

### 5.6 Version 1 payloads

An entry with `version = 1` has no sub-blocks and no reference channels. Its
payload is

```
2 bits   type        as in 5.2
6 bits   wasted
...      type body of a single sub-block [0, n)
```

and decodes as a version 2 payload without `has_ref` whose tree is one
sub-block. Encoders write version 2.

## 6. Integrity

- `header_crc` covers the fixed header (except the CRC itself and the four
  bytes after it), `valid_frames`, the block index and the metadata chunks.
- `block_crc` covers each block from its size table to its last byte.
- CRC-32C (Castagnoli) is used because x86 (SSE4.2) and ARMv8 compute it in
  hardware.
- **Audio MD5** (optional, chunk `"MD5 "`): the MD5 of the decoded audio of
  the whole entry, padding included. For integer entries it is FLAC's
  definition, so the value equals the one in a FLAC file of the same audio:
  the frames in order, channels interleaved, each sample as a little-endian
  two's-complement integer of `ceil(bits_per_sample / 8)` bytes. For float
  entries each sample is its four IEEE-754 bytes, little-endian.

The CRCs detect damage to the stored bytes and are checked on every read. The
MD5 is end to end: it is computed by the encoder from the samples it was
given, before coding, so comparing it after a full decode also catches an
encoder or decoder that produced the wrong samples under valid CRCs. It costs
a full decode, so it is checked on request (`verify`), not on ordinary reads.

## 7. Channels of unequal length

The encoder takes channels from one multichannel file, several files (one per
channel or group), or an array. If their lengths differ, `length_mismatch`
decides:

| Value       | Effect                                                                                                           |
|-------------|------------------------------------------------------------------------------------------------------------------|
| `"error"`   | Default. Raise `ValueError` naming every channel and its length, e.g. `S12_U05.CH1.wav: 1,234,567 frames (77.2 s)` |
| `"truncate"`| `num_frames = min` length; samples past it are dropped; `valid_frames[c] = num_frames`                           |
| `"pad"`     | `num_frames = max` length; shorter channels are zero-filled; `valid_frames[c]` = original length; `PADDED` set |

For both `"truncate"` and `"pad"` the encoder also records the original lengths
in the archive row (`source_frames`). Differing sample rates are always an
error. Differing integer bit depths are coded at the largest. Float sources
are stored as float (3.4) when every source is float; mixing float and
integer sources is an error unless a target bit depth is given, which
quantizes the float ones.

Why the default is an error: in CHiME-6 the four channels of one Kinect always
match, but different arrays of one session differ by 0.2 to 2.8 s, and by
934 s in S12. Truncating silently there would drop 15 minutes from five
arrays.

## 8. Reading

Non-normative; describes the intended reader.

- **Time window** `[t0, t1)`: frames `[f0, f1)` by rounding as audio slices do
  today; blocks `k0 = f0 // B` to `k1 = (f1 - 1) // B`; bytes
  `[block_offset[k0], block_offset[k1 + 1])`; trim the decoded frames.
- **Header and index**: the first read takes the first 512 KiB of the entry,
  which holds the fixed header, `valid_frames` and the whole block index of
  entries up to 65536 blocks (about 4.6 h at 16 kHz, 1.5 h at 48 kHz, with
  `B` = 4096). A longer index is read whole if it is at most 4 MiB (one more
  request), and otherwise only the entries `k0..k1+1` of the window are read. The header and index are cached per entry and process,
  so a cold remote read costs two requests and a warm one a single request.
- **Channel subset**: a reader decodes the requested channels and, for any
  that has a reference (5.5), its chain. When the subset is small relative to
  `C`, it MAY fetch the size tables and then coalesced runs of payloads
  (references included) instead of whole blocks; otherwise it fetches whole
  blocks and skips locally.
- **Output**: `(frames, channels)`, float32 in [-1, 1) by default, or the
  integer dtype on request, decoded straight into the output array. Float
  entries give back their float32 samples bit for bit.
- **Seeking**: sample-accurate and O(1). The block holding frame `f` is
  `f // B`, its bytes are two index entries away, and a block decodes
  without any earlier block. There is no seek table to search and no need to
  scan for sync codes, which is what FLAC seeking does.
- **Streaming reads**: a reader can play or process an entry of any length
  in bounded memory by walking the index and fetching a few blocks at a time
  (`omac_stream` in omniio). Each block is self-contained and carries its own
  CRC, so damage costs one block, not the rest of the entry.
- **Streaming writes** use the stream layout (3.6): `StreamEncoder` returns
  finished frames as samples are pushed, holding back at most a group of
  blocks (2^17 samples by default, one block if asked). omniio reads such an
  entry whole on first access, since its index is at the end; archives that
  want one-request windows convert it with `to_indexed` first.

## 9. Reference implementation

- Rust crate (`omac`), Python bindings through pyo3, wheels through maturin.
  Shipped as an optional extra (`omniio[omac]`) imported lazily, as with MIDI,
  so omniio itself stays pure Python.
- Decode parallel over (block, channel) pairs with rayon, GIL released. The
  thread count is a parameter, default 1, because a PyTorch DataLoader already
  runs one process per worker.
- Encoder (non-normative choices).
  - Analysis: a Tukey-windowed autocorrelation of the smallest sub-blocks
    (512 frames at the default level), computed in exact integer arithmetic
    on the windowed samples scaled by the sub-block's peak: to 15 bits when
    the peak fits 16 bits, and to 26 bits otherwise, as two 13-bit halves
    through the same 16-bit kernel. The wider form matters for clean
    recordings of more than 16 bits, whose noise floor lies below what 15
    bits can represent: without it, 24-bit/96 kHz microphone tracks came out
    10 to 19% larger than FLAC's.
  - Sub-block tree: a larger sub-block is estimated from the sum of its
    parts' autocorrelations, and a node is split when its children are
    estimated cheaper. Sub-blocks of up to four units are coded from those
    sums; larger ones get their own analysis. The top levels code every
    alternative instead.
  - Per sub-block: Levinson-Durbin, the best one or two orders by estimated
    size, the best fixed predictor when its estimate is within reach. The
    candidates are compared on a coarse partition plan and the full Rice
    partition search is run for the winner only. For samples of up to 16
    bits, coefficient precision is lowered where needed to keep
    `sum|coef| * 2^(w-1)` under `2^31`, so that encoder and decoder can use
    16-bit vector arithmetic.
  - Reference channel: a few blocks spread over the entry are probed first.
    Channels that want no reference in any of them skip the search
    everywhere, and the others try only the references that won. A 9-tap
    filter is fitted by least squares (after a delay search from level 7
    up); where the probe was not unanimous the choice is made on estimated
    size, coding both ways only when close.
  - Compression levels 0..8. Timed like libFLAC (in memory, no MD5), level 5
    encodes about 1.25x as fast as `flac -5` and level 6 about 1.9x as fast
    as `flac -8`, averaged over 14 real-audio sets.
- Vector code. On x86-64 the encoder and decoder use AVX2 where the CPU
  has it (detected at run time). On AArch64, where NEON is always present,
  the integer correlation kernels, the encoder's 16-bit residual loop and
  the decoder's 16-bit prediction loop have NEON versions; everything else
  is portable code that the compiler vectorizes. Every path computes the
  same integers and the same lane-wise floating-point sums, so the output
  does not depend on the CPU, the vector path or the thread count: fixed
  inputs encode to the same bytes on x86-64 and AArch64
  (`tests/golden.rs`). The NEON kernels are verified for exactness under
  emulation; their speed has not been measured on ARM hardware
  (`OMAC_NO_SIMD=1 cargo run --release --example bench_file ...` times the
  portable paths for comparison).
- Standalone files: an entry on its own is an `.omac` file (suggested media
  type `audio/x-omac`). Nothing else is added around it.
- Command-line tool (`omac`, `cargo install --path rust/omac --features cli`):
  `encode` (WAV of 8/16/24/32-bit integer or 32-bit float, or FLAC, whose
  tags are copied and whose MD5 is checked against the decoded samples and
  kept), `decode` (to WAV), `verify`, `info`, `tag` (in place when the
  padding allows; 4096 bytes are reserved by default), `convert` between the
  layouts, `recover`. With `-` it reads WAV from a pipe and writes the
  stream layout to one, or decodes a stream as it arrives.
- C API (`rust/omac/include/omac.h`, `cargo build --release --features capi`,
  static or shared library): encode, windowed and per-channel decode to
  int32 or float, info and tags, verify, retag, layout conversion, recovery,
  and the streaming encoder and decoder. Errors are codes plus a per-thread
  message; panics do not cross the boundary.
- omniio integration: `_detect_format` maps `b"OMAC"` to `omac`;
  `audio_write(..., target_format="omac", length_mismatch=..., omac_ref_depth=...)`
  accepts a list of paths; `audio_read(..., channels=[...])`. Archive rows carry
  `channels, sample_rate, bits_per_sample, block_size, num_frames,
  num_blocks`.

## 10. Testing

- Bit-exact round trip on: CHiME-6, DiPCo, AMI, EasyCom, LibriSpeech, VCTK,
  EARS, DNS5, MAESTRO, MusicNet and Slakh excerpts, random noise, silence
  (CONSTANT), full-scale square waves, 1-frame and `B±1`-frame entries,
  `bps` 4/8/16/24/32, `C` = 1, 2, 16, 300.
- Sub-blocks and reference channels: content that changes every few hundred
  frames; array-like channels (one source, per-channel delay and gain), read
  whole, in windows and as channel subsets, with one thread and several.
- Version 1 entries written by the first encoder are kept as fixtures and
  must decode to their recorded samples.
- The AVX2 and baseline encoders must produce the same bytes.
- Corrupt input must give an error, never a panic: a mutation test with CRCs
  recomputed (run in debug, where integer overflow panics), and `cargo-fuzz`.
- Edge cases (`tests/edge_cases.rs`): 16 signals (silence, DC and square
  waves at both rails, hard-clipped and full-scale sines, full-scale noise,
  impulses, clicks, wasted bits, gated bursts) at every bit depth 4..32;
  every level 0..8 on stereo versions of them; sample rates from 1 Hz to
  2^32 - 1 Hz including 11025, 22254, 37800, 44056, 47952 and the DSD rates;
  0 to `3B + 7` frames around every block and sub-block boundary; 300
  channels; and the same signals as 32-bit float with gain and above full
  scale. Each case is checked through the whole-entry decoder, a window read
  and `verify`.
- Float (`tests/container.rs`): every class of bit pattern (NaN payloads,
  infinities, negative zero, subnormals, random bits) comes back bit for bit.
- Container (`tests/container.rs`): tags and MD5 round trip; the MD5 equals
  FLAC's for the same audio (checked against `metaflac` in the Python tests);
  `verify` reports a wrong MD5 under valid CRCs; unknown chunk types are
  skipped; windows are decoded from only the bytes of their blocks.
- Stream layout (`tests/stream.rs`): entries written in pieces of random
  size decode through the trailer, through the push decoder and after
  conversion; with one group spanning the entry the result converts to the
  very bytes the indexed encoder writes; streams cut at 300 random bytes
  recover every whole block; 200 damaged streams (flipped bits, lost and
  inserted bytes, bursts of sync-like bytes) lose exactly the damaged block;
  tags are edited in place while the padding lasts.
- Portability (`tests/golden.rs`): the digests of 66 encoded entries (seven
  sample formats at every level, both float forms, a stream) are fixed in
  `tests/golden.txt`, and must come out the same with the vector kernels on
  and off. The whole suite also runs for `aarch64-unknown-linux-musl` under
  qemu-user.
- Command-line tool (`tests/cli.rs`): every WAV sample type round-trips to
  the same sample bytes through files and through pipes; FLAC input keeps
  its tags and the stored MD5 equals the one in the FLAC file; tag edits,
  layout conversion, recovery and error exits.
- C API (`tests/capi.rs`): a C99 program compiled with `-Wall -Wextra
  -Werror -pedantic` calls every function; clean under valgrind.
- Hi-res music (`~/omac_bench/hires/verify_hires.py`, not part of CI):
  public-domain 24-bit/96 kHz recordings (82 minutes of stereo piano as 31
  tracks, and a 25-minute session of 11 microphones as one entry) at every
  level, checked against the source FLAC files' own MD5.
- At scale (`~/omac_bench/scale/verify_scale.py`, not part of CI): every
  lossless entry of the OMNIIO audio archives is decoded, encoded, decoded
  again and compared, then verified against its MD5.
- Size and speed are compared with libFLAC on the same real excerpts
  (`examples/bench_file.rs`).

## 11. Open questions

- Default `B`: the Python binding picks 4096 frames below 32 kHz and 8192
  from there up. Larger blocks help music slightly and cost random-access
  granularity.
- Whether the reference delay earns its 9 bits. On CHiME-6 Kinects (up to
  10 frames between microphones) and the EasyCom glasses, searching for a
  delay saved nothing: in reverberant rooms the microphones are only
  coherent at low frequencies, which each channel's own predictor already
  covers. The reference encoder searches for one from level 7 up.
- A residual coder finer than Rice (table-driven ANS): estimated 0.2-1.6%.
- Packaging: a separate optional wheel (proposed above) versus building
  omniio itself with maturin.
