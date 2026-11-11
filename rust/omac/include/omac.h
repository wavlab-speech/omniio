/* OMAC: lossless multichannel audio codec. C API.
 *
 * Build the library with `cargo build --release --features capi`; link
 * target/release/libomac.a (plus -lpthread -ldl -lm) or the shared library.
 *
 * Conventions
 * - Samples are interleaved: frame 0 of every channel, then frame 1, ...
 * - Functions return OMAC_OK (0) or a negative error code; omac_last_error()
 *   then describes the failure (per thread, valid until the next call).
 * - Buffers the library returns (omac_buffer) are released with
 *   omac_buffer_free(). Everything else is owned by the caller.
 * - All functions are thread-safe; a stream encoder or decoder handle must
 *   not be used from two threads at once.
 */
#ifndef OMAC_H
#define OMAC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define OMAC_OK 0
#define OMAC_ERR_TRUNCATED (-1) /* input ended early */
#define OMAC_ERR_CORRUPT (-2)   /* a checksum or the structure is wrong */
#define OMAC_ERR_INVALID (-3)   /* an argument or a header field is out of range */

#define OMAC_FORMAT_INT 0
#define OMAC_FORMAT_FLOAT 1

typedef struct omac_buffer {
    uint8_t *data;
    size_t len;
    size_t cap; /* private */
} omac_buffer;

typedef struct omac_options {
    uint32_t block_size; /* frames per block; 0: 4096 below 32 kHz, 8192 above */
    uint32_t level;      /* 0 (fastest) .. 8 (smallest); 5 is the default */
    uint32_t threads;    /* 0 or 1: the calling thread */
    uint32_t ref_depth;  /* inter-channel prediction chain; 0 = independent channels */
    uint32_t md5;        /* nonzero: store an MD5 of the audio (as FLAC defines it) */
    uint32_t padding;    /* bytes reserved for later tag edits */
    /* Tags: tag_count pairs of NUL-terminated UTF-8 strings, key then value. */
    const char *const *tags;
    size_t tag_count;
} omac_options;

typedef struct omac_info {
    uint32_t version;
    uint32_t channels;
    uint32_t bits_per_sample;
    uint32_t sample_rate;
    uint32_t block_size;
    uint32_t num_blocks;
    uint64_t num_frames;
    uint32_t sample_format; /* OMAC_FORMAT_INT or OMAC_FORMAT_FLOAT */
    uint32_t is_stream;     /* stream layout (written piece by piece) */
    uint32_t has_md5;
    uint8_t md5[16];
    uint32_t tag_count;
} omac_info;

/* Library version, e.g. "0.1.0". */
const char *omac_version(void);
/* The last error on this thread, or "". */
const char *omac_last_error(void);
/* Fill `opt` with the defaults (level 5, one thread, ref_depth 1). */
void omac_options_default(omac_options *opt);
void omac_buffer_free(omac_buffer *buf);

/* Encode `frames` frames of integer samples of `bits_per_sample` bits.
 * `opt` may be NULL. */
int omac_encode_i32(const int32_t *samples, uint64_t frames, uint32_t channels, uint32_t sample_rate,
                    uint32_t bits_per_sample, const omac_options *opt, omac_buffer *out);
/* Encode 32-bit float samples, bit for bit. */
int omac_encode_f32(const float *samples, uint64_t frames, uint32_t channels, uint32_t sample_rate,
                    const omac_options *opt, omac_buffer *out);

/* Header fields of an entry. Checks the header CRC. */
int omac_read_info(const uint8_t *data, size_t len, omac_info *info);
/* Tag `index` (0 .. tag_count-1). The pointers are into a per-thread copy,
 * valid until the next omac_tag() call on this thread. */
int omac_tag(const uint8_t *data, size_t len, uint32_t index, const char **key, const char **value);

/* Decode frames [frame_lo, frame_hi) of the channels listed in `channels`
 * (NULL: all, and then `num_channels` is ignored) into `out`, which holds
 * (frame_hi - frame_lo) * channel count samples. Only the blocks of the
 * window are decoded. Block CRCs are checked.
 * _i32: the coded integers; an error for float entries.
 * _f32: float entries give their exact samples, integer entries [-1, 1). */
int omac_decode_i32(const uint8_t *data, size_t len, uint64_t frame_lo, uint64_t frame_hi,
                    const uint32_t *channels, uint32_t num_channels, uint32_t threads, int32_t *out);
int omac_decode_f32(const uint8_t *data, size_t len, uint64_t frame_lo, uint64_t frame_hi,
                    const uint32_t *channels, uint32_t num_channels, uint32_t threads, float *out);

/* Decode everything; check every CRC and, when stored, the MD5. */
int omac_verify(const uint8_t *data, size_t len, uint32_t threads);

/* Replace the tags (pairs as in omac_options). When *in_place is set on
 * return, `out` holds only the new first out->len bytes of the entry and
 * the rest is unchanged; otherwise it holds the whole rewritten entry. */
int omac_retag(const uint8_t *data, size_t len, const char *const *tags, size_t tag_count,
               int *in_place, omac_buffer *out);

/* Layout conversion without recoding, and salvage of a cut or damaged
 * stream (lost blocks become silence; *lost_blocks may be NULL). */
int omac_to_indexed(const uint8_t *data, size_t len, omac_buffer *out);
int omac_to_stream(const uint8_t *data, size_t len, omac_buffer *out);
int omac_recover(const uint8_t *data, size_t len, uint32_t *lost_blocks, omac_buffer *out);

/* ---- Streaming: write an entry without knowing its length ---- */

typedef struct omac_stream_encoder omac_stream_encoder;

/* `is_float`: samples are pushed with omac_stream_push_f32 and
 * bits_per_sample is ignored. Returns NULL on error. */
omac_stream_encoder *omac_stream_encoder_new(uint32_t channels, uint32_t sample_rate, uint32_t bits_per_sample,
                                             int is_float, const omac_options *opt);
/* The bytes that open the entry (owned by the encoder). */
int omac_stream_head(const omac_stream_encoder *enc, const uint8_t **data, size_t *len);
/* Add frames; `out` receives the bytes that are ready (possibly none). */
int omac_stream_push_i32(omac_stream_encoder *enc, const int32_t *samples, uint64_t frames, omac_buffer *out);
int omac_stream_push_f32(omac_stream_encoder *enc, const float *samples, uint64_t frames, omac_buffer *out);
/* The last bytes of the entry. The encoder accepts nothing afterwards. */
int omac_stream_finish(omac_stream_encoder *enc, omac_buffer *out);
void omac_stream_encoder_free(omac_stream_encoder *enc);

/* ---- Streaming: decode an entry as its bytes arrive ---- */

typedef struct omac_stream_decoder omac_stream_decoder;

omac_stream_decoder *omac_stream_decoder_new(void);
/* Add bytes. `out` receives the samples they completed, as int32 (or, with
 * as_float, float) in native byte order: out->len is in bytes. Damaged
 * blocks come out as silence. */
int omac_stream_decode(omac_stream_decoder *dec, const uint8_t *data, size_t len, int as_float, omac_buffer *out);
/* Stream parameters; an error until the head has arrived. num_frames is
 * the number of frames returned so far. */
int omac_stream_decoder_info(const omac_stream_decoder *dec, omac_info *info);
uint32_t omac_stream_decoder_lost_blocks(const omac_stream_decoder *dec);
int omac_stream_decoder_finished(const omac_stream_decoder *dec);
void omac_stream_decoder_free(omac_stream_decoder *dec);

#ifdef __cplusplus
}
#endif

#endif /* OMAC_H */
