/* Exercises every function of omac.h. Exits 0 and prints "ok" on success. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "omac.h"

#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "%s:%d: CHECK(%s) failed: %s\n", __FILE__, __LINE__, #cond, omac_last_error()); \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

enum { FRAMES = 50000, CH = 3 };

int main(void) {
    CHECK(strlen(omac_version()) > 0);
    int32_t *x = malloc(sizeof(int32_t) * FRAMES * CH);
    int32_t y = 0;
    uint32_t s = 12345;
    for (int i = 0; i < FRAMES * CH; i++) {
        s = s * 1664525u + 1013904223u;
        if (i % CH == 0) y += (int32_t)(s >> 22) - 512;
        if (y > 30000) y = 30000;
        if (y < -30000) y = -30000;
        x[i] = y / (1 + i % CH) + (int32_t)((s >> 8) & 7) - 3;
    }

    /* Encode with tags, checksum and padding. */
    const char *tags[] = {"TITLE", "from C \xe2\x9c\x93", "ARTIST", "nobody"};
    omac_options opt;
    omac_options_default(&opt);
    CHECK(opt.level == 5 && opt.ref_depth == 1);
    opt.md5 = 1;
    opt.padding = 200;
    opt.block_size = 1024;
    opt.tags = tags;
    opt.tag_count = 2;
    omac_buffer enc = {0};
    CHECK(omac_encode_i32(x, FRAMES, CH, 16000, 16, &opt, &enc) == OMAC_OK);
    CHECK(enc.len > 0 && enc.len < sizeof(int16_t) * FRAMES * CH);

    omac_info info;
    CHECK(omac_read_info(enc.data, enc.len, &info) == OMAC_OK);
    CHECK(info.channels == CH && info.num_frames == FRAMES && info.sample_rate == 16000);
    CHECK(info.bits_per_sample == 16 && info.sample_format == OMAC_FORMAT_INT && !info.is_stream);
    CHECK(info.has_md5 && info.tag_count == 2 && info.block_size == 1024);
    const char *k, *v;
    CHECK(omac_tag(enc.data, enc.len, 0, &k, &v) == OMAC_OK && !strcmp(k, "TITLE") && !strcmp(v, tags[1]));
    CHECK(omac_tag(enc.data, enc.len, 1, &k, &v) == OMAC_OK && !strcmp(k, "ARTIST"));
    CHECK(omac_tag(enc.data, enc.len, 2, &k, &v) == OMAC_ERR_INVALID);
    CHECK(omac_verify(enc.data, enc.len, 2) == OMAC_OK);

    /* Whole entry, then a window of two channels in another order. */
    int32_t *out = malloc(sizeof(int32_t) * FRAMES * CH);
    CHECK(omac_decode_i32(enc.data, enc.len, 0, FRAMES, NULL, 0, 1, out) == OMAC_OK);
    CHECK(!memcmp(out, x, sizeof(int32_t) * FRAMES * CH));
    uint32_t sel[] = {2, 0};
    CHECK(omac_decode_i32(enc.data, enc.len, 1234, 40001, sel, 2, 2, out) == OMAC_OK);
    for (int f = 1234; f < 40001; f++) {
        CHECK(out[(f - 1234) * 2] == x[f * CH + 2] && out[(f - 1234) * 2 + 1] == x[f * CH]);
    }
    float *fout = malloc(sizeof(float) * FRAMES * CH);
    CHECK(omac_decode_f32(enc.data, enc.len, 10, 20, NULL, 0, 1, fout) == OMAC_OK);
    CHECK(fout[0] == (float)x[10 * CH] / 32768.0f);
    CHECK(omac_decode_i32(enc.data, enc.len, 10, FRAMES + 1, NULL, 0, 1, out) == OMAC_ERR_INVALID);
    CHECK(strlen(omac_last_error()) > 0);

    /* Damage is detected, and arguments are checked. */
    enc.data[enc.len - 5] ^= 1;
    CHECK(omac_verify(enc.data, enc.len, 1) == OMAC_ERR_CORRUPT);
    enc.data[enc.len - 5] ^= 1;
    CHECK(omac_verify(enc.data, enc.len / 2, 1) != OMAC_OK);
    CHECK(omac_read_info(NULL, 10, &info) == OMAC_ERR_INVALID);
    CHECK(omac_encode_i32(x, FRAMES, 0, 16000, 16, NULL, &enc) != OMAC_OK);
    CHECK(omac_encode_i32(x, 10, CH, 16000, 8, NULL, &enc) == OMAC_ERR_INVALID); /* samples exceed 8 bits */

    /* Tags: replaced in place thanks to the padding, then outgrown. */
    const char *tags2[] = {"TITLE", "renamed", "YEAR", "2026", "GENRE", "test"};
    int in_place = -1;
    omac_buffer head = {0};
    CHECK(omac_retag(enc.data, enc.len, tags2, 3, &in_place, &head) == OMAC_OK);
    CHECK(in_place == 1 && head.len < enc.len);
    memcpy(enc.data, head.data, head.len);
    omac_buffer_free(&head);
    CHECK(omac_verify(enc.data, enc.len, 1) == OMAC_OK);
    CHECK(omac_read_info(enc.data, enc.len, &info) == OMAC_OK && info.tag_count == 3 && info.has_md5);
    char *big = malloc(5000);
    memset(big, 'z', 4999);
    big[4999] = 0;
    const char *tags3[] = {"NOTE", big};
    omac_buffer whole = {0};
    CHECK(omac_retag(enc.data, enc.len, tags3, 1, &in_place, &whole) == OMAC_OK && in_place == 0);
    CHECK(omac_verify(whole.data, whole.len, 1) == OMAC_OK);
    omac_buffer_free(&whole);
    free(big);

    /* Float, bit for bit, special values included. */
    float *fx = malloc(sizeof(float) * FRAMES);
    for (int i = 0; i < FRAMES; i++) fx[i] = sinf(i * 0.01f) * 1.5f;
    fx[5] = NAN;
    fx[6] = -0.0f;
    fx[7] = INFINITY;
    omac_buffer fenc = {0};
    CHECK(omac_encode_f32(fx, FRAMES / 2, 2, 48000, NULL, &fenc) == OMAC_OK);
    CHECK(omac_read_info(fenc.data, fenc.len, &info) == OMAC_OK && info.sample_format == OMAC_FORMAT_FLOAT);
    CHECK(omac_decode_f32(fenc.data, fenc.len, 0, FRAMES / 2, NULL, 0, 1, fout) == OMAC_OK);
    CHECK(!memcmp(fout, fx, sizeof(float) * FRAMES));
    CHECK(omac_decode_i32(fenc.data, fenc.len, 0, 10, NULL, 0, 1, out) == OMAC_ERR_INVALID);
    omac_buffer_free(&fenc);

    /* Streaming: written in pieces, read back in pieces. */
    omac_stream_encoder *se = omac_stream_encoder_new(CH, 16000, 16, 0, &opt);
    CHECK(se != NULL);
    const uint8_t *hd;
    size_t hl;
    CHECK(omac_stream_head(se, &hd, &hl) == OMAC_OK && hl > 40);
    size_t cap = 1 << 22, n = 0;
    uint8_t *stream = malloc(cap);
    memcpy(stream, hd, hl);
    n = hl;
    omac_buffer piece = {0};
    for (int f = 0; f < FRAMES; f += 777) {
        int m = FRAMES - f < 777 ? FRAMES - f : 777;
        CHECK(omac_stream_push_i32(se, x + f * CH, m, &piece) == OMAC_OK);
        CHECK(n + piece.len <= cap);
        memcpy(stream + n, piece.data, piece.len);
        n += piece.len;
        omac_buffer_free(&piece);
    }
    CHECK(omac_stream_finish(se, &piece) == OMAC_OK);
    memcpy(stream + n, piece.data, piece.len);
    n += piece.len;
    omac_buffer_free(&piece);
    CHECK(omac_stream_push_i32(se, x, 1, &piece) == OMAC_ERR_INVALID);
    omac_stream_encoder_free(se);
    CHECK(omac_read_info(stream, n, &info) == OMAC_OK && info.is_stream && info.num_frames == FRAMES && info.has_md5);
    CHECK(omac_verify(stream, n, 1) == OMAC_OK);

    omac_stream_decoder *sd = omac_stream_decoder_new();
    CHECK(omac_stream_decoder_info(sd, &info) == OMAC_ERR_INVALID);
    size_t got = 0;
    for (size_t at = 0; at < n; at += 3000) {
        size_t m = n - at < 3000 ? n - at : 3000;
        CHECK(omac_stream_decode(sd, stream + at, m, 0, &piece) == OMAC_OK);
        CHECK(got + piece.len <= sizeof(int32_t) * FRAMES * CH);
        memcpy((uint8_t *)out + got, piece.data, piece.len);
        got += piece.len;
        omac_buffer_free(&piece);
    }
    CHECK(got == sizeof(int32_t) * FRAMES * CH && !memcmp(out, x, got));
    CHECK(omac_stream_decoder_finished(sd) && omac_stream_decoder_lost_blocks(sd) == 0);
    CHECK(omac_stream_decoder_info(sd, &info) == OMAC_OK && info.num_frames == FRAMES && info.tag_count == 2);
    omac_stream_decoder_free(sd);

    /* Layouts convert without recoding; a cut stream is salvaged. */
    omac_buffer ix = {0}, back = {0}, rec = {0};
    CHECK(omac_to_indexed(stream, n, &ix) == OMAC_OK && omac_verify(ix.data, ix.len, 1) == OMAC_OK);
    CHECK(omac_to_stream(ix.data, ix.len, &back) == OMAC_OK && back.len == n && !memcmp(back.data, stream, n));
    uint32_t lost = 99;
    CHECK(omac_recover(stream, n / 2, &lost, &rec) == OMAC_OK && lost == 0);
    CHECK(omac_read_info(rec.data, rec.len, &info) == OMAC_OK && info.num_frames > 0 && info.num_frames < FRAMES);
    CHECK(omac_decode_i32(rec.data, rec.len, 0, info.num_frames, NULL, 0, 1, out) == OMAC_OK);
    CHECK(!memcmp(out, x, sizeof(int32_t) * info.num_frames * CH));
    omac_buffer_free(&ix);
    omac_buffer_free(&back);
    omac_buffer_free(&rec);
    omac_buffer_free(&rec); /* freeing twice is harmless */
    omac_stream_encoder_free(NULL);
    omac_stream_decoder_free(NULL);

    omac_buffer_free(&enc);
    free(stream);
    free(fx);
    free(fout);
    free(out);
    free(x);
    puts("ok");
    return 0;
}
