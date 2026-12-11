#include "exprim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(test)                                                            \
    do {                                                                       \
        if (!(test)) {                                                         \
            fprintf(stderr, "handles_unified failed at line %d: %s\n",         \
                    __LINE__, #test);                                          \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint8_t *read_file(const char *path, size_t *out_len) {
    FILE *stream = fopen(path, "rb");
    if (!stream) return NULL;
    if (fseek(stream, 0, SEEK_END) != 0) {
        fclose(stream);
        return NULL;
    }
    long size = ftell(stream);
    if (size <= 0 || size > 64 * 1024 * 1024) {
        fclose(stream);
        return NULL;
    }
    if (fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return NULL;
    }
    uint8_t *buf = malloc((size_t)size);
    if (!buf) {
        fclose(stream);
        return NULL;
    }
    if (fread(buf, 1, (size_t)size, stream) != (size_t)size) {
        free(buf);
        fclose(stream);
        return NULL;
    }
    if (fclose(stream) != 0) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)size;
    return buf;
}

static int bytes_contain(const uint8_t *data, size_t len, const char *needle) {
    size_t nlen = strlen(needle);
    if (len < nlen) return 0;
    for (size_t i = 0; i <= len - nlen; ++i) {
        if (memcmp(data + i, needle, nlen) == 0) return 1;
    }
    return 0;
}

/* Minimal IEEE 754 binary16 -> double decoder for C-side validation. */
static double decode_f16(uint16_t bits) {
    int sign = (bits >> 15) & 1;
    int exp = (bits >> 10) & 0x1F;
    int frac = bits & 0x03FF;
    double val = 0.0;
    if (exp == 0) {
        val = ldexp((double)frac, -24);
    } else if (exp == 0x1F) {
        return frac == 0 ? (sign ? -INFINITY : INFINITY) : NAN;
    } else {
        val = ldexp((double)(1024 + frac), exp - 25);
    }
    return sign ? -val : val;
}

static int verify_png_header(const ColorPrintOwnedBytes *png,
                             uint8_t expected_bit_depth) {
    CHECK(png->data != NULL && png->len >= 33);
    CHECK(memcmp(png->data, "\x89PNG\r\n\x1a\n", 8) == 0);
    /* IHDR chunk starts at offset 8: 4-byte length (13), "IHDR", 4w, 4h, bit_depth at offset 24. */
    CHECK(memcmp(png->data + 12, "IHDR", 4) == 0);
    CHECK(png->data[24] == expected_bit_depth);
    CHECK(png->data[25] == 2); /* RGB color type */
    CHECK(bytes_contain(png->data, png->len, "iCCP"));
    return 0;
}

int main(int argc, char **argv) {
    CHECK(argc == 3);
    size_t pdf_len = 0;
    size_t icc_len = 0;
    uint8_t *pdf = read_file(argv[1], &pdf_len);
    uint8_t *press_icc = read_file(argv[2], &icc_len);
    CHECK(pdf != NULL && pdf_len > 0);
    CHECK(press_icc != NULL && icc_len > 0);

    /* 1. ABI versions */
    CHECK(color_print_abi_version() == 1u);
    CHECK(color_print_abi_minor_version() == 2u);

    /* 2. Unified document inspect & preflight match stateless v1 byte-for-byte */
    ColorPrintOwnedBytes v1_inspect = {0};
    ColorPrintOwnedBytes v1_preflight = {0};
    CHECK(color_print_inspect_v1(pdf, pdf_len, &v1_inspect) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(color_print_preflight_v1(pdf, pdf_len, NULL, 0, &v1_preflight) ==
          COLOR_PRINT_STATUS_OK);

    ColorPrintDocument *doc = NULL;
    CHECK(color_print_document_open(pdf, pdf_len, NULL, &doc) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(doc != NULL);
    CHECK(color_print_document_page_count(doc) == 1u);

    ColorPrintOwnedBytes doc_inspect = {0};
    ColorPrintOwnedBytes doc_preflight = {0};
    ColorPrintOwnedBytes sha = {0};
    CHECK(color_print_document_inspect(doc, NULL, &doc_inspect) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(doc_inspect.len == v1_inspect.len);
    CHECK(memcmp(doc_inspect.data, v1_inspect.data, doc_inspect.len) == 0);

    CHECK(color_print_document_preflight(doc, NULL, 0, NULL, &doc_preflight) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(doc_preflight.len == v1_preflight.len);
    CHECK(memcmp(doc_preflight.data, v1_preflight.data, doc_preflight.len) ==
          0);

    /* Non-empty slot rejected with status 1 and left untouched */
    uint8_t *saved_ptr = doc_preflight.data;
    size_t saved_len = doc_preflight.len;
    CHECK(color_print_document_preflight(doc, NULL, 0, NULL, &doc_preflight) ==
          COLOR_PRINT_STATUS_INVALID_ARGUMENT);
    CHECK(doc_preflight.data == saved_ptr && doc_preflight.len == saved_len);

    CHECK(color_print_document_source_sha256(doc, &sha) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(sha.len == 64);

    /* Cooperative per-call cancellation returns status 4 */
    ColorPrintCancellation *cancel = color_print_cancellation_new();
    CHECK(cancel != NULL);
    color_print_cancellation_cancel(cancel);
    ColorPrintOwnedBytes cancelled_out = {0};
    CHECK(color_print_document_inspect(doc, cancel, &cancelled_out) ==
          COLOR_PRINT_STATUS_CANCELLED);
    CHECK(cancelled_out.data == NULL && cancelled_out.len == 0);
    CHECK(color_print_document_preflight(doc, NULL, 0, cancel,
                                         &cancelled_out) ==
          COLOR_PRINT_STATUS_CANCELLED);
    CHECK(cancelled_out.data == NULL && cancelled_out.len == 0);

    /* 3. Reusable ProofSession: RGB8 PNG, RGB16 PNG, RGB_F16 buffer */
    ColorPrintProofOptions opts = {0};
    opts.struct_size = sizeof(ColorPrintProofOptions);
    opts.mode = COLOR_PRINT_PROOF_MODE_PAPER;
    opts.intent = COLOR_PRINT_PROOF_INTENT_RELATIVE;
    opts.bpc = 1u;
    opts.dpi = 72u;
    opts.format = COLOR_PRINT_PROOF_FORMAT_RGB8;

    /* Bad struct_size rejected with status 1 */
    ColorPrintProofOptions bad_opts = opts;
    bad_opts.struct_size = 4;
    ColorPrintProofSession *ps_bad = NULL;
    CHECK(color_print_proof_session_open(doc, press_icc, icc_len, NULL, 0,
                                         &bad_opts, &ps_bad) ==
          COLOR_PRINT_STATUS_INVALID_ARGUMENT);
    CHECK(ps_bad == NULL);

    ColorPrintProofSession *ps8 = NULL;
    CHECK(color_print_proof_session_open(doc, press_icc, icc_len, NULL, 0,
                                         &opts, &ps8) == COLOR_PRINT_STATUS_OK);
    opts.format = COLOR_PRINT_PROOF_FORMAT_RGB16;
    ColorPrintProofSession *ps16 = NULL;
    CHECK(color_print_proof_session_open(doc, press_icc, icc_len, NULL, 0,
                                         &opts, &ps16) ==
          COLOR_PRINT_STATUS_OK);
    opts.format = COLOR_PRINT_PROOF_FORMAT_RGB_F16;
    ColorPrintProofSession *psf16 = NULL;
    CHECK(color_print_proof_session_open(doc, press_icc, icc_len, NULL, 0,
                                         &opts, &psf16) ==
          COLOR_PRINT_STATUS_OK);

    /* 4. Load PlateSet before freeing ColorPrintDocument */
    ColorPrintBackendConfig backend = {0};
    backend.struct_size = sizeof(ColorPrintBackendConfig);
    backend.policy = COLOR_PRINT_BACKEND_NATIVE_ONLY;
    ColorPrintPlateSet *plates = NULL;
    CHECK(color_print_plate_set_load(doc, 1u, 72u, &backend, 0, NULL,
                                     &plates) == COLOR_PRINT_STATUS_OK);
    CHECK(plates != NULL);

    /* Document can now be freed while all child handles remain self-contained! */
    color_print_document_free(&doc);
    CHECK(doc == NULL);
    color_print_document_free(&doc); /* idempotent double free */

    /* RGB8 PNG */
    ColorPrintOwnedBytes png8 = {0};
    CHECK(color_print_proof_session_proof_page_png(ps8, 1u, NULL, &png8) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(verify_png_header(&png8, 8u) == 0);
    color_print_owned_bytes_free(&png8);

    /* RGB16 PNG: IHDR bit depth = 16 + iCCP chunk */
    ColorPrintOwnedBytes png16 = {0};
    CHECK(color_print_proof_session_proof_page_png(ps16, 1u, NULL, &png16) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(verify_png_header(&png16, 16u) == 0);
    color_print_owned_bytes_free(&png16);

    /* RGB_F16 PNG must return UNSUPPORTED (6) */
    ColorPrintOwnedBytes png_f16 = {0};
    CHECK(color_print_proof_session_proof_page_png(psf16, 1u, NULL, &png_f16) ==
          COLOR_PRINT_STATUS_UNSUPPORTED);
    CHECK(png_f16.data == NULL && png_f16.len == 0);

    /* RGB_F16 ProofBuffer: byte_len == w * h * 6, finite values in [0, 1], ICC & JSON */
    ColorPrintProofBuffer *buf_f16 = NULL;
    CHECK(color_print_proof_session_proof_page_buffer(psf16, 1u, NULL,
                                                      &buf_f16) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(buf_f16 != NULL);
    uint32_t w = color_print_proof_buffer_width(buf_f16);
    uint32_t h = color_print_proof_buffer_height(buf_f16);
    CHECK(w > 0 && h > 0);
    CHECK(color_print_proof_buffer_format(buf_f16) ==
          COLOR_PRINT_PROOF_FORMAT_RGB_F16);
    CHECK(color_print_proof_buffer_row_stride_bytes(buf_f16) == (size_t)w * 6u);
    size_t byte_len = color_print_proof_buffer_byte_len(buf_f16);
    CHECK(byte_len == (size_t)w * (size_t)h * 6u);

    /* Undersized pixel read returns LIMIT (3) and reports required bytes */
    uint8_t tiny[4] = {0};
    size_t written = 0;
    CHECK(color_print_proof_buffer_read_pixels(buf_f16, tiny, sizeof(tiny),
                                               &written) ==
          COLOR_PRINT_STATUS_LIMIT);
    CHECK(written == byte_len);

    uint8_t *raw = malloc(byte_len);
    CHECK(raw != NULL);
    CHECK(color_print_proof_buffer_read_pixels(buf_f16, raw, byte_len,
                                               &written) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(written == byte_len);

    for (size_t off = 0; off < byte_len; off += 2) {
        uint16_t bits = 0;
        memcpy(&bits, raw + off, sizeof(bits));
        double val = decode_f16(bits);
        CHECK(isfinite(val) && val >= 0.0 && val <= 1.0);
    }
    free(raw);

    ColorPrintOwnedBytes icc_out = {0};
    CHECK(color_print_proof_buffer_icc_profile(buf_f16, &icc_out) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(icc_out.data != NULL && icc_out.len > 128);
    color_print_owned_bytes_free(&icc_out);

    ColorPrintOwnedBytes prov_out = {0};
    CHECK(color_print_proof_buffer_provenance_json(buf_f16, &prov_out) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(bytes_contain(prov_out.data, prov_out.len, "\"rgb_f16\""));
    CHECK(bytes_contain(prov_out.data, prov_out.len, "\"display_icc_encoded\""));
    color_print_owned_bytes_free(&prov_out);

    color_print_proof_buffer_free(&buf_f16);
    CHECK(buf_f16 == NULL);
    color_print_proof_buffer_free(&buf_f16);

    /* 5. PlateSet + PlateProofSession across all 4 view modes, masks & sample_json */
    uint32_t pw = color_print_plate_set_width(plates);
    uint32_t ph = color_print_plate_set_height(plates);
    uint32_t pcount = color_print_plate_set_plate_count(plates);
    CHECK(pw > 0 && ph > 0 && pcount >= 4u);
    CHECK(color_print_plate_set_max_process_tac_units(plates) > 0u);

    ColorPrintOwnedBytes pname = {0};
    CHECK(color_print_plate_set_plate_name(plates, 0u, &pname) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(pname.len == 4u && memcmp(pname.data, "Cyan", 4u) == 0);
    color_print_owned_bytes_free(&pname);

    ColorPrintPlateProofSession *pps = NULL;
    CHECK(color_print_plate_proof_session_open(
              press_icc, icc_len, NULL, 0, COLOR_PRINT_PROOF_MODE_PAPER,
              &pps) == COLOR_PRINT_STATUS_OK);
    CHECK(pps != NULL);

    uint8_t *mask = malloc((size_t)pcount);
    CHECK(mask != NULL);
    memset(mask, 1, (size_t)pcount);
    mask[1] = 0; /* Disable Magenta */

    const uint32_t views[4] = {
        COLOR_PRINT_VIEW_PRESS_SIMULATION,
        COLOR_PRINT_VIEW_SINGLE_PLATE,
        COLOR_PRINT_VIEW_PROCESS_TAC,
        COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING,
    };
    for (size_t i = 0; i < 4; ++i) {
        ColorPrintPlateViewConfig vcfg = {0};
        vcfg.struct_size = sizeof(ColorPrintPlateViewConfig);
        vcfg.view_mode = views[i];
        vcfg.single_plate_index = 0u;
        vcfg.tac_limit_percent = 300u;
        vcfg.gamut_threshold_de00 = 2.0;

        ColorPrintProofBuffer *vbuf = NULL;
        CHECK(color_print_plate_set_render_view(
                  plates, pps, mask, (size_t)pcount, &vcfg,
                  COLOR_PRINT_PROOF_FORMAT_RGB16, NULL, &vbuf) ==
              COLOR_PRINT_STATUS_OK);
        CHECK(vbuf != NULL);
        CHECK(color_print_proof_buffer_format(vbuf) ==
              COLOR_PRINT_PROOF_FORMAT_RGB16);
        CHECK(color_print_proof_buffer_byte_len(vbuf) ==
              (size_t)pw * (size_t)ph * 6u);
        color_print_proof_buffer_free(&vbuf);
        CHECK(vbuf == NULL);
    }

    /* NULL session allowed for SINGLE_PLATE, rejected for PRESS_SIMULATION */
    {
        ColorPrintPlateViewConfig vcfg = {0};
        vcfg.struct_size = sizeof(ColorPrintPlateViewConfig);
        vcfg.view_mode = COLOR_PRINT_VIEW_SINGLE_PLATE;
        ColorPrintProofBuffer *sbuf = NULL;
        CHECK(color_print_plate_set_render_view(
                  plates, NULL, NULL, 0, &vcfg, COLOR_PRINT_PROOF_FORMAT_RGB8,
                  NULL, &sbuf) == COLOR_PRINT_STATUS_OK);
        color_print_proof_buffer_free(&sbuf);

        vcfg.view_mode = COLOR_PRINT_VIEW_PRESS_SIMULATION;
        CHECK(color_print_plate_set_render_view(
                  plates, NULL, NULL, 0, &vcfg, COLOR_PRINT_PROOF_FORMAT_RGB8,
                  NULL, &sbuf) == COLOR_PRINT_STATUS_INVALID_ARGUMENT);
        CHECK(sbuf == NULL);

        /* Cancelled render returns status 4 */
        CHECK(color_print_plate_set_render_view(
                  plates, pps, NULL, 0, &vcfg, COLOR_PRINT_PROOF_FORMAT_RGB8,
                  cancel, &sbuf) == COLOR_PRINT_STATUS_CANCELLED);
        CHECK(sbuf == NULL);
    }

    /* Cursor sampling returns PixelReadout JSON */
    ColorPrintOwnedBytes sample_json = {0};
    CHECK(color_print_plate_set_sample_json(plates, pps, mask, (size_t)pcount,
                                            10u, 14u, 300u, 2.0,
                                            &sample_json) ==
          COLOR_PRINT_STATUS_OK);
    CHECK(bytes_contain(sample_json.data, sample_json.len,
                        "\"process_cmyk_u16\""));
    CHECK(bytes_contain(sample_json.data, sample_json.len, "\"display_rgb8\""));
    color_print_owned_bytes_free(&sample_json);

    /* Cleanup + idempotent double frees */
    free(mask);
    color_print_plate_proof_session_free(&pps);
    CHECK(pps == NULL);
    color_print_plate_proof_session_free(&pps);
    color_print_plate_set_free(&plates);
    CHECK(plates == NULL);
    color_print_plate_set_free(&plates);
    color_print_proof_session_free(&ps8);
    color_print_proof_session_free(&ps16);
    color_print_proof_session_free(&psf16);
    color_print_proof_session_free(&psf16);
    color_print_cancellation_free(&cancel);
    color_print_cancellation_free(&cancel);
    color_print_owned_bytes_free(&v1_inspect);
    color_print_owned_bytes_free(&v1_preflight);
    color_print_owned_bytes_free(&doc_inspect);
    color_print_owned_bytes_free(&doc_preflight);
    color_print_owned_bytes_free(&sha);
    free(pdf);
    free(press_icc);

    puts("C ABI unified handle, Rgb16/RgbF16 and PlateProofSession checks passed");
    return 0;
}
