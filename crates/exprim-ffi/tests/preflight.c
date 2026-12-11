#include "color_print.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { fprintf(stderr, "failed at line %d: %s\n", __LINE__, #test); return 1; } } while (0)

static int bytes_contain(const ColorPrintOwnedBytes *bytes, const char *text) {
    size_t count = strlen(text);
    if (bytes->len < count) return 0;
    for (size_t offset = 0; offset <= bytes->len - count; ++offset) {
        if (memcmp(bytes->data + offset, text, count) == 0) return 1;
    }
    return 0;
}

static int handle_checks(const uint8_t *pdf, size_t size);

int main(int argc, char **argv) {
    CHECK(argc == 2 || argc == 4);
    FILE *stream = fopen(argv[1], "rb");
    CHECK(stream != NULL);
    CHECK(fseek(stream, 0, SEEK_END) == 0);
    long size = ftell(stream);
    CHECK(size > 0 && size < 1024 * 1024);
    CHECK(fseek(stream, 0, SEEK_SET) == 0);
    uint8_t *pdf = malloc((size_t)size);
    CHECK(pdf != NULL);
    CHECK(fread(pdf, 1, (size_t)size, stream) == (size_t)size);
    CHECK(fclose(stream) == 0);

    if (argc == 4 && strcmp(argv[2], "--dump-preflight") == 0) {
        ColorPrintOwnedBytes dumped = {0};
        CHECK(color_print_preflight_v1(pdf, (size_t)size, NULL, 0, &dumped) == 0);
        CHECK(dumped.data != NULL && dumped.len > 2);
        FILE *json = fopen(argv[3], "wb");
        CHECK(json != NULL && fwrite(dumped.data, 1, dumped.len, json) == dumped.len);
        CHECK(fclose(json) == 0);
        color_print_owned_bytes_free(&dumped);
        CHECK(dumped.data == NULL && dumped.len == 0);
        free(pdf);
        return 0;
    }

    CHECK(color_print_abi_version() == 1);
    ColorPrintOwnedBytes result = {0};
    CHECK(color_print_preflight_v1(NULL, 1, NULL, 0, &result) == 1);
    CHECK(result.data == NULL && result.len == 0);
    CHECK(color_print_preflight_v1(pdf, (size_t)size, NULL, 0, NULL) == 1);
    CHECK(color_print_preflight_v1((const uint8_t *)"not a PDF", 9, NULL, 0, &result) == 2);
    CHECK(result.data == NULL && result.len == 0);
    CHECK(color_print_preflight_v1(pdf, (size_t)size, (const uint8_t *)"invalid toml =", 14, &result) == 1);
    CHECK(result.data == NULL && result.len == 0);
    CHECK(color_print_preflight_v1(pdf, (size_t)size, NULL, 1, &result) == 1);
    CHECK(color_print_preflight_v1(pdf, (size_t)size, (const uint8_t *)"", 0, &result) == 1);
    uint8_t *oversized_rules = calloc(65537, 1);
    CHECK(oversized_rules != NULL);
    CHECK(color_print_preflight_v1(pdf, (size_t)size, oversized_rules, 65537, &result) == 3);
    free(oversized_rules);
    CHECK(result.data == NULL && result.len == 0);

    CHECK(color_print_preflight_v1(pdf, (size_t)size, NULL, 0, &result) == 0);
    CHECK(result.data != NULL && result.len > 2);
    CHECK(bytes_contain(&result, "\"schema_version\"") && bytes_contain(&result, "\"report\""));
    CHECK(bytes_contain(&result, "\"findings\""));
    uint8_t *saved = result.data;
    size_t saved_len = result.len;
    CHECK(color_print_preflight_v1(pdf, (size_t)size, NULL, 0, &result) == 1);
    CHECK(result.data == saved && result.len == saved_len);

    color_print_owned_bytes_free(&result);
    CHECK(result.data == NULL && result.len == 0);
    color_print_owned_bytes_free(&result);
    CHECK(result.data == NULL && result.len == 0);
    CHECK(color_print_inspect_v1(NULL, 1, &result) == 1);
    CHECK(color_print_inspect_v1(pdf, (size_t)size, &result) == 0);
    CHECK(bytes_contain(&result, "\"spot_colorants\""));
    CHECK(bytes_contain(&result, "\"inspect\""));
    CHECK(color_print_inspect_v1(pdf, (size_t)size, &result) == 1);
    color_print_owned_bytes_free(&result);
    CHECK(color_print_proof_v1(pdf, (size_t)size, NULL, 0, NULL, 0, 1, 72, &result) == 1);
    if (argc == 4) {
        FILE *profile = fopen(argv[2], "rb");
        CHECK(profile != NULL && fseek(profile, 0, SEEK_END) == 0);
        long len = ftell(profile);
        CHECK(len > 0 && len <= 64 * 1024 * 1024 && fseek(profile, 0, SEEK_SET) == 0);
        uint8_t *icc = malloc((size_t)len);
        CHECK(icc != NULL && fread(icc, 1, (size_t)len, profile) == (size_t)len);
        CHECK(fclose(profile) == 0);
        CHECK(color_print_proof_v1(pdf, (size_t)size, icc, (size_t)len, NULL, 0, 0, 72, &result) == 1);
        CHECK(color_print_proof_v1(pdf, (size_t)size, icc, (size_t)len, NULL, 0, 1, 72, &result) == 0);
        CHECK(result.len >= 33 && memcmp(result.data, "\x89PNG\r\n\x1a\n", 8) == 0);
        FILE *png = fopen(argv[3], "wb");
        CHECK(png != NULL && fwrite(result.data, 1, result.len, png) == result.len);
        CHECK(fclose(png) == 0);
        color_print_owned_bytes_free(&result);
        free(icc);
    }
    CHECK(handle_checks(pdf, (size_t)size) == 0);
    free(pdf);
    puts("C ABI v1 preflight, ownership and handle checks passed");
    return 0;
}

/* Reusable handle coverage: ownership, cancellation and bounded strips. */
static int handle_checks(const uint8_t *pdf, size_t size) {
    ColorPrintCancellation *cancel = color_print_cancellation_new();
    CHECK(cancel != NULL);
    CHECK(color_print_cancellation_is_cancelled(cancel) == 0);
    CHECK(color_print_cancellation_is_cancelled(NULL) == 1);

    ColorPrintDocument *document = NULL;
    uint32_t pages = color_print_document_page_count(document);
    CHECK(pages == 0);
    CHECK(color_print_document_open(pdf, size, cancel, NULL) == 1);
    CHECK(color_print_document_open(NULL, 1, NULL, &document) == 1);
    CHECK(document == NULL);
    CHECK(color_print_document_open(pdf, size, cancel, &document) == 0);
    CHECK(document != NULL);
    /* A live handle in the slot is rejected rather than leaked. */
    ColorPrintDocument *again = document;
    CHECK(color_print_document_open(pdf, size, NULL, &again) == 1);
    CHECK(again == document);
    CHECK(color_print_document_page_count(document) == 1);
    CHECK(color_print_document_page_count(NULL) == 0);
    ColorPrintPage *page = NULL;
    CHECK(color_print_page_prepare(document, 0, 72, &page) == 1);
    CHECK(color_print_page_prepare(document, 1, 0, &page) == 1);
    CHECK(color_print_page_prepare(document, 2, 72, &page) == 1);
    CHECK(color_print_page_prepare(NULL, 1, 72, &page) == 1);
    CHECK(page == NULL);
    CHECK(color_print_page_prepare(document, 1, 72, &page) == 0);
    CHECK(page != NULL);
    /* The page owns what it needs, so the document can go immediately. */
    color_print_document_free(&document);
    CHECK(document == NULL);
    color_print_document_free(&document);

    CHECK(color_print_page_width(page) > 0);
    CHECK(color_print_page_height(page) > 0);
    uint32_t plates = color_print_page_plate_count(page);
    CHECK(plates >= 4);
    CHECK(color_print_page_width(NULL) == 0 && color_print_page_plate_count(NULL) == 0);

    ColorPrintOwnedBytes name = {0};
    CHECK(color_print_page_plate_name(page, plates, &name) == 1);
    CHECK(name.data == NULL && name.len == 0);
    for (uint32_t index = 0; index < plates; ++index) {
        CHECK(color_print_page_plate_name(page, index, &name) == 0);
        CHECK(name.data != NULL && name.len > 0);
        color_print_owned_bytes_free(&name);
        CHECK(name.data == NULL && name.len == 0);
    }
    CHECK(color_print_page_plate_name(page, 0, &name) == 0);
    CHECK(bytes_contain(&name, "Cyan"));
    color_print_owned_bytes_free(&name);

    ColorPrintStrip *strip = NULL;
    CHECK(color_print_page_render_strip(page, 0, 0, 0, &strip) == 1);
    CHECK(color_print_page_render_strip(NULL, 0, 1, 0, &strip) == 1);
    CHECK(strip == NULL);
    CHECK(color_print_page_render_strip(page, 0, 1, 0, &strip) == 0);
    CHECK(strip != NULL);
    CHECK(color_print_strip_width(strip) == color_print_page_width(page));
    CHECK(color_print_strip_rows(strip) == 1);
    CHECK(color_print_strip_plate_count(strip) == plates);
    CHECK(color_print_strip_width(NULL) == 0 && color_print_strip_rows(NULL) == 0);
    color_print_page_free(&page);
    CHECK(page == NULL);

    size_t len = color_print_strip_plane_len(strip, 0);
    CHECK(len == (size_t)color_print_strip_width(strip));
    CHECK(color_print_strip_plane_len(strip, plates) == 0);
    uint16_t tiny = 0;
    size_t written = 0;
    /* Undersized buffers report the required length and write nothing. */
    CHECK(color_print_strip_read_plane(strip, 0, &tiny, 1, &written) == 3);
    CHECK(written == len);
    uint16_t *plane = malloc(len * sizeof(uint16_t));
    CHECK(plane != NULL);
    CHECK(color_print_strip_read_plane(strip, 0, plane, len, &written) == 0);
    CHECK(written == len);
    CHECK(color_print_strip_read_plane(strip, 0, plane, len, NULL) == 1);
    CHECK(color_print_strip_read_plane(strip, plates, plane, len, &written) == 1);
    free(plane);
    color_print_strip_free(&strip);
    CHECK(strip == NULL);
    color_print_strip_free(&strip);

    /* Cancellation is cooperative: a set token fails new and running work. */
    color_print_cancellation_cancel(cancel);
    CHECK(color_print_cancellation_is_cancelled(cancel) == 1);
    CHECK(color_print_document_open(pdf, size, cancel, &document) == 4);
    CHECK(document == NULL);
    color_print_cancellation_cancel(NULL);
    color_print_cancellation_free(&cancel);
    CHECK(cancel == NULL);
    color_print_cancellation_free(&cancel);
    return 0;
}
