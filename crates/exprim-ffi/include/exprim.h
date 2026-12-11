#ifndef EXPRIM_H
#define EXPRIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * A buffer owned by the caller after a successful call.
 *
 * `data` is followed by `len`. A cleared slot has `data == NULL` and
 * `len == 0`; releasing a cleared slot is valid. The struct must not be
 * copied: only the original slot may be passed to
 * `color_print_owned_bytes_free`, and it must not be released concurrently.
 * The slot passed to the ABI must be non-null, correctly aligned, initialized
 * and exclusively owned by the caller for the duration of the call.
 */
typedef struct ColorPrintOwnedBytes {
    uint8_t *data;
    size_t len;
} ColorPrintOwnedBytes;

/* Status codes returned by the ABI. */
#define COLOR_PRINT_STATUS_OK 0
#define COLOR_PRINT_STATUS_INVALID_ARGUMENT 1
#define COLOR_PRINT_STATUS_DOCUMENT 2
#define COLOR_PRINT_STATUS_LIMIT 3
#define COLOR_PRINT_STATUS_CANCELLED 4
#define COLOR_PRINT_STATUS_PANIC 5
/* The document uses a feature this engine slice refuses rather than
 * mis-renders. Returned by the handle ABI instead of a generic document error;
 * the one-shot v1 entry points still report it as status 2. */
#define COLOR_PRINT_STATUS_UNSUPPORTED 6

/*
 * Returns the ABI major version, currently 1.
 */
uint32_t color_print_abi_version(void);

/*
 * Returns the ABI minor version, currently 2 (unified handle-based API plus
 * Rgb16 / RgbF16 proof buffers and PlateSet / PlateProofSession).
 */
uint32_t color_print_abi_minor_version(void);

/*
 * Preflights `pdf` (`pdf_len` bytes) against UTF-8 TOML `rules`
 * (`rules_len` bytes) and writes UTF-8 JSON into `out`.
 *
 * `pdf` must be non-null with a non-zero length. A NULL `rules` with zero
 * `rules_len` selects the bundled digital profile; a non-NULL `rules` with zero
 * `rules_len` is empty TOML and is rejected. PDF and rules lengths above the
 * configured limits return status 3.
 * On success `out` receives a JSON document with `schema_version` and
 * `report`; PDF findings are report data and do not change the status.
 *
 * Returns 0 for a completed report, 1 for invalid arguments, 2 for a
 * document or processing error (including an unsupported feature), 3 for a
 * configured resource limit, 4 for cancellation and 5 for a contained panic.
 * On failure an initially empty `out` stays empty and a non-empty `out` is left
 * untouched.
 *
 * `out` must be non-null, correctly aligned, initialized, writable and
 * exclusive, and must not overlap `pdf` or `rules`. The input memory only has
 * to stay valid for the duration of the call.
 */
int32_t color_print_preflight_v1(const uint8_t *pdf, size_t pdf_len,
                                 const uint8_t *rules, size_t rules_len,
                                 ColorPrintOwnedBytes *out);

/*
 * Inventories `pdf` (`pdf_len` bytes) and writes UTF-8 JSON into `out`.
 *
 * Ownership, status codes and output-slot rules are identical to
 * `color_print_preflight_v1`; the call simply takes no rules input, so the
 * bundled defaults always apply. `pdf` must be non-null with a non-zero length,
 * and lengths above the configured limit return status 3.
 * On success `out` receives a JSON document with `schema_version`,
 * `operation` and `report`.
 *
 * Returns 0 for a completed report, 1 for invalid arguments, 2 for a
 * document or processing error (including an unsupported feature), 3 for a
 * configured resource limit, 4 for cancellation and 5 for a contained panic.
 * On failure an initially empty `out` stays empty and a non-empty `out` is left
 * untouched.
 *
 * `out` must be non-null, correctly aligned, initialized, writable and
 * exclusive, and must not overlap `pdf`. The input memory only has to stay
 * valid for the duration of the call.
 */
int32_t color_print_inspect_v1(const uint8_t *pdf, size_t pdf_len,
                               ColorPrintOwnedBytes *out);

/*
 * Approximate soft proof of one page of `pdf`, written into `out` as a PNG.
 *
 * `pdf` (`pdf_len` bytes), `press_icc` (`press_icc_len` bytes, an ICC
 * output-class press profile) and the optional `display_icc`
 * (`display_icc_len` bytes, an ICC RGB display profile) must be readable for
 * the duration of the call. A NULL `display_icc` with zero `display_icc_len`
 * selects sRGB; a non-NULL pointer with zero length is rejected. `page` is
 * one-based and `dpi` is the proof resolution; both must be non-zero.
 * Lengths above the configured limits return status 3.
 *
 * On success `out` receives a length-delimited PNG: 8-bit RGB8 at `dpi`,
 * tagged with the ICC profile actually used for the display (the caller's, or
 * sRGB when none was supplied), and carrying text chunks that name the
 * approximation, the source, press and display profile identities, the 8-bit
 * output precision and the transform backend. The image is a preview of the
 * press appearance, not a measured result: spot inks and plate overprint are
 * not simulated.
 *
 * Returns 0 for a completed proof, 1 for invalid arguments (including a
 * zero page or dpi), 2 for a document or processing error (including an
 * unsupported feature), 3 for a configured resource limit, 4 for cancellation
 * and 5 for a contained panic. On failure an initially empty `out` stays empty
 * and a non-empty `out` is left untouched.
 *
 * `out` must be non-null, correctly aligned, initialized, writable and
 * exclusive, and must not overlap `pdf`, `press_icc` or `display_icc`.
 */
int32_t color_print_proof_v1(const uint8_t *pdf, size_t pdf_len,
                             const uint8_t *press_icc, size_t press_icc_len,
                             const uint8_t *display_icc,
                             size_t display_icc_len, uint32_t page,
                             uint32_t dpi, ColorPrintOwnedBytes *out);

/*
 * Releases a buffer produced by this library and clears both fields.
 * Passing a cleared slot is valid. A NULL pointer is ignored. `bytes` must be
 * non-null or NULL, correctly aligned, initialized, writable and exclusive,
 * and must not be released concurrently.
 */
void color_print_owned_bytes_free(ColorPrintOwnedBytes *bytes);

/*
 * Reusable native handles.
 *
 * Every handle below is an opaque, heap-allocated object with exactly one
 * owner: the pointer returned through an output parameter. The owner releases
 * it with the matching `_free` function, which takes the address of its own
 * pointer, clears it and accepts NULL. Handles are not copied; passing the same
 * handle to two owners and freeing twice is a caller error. Child handles
 * (`ColorPrintPage`, `ColorPrintProofSession`, `ColorPrintPlateSet`,
 * `ColorPrintProofBuffer`, `ColorPrintStrip`) are self-contained after
 * creation, so the document handle may be freed immediately after creating
 * them. Handles must not be used concurrently from several threads, except
 * that a cancellation handle may be cancelled from any thread while an
 * operation runs.
 *
 * Output handle parameters follow the same slot rule as ColorPrintOwnedBytes:
 * non-null, aligned, initialized to NULL, writable and exclusive. A non-NULL
 * incoming value is rejected with status 1 and left untouched.
 */
typedef struct ColorPrintCancellation ColorPrintCancellation;
typedef struct ColorPrintDocument ColorPrintDocument;
typedef struct ColorPrintPage ColorPrintPage;
typedef struct ColorPrintStrip ColorPrintStrip;
typedef struct ColorPrintProofSession ColorPrintProofSession;
typedef struct ColorPrintProofBuffer ColorPrintProofBuffer;
typedef struct ColorPrintPlateSet ColorPrintPlateSet;
typedef struct ColorPrintPlateProofSession ColorPrintPlateProofSession;

/* --- Proof & Separation Constants --- */
#define COLOR_PRINT_PROOF_MODE_PAPER 0u
#define COLOR_PRINT_PROOF_MODE_RELATIVE 1u

#define COLOR_PRINT_PROOF_INTENT_PERCEPTUAL 0u
#define COLOR_PRINT_PROOF_INTENT_RELATIVE 1u
#define COLOR_PRINT_PROOF_INTENT_SATURATION 2u
#define COLOR_PRINT_PROOF_INTENT_ABSOLUTE 3u

#define COLOR_PRINT_PROOF_FORMAT_RGB8 0u    /* 3 bytes/px, u8 per channel */
#define COLOR_PRINT_PROOF_FORMAT_RGB16 1u   /* 6 bytes/px, host-endian u16 per channel */
#define COLOR_PRINT_PROOF_FORMAT_RGB_F16 2u /* 6 bytes/px, IEEE 754 binary16 bits in u16 */

#define COLOR_PRINT_BACKEND_NATIVE_ONLY 0u
#define COLOR_PRINT_BACKEND_GHOSTSCRIPT_ONLY 1u
#define COLOR_PRINT_BACKEND_NATIVE_THEN_GHOSTSCRIPT 2u

#define COLOR_PRINT_VIEW_PRESS_SIMULATION 0u
#define COLOR_PRINT_VIEW_SINGLE_PLATE 1u
#define COLOR_PRINT_VIEW_PROCESS_TAC 2u
#define COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING 3u

/* Structs carry `struct_size = sizeof(...)` for forward-compatible ABI validation. */
typedef struct ColorPrintProofOptions {
    size_t struct_size;
    uint32_t mode;   /* COLOR_PRINT_PROOF_MODE_* */
    uint32_t intent; /* COLOR_PRINT_PROOF_INTENT_* */
    uint32_t bpc;    /* 0 = false, 1 = true */
    uint32_t dpi;    /* non-zero, <= MAX_PROOF_DPI */
    uint32_t format; /* COLOR_PRINT_PROOF_FORMAT_* */
} ColorPrintProofOptions;

typedef struct ColorPrintBackendConfig {
    size_t struct_size;
    uint32_t policy;        /* COLOR_PRINT_BACKEND_* */
    const uint8_t *gs_path; /* UTF-8 executable path (NULL/0 for NATIVE_ONLY) */
    size_t gs_path_len;
    uint64_t gs_timeout_ms; /* 0 = SDK default subprocess timeout */
} ColorPrintBackendConfig;

typedef struct ColorPrintPlateViewConfig {
    size_t struct_size;
    uint32_t view_mode;          /* COLOR_PRINT_VIEW_* */
    uint32_t single_plate_index; /* used when view_mode == SINGLE_PLATE */
    uint16_t tac_limit_percent;  /* used when view_mode == PROCESS_TAC (0 = default 300) */
    uint16_t _reserved;          /* must be 0 */
    double gamut_threshold_de00; /* used when view_mode == DISPLAY_GAMUT_WARNING */
} ColorPrintPlateViewConfig;

/*
 * Creates a shared cancellation token. Returns NULL only if allocation fails.
 * The token starts unset. Every handle that receives it keeps its own
 * reference, so the caller may free its handle at any time.
 */
ColorPrintCancellation *color_print_cancellation_new(void);

/*
 * Requests cancellation. Running operations observe it cooperatively and
 * return status 4. Passing NULL is a no-op. This is the only handle operation
 * that is safe to call concurrently with another thread's use of the token.
 */
void color_print_cancellation_cancel(ColorPrintCancellation *cancellation);

/*
 * Returns 1 when cancellation has been requested and 0 otherwise. A NULL
 * handle reports 1, so a caller that lost the handle stops rather than runs.
 */
int32_t color_print_cancellation_is_cancelled(
    const ColorPrintCancellation *cancellation);

/*
 * Releases one reference to the token and clears the caller's pointer.
 * NULL is ignored.
 */
void color_print_cancellation_free(ColorPrintCancellation **cancellation);

/*
 * Opens `pdf` (`pdf_len` bytes) as a reusable document and writes the handle
 * into `out`. The bytes are copied, so the caller's buffer only has to stay
 * valid for the duration of the call. `pdf` must be non-null with a non-zero
 * length bounded by the configured PDF limit.
 *
 * `cancellation` is NULL or a token created by
 * `color_print_cancellation_new`; the document keeps a reference to it and
 * every later operation honours it. An already-cancelled token returns
 * status 4 before the PDF is parsed.
 *
 * Returns 0 on success, 1 for invalid arguments, 2 for a document error,
 * 3 for a resource limit, 4 for cancellation, 5 for a contained panic and
 * 6 for an unsupported feature. On failure `out` stays NULL.
 */
int32_t color_print_document_open(const uint8_t *pdf, size_t pdf_len,
                                  const ColorPrintCancellation *cancellation,
                                  ColorPrintDocument **out);

/*
 * Returns the number of pages in the document, addressed from one, or 0 for
 * a NULL handle.
 */
uint32_t color_print_document_page_count(const ColorPrintDocument *document);

/*
 * Inventories the already-opened `document` and writes UTF-8 JSON into
 * `out_json` (byte-identical to `color_print_inspect_v1` without re-parsing
 * or re-hashing the PDF). Honours both the document's open-time cancellation
 * token and the optional per-call `cancellation` token.
 */
int32_t color_print_document_inspect(
    const ColorPrintDocument *document,
    const ColorPrintCancellation *cancellation,
    ColorPrintOwnedBytes *out_json);

/*
 * Preflights the already-opened `document` against UTF-8 TOML `rules`
 * (`NULL` / `0` for the bundled digital profile) and writes UTF-8 JSON into
 * `out_json` (byte-identical to `color_print_preflight_v1`). Honours both the
 * document's open-time cancellation token and the optional per-call
 * `cancellation` token.
 */
int32_t color_print_document_preflight(
    const ColorPrintDocument *document,
    const uint8_t *rules, size_t rules_len,
    const ColorPrintCancellation *cancellation,
    ColorPrintOwnedBytes *out_json);

/*
 * Writes the lowercase hexadecimal SHA-256 digest of the opened `document` as
 * UTF-8 bytes into `out_utf8`.
 */
int32_t color_print_document_source_sha256(
    const ColorPrintDocument *document,
    ColorPrintOwnedBytes *out_utf8);

/*
 * Releases a document handle and clears the caller's pointer. Child handles
 * already created from it remain valid. NULL is ignored.
 */
void color_print_document_free(ColorPrintDocument **document);

/*
 * Prepares the native plate plan for one-based `page` at `dpi` and writes the
 * page handle into `out`. `page` and `dpi` must be non-zero and the page must
 * exist. No raster is allocated: the page validates geometry and paint for
 * the whole page and renders strips on demand.
 *
 * Returns 0 on success, 1 for invalid arguments (including a page outside the
 * document), 2 for a document error, 3 for a resource limit, 4 for
 * cancellation, 5 for a contained panic and 6 for an unsupported feature.
 * On failure `out` stays NULL. The document handle is only borrowed and may be
 * freed as soon as the call returns.
 */
int32_t color_print_page_prepare(const ColorPrintDocument *document,
                                 uint32_t page, uint32_t dpi,
                                 ColorPrintPage **out);

/*
 * Output raster width in pixels, or 0 for a NULL handle.
 */
uint32_t color_print_page_width(const ColorPrintPage *page);

/*
 * Output raster height in pixels, or 0 for a NULL handle.
 */
uint32_t color_print_page_height(const ColorPrintPage *page);

/*
 * Number of ink plates: always Cyan, Magenta, Yellow, Black followed by the
 * sorted spot names. Returns 0 for a NULL handle.
 */
uint32_t color_print_page_plate_count(const ColorPrintPage *page);

/*
 * Writes the UTF-8 name of plate `index` into `out` as owned bytes, freed with
 * `color_print_owned_bytes_free`. Returns 1 when `index` is out of range.
 *
 * Returns 0 on success, 1 for invalid arguments, 2 for an output error,
 * 3 for a resource limit, 4 for cancellation, 5 for a contained panic and
 * 6 for an unsupported feature.
 */
int32_t color_print_page_plate_name(const ColorPrintPage *page, uint32_t index,
                                    ColorPrintOwnedBytes *out);

/*
 * Releases a page handle and clears the caller's pointer. Strips already
 * rendered from it remain valid. NULL is ignored.
 */
void color_print_page_free(ColorPrintPage **page);

/*
 * Renders rows [`start_row`, `start_row` + `rows`) of the prepared page and
 * writes the strip handle into `out`. `rows` must be non-zero and the row
 * range must lie inside the page. `budget` caps the strip allocation in bytes;
 * 0 selects the SDK default, and a range that cannot fit returns status 3.
 *
 * Returns 0 on success, 1 for invalid arguments (including zero rows), 2 for a
 * document error, 3 for a resource limit (including the budget), 4 for
 * cancellation, 5 for a contained panic and 6 when the requested range or a
 * page feature is unsupported. On failure `out` stays NULL.
 */
int32_t color_print_page_render_strip(const ColorPrintPage *page,
                                      uint32_t start_row, uint32_t rows,
                                      size_t budget, ColorPrintStrip **out);

/*
 * Strip width in pixels, matching the page width. 0 for a NULL handle.
 */
uint32_t color_print_strip_width(const ColorPrintStrip *strip);

/*
 * Number of rendered rows. 0 for a NULL handle.
 */
uint32_t color_print_strip_rows(const ColorPrintStrip *strip);

/*
 * Number of plates in the strip, in the same order as the page's plate names.
 * 0 for a NULL handle.
 */
uint32_t color_print_strip_plate_count(const ColorPrintStrip *strip);

/*
 * Number of 16-bit samples in one plane of the strip, i.e.
 * width * rows. Returns 0 for a NULL handle or an out-of-range plane.
 */
size_t color_print_strip_plane_len(const ColorPrintStrip *strip,
                                   uint32_t plane);

/*
 * Copies plane `plane` into the caller's buffer as `capacity` 16-bit samples.
 *
 * `written` is a non-null, aligned, exclusive slot. It receives the plane
 * length on success, and the required length when the buffer is too small, so
 * a caller can size the buffer and retry. `out` must be non-null and aligned
 * to uint16_t, and `capacity` is counted in samples, not bytes.
 *
 * Returns 0 on success, 1 for invalid arguments (NULL strip, plane or
 * `written`, or an out-of-range plane), 3 when `capacity` is too small, 5 for a
 * contained panic. The buffer must not overlap the strip.
 */
int32_t color_print_strip_read_plane(const ColorPrintStrip *strip,
                                     uint32_t plane, uint16_t *out,
                                     size_t capacity, size_t *written);

/*
 * Releases a strip handle and clears the caller's pointer. NULL is ignored.
 */
void color_print_strip_free(ColorPrintStrip **strip);

/* --- Reusable ProofSession (ICC transforms compiled once per document) --- */

/*
 * Compiles the press and appearance ICC transforms once for `document` under
 * `options` (`options->struct_size == sizeof(ColorPrintProofOptions)`).
 * `display_icc` may be NULL with `display_icc_len == 0` to select sRGB.
 * The returned session keeps the document alive after `document` is freed.
 */
int32_t color_print_proof_session_open(
    const ColorPrintDocument *document,
    const uint8_t *press_icc, size_t press_icc_len,
    const uint8_t *display_icc, size_t display_icc_len,
    const ColorPrintProofOptions *options,
    ColorPrintProofSession **out);

/*
 * Renders one-based `page` as a tagged PNG into `out_png`.
 * Supports `COLOR_PRINT_PROOF_FORMAT_RGB8` (8-bit PNG) and
 * `COLOR_PRINT_PROOF_FORMAT_RGB16` (16-bit big-endian PNG per PNG 7.2).
 * Returns status 6 (UNSUPPORTED) for `COLOR_PRINT_PROOF_FORMAT_RGB_F16`
 * because PNG has no native IEEE-754 float16 encoding.
 */
int32_t color_print_proof_session_proof_page_png(
    ColorPrintProofSession *session,
    uint32_t page,
    const ColorPrintCancellation *cancellation,
    ColorPrintOwnedBytes *out_png);

/*
 * Renders one-based `page` into an opaque `ColorPrintProofBuffer` carrying
 * raw `RGB8`, `RGB16`, or `RGB_F16` pixels, the exact display ICC profile
 * bytes, and JSON provenance.
 */
int32_t color_print_proof_session_proof_page_buffer(
    ColorPrintProofSession *session,
    uint32_t page,
    const ColorPrintCancellation *cancellation,
    ColorPrintProofBuffer **out);

/*
 * Releases a proof session handle and clears the caller's pointer. NULL is
 * ignored.
 */
void color_print_proof_session_free(ColorPrintProofSession **session);

/* --- Proof Buffer (RGB8 / RGB16 / RGB_F16 + attached ICC + provenance JSON) --- */

uint32_t color_print_proof_buffer_width(const ColorPrintProofBuffer *buf);
uint32_t color_print_proof_buffer_height(const ColorPrintProofBuffer *buf);
uint32_t color_print_proof_buffer_format(const ColorPrintProofBuffer *buf);
size_t color_print_proof_buffer_row_stride_bytes(
    const ColorPrintProofBuffer *buf);
size_t color_print_proof_buffer_byte_len(const ColorPrintProofBuffer *buf);

/*
 * Copies raw interleaved pixels in host byte order into `out` (`capacity_bytes`
 * bytes). `written` receives the byte count written on success, or the required
 * byte count on LIMIT (status 3).
 */
int32_t color_print_proof_buffer_read_pixels(
    const ColorPrintProofBuffer *buf,
    uint8_t *out, size_t capacity_bytes, size_t *written);

/*
 * Returns the exact display ICC profile bytes (caller-supplied or built-in
 * sRGB) used to encode `buf` as owned bytes.
 */
int32_t color_print_proof_buffer_icc_profile(
    const ColorPrintProofBuffer *buf,
    ColorPrintOwnedBytes *out_icc);

/*
 * Returns UTF-8 JSON provenance (document/press/display SHA-256, backend,
 * spot preview tiers when applicable, and pixel format) as owned bytes.
 */
int32_t color_print_proof_buffer_provenance_json(
    const ColorPrintProofBuffer *buf,
    ColorPrintOwnedBytes *out_json);

/*
 * Releases a proof buffer handle and clears the caller's pointer. NULL is
 * ignored.
 */
void color_print_proof_buffer_free(ColorPrintProofBuffer **buf);

/* --- PlateSet & PlateProofSession (with BackendChoice, view modes & cursor readout) --- */

/*
 * Loads separated ink plates for one-based `page` at `dpi` using `backend`
 * (`backend->struct_size == sizeof(ColorPrintBackendConfig)`). `max_pixels == 0`
 * selects the SDK default (`MAX_PLATE_PROOF_PIXELS`).
 */
int32_t color_print_plate_set_load(
    const ColorPrintDocument *document,
    uint32_t page, uint32_t dpi,
    const ColorPrintBackendConfig *backend,
    size_t max_pixels,
    const ColorPrintCancellation *cancellation,
    ColorPrintPlateSet **out);

uint32_t color_print_plate_set_width(const ColorPrintPlateSet *plates);
uint32_t color_print_plate_set_height(const ColorPrintPlateSet *plates);
uint32_t color_print_plate_set_plate_count(const ColorPrintPlateSet *plates);
uint16_t color_print_plate_set_max_process_tac_units(
    const ColorPrintPlateSet *plates);

int32_t color_print_plate_set_plate_name(
    const ColorPrintPlateSet *plates, uint32_t index,
    ColorPrintOwnedBytes *out_utf8);

void color_print_plate_set_free(ColorPrintPlateSet **plates);

/*
 * Compiles press-to-display and colorimetric Lab transforms for plate-backed
 * soft proofing. `display_icc` may be NULL with `display_icc_len == 0` for
 * sRGB. `mode` must be `COLOR_PRINT_PROOF_MODE_PAPER` or
 * `COLOR_PRINT_PROOF_MODE_RELATIVE`.
 */
int32_t color_print_plate_proof_session_open(
    const uint8_t *press_icc, size_t press_icc_len,
    const uint8_t *display_icc, size_t display_icc_len,
    uint32_t mode,
    ColorPrintPlateProofSession **out);

/*
 * Attaches an operator-supplied ICC `ncl2` named-color spot library (Tier 2)
 * to `session`. Earlier attached libraries take precedence on name collisions.
 */
int32_t color_print_plate_proof_session_add_named_color_icc(
    ColorPrintPlateProofSession *session,
    const uint8_t *icc, size_t icc_len);

void color_print_plate_proof_session_free(
    ColorPrintPlateProofSession **session);

/*
 * Renders `plates` under `view` (`view->struct_size ==
 * sizeof(ColorPrintPlateViewConfig)`) and `proof_format`
 * (`COLOR_PRINT_PROOF_FORMAT_*`) into a `ColorPrintProofBuffer`.
 *
 * `session` may be NULL for `SINGLE_PLATE` and `PROCESS_TAC` views (mirroring
 * `render_plate_without_press`). `plate_mask` may be NULL with
 * `plate_mask_len == 0` to enable all plates; otherwise `plate_mask_len` must
 * equal `color_print_plate_set_plate_count(plates)`.
 */
int32_t color_print_plate_set_render_view(
    const ColorPrintPlateSet *plates,
    const ColorPrintPlateProofSession *session,
    const uint8_t *plate_mask, size_t plate_mask_len,
    const ColorPrintPlateViewConfig *view,
    uint32_t proof_format,
    const ColorPrintCancellation *cancellation,
    ColorPrintProofBuffer **out);

/*
 * Samples raw ink coverage, process TAC, and optional press/display
 * colorimetric readouts at pixel `(x, y)` and writes UTF-8 JSON serialized
 * `PixelReadout` into `out_json`. `session` may be NULL for raw plate readout
 * without ICC transforms; `tac_limit_percent == 0` uses default 300.
 */
int32_t color_print_plate_set_sample_json(
    const ColorPrintPlateSet *plates,
    const ColorPrintPlateProofSession *session,
    const uint8_t *plate_mask, size_t plate_mask_len,
    uint32_t x, uint32_t y,
    uint16_t tac_limit_percent,
    double gamut_threshold_de00,
    ColorPrintOwnedBytes *out_json);

#ifdef __cplusplus
}
#endif

#endif /* EXPRIM_H */
