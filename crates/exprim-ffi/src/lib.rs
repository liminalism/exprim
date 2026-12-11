//! C ABI for `exprim` prepress inspection, preflight, proofing, and plates.
//!
//! This is the only crate in the workspace allowed to contain `unsafe` for the
//! C ABI boundary. Every raw pointer is validated on entry, ownership of every
//! allocation handed to C is transferred directly to the caller, and every
//! panic is contained before it can cross the boundary.
//!
//! Every entry point is built from the same three pieces: [`entry`] contains
//! panics, [`output_slot`] validates the caller's output slot, and
//! [`required_input`] / [`optional_input`] validate a pointer and its length
//! before any slice is formed. Each exported routine then adds only its own
//! argument list and one `exprim` call.

use exprim::cmm::builtin;
use exprim::prepress::{
    ABI_MINOR_VERSION, ABI_VERSION, Error, InspectLimits, MAX_PDF_BYTES, MAX_RULES_BYTES,
    PreflightRequest, PrintDocument, SourceIdentity, inspect_json, preflight_json,
};
use exprim::proof::{ProofBuffer, ProofImage, ProofMode, ProofPixels, ProofRequest};
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::sync::Arc;

mod handles;

pub use handles::{
    COLOR_PRINT_BACKEND_GHOSTSCRIPT_ONLY, COLOR_PRINT_BACKEND_NATIVE_ONLY,
    COLOR_PRINT_BACKEND_NATIVE_THEN_GHOSTSCRIPT, COLOR_PRINT_PROOF_FORMAT_RGB_F16,
    COLOR_PRINT_PROOF_FORMAT_RGB8, COLOR_PRINT_PROOF_FORMAT_RGB16,
    COLOR_PRINT_PROOF_INTENT_ABSOLUTE, COLOR_PRINT_PROOF_INTENT_PERCEPTUAL,
    COLOR_PRINT_PROOF_INTENT_RELATIVE, COLOR_PRINT_PROOF_INTENT_SATURATION,
    COLOR_PRINT_PROOF_MODE_PAPER, COLOR_PRINT_PROOF_MODE_RELATIVE,
    COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING, COLOR_PRINT_VIEW_PRESS_SIMULATION,
    COLOR_PRINT_VIEW_PROCESS_TAC, COLOR_PRINT_VIEW_SINGLE_PLATE, ColorPrintBackendConfig,
    ColorPrintCancellation, ColorPrintDocument, ColorPrintPage, ColorPrintPlateProofSession,
    ColorPrintPlateSet, ColorPrintPlateViewConfig, ColorPrintProofBuffer, ColorPrintProofOptions,
    ColorPrintProofSession, ColorPrintStrip, color_print_cancellation_cancel,
    color_print_cancellation_free, color_print_cancellation_is_cancelled,
    color_print_cancellation_new, color_print_document_free, color_print_document_inspect,
    color_print_document_open, color_print_document_page_count, color_print_document_preflight,
    color_print_document_source_sha256, color_print_page_free, color_print_page_height,
    color_print_page_plate_count, color_print_page_plate_name, color_print_page_prepare,
    color_print_page_render_strip, color_print_page_width,
    color_print_plate_proof_session_add_named_color_icc, color_print_plate_proof_session_free,
    color_print_plate_proof_session_open, color_print_plate_set_free, color_print_plate_set_height,
    color_print_plate_set_load, color_print_plate_set_max_process_tac_units,
    color_print_plate_set_plate_count, color_print_plate_set_plate_name,
    color_print_plate_set_render_view, color_print_plate_set_sample_json,
    color_print_plate_set_width, color_print_proof_buffer_byte_len,
    color_print_proof_buffer_format, color_print_proof_buffer_free,
    color_print_proof_buffer_height, color_print_proof_buffer_icc_profile,
    color_print_proof_buffer_provenance_json, color_print_proof_buffer_read_pixels,
    color_print_proof_buffer_row_stride_bytes, color_print_proof_buffer_width,
    color_print_proof_session_free, color_print_proof_session_open,
    color_print_proof_session_proof_page_buffer, color_print_proof_session_proof_page_png,
    color_print_strip_free, color_print_strip_plane_len, color_print_strip_plate_count,
    color_print_strip_read_plane, color_print_strip_rows, color_print_strip_width,
};

/// A buffer allocated by this library and owned by the caller until released.
///
/// `data` is followed by `len`, matching the layout declared in `exprim.h` and
/// `color_print.h`. A cleared slot has both fields null/zero.
#[repr(C)]
#[derive(Debug)]
pub struct ColorPrintOwnedBytes {
    pub data: *mut u8,
    pub len: usize,
}

/// Status codes shared with `exprim.h` / `color_print.h`.
pub(crate) const STATUS_OK: i32 = 0;
pub(crate) const STATUS_INVALID_ARGUMENT: i32 = 1;
pub(crate) const STATUS_DOCUMENT: i32 = 2;
pub(crate) const STATUS_LIMIT: i32 = 3;
pub(crate) const STATUS_CANCELLED: i32 = 4;
pub(crate) const STATUS_PANIC: i32 = 5;
/// Refusal to render an unsupported feature, used by the handle ABI.
pub(crate) const STATUS_UNSUPPORTED: i32 = 6;

/// Largest ICC profile accepted by the proof entry points.
///
/// This mirrors `exprim::icc::Limits::default().bytes`, the ceiling the ICC
/// parser enforces, so a profile accepted here is still bounded there.
pub(crate) const MAX_ICC_BYTES: usize = 64 * 1024 * 1024;

/// What a proof is, in the words the PNG carries: a preview, not a measurement.
const APPROXIMATION: &str = "Approximate soft proof from Exprim's sRGB composite. \
Spot inks and plate overprint are not simulated; this is a preview, not a measurement.";

/// Major version of the exported C ABI.
#[unsafe(no_mangle)]
pub extern "C" fn color_print_abi_version() -> u32 {
    ABI_VERSION
}

/// Minor version of the exported C ABI (2 = unified handles + Rgb16/RgbF16).
#[unsafe(no_mangle)]
pub extern "C" fn color_print_abi_minor_version() -> u32 {
    ABI_MINOR_VERSION
}

/// Preflight a PDF and write a JSON report into `out`.
///
/// # Safety
///
/// - `out` must be null or a valid, non-null, correctly aligned and initialized
///   pointer to an exclusive `ColorPrintOwnedBytes` for the whole call. It must
///   not overlap the `pdf` or `rules` input buffers.
/// - `pdf` must be non-null and point to `pdf_len` (non-zero) readable bytes for
///   the whole call.
/// - `rules` must be null with zero `rules_len`, or non-null and point to
///   `rules_len` (non-zero) readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_preflight_v1(
    pdf: *const u8,
    pdf_len: usize,
    rules: *const u8,
    rules_len: usize,
    out: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        // SAFETY: caller upholds this function's documented pointer invariants.
        status(unsafe { preflight_v1(pdf, pdf_len, rules, rules_len, out) })
    })
}

/// Inventory a PDF and write a JSON report into `out`.
///
/// The ownership, status and output-slot rules are exactly those of
/// [`color_print_preflight_v1`]; there is simply no rules input, so the
/// bundled defaults always apply.
///
/// # Safety
///
/// - `out` must be null or a valid, non-null, correctly aligned and initialized
///   pointer to an exclusive `ColorPrintOwnedBytes` for the whole call. It must
///   not overlap the `pdf` input buffer.
/// - `pdf` must be non-null and point to `pdf_len` (non-zero) readable bytes for
///   the whole call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_inspect_v1(
    pdf: *const u8,
    pdf_len: usize,
    out: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        // SAFETY: caller upholds this function's documented pointer invariants.
        status(unsafe { inspect_v1(pdf, pdf_len, out) })
    })
}

/// Approximate soft proof of one page, written into `out` as a PNG.
///
/// The PNG is 8-bit RGB8 at `dpi`, tagged with the ICC profile actually used
/// for the display (the caller's, or sRGB when `display_icc` is absent), and
/// carries text chunks naming the approximation and the source, press and
/// display profile identities.
///
/// # Safety
///
/// - `out` must be null or a valid, non-null, correctly aligned and initialized
///   pointer to an exclusive `ColorPrintOwnedBytes` for the whole call. It must
///   not overlap the `pdf`, `press_icc` or `display_icc` input buffers.
/// - `pdf` must be non-null and point to `pdf_len` (non-zero) readable bytes for
///   the whole call.
/// - `press_icc` must be non-null and point to `press_icc_len` (non-zero)
///   readable bytes for the whole call.
/// - `display_icc` must be null with zero `display_icc_len`, or non-null and
///   point to `display_icc_len` (non-zero) readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_v1(
    pdf: *const u8,
    pdf_len: usize,
    press_icc: *const u8,
    press_icc_len: usize,
    display_icc: *const u8,
    display_icc_len: usize,
    page: u32,
    dpi: u32,
    out: *mut ColorPrintOwnedBytes,
) -> i32 {
    let run = || -> Result<i32, i32> {
        // SAFETY: caller upholds documented invariants for `out`.
        let slot = unsafe { output_slot(out) }?;
        // Page and resolution are checked before any input is turned into a slice.
        let page = NonZeroU32::new(page).ok_or(STATUS_INVALID_ARGUMENT)?;
        let dpi = NonZeroU32::new(dpi).ok_or(STATUS_INVALID_ARGUMENT)?;
        // SAFETY: caller upholds documented invariants for `pdf`, `press_icc`, `display_icc`.
        let pdf = unsafe { required_input(pdf, pdf_len, MAX_PDF_BYTES) }?;
        // SAFETY: caller upholds documented invariants for `press_icc`.
        let press = unsafe { required_input(press_icc, press_icc_len, MAX_ICC_BYTES) }?;
        // SAFETY: caller upholds documented invariants for `display_icc`.
        let display = unsafe { optional_input(display_icc, display_icc_len, MAX_ICC_BYTES) }?;

        let document = PrintDocument::open(Arc::from(pdf), InspectLimits::default())
            .map_err(|error| status_of(&error))?;
        // The display profile is resolved before the request so the PNG is tagged
        // with the profile actually used, sRGB included.
        let srgb;
        let display = match display {
            Some(bytes) => bytes,
            None => {
                srgb = builtin("srgb").map_err(|_| STATUS_DOCUMENT)?;
                srgb.as_slice()
            }
        };
        let request = ProofRequest::new(press, page, dpi)
            .with_display(display)
            .with_mode(ProofMode::Paper);
        let image = document
            .proof(&request)
            .map_err(|error| status_of(&error))?;
        let png = encode_png(&image, display, document.source()).map_err(|_| STATUS_DOCUMENT)?;
        Ok(write_owned(slot, png))
    };
    entry(|| status(run()))
}

/// Release a buffer produced by this library and clear both fields.
///
/// # Safety
///
/// `bytes` must be null or a valid, non-null, correctly aligned and initialized
/// pointer to a writable, exclusive `ColorPrintOwnedBytes` that is not
/// concurrently accessed. The slot must not be copied: only the original slot
/// may be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_owned_bytes_free(bytes: *mut ColorPrintOwnedBytes) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if bytes.is_null() || !bytes.is_aligned() {
            return;
        }
        // SAFETY: the caller guarantees `bytes` is valid, aligned, initialized,
        // writable and exclusive.
        let slot = unsafe { &mut *bytes };
        if slot.data.is_null() {
            // A cleared slot is valid to free again.
            slot.len = 0;
            return;
        }
        // Clear the caller-visible slot before the allocation is reconstructed,
        // so a contained panic can never leave it pointing at freed memory.
        let owned = std::mem::replace(
            slot,
            ColorPrintOwnedBytes {
                data: ptr::null_mut(),
                len: 0,
            },
        );
        // SAFETY: `owned.data` came from `Box::into_raw` of a boxed slice in
        // `write_owned` with exactly `owned.len`, and ownership was transferred
        // directly to this slot, so this is the unique owner.
        let buffer =
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(owned.data, owned.len)) };
        drop(buffer);
    }));
}

/// Preflight under already-validated pointers.
unsafe fn preflight_v1(
    pdf: *const u8,
    pdf_len: usize,
    rules: *const u8,
    rules_len: usize,
    out: *mut ColorPrintOwnedBytes,
) -> Result<i32, i32> {
    // SAFETY: caller guarantees `out`, `pdf`, and `rules` follow FFI entry invariants.
    let slot = unsafe { output_slot(out) }?;
    // SAFETY: caller guarantees `pdf` is valid for `pdf_len` bytes when non-null.
    let pdf = unsafe { required_input(pdf, pdf_len, MAX_PDF_BYTES) }?;
    // SAFETY: caller guarantees `rules` is null or valid for `rules_len` bytes.
    let rules = unsafe { optional_input(rules, rules_len, MAX_RULES_BYTES) }?;
    let mut request = PreflightRequest::new(pdf);
    if let Some(rules) = rules {
        request = request.with_rules(rules);
    }
    Ok(match preflight_json(&request) {
        Ok(json) => write_owned(slot, json),
        Err(error) => status_of(&error),
    })
}

/// Inventory under already-validated pointers.
unsafe fn inspect_v1(
    pdf: *const u8,
    pdf_len: usize,
    out: *mut ColorPrintOwnedBytes,
) -> Result<i32, i32> {
    // SAFETY: caller guarantees `out` and `pdf` follow FFI entry invariants.
    let slot = unsafe { output_slot(out) }?;
    // SAFETY: caller guarantees `pdf` is valid for `pdf_len` bytes when non-null.
    let pdf = unsafe { required_input(pdf, pdf_len, MAX_PDF_BYTES) }?;
    Ok(match inspect_json(pdf) {
        Ok(json) => write_owned(slot, json),
        Err(error) => status_of(&error),
    })
}

/// Contain a panic so it can never cross the C boundary.
pub(crate) fn entry(body: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(body)).unwrap_or(STATUS_PANIC)
}

/// Collapse an inner outcome to the C status: a completed call or its failure.
fn status(outcome: Result<i32, i32>) -> i32 {
    match outcome {
        Ok(status) | Err(status) => status,
    }
}

/// Validate the caller's output slot and hand back exclusive access to it.
///
/// A slot that already holds bytes is rejected without touching its contents.
///
/// # Safety
///
/// `out` must be null or a valid, aligned, initialized and writable pointer to
/// an exclusive `ColorPrintOwnedBytes` for the lifetime of the returned borrow.
pub(crate) unsafe fn output_slot<'a>(
    out: *mut ColorPrintOwnedBytes,
) -> Result<&'a mut ColorPrintOwnedBytes, i32> {
    if out.is_null() || !out.is_aligned() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `out` is non-null, aligned, initialized, writable and exclusive.
    let slot = unsafe { &mut *out };
    if !slot.data.is_null() || slot.len != 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    Ok(slot)
}

/// Validate a mandatory input pointer and length, then borrow the bytes.
///
/// The null, zero-length and length-cap checks all run before the slice exists.
///
/// # Safety
///
/// `pointer` must be non-null and point to `len` readable bytes that stay valid
/// for the lifetime of the returned borrow, and must not alias any output slot.
pub(crate) unsafe fn required_input<'a>(
    pointer: *const u8,
    len: usize,
    max: usize,
) -> Result<&'a [u8], i32> {
    if pointer.is_null() || len == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    if len > max {
        return Err(STATUS_LIMIT);
    }
    // SAFETY: the pointer is non-null, the length is non-zero and bounded, and
    // the caller guarantees that many readable bytes for this borrow.
    Ok(unsafe { std::slice::from_raw_parts(pointer, len) })
}

/// Validate an optional input pointer and length, then borrow the bytes.
///
/// Null with zero length means absent. A non-null pointer with zero length is
/// rejected, matching the rules input: it would be an empty document rather
/// than "use the default".
///
/// # Safety
///
/// `pointer` must be null, or point to `len` readable bytes that stay valid for
/// the lifetime of the returned borrow, and must not alias any output slot.
pub(crate) unsafe fn optional_input<'a>(
    pointer: *const u8,
    len: usize,
    max: usize,
) -> Result<Option<&'a [u8]>, i32> {
    if pointer.is_null() {
        return if len == 0 {
            Ok(None)
        } else {
            Err(STATUS_INVALID_ARGUMENT)
        };
    }
    if len == 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    if len > max {
        return Err(STATUS_LIMIT);
    }
    // SAFETY: the pointer is non-null, the length is non-zero and bounded, and
    // the caller guarantees that many readable bytes for this borrow.
    Ok(Some(unsafe { std::slice::from_raw_parts(pointer, len) }))
}

/// Hand an owned buffer to the caller through `slot`.
pub(crate) fn write_owned(slot: &mut ColorPrintOwnedBytes, payload: Vec<u8>) -> i32 {
    let len = payload.len();
    if len == 0 {
        return STATUS_DOCUMENT;
    }
    let data = Box::into_raw(payload.into_boxed_slice()) as *mut u8;
    slot.data = data;
    slot.len = len;
    STATUS_OK
}

/// Encode an RGB8 `ProofImage` as a PNG tagged with its display profile and limits.
fn encode_png(
    image: &ProofImage,
    display: &[u8],
    source: &SourceIdentity,
) -> Result<Vec<u8>, png::EncodingError> {
    encode_png_inner(
        image.width,
        image.height,
        png::BitDepth::Eight,
        &image.rgb8,
        display,
        source,
        image.page,
        &image.press_sha256,
        &image.display_sha256,
        &image.backend,
        image.mode,
        format!(
            "8-bit RGB8 display samples at {} dpi, {}x{} px. Colour transforms are 16-bit and rounded to 8-bit output.",
            image.dpi, image.width, image.height
        ),
    )
}

/// Encode an `Rgb8` or `Rgb16` [`ProofBuffer`] as a tagged PNG.
///
/// Returns `Err(STATUS_UNSUPPORTED)` for [`ProofPixels::RgbF16`] because PNG
/// has no native IEEE-754 binary16 encoding.
pub(crate) fn encode_proof_buffer_png(buffer: &ProofBuffer) -> Result<Vec<u8>, i32> {
    let prov = &buffer.provenance;
    match &buffer.pixels {
        ProofPixels::Rgb8(rgb8) => encode_png_inner(
            buffer.width,
            buffer.height,
            png::BitDepth::Eight,
            rgb8,
            &buffer.display_icc,
            &prov.document,
            prov.page,
            &prov.press_sha256,
            &prov.display_sha256,
            &prov.backend,
            prov.mode,
            format!(
                "8-bit RGB8 display samples at {} dpi, {}x{} px. Colour transforms are 16-bit and rounded to 8-bit output.",
                prov.dpi, buffer.width, buffer.height
            ),
        )
        .map_err(|_| STATUS_DOCUMENT),
        ProofPixels::Rgb16(_) => {
            let be_bytes = buffer
                .pixels
                .to_rgb16_be_bytes()
                .ok_or(STATUS_DOCUMENT)?;
            encode_png_inner(
                buffer.width,
                buffer.height,
                png::BitDepth::Sixteen,
                &be_bytes,
                &buffer.display_icc,
                &prov.document,
                prov.page,
                &prov.press_sha256,
                &prov.display_sha256,
                &prov.backend,
                prov.mode,
                format!(
                    "16-bit RGB16 display samples at {} dpi, {}x{} px. Full 16-bit colour transform precision preserved (PNG big-endian 16-bit RGB).",
                    prov.dpi, buffer.width, buffer.height
                ),
            )
            .map_err(|_| STATUS_DOCUMENT)
        }
        ProofPixels::RgbF16(_) => Err(STATUS_UNSUPPORTED),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_png_inner(
    width: u32,
    height: u32,
    bit_depth: png::BitDepth,
    image_data: &[u8],
    display: &[u8],
    source: &SourceIdentity,
    page: u32,
    press_sha256: &str,
    display_sha256: &str,
    backend: &str,
    mode: ProofMode,
    precision_note: String,
) -> Result<Vec<u8>, png::EncodingError> {
    let mut info = png::Info::with_size(width, height);
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = bit_depth;
    info.icc_profile = Some(Cow::Borrowed(display));
    let mut buffer = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut buffer, info)?;
    for (keyword, text) in [
        ("Description", APPROXIMATION.to_owned()),
        ("Precision", precision_note),
        (
            "Source",
            format!(
                "PDF sha256 {} ({} bytes), page {}",
                source.sha256, source.bytes, page
            ),
        ),
        ("PressICC", format!("sha256 {press_sha256}")),
        ("DisplayICC", format!("sha256 {display_sha256}")),
        ("Backend", format!("{backend} ({} mode)", mode_name(mode))),
    ] {
        encoder.add_text_chunk(keyword.to_owned(), text)?;
    }
    let mut writer = encoder.write_header()?;
    writer.write_image_data(image_data)?;
    writer.finish()?;
    Ok(buffer)
}

/// The proof mode as the PNG text records it.
fn mode_name(mode: ProofMode) -> &'static str {
    match mode {
        ProofMode::Paper => "paper",
        ProofMode::Relative => "relative",
    }
}

pub(crate) fn status_of(error: &Error) -> i32 {
    match error {
        Error::InvalidArgument(_) => STATUS_INVALID_ARGUMENT,
        Error::Document(_) | Error::Encoding(_) => STATUS_DOCUMENT,
        Error::Limit(_) => STATUS_LIMIT,
        Error::Cancelled => STATUS_CANCELLED,
        // Unsupported features are a refusal to render: the handle ABI reports
        // them with their own status so a caller can tell them from a document
        // error. The one-shot v1 entry points keep collapsing them into 2 so
        // their published status set does not change.
        Error::Unsupported(_) => STATUS_DOCUMENT,
    }
}
