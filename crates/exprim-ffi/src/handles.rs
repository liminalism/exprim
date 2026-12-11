//! Reusable native handles for the unified C ABI.
//!
//! Each handle is a boxed Rust value whose raw pointer is the C handle. The
//! caller owns exactly one pointer and releases it with the matching `_free`,
//! which reconstructs the box and clears the caller's pointer. Documents,
//! pages, strips, proof sessions, proof buffers, plate sets, and plate proof
//! sessions are self-contained handles: child handles keep their shared
//! `Arc<PrintDocument>` alive internally without lifetime transmutation, so the
//! caller may free `ColorPrintDocument` immediately after creating them.
//!
//! Every entry point follows the same shape: contain panics with [`entry`],
//! validate the caller's output slot before touching it, and write the handle
//! only after the work has succeeded, so a failure always leaves the slot NULL.

use crate::{
    ColorPrintOwnedBytes, MAX_ICC_BYTES, STATUS_DOCUMENT, STATUS_INVALID_ARGUMENT, STATUS_LIMIT,
    STATUS_OK, STATUS_UNSUPPORTED, encode_proof_buffer_png, entry, optional_input, output_slot,
    required_input, status_of, write_owned,
};
use exprim::plates::{
    DEFAULT_TAC_LIMIT_PERCENT, MAX_PLATE_PROOF_PIXELS, NamedColorLibrary, PlateMask,
    PlateProofBuffer, PlateProofSession, PlateSet, PlateStrip, PlateViewMode, PreparedPlates,
    render_plate_without_press_buffer, sample_plates_only,
};
use exprim::prepress::{
    Cancellation, Error, InspectLimits, MAX_PDF_BYTES, MAX_RULES_BYTES, PrintDocument,
};
use exprim::proof::{
    MAX_PROOF_DPI, ProofBuffer, ProofConfig, ProofFormat, ProofIntent, ProofMode, ProofPixels,
    ProofSession,
};
use exprim::separation::{BackendChoice, DEFAULT_GS_TIMEOUT};
use std::fmt;
use std::num::{NonZeroU32, NonZeroUsize};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

/// Maximum UTF-8 byte length for a Ghostscript executable path passed over FFI.
const MAX_PATH_BYTES: usize = 32 * 1024;

/* --- Proof & Separation Constants shared with `exprim.h` / `color_print.h` --- */

pub const COLOR_PRINT_PROOF_MODE_PAPER: u32 = 0;
pub const COLOR_PRINT_PROOF_MODE_RELATIVE: u32 = 1;

pub const COLOR_PRINT_PROOF_INTENT_PERCEPTUAL: u32 = 0;
pub const COLOR_PRINT_PROOF_INTENT_RELATIVE: u32 = 1;
pub const COLOR_PRINT_PROOF_INTENT_SATURATION: u32 = 2;
pub const COLOR_PRINT_PROOF_INTENT_ABSOLUTE: u32 = 3;

pub const COLOR_PRINT_PROOF_FORMAT_RGB8: u32 = 0;
pub const COLOR_PRINT_PROOF_FORMAT_RGB16: u32 = 1;
pub const COLOR_PRINT_PROOF_FORMAT_RGB_F16: u32 = 2;

pub const COLOR_PRINT_BACKEND_NATIVE_ONLY: u32 = 0;
pub const COLOR_PRINT_BACKEND_GHOSTSCRIPT_ONLY: u32 = 1;
pub const COLOR_PRINT_BACKEND_NATIVE_THEN_GHOSTSCRIPT: u32 = 2;

pub const COLOR_PRINT_VIEW_PRESS_SIMULATION: u32 = 0;
pub const COLOR_PRINT_VIEW_SINGLE_PLATE: u32 = 1;
pub const COLOR_PRINT_VIEW_PROCESS_TAC: u32 = 2;
pub const COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING: u32 = 3;

/// Configuration for [`color_print_proof_session_open`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ColorPrintProofOptions {
    pub struct_size: usize,
    pub mode: u32,
    pub intent: u32,
    pub bpc: u32,
    pub dpi: u32,
    pub format: u32,
}

/// Configuration for [`color_print_plate_set_load`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ColorPrintBackendConfig {
    pub struct_size: usize,
    pub policy: u32,
    pub gs_path: *const u8,
    pub gs_path_len: usize,
    pub gs_timeout_ms: u64,
}

/// Configuration for [`color_print_plate_set_render_view`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ColorPrintPlateViewConfig {
    pub struct_size: usize,
    pub view_mode: u32,
    pub single_plate_index: u32,
    pub tac_limit_percent: u16,
    pub _reserved: u16,
    pub gamut_threshold_de00: f64,
}

/// Shared cancellation token handed to the C side.
pub struct ColorPrintCancellation(Arc<AtomicBool>);

impl fmt::Debug for ColorPrintCancellation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintCancellation")
            .field("cancelled", &self.0.load(Ordering::Relaxed))
            .finish()
    }
}

/// An opened document that outlives any single page or proof session.
pub struct ColorPrintDocument(Arc<PrintDocument>);

impl fmt::Debug for ColorPrintDocument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintDocument")
            .field("pages", &self.0.page_count())
            .finish_non_exhaustive()
    }
}

/// A validated plate plan for one page, safely keeping its document alive via
/// `Arc<PrintDocument>` inside [`PreparedPlates<'static>`].
pub struct ColorPrintPage {
    plates: PreparedPlates<'static>,
    width: u32,
    height: u32,
    plates_by_name: Vec<String>,
}

impl fmt::Debug for ColorPrintPage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintPage")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("plate_count", &self.plates_by_name.len())
            .finish_non_exhaustive()
    }
}

/// One rendered row range of a page's plates.
pub struct ColorPrintStrip {
    strip: PlateStrip,
    width: u32,
    rows: u32,
    plane_count: u32,
}

impl fmt::Debug for ColorPrintStrip {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintStrip")
            .field("width", &self.width)
            .field("rows", &self.rows)
            .field("plane_count", &self.plane_count)
            .finish_non_exhaustive()
    }
}

/// Reusable proof session holding compiled ICC transforms and an `Arc<PrintDocument>`.
pub struct ColorPrintProofSession(ProofSession<'static>);

impl fmt::Debug for ColorPrintProofSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintProofSession")
            .finish_non_exhaustive()
    }
}

enum ProofBufferInner {
    Page(ProofBuffer),
    Plate(PlateProofBuffer),
}

/// Opaque proof raster buffer carrying RGB8 / RGB16 / RGB_F16 pixels, display
/// ICC profile bytes, and JSON provenance.
pub struct ColorPrintProofBuffer(ProofBufferInner);

impl fmt::Debug for ColorPrintProofBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintProofBuffer")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("format", &self.format())
            .finish_non_exhaustive()
    }
}

impl ColorPrintProofBuffer {
    fn width(&self) -> u32 {
        match &self.0 {
            ProofBufferInner::Page(buf) => buf.width,
            ProofBufferInner::Plate(buf) => buf.width,
        }
    }

    fn height(&self) -> u32 {
        match &self.0 {
            ProofBufferInner::Page(buf) => buf.height,
            ProofBufferInner::Plate(buf) => buf.height,
        }
    }

    fn pixels(&self) -> &ProofPixels {
        match &self.0 {
            ProofBufferInner::Page(buf) => &buf.pixels,
            ProofBufferInner::Plate(buf) => &buf.pixels,
        }
    }

    fn format(&self) -> ProofFormat {
        self.pixels().format()
    }

    fn row_stride_bytes(&self) -> usize {
        match &self.0 {
            ProofBufferInner::Page(buf) => buf.row_stride_bytes(),
            ProofBufferInner::Plate(buf) => buf.row_stride_bytes(),
        }
    }

    fn byte_len(&self) -> usize {
        self.pixels().byte_len()
    }

    fn display_icc(&self) -> &[u8] {
        match &self.0 {
            ProofBufferInner::Page(buf) => &buf.display_icc,
            ProofBufferInner::Plate(buf) => &buf.display_icc,
        }
    }

    fn provenance_json(&self) -> Result<Vec<u8>, i32> {
        match &self.0 {
            ProofBufferInner::Page(buf) => {
                serde_json::to_vec(&buf.provenance).map_err(|_| STATUS_DOCUMENT)
            }
            ProofBufferInner::Plate(buf) => {
                serde_json::to_vec(&buf.provenance).map_err(|_| STATUS_DOCUMENT)
            }
        }
    }
}

/// Separated in-memory ink plates for one PDF page.
pub struct ColorPrintPlateSet(Arc<PlateSet>);

impl fmt::Debug for ColorPrintPlateSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintPlateSet")
            .field("width", &self.0.geometry.width_px)
            .field("height", &self.0.geometry.height_px)
            .field("plates", &self.0.plates.len())
            .finish_non_exhaustive()
    }
}

/// Compiled press/display ICC pipeline (plus optional `ncl2` spot libraries)
/// for rendering and sampling [`ColorPrintPlateSet`] views.
pub struct ColorPrintPlateProofSession(PlateProofSession);

impl fmt::Debug for ColorPrintPlateProofSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ColorPrintPlateProofSession")
            .finish_non_exhaustive()
    }
}

/// Validate a caller's handle output slot and hand back exclusive access.
///
/// The slot must be non-null, aligned and already cleared: accepting a live
/// pointer would leak the handle it held.
///
/// # Safety
///
/// `out` must be null or a valid, aligned, initialized and writable pointer to
/// an exclusive `*mut T` for the lifetime of the returned borrow.
unsafe fn handle_slot<'a, T>(out: *mut *mut T) -> Result<&'a mut *mut T, i32> {
    if out.is_null() || !out.is_aligned() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `out` is non-null, aligned, initialized, writable and exclusive.
    let slot = unsafe { &mut *out };
    if !slot.is_null() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    Ok(slot)
}

/// Hand a boxed handle to the caller through `slot`.
fn write_handle<T>(slot: &mut *mut T, value: T) -> i32 {
    *slot = Box::into_raw(Box::new(value));
    STATUS_OK
}

/// Reconstruct and drop a handle, clearing the caller's pointer first.
///
/// # Safety
///
/// `slot` must be null or a pointer returned by this module for the same `T`
/// and not yet released.
unsafe fn release<T>(slot: *mut *mut T) {
    if slot.is_null() || !slot.is_aligned() {
        return;
    }
    // SAFETY: `slot` is non-null, aligned, initialized, writable and exclusive.
    let caller = unsafe { &mut *slot };
    let handle = std::mem::replace(caller, ptr::null_mut());
    if handle.is_null() {
        return;
    }
    // SAFETY: `handle` came from `Box::into_raw` in `write_handle`, ownership
    // was transferred to the caller, and it is now replaced, so this is unique.
    drop(unsafe { Box::from_raw(handle) });
}

/// Borrow a handle for the duration of a call.
///
/// # Safety
///
/// `handle` must be null or a live pointer returned by this module, not
/// concurrently mutated.
unsafe fn borrow<'a, T>(handle: *const T) -> Option<&'a T> {
    if handle.is_null() || !handle.is_aligned() {
        return None;
    }
    // SAFETY: the caller guarantees a live, aligned, shared pointer.
    Some(unsafe { &*handle })
}

/// Mutably borrow a handle for the duration of a call.
///
/// # Safety
///
/// `handle` must be null or a live, exclusive pointer returned by this module.
unsafe fn borrow_mut<'a, T>(handle: *mut T) -> Option<&'a mut T> {
    if handle.is_null() || !handle.is_aligned() {
        return None;
    }
    // SAFETY: the caller guarantees a live, aligned, exclusive pointer.
    Some(unsafe { &mut *handle })
}

/// Convert an optional C cancellation handle into an SDK [`Cancellation`].
///
/// # Safety
///
/// `cancellation` must be null or a live token handle.
unsafe fn cancellation_of(cancellation: *const ColorPrintCancellation) -> Cancellation {
    // SAFETY: caller guarantees `cancellation` is null or a live token handle.
    match unsafe { borrow(cancellation) } {
        Some(token) => Cancellation::new(Arc::clone(&token.0)),
        None => Cancellation::default(),
    }
}

/// Collapse an inner outcome to the C status: a completed call or its failure.
fn status(outcome: Result<i32, i32>) -> i32 {
    match outcome {
        Ok(status) | Err(status) => status,
    }
}

/// Map an SDK failure onto the handle ABI status set.
///
/// Unsupported features keep their own status here; the one-shot v1 entry
/// points still collapse them into a document error.
fn handle_status(error: &Error) -> i32 {
    match error {
        Error::Unsupported(_) => STATUS_UNSUPPORTED,
        other => status_of(other),
    }
}

fn parse_proof_mode(mode: u32) -> Result<ProofMode, i32> {
    match mode {
        COLOR_PRINT_PROOF_MODE_PAPER => Ok(ProofMode::Paper),
        COLOR_PRINT_PROOF_MODE_RELATIVE => Ok(ProofMode::Relative),
        _ => Err(STATUS_INVALID_ARGUMENT),
    }
}

fn parse_proof_intent(intent: u32) -> Result<ProofIntent, i32> {
    match intent {
        COLOR_PRINT_PROOF_INTENT_PERCEPTUAL => Ok(ProofIntent::Perceptual),
        COLOR_PRINT_PROOF_INTENT_RELATIVE => Ok(ProofIntent::Relative),
        COLOR_PRINT_PROOF_INTENT_SATURATION => Ok(ProofIntent::Saturation),
        COLOR_PRINT_PROOF_INTENT_ABSOLUTE => Ok(ProofIntent::Absolute),
        _ => Err(STATUS_INVALID_ARGUMENT),
    }
}

fn parse_proof_format(format: u32) -> Result<ProofFormat, i32> {
    match format {
        COLOR_PRINT_PROOF_FORMAT_RGB8 => Ok(ProofFormat::Rgb8),
        COLOR_PRINT_PROOF_FORMAT_RGB16 => Ok(ProofFormat::Rgb16),
        COLOR_PRINT_PROOF_FORMAT_RGB_F16 => Ok(ProofFormat::RgbF16),
        _ => Err(STATUS_INVALID_ARGUMENT),
    }
}

fn format_to_u32(format: ProofFormat) -> u32 {
    match format {
        ProofFormat::Rgb8 => COLOR_PRINT_PROOF_FORMAT_RGB8,
        ProofFormat::Rgb16 => COLOR_PRINT_PROOF_FORMAT_RGB16,
        ProofFormat::RgbF16 => COLOR_PRINT_PROOF_FORMAT_RGB_F16,
    }
}

/// Decode a validated `ColorPrintPlateViewConfig` into `(PlateViewMode, tac_limit_percent)`.
fn parse_plate_view(cfg: &ColorPrintPlateViewConfig) -> Result<(PlateViewMode, u16), i32> {
    if cfg.struct_size != size_of::<ColorPrintPlateViewConfig>() || cfg._reserved != 0 {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let tac_limit = if cfg.tac_limit_percent == 0 {
        DEFAULT_TAC_LIMIT_PERCENT
    } else {
        cfg.tac_limit_percent
    };
    let mode = match cfg.view_mode {
        COLOR_PRINT_VIEW_PRESS_SIMULATION => PlateViewMode::PressSimulation,
        COLOR_PRINT_VIEW_SINGLE_PLATE => {
            let index =
                usize::try_from(cfg.single_plate_index).map_err(|_| STATUS_INVALID_ARGUMENT)?;
            PlateViewMode::SinglePlate { index }
        }
        COLOR_PRINT_VIEW_PROCESS_TAC => PlateViewMode::ProcessTac {
            limit_percent: tac_limit,
        },
        COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING => {
            if !cfg.gamut_threshold_de00.is_finite() || cfg.gamut_threshold_de00 < 0.0 {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            PlateViewMode::DisplayGamutWarning {
                threshold_de00: cfg.gamut_threshold_de00,
            }
        }
        _ => return Err(STATUS_INVALID_ARGUMENT),
    };
    Ok((mode, tac_limit))
}

/// Decode an optional C plate mask (`NULL` / `0` = all plates enabled).
///
/// # Safety
///
/// `plate_mask` must be null with `plate_mask_len == 0`, or point to
/// `plate_mask_len` readable bytes for the duration of the call.
unsafe fn parse_plate_mask(
    plates: &PlateSet,
    plate_mask: *const u8,
    plate_mask_len: usize,
) -> Result<PlateMask, i32> {
    if plate_mask.is_null() {
        return if plate_mask_len == 0 {
            Ok(plates.full_mask())
        } else {
            Err(STATUS_INVALID_ARGUMENT)
        };
    }
    if plate_mask_len == 0 || plate_mask_len != plates.plates.len() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    // SAFETY: `plate_mask` is non-null and `plate_mask_len == plates.plates.len() > 0`.
    let bytes = unsafe { std::slice::from_raw_parts(plate_mask, plate_mask_len) };
    Ok(PlateMask {
        enabled: bytes.iter().map(|&flag| flag != 0).collect(),
    })
}

/// Decode a validated `ColorPrintBackendConfig` into `(BackendChoice, Option<Duration>)`.
///
/// # Safety
///
/// `backend` must be null or a valid, aligned pointer to an initialized
/// `ColorPrintBackendConfig` whose `gs_path` (if non-null) points to
/// `gs_path_len` readable UTF-8 bytes.
unsafe fn parse_backend_config(
    backend: *const ColorPrintBackendConfig,
) -> Result<(BackendChoice, Option<Duration>), i32> {
    // SAFETY: caller guarantees `backend` is null or a valid aligned pointer.
    let cfg = unsafe { borrow(backend) }.ok_or(STATUS_INVALID_ARGUMENT)?;
    if cfg.struct_size != size_of::<ColorPrintBackendConfig>() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let timeout = if cfg.gs_timeout_ms == 0 {
        Some(DEFAULT_GS_TIMEOUT)
    } else {
        Some(Duration::from_millis(cfg.gs_timeout_ms))
    };
    let choice = match cfg.policy {
        COLOR_PRINT_BACKEND_NATIVE_ONLY => {
            if !cfg.gs_path.is_null() || cfg.gs_path_len != 0 {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            BackendChoice::NativeOnly
        }
        COLOR_PRINT_BACKEND_GHOSTSCRIPT_ONLY => {
            // SAFETY: caller guarantees `gs_path` is readable for `gs_path_len` bytes.
            let path = unsafe { parse_utf8_path(cfg.gs_path, cfg.gs_path_len) }?;
            BackendChoice::GhostscriptOnly { executable: path }
        }
        COLOR_PRINT_BACKEND_NATIVE_THEN_GHOSTSCRIPT => {
            // SAFETY: caller guarantees `gs_path` is readable for `gs_path_len` bytes.
            let path = unsafe { parse_utf8_path(cfg.gs_path, cfg.gs_path_len) }?;
            BackendChoice::NativeThenGhostscript { executable: path }
        }
        _ => return Err(STATUS_INVALID_ARGUMENT),
    };
    Ok((choice, timeout))
}

/// # Safety
///
/// `ptr` must point to `len` readable bytes when non-null.
unsafe fn parse_utf8_path(ptr: *const u8, len: usize) -> Result<PathBuf, i32> {
    // SAFETY: caller guarantees `ptr` is valid for `len` bytes when non-null.
    let bytes = unsafe { required_input(ptr, len, MAX_PATH_BYTES) }?;
    if bytes.contains(&0) {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    let text = std::str::from_utf8(bytes).map_err(|_| STATUS_INVALID_ARGUMENT)?;
    if text.trim().is_empty() {
        return Err(STATUS_INVALID_ARGUMENT);
    }
    Ok(PathBuf::from(text))
}

/* ==========================================================================
 * Cancellation handles
 * ========================================================================== */

/// Creates a shared cancellation token.
#[unsafe(no_mangle)]
pub extern "C" fn color_print_cancellation_new() -> *mut ColorPrintCancellation {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        Box::into_raw(Box::new(ColorPrintCancellation(Arc::new(AtomicBool::new(
            false,
        )))))
    }))
    .unwrap_or(ptr::null_mut())
}

/// Requests cancellation; running operations then return status 4.
///
/// # Safety
///
/// `cancellation` must be null or a live token handle that is not
/// concurrently freed. Cancelling is the only operation safe to run beside
/// another thread's use of the token.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_cancellation_cancel(
    cancellation: *mut ColorPrintCancellation,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned token handle.
        if let Some(token) = unsafe { borrow(cancellation) } {
            token.0.store(true, Ordering::Relaxed);
        }
    }));
}

/// Reports whether cancellation has been requested; NULL reports 1.
///
/// # Safety
///
/// `cancellation` must be null or a live token handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_cancellation_is_cancelled(
    cancellation: *const ColorPrintCancellation,
) -> i32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `cancellation` is null or a live token handle.
        match unsafe { borrow(cancellation) } {
            Some(token) if !token.0.load(Ordering::Relaxed) => 0,
            // A NULL handle cannot be trusted to mean "not cancelled".
            _ => 1,
        }
    }))
    .unwrap_or(1)
}

/// Releases a token handle and clears the caller's pointer; NULL is ignored.
///
/// # Safety
///
/// `cancellation` must be null or a live token handle that is not
/// concurrently used.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_cancellation_free(
    cancellation: *mut *mut ColorPrintCancellation,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(cancellation) };
    }));
}

/* ==========================================================================
 * Document handles
 * ========================================================================== */

/// Opens a reusable document and writes its handle into `out`.
///
/// # Safety
///
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintDocument` holding NULL.
/// - `pdf` must be non-null and point to `pdf_len` readable bytes for the call.
/// - `cancellation` must be null or a live token handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_open(
    pdf: *const u8,
    pdf_len: usize,
    cancellation: *const ColorPrintCancellation,
    out: *mut *mut ColorPrintDocument,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `pdf` points to `pdf_len` readable bytes.
            let pdf = unsafe { required_input(pdf, pdf_len, MAX_PDF_BYTES) }?;
            let limits = InspectLimits {
                // SAFETY: caller guarantees `cancellation` is null or a live token handle.
                cancellation: unsafe { borrow(cancellation) }.map(|token| Arc::clone(&token.0)),
                ..InspectLimits::default()
            };
            let document = PrintDocument::open(Arc::from(pdf), limits)
                .map_err(|error| handle_status(&error))?;
            Ok(write_handle(slot, ColorPrintDocument(Arc::new(document))))
        })())
    })
}

/// Number of pages in the document, or 0 for a NULL handle.
///
/// # Safety
///
/// `document` must be null or a live document handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_page_count(
    document: *const ColorPrintDocument,
) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `document` is null or a live document handle.
        unsafe { borrow(document) }.map_or(0, |document| document.0.page_count())
    }))
    .unwrap_or(0)
}

/// Inventories an already-opened document and writes UTF-8 JSON into `out_json`.
///
/// # Safety
///
/// - `document` must be null or a live document handle.
/// - `cancellation` must be null or a live token handle.
/// - `out_json` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_inspect(
    document: *const ColorPrintDocument,
    cancellation: *const ColorPrintCancellation,
    out_json: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_json`.
            let slot = unsafe { output_slot(out_json) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            let envelope = document
                .0
                .inspect_with_cancellation(&cancel)
                .map_err(|error| handle_status(&error))?;
            let json = serde_json::to_vec(&envelope).map_err(|_| STATUS_DOCUMENT)?;
            Ok(write_owned(slot, json))
        })())
    })
}

/// Preflights an already-opened document and writes UTF-8 JSON into `out_json`.
///
/// # Safety
///
/// - `document` must be null or a live document handle.
/// - `rules` must be null with `rules_len == 0`, or point to `rules_len`
///   readable UTF-8 TOML bytes.
/// - `cancellation` must be null or a live token handle.
/// - `out_json` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_preflight(
    document: *const ColorPrintDocument,
    rules: *const u8,
    rules_len: usize,
    cancellation: *const ColorPrintCancellation,
    out_json: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_json`.
            let slot = unsafe { output_slot(out_json) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `rules` is null or valid for `rules_len` bytes.
            let rules = unsafe { optional_input(rules, rules_len, MAX_RULES_BYTES) }?;
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            let envelope = document
                .0
                .preflight_with_cancellation(rules, &cancel)
                .map_err(|error| handle_status(&error))?;
            let json = serde_json::to_vec(&envelope).map_err(|_| STATUS_DOCUMENT)?;
            Ok(write_owned(slot, json))
        })())
    })
}

/// Writes the lowercase hex SHA-256 of the opened document into `out_utf8`.
///
/// # Safety
///
/// - `document` must be null or a live document handle.
/// - `out_utf8` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_source_sha256(
    document: *const ColorPrintDocument,
    out_utf8: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_utf8`.
            let slot = unsafe { output_slot(out_utf8) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            Ok(write_owned(
                slot,
                document.0.source().sha256.as_bytes().to_vec(),
            ))
        })())
    })
}

/// Releases a document handle and clears the caller's pointer.
///
/// # Safety
///
/// `document` must be null or a live document handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_document_free(document: *mut *mut ColorPrintDocument) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(document) };
    }));
}

/* ==========================================================================
 * Prepared plate page & strip handles
 * ========================================================================== */

/// Prepares the plate plan for one page and writes its handle into `out`.
///
/// The page keeps the document alive via `Arc<PrintDocument>`, so the caller
/// may free its document handle as soon as this returns.
///
/// # Safety
///
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintPage` holding NULL.
/// - `document` must be null or a live document handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_prepare(
    document: *const ColorPrintDocument,
    page: u32,
    dpi: u32,
    out: *mut *mut ColorPrintPage,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let page = NonZeroU32::new(page).ok_or(STATUS_INVALID_ARGUMENT)?;
            let dpi = NonZeroU32::new(dpi).ok_or(STATUS_INVALID_ARGUMENT)?;
            let prepared = PrintDocument::prepare_plates_shared(Arc::clone(&document.0), page, dpi)
                .map_err(|error| handle_status(&error))?;
            let [width, height] = prepared.dimensions();
            let plates_by_name = prepared.plate_names().to_vec();
            Ok(write_handle(
                slot,
                ColorPrintPage {
                    plates: prepared,
                    width,
                    height,
                    plates_by_name,
                },
            ))
        })())
    })
}

/// Page width in pixels, or 0 for a NULL handle.
///
/// # Safety
///
/// `page` must be null or a live page handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_width(page: *const ColorPrintPage) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `page` is null or a live page handle.
        unsafe { borrow(page) }.map_or(0, |page| page.width)
    }))
    .unwrap_or(0)
}

/// Page height in pixels, or 0 for a NULL handle.
///
/// # Safety
///
/// `page` must be null or a live page handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_height(page: *const ColorPrintPage) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `page` is null or a live page handle.
        unsafe { borrow(page) }.map_or(0, |page| page.height)
    }))
    .unwrap_or(0)
}

/// Number of plates, process planes first then sorted spots; 0 for NULL.
///
/// # Safety
///
/// `page` must be null or a live page handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_plate_count(page: *const ColorPrintPage) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `page` is null or a live page handle.
        unsafe { borrow(page) }.map_or(0, |page| {
            u32::try_from(page.plates_by_name.len()).unwrap_or(u32::MAX)
        })
    }))
    .unwrap_or(0)
}

/// Writes the UTF-8 name of plate `index` into `out` as owned bytes.
///
/// # Safety
///
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
/// - `page` must be null or a live page handle.
/// - `out` must not overlap the page handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_plate_name(
    page: *const ColorPrintPage,
    index: u32,
    out: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { output_slot(out) }?;
            // SAFETY: caller guarantees `page` is null or a live page handle.
            let page = unsafe { borrow(page) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let index = usize::try_from(index).map_err(|_| STATUS_INVALID_ARGUMENT)?;
            let name = page
                .plates_by_name
                .get(index)
                .ok_or(STATUS_INVALID_ARGUMENT)?;
            Ok(write_owned(slot, name.as_bytes().to_vec()))
        })())
    })
}

/// Releases a page handle and clears the caller's pointer.
///
/// # Safety
///
/// `page` must be null or a live page handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_free(page: *mut *mut ColorPrintPage) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(page) };
    }));
}

/// Renders one bounded row range and writes the strip handle into `out`.
///
/// # Safety
///
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintStrip` holding NULL.
/// - `page` must be null or a live page handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_page_render_strip(
    page: *const ColorPrintPage,
    start_row: u32,
    rows: u32,
    budget: usize,
    out: *mut *mut ColorPrintStrip,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `page` is null or a live page handle.
            let page = unsafe { borrow(page) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            if rows == 0 {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            let budget = NonZeroUsize::new(budget);
            let strip = page
                .plates
                .render_strip(start_row, rows, budget)
                .map_err(|error| handle_status(&error))?;
            Ok(write_handle(
                slot,
                ColorPrintStrip {
                    strip,
                    width: page.width,
                    rows,
                    plane_count: u32::try_from(page.plates_by_name.len()).unwrap_or(u32::MAX),
                },
            ))
        })())
    })
}

/// Strip width in pixels; 0 for a NULL handle.
///
/// # Safety
///
/// `strip` must be null or a live strip handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_width(strip: *const ColorPrintStrip) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `strip` is null or a live strip handle.
        unsafe { borrow(strip) }.map_or(0, |strip| strip.width)
    }))
    .unwrap_or(0)
}

/// Number of rendered rows; 0 for a NULL handle.
///
/// # Safety
///
/// `strip` must be null or a live strip handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_rows(strip: *const ColorPrintStrip) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `strip` is null or a live strip handle.
        unsafe { borrow(strip) }.map_or(0, |strip| strip.rows)
    }))
    .unwrap_or(0)
}

/// Number of plates in the strip; 0 for a NULL handle.
///
/// # Safety
///
/// `strip` must be null or a live strip handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_plate_count(strip: *const ColorPrintStrip) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `strip` is null or a live strip handle.
        unsafe { borrow(strip) }.map_or(0, |strip| strip.plane_count)
    }))
    .unwrap_or(0)
}

/// Length in samples of one plane, i.e. width * rows; 0 when absent.
///
/// # Safety
///
/// `strip` must be null or a live strip handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_plane_len(
    strip: *const ColorPrintStrip,
    plane: u32,
) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let index = usize::try_from(plane).unwrap_or(usize::MAX);
        // SAFETY: caller guarantees `strip` is null or a live strip handle.
        unsafe { borrow(strip) }
            .and_then(|strip| strip.strip.plane(index))
            .map_or(0, <[u16]>::len)
    }))
    .unwrap_or(0)
}

/// Copies one plane into the caller's buffer of `capacity` samples.
///
/// `written` receives the plane length on success, and the required length when
/// the buffer is too small, so a caller can size and retry.
///
/// # Safety
///
/// - `strip` must be null or a live strip handle.
/// - `out` must be null, or point to `capacity` writable `u16` samples that do
///   not overlap the strip.
/// - `written` must be null or a valid, aligned, exclusive `size_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_read_plane(
    strip: *const ColorPrintStrip,
    plane: u32,
    out: *mut u16,
    capacity: usize,
    written: *mut usize,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            if written.is_null() || !written.is_aligned() {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            // SAFETY: `written` is non-null, aligned, exclusive and writable.
            let written = unsafe { &mut *written };
            *written = 0;
            // SAFETY: caller guarantees `strip` is null or a live strip handle.
            let strip = unsafe { borrow(strip) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let index = usize::try_from(plane).map_err(|_| STATUS_INVALID_ARGUMENT)?;
            let samples = strip.strip.plane(index).ok_or(STATUS_INVALID_ARGUMENT)?;
            *written = samples.len();
            if capacity < samples.len() {
                return Err(STATUS_LIMIT);
            }
            if out.is_null() || !out.is_aligned() {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            // SAFETY: `out` is non-null, aligned and the caller guarantees
            // `capacity` writable samples, which covers `samples.len()`, and
            // that they do not overlap the strip.
            unsafe { ptr::copy_nonoverlapping(samples.as_ptr(), out, samples.len()) };
            Ok(STATUS_OK)
        })())
    })
}

/// Releases a strip handle and clears the caller's pointer.
///
/// # Safety
///
/// `strip` must be null or a live strip handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_strip_free(strip: *mut *mut ColorPrintStrip) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(strip) };
    }));
}

/* ==========================================================================
 * Reusable ProofSession handles
 * ========================================================================== */

/// Compiles press and appearance ICC transforms once for `document`.
///
/// # Safety
///
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintProofSession` holding NULL.
/// - `document` must be null or a live document handle.
/// - `press_icc` must point to `press_icc_len` readable bytes.
/// - `display_icc` must be null with `display_icc_len == 0`, or point to
///   `display_icc_len` readable bytes.
/// - `options` must point to a valid, aligned, initialized
///   [`ColorPrintProofOptions`] with `struct_size == sizeof(ColorPrintProofOptions)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_session_open(
    document: *const ColorPrintDocument,
    press_icc: *const u8,
    press_icc_len: usize,
    display_icc: *const u8,
    display_icc_len: usize,
    options: *const ColorPrintProofOptions,
    out: *mut *mut ColorPrintProofSession,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `options` is null or a valid aligned struct pointer.
            let opts = unsafe { borrow(options) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            if opts.struct_size != size_of::<ColorPrintProofOptions>() {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            let mode = parse_proof_mode(opts.mode)?;
            let intent = parse_proof_intent(opts.intent)?;
            let bpc = match opts.bpc {
                0 => false,
                1 => true,
                _ => return Err(STATUS_INVALID_ARGUMENT),
            };
            let dpi = NonZeroU32::new(opts.dpi).ok_or(STATUS_INVALID_ARGUMENT)?;
            if dpi.get() > MAX_PROOF_DPI {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            let format = parse_proof_format(opts.format)?;
            // SAFETY: caller guarantees `press_icc` points to `press_icc_len` readable bytes.
            let press = unsafe { required_input(press_icc, press_icc_len, MAX_ICC_BYTES) }?;
            // SAFETY: caller guarantees `display_icc` is null or valid for `display_icc_len` bytes.
            let display = unsafe { optional_input(display_icc, display_icc_len, MAX_ICC_BYTES) }?;

            let config = ProofConfig::new(mode, intent, bpc, dpi).with_format(format);
            let session =
                ProofSession::from_shared(Arc::clone(&document.0), config, press, display)
                    .map_err(|error| handle_status(&error))?;
            Ok(write_handle(slot, ColorPrintProofSession(session)))
        })())
    })
}

/// Renders one-based `page` as a tagged PNG into `out_png`.
///
/// Supports `RGB8` (8-bit PNG) and `RGB16` (16-bit big-endian PNG). Returns
/// `COLOR_PRINT_STATUS_UNSUPPORTED (6)` for `RGB_F16`.
///
/// # Safety
///
/// - `session` must be null or a live, exclusive proof session handle.
/// - `cancellation` must be null or a live token handle.
/// - `out_png` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_session_proof_page_png(
    session: *mut ColorPrintProofSession,
    page: u32,
    cancellation: *const ColorPrintCancellation,
    out_png: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_png`.
            let slot = unsafe { output_slot(out_png) }?;
            // SAFETY: caller guarantees `session` is null or a live, exclusive handle.
            let session = unsafe { borrow_mut(session) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let page = NonZeroU32::new(page).ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            if cancel.is_cancelled() {
                return Err(crate::STATUS_CANCELLED);
            }
            if session.0.config().format == ProofFormat::RgbF16 {
                return Err(STATUS_UNSUPPORTED);
            }
            let buffer = session
                .0
                .proof_page_buffer(page, &cancel)
                .map_err(|error| handle_status(&error))?;
            let png = encode_proof_buffer_png(&buffer)?;
            Ok(write_owned(slot, png))
        })())
    })
}

/// Renders one-based `page` into an opaque [`ColorPrintProofBuffer`].
///
/// # Safety
///
/// - `session` must be null or a live, exclusive proof session handle.
/// - `cancellation` must be null or a live token handle.
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintProofBuffer` holding NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_session_proof_page_buffer(
    session: *mut ColorPrintProofSession,
    page: u32,
    cancellation: *const ColorPrintCancellation,
    out: *mut *mut ColorPrintProofBuffer,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `session` is null or a live, exclusive handle.
            let session = unsafe { borrow_mut(session) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let page = NonZeroU32::new(page).ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            let buffer = session
                .0
                .proof_page_buffer(page, &cancel)
                .map_err(|error| handle_status(&error))?;
            Ok(write_handle(
                slot,
                ColorPrintProofBuffer(ProofBufferInner::Page(buffer)),
            ))
        })())
    })
}

/// Releases a proof session handle and clears the caller's pointer.
///
/// # Safety
///
/// `session` must be null or a live proof session handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_session_free(session: *mut *mut ColorPrintProofSession) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(session) };
    }));
}

/* ==========================================================================
 * ProofBuffer handles
 * ========================================================================== */

/// Width of `buf` in pixels, or 0 for a NULL handle.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_width(buf: *const ColorPrintProofBuffer) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
        unsafe { borrow(buf) }.map_or(0, ColorPrintProofBuffer::width)
    }))
    .unwrap_or(0)
}

/// Height of `buf` in pixels, or 0 for a NULL handle.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_height(buf: *const ColorPrintProofBuffer) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
        unsafe { borrow(buf) }.map_or(0, ColorPrintProofBuffer::height)
    }))
    .unwrap_or(0)
}

/// Pixel format constant (`COLOR_PRINT_PROOF_FORMAT_*`), or 0 for NULL.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_format(buf: *const ColorPrintProofBuffer) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
        unsafe { borrow(buf) }.map_or(0, |buf| format_to_u32(buf.format()))
    }))
    .unwrap_or(0)
}

/// Row stride in bytes, or 0 for NULL.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_row_stride_bytes(
    buf: *const ColorPrintProofBuffer,
) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
        unsafe { borrow(buf) }.map_or(0, ColorPrintProofBuffer::row_stride_bytes)
    }))
    .unwrap_or(0)
}

/// Total pixel byte length in host byte order, or 0 for NULL.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_byte_len(
    buf: *const ColorPrintProofBuffer,
) -> usize {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
        unsafe { borrow(buf) }.map_or(0, ColorPrintProofBuffer::byte_len)
    }))
    .unwrap_or(0)
}

/// Copies raw interleaved pixels in host byte order into `out`.
///
/// `written` receives the written byte count on success, or the required byte
/// count when `capacity_bytes` is too small (`STATUS_LIMIT = 3`).
///
/// # Safety
///
/// - `buf` must be null or a live proof buffer handle.
/// - `out` must be null, or point to `capacity_bytes` writable bytes that do
///   not overlap `buf`.
/// - `written` must be null or a valid, aligned, exclusive `size_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_read_pixels(
    buf: *const ColorPrintProofBuffer,
    out: *mut u8,
    capacity_bytes: usize,
    written: *mut usize,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            if written.is_null() || !written.is_aligned() {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            // SAFETY: `written` is non-null, aligned, exclusive and writable.
            let written = unsafe { &mut *written };
            *written = 0;
            // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
            let buf = unsafe { borrow(buf) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let required = buf.byte_len();
            *written = required;
            if capacity_bytes < required {
                return Err(STATUS_LIMIT);
            }
            if out.is_null() {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            // SAFETY: `out` is non-null, byte-aligned, and the caller guarantees
            // `capacity_bytes >= required` writable non-overlapping bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(out, required) };
            let copied = buf.pixels().write_host_bytes(dst).ok_or(STATUS_LIMIT)?;
            *written = copied;
            Ok(STATUS_OK)
        })())
    })
}

/// Copies the exact display ICC profile bytes of `buf` into `out_icc`.
///
/// # Safety
///
/// - `buf` must be null or a live proof buffer handle.
/// - `out_icc` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_icc_profile(
    buf: *const ColorPrintProofBuffer,
    out_icc: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_icc`.
            let slot = unsafe { output_slot(out_icc) }?;
            // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
            let buf = unsafe { borrow(buf) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            Ok(write_owned(slot, buf.display_icc().to_vec()))
        })())
    })
}

/// Serializes the buffer's provenance as UTF-8 JSON into `out_json`.
///
/// # Safety
///
/// - `buf` must be null or a live proof buffer handle.
/// - `out_json` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_provenance_json(
    buf: *const ColorPrintProofBuffer,
    out_json: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_json`.
            let slot = unsafe { output_slot(out_json) }?;
            // SAFETY: caller guarantees `buf` is null or a live proof buffer handle.
            let buf = unsafe { borrow(buf) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let json = buf.provenance_json()?;
            Ok(write_owned(slot, json))
        })())
    })
}

/// Releases a proof buffer handle and clears the caller's pointer.
///
/// # Safety
///
/// `buf` must be null or a live proof buffer handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_proof_buffer_free(buf: *mut *mut ColorPrintProofBuffer) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(buf) };
    }));
}

/* ==========================================================================
 * PlateSet & PlateProofSession handles
 * ========================================================================== */

/// Loads separated ink plates for one-based `page` at `dpi` under `backend`.
///
/// # Safety
///
/// - `document` must be null or a live document handle.
/// - `backend` must be null or a valid, aligned pointer to an initialized
///   [`ColorPrintBackendConfig`].
/// - `cancellation` must be null or a live token handle.
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintPlateSet` holding NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_load(
    document: *const ColorPrintDocument,
    page: u32,
    dpi: u32,
    backend: *const ColorPrintBackendConfig,
    max_pixels: usize,
    cancellation: *const ColorPrintCancellation,
    out: *mut *mut ColorPrintPlateSet,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `document` is null or a live document handle.
            let document = unsafe { borrow(document) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let page = NonZeroU32::new(page).ok_or(STATUS_INVALID_ARGUMENT)?;
            let dpi = NonZeroU32::new(dpi).ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `backend` is null or a valid aligned config struct.
            let (backend_choice, timeout) = unsafe { parse_backend_config(backend) }?;
            let pixel_budget = if max_pixels == 0 {
                MAX_PLATE_PROOF_PIXELS
            } else {
                max_pixels
            };
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            let plate_set = PlateSet::load_page_with_timeout(
                &document.0,
                page,
                dpi,
                &backend_choice,
                pixel_budget,
                timeout,
                &cancel,
            )
            .map_err(|error| handle_status(&error))?;
            Ok(write_handle(slot, ColorPrintPlateSet(Arc::new(plate_set))))
        })())
    })
}

/// Plate raster width in pixels, or 0 for NULL.
///
/// # Safety
///
/// `plates` must be null or a live plate set handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_width(plates: *const ColorPrintPlateSet) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `plates` is null or a live plate set handle.
        unsafe { borrow(plates) }.map_or(0, |plates| plates.0.geometry.width_px)
    }))
    .unwrap_or(0)
}

/// Plate raster height in pixels, or 0 for NULL.
///
/// # Safety
///
/// `plates` must be null or a live plate set handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_height(plates: *const ColorPrintPlateSet) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `plates` is null or a live plate set handle.
        unsafe { borrow(plates) }.map_or(0, |plates| plates.0.geometry.height_px)
    }))
    .unwrap_or(0)
}

/// Number of plates in `plates`, or 0 for NULL.
///
/// # Safety
///
/// `plates` must be null or a live plate set handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_plate_count(
    plates: *const ColorPrintPlateSet,
) -> u32 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `plates` is null or a live plate set handle.
        unsafe { borrow(plates) }.map_or(0, |plates| {
            u32::try_from(plates.0.plates.len()).unwrap_or(u32::MAX)
        })
    }))
    .unwrap_or(0)
}

/// Peak process TAC in hundredths of a percent (`0..=40000`), or 0 for NULL.
///
/// # Safety
///
/// `plates` must be null or a live plate set handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_max_process_tac_units(
    plates: *const ColorPrintPlateSet,
) -> u16 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: caller guarantees `plates` is null or a live plate set handle.
        unsafe { borrow(plates) }.map_or(0, |plates| plates.0.max_process_tac_units)
    }))
    .unwrap_or(0)
}

/// Writes the UTF-8 name of plate `index` into `out_utf8`.
///
/// # Safety
///
/// - `plates` must be null or a live plate set handle.
/// - `out_utf8` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_plate_name(
    plates: *const ColorPrintPlateSet,
    index: u32,
    out_utf8: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_utf8`.
            let slot = unsafe { output_slot(out_utf8) }?;
            // SAFETY: caller guarantees `plates` is null or a live plate set handle.
            let plates = unsafe { borrow(plates) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let index = usize::try_from(index).map_err(|_| STATUS_INVALID_ARGUMENT)?;
            let plane = plates.0.plates.get(index).ok_or(STATUS_INVALID_ARGUMENT)?;
            Ok(write_owned(slot, plane.name.as_bytes().to_vec()))
        })())
    })
}

/// Releases a plate set handle and clears the caller's pointer.
///
/// # Safety
///
/// `plates` must be null or a live plate set handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_free(plates: *mut *mut ColorPrintPlateSet) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(plates) };
    }));
}

/// Compiles press-to-display and Lab transforms for plate-backed soft proofing.
///
/// # Safety
///
/// - `press_icc` must point to `press_icc_len` readable bytes.
/// - `display_icc` must be null with `display_icc_len == 0`, or point to
///   `display_icc_len` readable bytes.
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintPlateProofSession` holding NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_proof_session_open(
    press_icc: *const u8,
    press_icc_len: usize,
    display_icc: *const u8,
    display_icc_len: usize,
    mode: u32,
    out: *mut *mut ColorPrintPlateProofSession,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            let mode = parse_proof_mode(mode)?;
            // SAFETY: caller guarantees `press_icc` points to `press_icc_len` readable bytes.
            let press = unsafe { required_input(press_icc, press_icc_len, MAX_ICC_BYTES) }?;
            // SAFETY: caller guarantees `display_icc` is null or valid for `display_icc_len` bytes.
            let display = unsafe { optional_input(display_icc, display_icc_len, MAX_ICC_BYTES) }?;
            let session = PlateProofSession::new(press, display, mode)
                .map_err(|error| handle_status(&error))?;
            Ok(write_handle(slot, ColorPrintPlateProofSession(session)))
        })())
    })
}

/// Attaches an ICC `ncl2` named-color spot library to `session`.
///
/// # Safety
///
/// - `session` must be null or a live, exclusive plate proof session handle.
/// - `icc` must point to `icc_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_proof_session_add_named_color_icc(
    session: *mut ColorPrintPlateProofSession,
    icc: *const u8,
    icc_len: usize,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller guarantees `session` is null or a live, exclusive handle.
            let session = unsafe { borrow_mut(session) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `icc` points to `icc_len` readable bytes.
            let bytes = unsafe { required_input(icc, icc_len, MAX_ICC_BYTES) }?;
            let library =
                NamedColorLibrary::from_icc(bytes).map_err(|error| handle_status(&error))?;
            session.0.add_named_color_library(library);
            Ok(STATUS_OK)
        })())
    })
}

/// Releases a plate proof session handle and clears the caller's pointer.
///
/// # Safety
///
/// `session` must be null or a live plate proof session handle not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_proof_session_free(
    session: *mut *mut ColorPrintPlateProofSession,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the caller guarantees a live, aligned, exclusive handle.
        unsafe { release(session) };
    }));
}

/// Renders a plate view into an opaque [`ColorPrintProofBuffer`].
///
/// # Safety
///
/// - `plates` must be null or a live plate set handle.
/// - `session` may be null for `SINGLE_PLATE` and `PROCESS_TAC` views, or a
///   live plate proof session handle.
/// - `plate_mask` must be null with `plate_mask_len == 0`, or point to
///   `plate_mask_len` readable bytes.
/// - `view` must be null or a valid, aligned pointer to an initialized
///   [`ColorPrintPlateViewConfig`].
/// - `cancellation` must be null or a live token handle.
/// - `out` must be null or a valid, aligned, initialized pointer to an
///   exclusive `*mut ColorPrintProofBuffer` holding NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_render_view(
    plates: *const ColorPrintPlateSet,
    session: *const ColorPrintPlateProofSession,
    plate_mask: *const u8,
    plate_mask_len: usize,
    view: *const ColorPrintPlateViewConfig,
    proof_format: u32,
    cancellation: *const ColorPrintCancellation,
    out: *mut *mut ColorPrintProofBuffer,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out`.
            let slot = unsafe { handle_slot(out) }?;
            // SAFETY: caller guarantees `plates` is null or a live plate set handle.
            let plates = unsafe { borrow(plates) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `view` is null or a valid aligned struct pointer.
            let view_cfg = unsafe { borrow(view) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            let (view_mode, tac_limit) = parse_plate_view(view_cfg)?;
            let format = parse_proof_format(proof_format)?;
            // SAFETY: caller guarantees `plate_mask` is null or readable for `plate_mask_len` bytes.
            let mask = unsafe { parse_plate_mask(&plates.0, plate_mask, plate_mask_len) }?;
            // SAFETY: caller guarantees `cancellation` is null or a live token handle.
            let cancel = unsafe { cancellation_of(cancellation) };
            // SAFETY: caller guarantees `session` is null or a live plate proof session handle.
            let buffer = match unsafe { borrow(session) } {
                Some(session) => session
                    .0
                    .render_buffer(&plates.0, &mask, view_mode, tac_limit, format, &cancel)
                    .map_err(|error| handle_status(&error))?,
                None => render_plate_without_press_buffer(&plates.0, view_mode, format, &cancel)
                    .map_err(|error| handle_status(&error))?,
            };
            Ok(write_handle(
                slot,
                ColorPrintProofBuffer(ProofBufferInner::Plate(buffer)),
            ))
        })())
    })
}

/// Samples raw ink coverage and optional press/display colorimetric readouts at
/// `(x, y)` and writes UTF-8 JSON serialized `PixelReadout` into `out_json`.
///
/// # Safety
///
/// - `plates` must be null or a live plate set handle.
/// - `session` may be null for raw plate readout, or a live plate proof session
///   handle.
/// - `plate_mask` must be null with `plate_mask_len == 0`, or point to
///   `plate_mask_len` readable bytes.
/// - `out_json` must be null or a valid, aligned, initialized pointer to an
///   exclusive, cleared [`ColorPrintOwnedBytes`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn color_print_plate_set_sample_json(
    plates: *const ColorPrintPlateSet,
    session: *const ColorPrintPlateProofSession,
    plate_mask: *const u8,
    plate_mask_len: usize,
    x: u32,
    y: u32,
    tac_limit_percent: u16,
    gamut_threshold_de00: f64,
    out_json: *mut ColorPrintOwnedBytes,
) -> i32 {
    entry(|| {
        status((|| -> Result<i32, i32> {
            // SAFETY: caller upholds documented slot invariants for `out_json`.
            let slot = unsafe { output_slot(out_json) }?;
            // SAFETY: caller guarantees `plates` is null or a live plate set handle.
            let plates = unsafe { borrow(plates) }.ok_or(STATUS_INVALID_ARGUMENT)?;
            // SAFETY: caller guarantees `plate_mask` is null or readable for `plate_mask_len` bytes.
            let mask = unsafe { parse_plate_mask(&plates.0, plate_mask, plate_mask_len) }?;
            let tac_limit = if tac_limit_percent == 0 {
                DEFAULT_TAC_LIMIT_PERCENT
            } else {
                tac_limit_percent
            };
            if !gamut_threshold_de00.is_finite() || gamut_threshold_de00 < 0.0 {
                return Err(STATUS_INVALID_ARGUMENT);
            }
            // SAFETY: caller guarantees `session` is null or a live plate proof session handle.
            let readout = match unsafe { borrow(session) } {
                Some(session) => {
                    session
                        .0
                        .sample(&plates.0, &mask, x, y, tac_limit, gamut_threshold_de00)
                }
                None => sample_plates_only(&plates.0, x, y, tac_limit),
            }
            .ok_or(STATUS_INVALID_ARGUMENT)?;
            let json = serde_json::to_vec(&readout).map_err(|_| STATUS_DOCUMENT)?;
            Ok(write_owned(slot, json))
        })())
    })
}
