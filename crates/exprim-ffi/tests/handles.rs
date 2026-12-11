//! Contract tests for the reusable handle ABI.
//!
//! The C smoke tests in `tests/preflight.c` and `tests/handles_unified.c` are
//! compiled here when a C compiler is available on PATH, so a header or
//! signature drift fails `cargo test` instead of waiting for a manual build.
//! The same handles are then driven from Rust, which is always available.

#![allow(clippy::undocumented_unsafe_blocks)]

use exprim::prepress::{
    ABI_MINOR_VERSION, ABI_VERSION, InspectLimits, PreflightRequest, PrintDocument, SCHEMA_VERSION,
    inspect_json, preflight_json,
};
use exprim::proof::f16::f16_bits_to_f32;
use exprim_ffi::{
    COLOR_PRINT_BACKEND_NATIVE_ONLY, COLOR_PRINT_PROOF_FORMAT_RGB_F16,
    COLOR_PRINT_PROOF_FORMAT_RGB8, COLOR_PRINT_PROOF_FORMAT_RGB16,
    COLOR_PRINT_PROOF_INTENT_RELATIVE, COLOR_PRINT_PROOF_MODE_PAPER,
    COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING, COLOR_PRINT_VIEW_PRESS_SIMULATION,
    COLOR_PRINT_VIEW_PROCESS_TAC, COLOR_PRINT_VIEW_SINGLE_PLATE, ColorPrintBackendConfig,
    ColorPrintCancellation, ColorPrintDocument, ColorPrintOwnedBytes, ColorPrintPage,
    ColorPrintPlateProofSession, ColorPrintPlateSet, ColorPrintPlateViewConfig,
    ColorPrintProofBuffer, ColorPrintProofOptions, ColorPrintProofSession, ColorPrintStrip,
    color_print_abi_minor_version, color_print_abi_version, color_print_cancellation_cancel,
    color_print_cancellation_free, color_print_cancellation_is_cancelled,
    color_print_cancellation_new, color_print_document_free, color_print_document_inspect,
    color_print_document_open, color_print_document_page_count, color_print_document_preflight,
    color_print_document_source_sha256, color_print_inspect_v1, color_print_owned_bytes_free,
    color_print_page_free, color_print_page_height, color_print_page_plate_count,
    color_print_page_plate_name, color_print_page_prepare, color_print_page_render_strip,
    color_print_page_width, color_print_plate_proof_session_add_named_color_icc,
    color_print_plate_proof_session_free, color_print_plate_proof_session_open,
    color_print_plate_set_free, color_print_plate_set_height, color_print_plate_set_load,
    color_print_plate_set_max_process_tac_units, color_print_plate_set_plate_count,
    color_print_plate_set_plate_name, color_print_plate_set_render_view,
    color_print_plate_set_sample_json, color_print_plate_set_width, color_print_preflight_v1,
    color_print_proof_buffer_byte_len, color_print_proof_buffer_format,
    color_print_proof_buffer_free, color_print_proof_buffer_height,
    color_print_proof_buffer_icc_profile, color_print_proof_buffer_provenance_json,
    color_print_proof_buffer_read_pixels, color_print_proof_buffer_row_stride_bytes,
    color_print_proof_buffer_width, color_print_proof_session_free, color_print_proof_session_open,
    color_print_proof_session_proof_page_buffer, color_print_proof_session_proof_page_png,
    color_print_strip_free, color_print_strip_plane_len, color_print_strip_plate_count,
    color_print_strip_read_plane, color_print_strip_rows, color_print_strip_width,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::{Arc, OnceLock};

const FIXTURE: &[u8] = include_bytes!("../../exprim-prepress/tests/fixtures/analytical-plates.pdf");

const OK: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const LIMIT: i32 = 3;
const CANCELLED: i32 = 4;
const UNSUPPORTED: i32 = 6;

fn press_icc_bytes() -> Option<&'static [u8]> {
    static CACHE: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            if let Ok(env_dir) = std::env::var("EXPRIM_REFERENCE_DATA") {
                let candidate = PathBuf::from(env_dir).join("PSOcoated_v3.icc");
                if let Ok(bytes) = std::fs::read(candidate) {
                    return Some(bytes);
                }
            }
            let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
            for rel in [
                "../../../color-print-project/reference-data/PSOcoated_v3.icc",
                "../../color-print-project/reference-data/PSOcoated_v3.icc",
                "../../reference-data/PSOcoated_v3.icc",
                "../reference-data/PSOcoated_v3.icc",
            ] {
                if let Ok(bytes) = std::fs::read(manifest.join(rel)) {
                    return Some(bytes);
                }
            }
            None
        })
        .as_deref()
}

/// Compile both C consumer tests against the published headers.
///
/// A missing compiler is not a failure on a host that has none, but a compiler
/// that rejects the headers is.
#[test]
fn c_smoke_test_compiles_against_the_header() {
    let manifest = env!("CARGO_MANIFEST_DIR");
    let sources = [
        (
            format!("{manifest}/tests/preflight.c"),
            std::env::temp_dir().join("exprim_ffi_preflight_smoke.o"),
        ),
        (
            format!("{manifest}/tests/handles_unified.c"),
            std::env::temp_dir().join("exprim_ffi_handles_unified_smoke.o"),
        ),
    ];
    let include = format!("{manifest}/include");
    let compilers: [(&str, &[&str]); 3] = [
        ("cc", &["-std=c11"]),
        ("clang", &["-std=c11"]),
        ("gcc", &["-std=c11"]),
    ];
    for (compiler, flags) in compilers {
        let mut found = false;
        for (source, object) in &sources {
            let status = Command::new(compiler)
                .args(flags)
                .args(["-Wall", "-Wextra", "-Werror", "-c"])
                .arg(source)
                .arg("-I")
                .arg(&include)
                .arg("-o")
                .arg(object)
                .status();
            let _ = std::fs::remove_file(object);
            match status {
                Ok(status) => {
                    found = true;
                    assert!(
                        status.success(),
                        "{compiler} rejected C test {source} against exprim.h / color_print.h"
                    );
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                // A compiler that exists but cannot be run is a real failure.
                Err(error) => assert!(
                    error.kind() == std::io::ErrorKind::NotFound,
                    "could not run {compiler}: {error}"
                ),
            }
        }
        if found {
            return;
        }
    }
    eprintln!("no C compiler found on PATH; C smoke test was not compiled");
}

/// Open the fixture as a reusable document.
fn open_document() -> *mut ColorPrintDocument {
    let mut document: *mut ColorPrintDocument = ptr::null_mut();
    let status = unsafe {
        color_print_document_open(FIXTURE.as_ptr(), FIXTURE.len(), ptr::null(), &mut document)
    };
    assert_eq!(status, OK);
    assert!(!document.is_null());
    document
}

#[test]
fn document_handle_is_reusable_and_explicitly_owned() {
    let document = open_document();
    assert_eq!(unsafe { color_print_document_page_count(document) }, 1);
    assert_eq!(unsafe { color_print_document_page_count(ptr::null()) }, 0);

    // A live handle in the slot is rejected, not leaked or overwritten.
    let mut again = document;
    assert_eq!(
        unsafe {
            color_print_document_open(FIXTURE.as_ptr(), FIXTURE.len(), ptr::null(), &mut again)
        },
        INVALID_ARGUMENT
    );
    assert_eq!(again, document);

    unsafe { color_print_document_free(&mut again) };
    assert!(again.is_null());
    // A cleared pointer is valid to free again.
    unsafe { color_print_document_free(&mut again) };
}

#[test]
fn page_outlives_its_document_and_exposes_plates() {
    let mut document = open_document();
    let mut page: *mut ColorPrintPage = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_page_prepare(document, 0, 72, &mut page) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { color_print_page_prepare(document, 2, 72, &mut page) },
        INVALID_ARGUMENT
    );
    assert!(page.is_null());
    assert_eq!(
        unsafe { color_print_page_prepare(document, 1, 72, &mut page) },
        OK
    );
    // The page owns what it needs, so the document can go immediately.
    unsafe { color_print_document_free(&mut document) };
    assert!(document.is_null());

    assert!(unsafe { color_print_page_width(page) } > 0);
    assert!(unsafe { color_print_page_height(page) } > 0);
    let plates = unsafe { color_print_page_plate_count(page) };
    assert!(plates >= 4);
    assert_eq!(unsafe { color_print_page_width(ptr::null()) }, 0);

    let mut name = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_page_plate_name(page, plates, &mut name) },
        INVALID_ARGUMENT
    );
    assert_eq!(
        unsafe { color_print_page_plate_name(page, 0, &mut name) },
        OK
    );
    let cyan = unsafe { std::slice::from_raw_parts(name.data, name.len) };
    assert_eq!(cyan, b"Cyan");
    unsafe { color_print_owned_bytes_free(&mut name) };
    assert!(name.data.is_null() && name.len == 0);

    unsafe { color_print_page_free(&mut page) };
    assert!(page.is_null());
}

#[test]
fn strip_output_is_bounded_and_reports_the_required_length() {
    let mut document = open_document();
    let mut page: *mut ColorPrintPage = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_page_prepare(document, 1, 72, &mut page) },
        OK
    );
    unsafe { color_print_document_free(&mut document) };

    let mut strip: *mut ColorPrintStrip = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_page_render_strip(page, 0, 0, 0, &mut strip) },
        INVALID_ARGUMENT
    );
    assert!(strip.is_null());
    // A one-sample budget cannot hold one row of one plate.
    assert_eq!(
        unsafe { color_print_page_render_strip(page, 0, 1, 1, &mut strip) },
        LIMIT
    );
    assert!(strip.is_null());
    assert_eq!(
        unsafe { color_print_page_render_strip(page, 0, 1, 0, &mut strip) },
        OK
    );

    let width = unsafe { color_print_strip_width(strip) };
    assert_eq!(width, unsafe { color_print_page_width(page) });
    assert_eq!(unsafe { color_print_strip_rows(strip) }, 1);
    assert_eq!(unsafe { color_print_strip_plate_count(strip) }, unsafe {
        color_print_page_plate_count(page)
    });
    let len = unsafe { color_print_strip_plane_len(strip, 0) };
    assert_eq!(len, width as usize);
    assert_eq!(unsafe { color_print_strip_plane_len(strip, 99) }, 0);

    let mut tiny = 0u16;
    let mut written = usize::MAX;
    assert_eq!(
        unsafe { color_print_strip_read_plane(strip, 0, &mut tiny, 1, &mut written) },
        LIMIT
    );
    assert_eq!(written, len);

    let mut plane = vec![0u16; len];
    assert_eq!(
        unsafe { color_print_strip_read_plane(strip, 0, plane.as_mut_ptr(), len, &mut written) },
        OK
    );
    assert_eq!(written, len);
    assert_eq!(
        unsafe { color_print_strip_read_plane(strip, 0, plane.as_mut_ptr(), len, ptr::null_mut()) },
        INVALID_ARGUMENT
    );

    unsafe { color_print_page_free(&mut page) };
    // The strip is independent of the page that rendered it.
    assert_eq!(unsafe { color_print_strip_width(strip) }, width);
    unsafe { color_print_strip_free(&mut strip) };
    assert!(strip.is_null());
}

#[test]
fn cancellation_is_shared_and_cooperative() {
    let mut cancel: *mut ColorPrintCancellation = color_print_cancellation_new();
    assert!(!cancel.is_null());
    assert_eq!(unsafe { color_print_cancellation_is_cancelled(cancel) }, 0);
    // A lost handle must stop work rather than report "not cancelled".
    assert_eq!(
        unsafe { color_print_cancellation_is_cancelled(ptr::null()) },
        1
    );

    let mut document: *mut ColorPrintDocument = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_document_open(FIXTURE.as_ptr(), FIXTURE.len(), cancel, &mut document)
        },
        OK
    );
    unsafe { color_print_cancellation_cancel(cancel) };
    assert_eq!(unsafe { color_print_cancellation_is_cancelled(cancel) }, 1);

    // The document took its own reference, so it still sees the set token.
    let mut page: *mut ColorPrintPage = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_page_prepare(document, 1, 72, &mut page) },
        CANCELLED
    );
    assert!(page.is_null());
    unsafe { color_print_document_free(&mut document) };

    unsafe { color_print_cancellation_free(&mut cancel) };
    assert!(cancel.is_null());
    unsafe { color_print_cancellation_free(&mut cancel) };
}

#[test]
fn c_abi_preflight_and_inspect_match_sdk_on_analytical_fixture()
-> Result<(), Box<dyn std::error::Error>> {
    let sdk_preflight = preflight_json(&PreflightRequest::new(FIXTURE))?;
    let sdk_inspect = inspect_json(FIXTURE)?;

    let mut c_preflight_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    let preflight_status = unsafe {
        color_print_preflight_v1(
            FIXTURE.as_ptr(),
            FIXTURE.len(),
            ptr::null(),
            0,
            &mut c_preflight_slot,
        )
    };
    assert_eq!(preflight_status, OK);
    assert!(!c_preflight_slot.data.is_null() && c_preflight_slot.len > 0);
    let c_preflight =
        unsafe { std::slice::from_raw_parts(c_preflight_slot.data, c_preflight_slot.len) }.to_vec();
    unsafe { color_print_owned_bytes_free(&mut c_preflight_slot) };
    assert!(c_preflight_slot.data.is_null() && c_preflight_slot.len == 0);

    let mut c_inspect_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    let inspect_status =
        unsafe { color_print_inspect_v1(FIXTURE.as_ptr(), FIXTURE.len(), &mut c_inspect_slot) };
    assert_eq!(inspect_status, OK);
    assert!(!c_inspect_slot.data.is_null() && c_inspect_slot.len > 0);
    let c_inspect =
        unsafe { std::slice::from_raw_parts(c_inspect_slot.data, c_inspect_slot.len) }.to_vec();
    unsafe { color_print_owned_bytes_free(&mut c_inspect_slot) };
    assert!(c_inspect_slot.data.is_null() && c_inspect_slot.len == 0);

    assert_eq!(c_preflight, sdk_preflight);
    assert_eq!(c_inspect, sdk_inspect);

    // Cross-check the envelope identities carried inside the identical JSON bytes.
    let document = PrintDocument::open(Arc::from(FIXTURE), InspectLimits::default())?;
    let preflight_env = document.preflight(None)?;
    let inspect_env = document.inspect()?;
    assert_eq!(preflight_env.schema_version, SCHEMA_VERSION);
    assert_eq!(inspect_env.schema_version, SCHEMA_VERSION);
    assert_eq!(preflight_env.source.sha256, inspect_env.source.sha256);
    assert!(!preflight_env.source.sha256.is_empty());
    assert!(!preflight_env.profile.sha256.is_empty());

    let preflight_text = std::str::from_utf8(&c_preflight)?;
    let inspect_text = std::str::from_utf8(&c_inspect)?;
    assert!(preflight_text.contains(&format!("\"schema_version\":{SCHEMA_VERSION}")));
    assert!(preflight_text.contains(&format!("\"sha256\":\"{}\"", preflight_env.source.sha256)));
    assert!(preflight_text.contains(&format!("\"sha256\":\"{}\"", preflight_env.profile.sha256)));
    assert!(preflight_text.contains("\"report\":"));
    assert!(inspect_text.contains(&format!("\"schema_version\":{SCHEMA_VERSION}")));
    assert!(inspect_text.contains(&format!("\"sha256\":\"{}\"", inspect_env.source.sha256)));
    assert!(inspect_text.contains("\"report\":"));

    Ok(())
}

fn take_owned(slot: &mut ColorPrintOwnedBytes) -> Vec<u8> {
    assert!(!slot.data.is_null() && slot.len > 0);
    let bytes = unsafe { std::slice::from_raw_parts(slot.data, slot.len) }.to_vec();
    unsafe { color_print_owned_bytes_free(slot) };
    assert!(slot.data.is_null() && slot.len == 0);
    bytes
}

#[test]
fn unified_document_inspect_preflight_and_sha256_match_v1_and_honor_cancellation()
-> Result<(), Box<dyn std::error::Error>> {
    assert_eq!(color_print_abi_version(), ABI_VERSION);
    assert_eq!(color_print_abi_minor_version(), ABI_MINOR_VERSION);

    let sdk_preflight = preflight_json(&PreflightRequest::new(FIXTURE))?;
    let sdk_inspect = inspect_json(FIXTURE)?;
    let sdk_doc = PrintDocument::open(Arc::from(FIXTURE), InspectLimits::default())?;

    let mut doc = open_document();
    let mut inspect_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_document_inspect(doc, ptr::null(), &mut inspect_slot) },
        OK
    );
    assert_eq!(take_owned(&mut inspect_slot), sdk_inspect);

    let mut preflight_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe {
            color_print_document_preflight(doc, ptr::null(), 0, ptr::null(), &mut preflight_slot)
        },
        OK
    );
    // Non-empty slot rejected without clobbering existing buffer.
    let saved_ptr = preflight_slot.data;
    let saved_len = preflight_slot.len;
    assert_eq!(
        unsafe {
            color_print_document_preflight(doc, ptr::null(), 0, ptr::null(), &mut preflight_slot)
        },
        INVALID_ARGUMENT
    );
    assert_eq!(preflight_slot.data, saved_ptr);
    assert_eq!(preflight_slot.len, saved_len);
    assert_eq!(take_owned(&mut preflight_slot), sdk_preflight);

    let mut sha_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_document_source_sha256(doc, &mut sha_slot) },
        OK
    );
    assert_eq!(
        take_owned(&mut sha_slot),
        sdk_doc.source().sha256.as_bytes()
    );

    // Per-call cancellation returns status 4 even when the document token is unset.
    let mut cancel = color_print_cancellation_new();
    unsafe { color_print_cancellation_cancel(cancel) };
    assert_eq!(
        unsafe { color_print_document_inspect(doc, cancel, &mut inspect_slot) },
        CANCELLED
    );
    assert_eq!(
        unsafe { color_print_document_preflight(doc, ptr::null(), 0, cancel, &mut preflight_slot) },
        CANCELLED
    );

    unsafe { color_print_cancellation_free(&mut cancel) };
    unsafe { color_print_document_free(&mut doc) };
    Ok(())
}

#[test]
fn proof_session_handles_rgb8_rgb16_png_and_rgb_f16_buffer_after_document_free()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = press_icc_bytes() else {
        eprintln!("skipping proof_session FFI test: PSOcoated_v3.icc not found");
        return Ok(());
    };
    let mut doc = open_document();
    let mut opts = ColorPrintProofOptions {
        struct_size: size_of::<ColorPrintProofOptions>(),
        mode: COLOR_PRINT_PROOF_MODE_PAPER,
        intent: COLOR_PRINT_PROOF_INTENT_RELATIVE,
        bpc: 1,
        dpi: 72,
        format: COLOR_PRINT_PROOF_FORMAT_RGB8,
    };

    // Invalid struct_size rejected.
    let mut bad_opts = opts;
    bad_opts.struct_size = 4;
    let mut ps_bad: *mut ColorPrintProofSession = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_proof_session_open(
                doc,
                press.as_ptr(),
                press.len(),
                ptr::null(),
                0,
                &bad_opts,
                &mut ps_bad,
            )
        },
        INVALID_ARGUMENT
    );
    assert!(ps_bad.is_null());

    let mut ps8: *mut ColorPrintProofSession = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_proof_session_open(
                doc,
                press.as_ptr(),
                press.len(),
                ptr::null(),
                0,
                &opts,
                &mut ps8,
            )
        },
        OK
    );

    opts.format = COLOR_PRINT_PROOF_FORMAT_RGB16;
    let mut ps16: *mut ColorPrintProofSession = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_proof_session_open(
                doc,
                press.as_ptr(),
                press.len(),
                ptr::null(),
                0,
                &opts,
                &mut ps16,
            )
        },
        OK
    );

    opts.format = COLOR_PRINT_PROOF_FORMAT_RGB_F16;
    let mut psf16: *mut ColorPrintProofSession = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_proof_session_open(
                doc,
                press.as_ptr(),
                press.len(),
                ptr::null(),
                0,
                &opts,
                &mut psf16,
            )
        },
        OK
    );

    // Free document immediately: child proof sessions keep Arc<PrintDocument> alive.
    unsafe { color_print_document_free(&mut doc) };
    assert!(doc.is_null());

    // RGB8 PNG: IHDR bit depth = 8 + iCCP.
    let mut png8_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_proof_session_proof_page_png(ps8, 1, ptr::null(), &mut png8_slot) },
        OK
    );
    let png8 = take_owned(&mut png8_slot);
    assert!(png8.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(png8[24], 8);
    assert!(png8.windows(4).any(|w| w == b"iCCP"));

    // RGB16 PNG: IHDR bit depth = 16 + iCCP + 16-bit Precision text chunk.
    let mut png16_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_proof_session_proof_page_png(ps16, 1, ptr::null(), &mut png16_slot) },
        OK
    );
    let png16 = take_owned(&mut png16_slot);
    assert!(png16.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(png16[24], 16);
    assert!(png16.windows(4).any(|w| w == b"iCCP"));
    assert!(png16.windows(12).any(|w| w == b"16-bit RGB16"));

    // RGB_F16 PNG must return UNSUPPORTED (6).
    let mut png_f16_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe {
            color_print_proof_session_proof_page_png(psf16, 1, ptr::null(), &mut png_f16_slot)
        },
        UNSUPPORTED
    );
    assert!(png_f16_slot.data.is_null() && png_f16_slot.len == 0);

    // RGB_F16 buffer: verify dimensions, stride, LIMIT retry, valid binary16 pixels, ICC & JSON.
    verify_rgb_f16_proof_buffer(psf16)?;

    unsafe { color_print_proof_session_free(&mut ps8) };
    unsafe { color_print_proof_session_free(&mut ps16) };
    unsafe { color_print_proof_session_free(&mut psf16) };
    unsafe { color_print_proof_session_free(&mut psf16) };
    Ok(())
}

fn verify_rgb_f16_proof_buffer(
    psf16: *mut ColorPrintProofSession,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut buf: *mut ColorPrintProofBuffer = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_proof_session_proof_page_buffer(psf16, 1, ptr::null(), &mut buf) },
        OK
    );
    let w = unsafe { color_print_proof_buffer_width(buf) };
    let h = unsafe { color_print_proof_buffer_height(buf) };
    assert!(w > 0 && h > 0);
    assert_eq!(
        unsafe { color_print_proof_buffer_format(buf) },
        COLOR_PRINT_PROOF_FORMAT_RGB_F16
    );
    assert_eq!(
        unsafe { color_print_proof_buffer_row_stride_bytes(buf) },
        (w as usize) * 6
    );
    let byte_len = unsafe { color_print_proof_buffer_byte_len(buf) };
    assert_eq!(byte_len, (w as usize) * (h as usize) * 6);

    let mut tiny = [0u8; 4];
    let mut written = 0usize;
    assert_eq!(
        unsafe {
            color_print_proof_buffer_read_pixels(buf, tiny.as_mut_ptr(), tiny.len(), &mut written)
        },
        LIMIT
    );
    assert_eq!(written, byte_len);

    let mut raw = vec![0u8; byte_len];
    assert_eq!(
        unsafe {
            color_print_proof_buffer_read_pixels(buf, raw.as_mut_ptr(), raw.len(), &mut written)
        },
        OK
    );
    assert_eq!(written, byte_len);
    for &pair in raw.as_chunks::<2>().0 {
        let bits = u16::from_ne_bytes(pair);
        let v = f16_bits_to_f32(bits);
        assert!(v.is_finite() && (0.0..=1.0).contains(&v));
    }

    let mut icc_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_proof_buffer_icc_profile(buf, &mut icc_slot) },
        OK
    );
    let icc_bytes = take_owned(&mut icc_slot);
    assert!(icc_bytes.len() > 128);

    let mut prov_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_proof_buffer_provenance_json(buf, &mut prov_slot) },
        OK
    );
    let prov_text = String::from_utf8(take_owned(&mut prov_slot))?;
    assert!(prov_text.contains("\"rgb_f16\""));
    assert!(prov_text.contains("\"display_icc_encoded\""));

    unsafe { color_print_proof_buffer_free(&mut buf) };
    assert!(buf.is_null());
    unsafe { color_print_proof_buffer_free(&mut buf) };
    Ok(())
}

#[test]
fn plate_set_and_plate_proof_session_handle_lifecycle_and_views()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = press_icc_bytes() else {
        eprintln!("skipping plate_proof_session FFI test: PSOcoated_v3.icc not found");
        return Ok(());
    };
    let mut doc = open_document();
    let backend = ColorPrintBackendConfig {
        struct_size: size_of::<ColorPrintBackendConfig>(),
        policy: COLOR_PRINT_BACKEND_NATIVE_ONLY,
        gs_path: ptr::null(),
        gs_path_len: 0,
        gs_timeout_ms: 0,
    };
    let mut plates: *mut ColorPrintPlateSet = ptr::null_mut();
    assert_eq!(
        unsafe { color_print_plate_set_load(doc, 1, 72, &backend, 0, ptr::null(), &mut plates) },
        OK
    );
    unsafe { color_print_document_free(&mut doc) };

    let w = unsafe { color_print_plate_set_width(plates) };
    let h = unsafe { color_print_plate_set_height(plates) };
    let count = unsafe { color_print_plate_set_plate_count(plates) };
    assert!(w > 0 && h > 0 && count >= 4);
    assert!(unsafe { color_print_plate_set_max_process_tac_units(plates) } > 0);

    let mut name_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe { color_print_plate_set_plate_name(plates, 0, &mut name_slot) },
        OK
    );
    assert_eq!(take_owned(&mut name_slot), b"Cyan");
    assert_eq!(
        unsafe { color_print_plate_set_plate_name(plates, count, &mut name_slot) },
        INVALID_ARGUMENT
    );

    let mut pps: *mut ColorPrintPlateProofSession = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_plate_proof_session_open(
                press.as_ptr(),
                press.len(),
                ptr::null(),
                0,
                COLOR_PRINT_PROOF_MODE_PAPER,
                &mut pps,
            )
        },
        OK
    );

    // Invalid ncl2 ICC rejected cleanly with status 1.
    assert_eq!(
        unsafe {
            color_print_plate_proof_session_add_named_color_icc(pps, press.as_ptr(), press.len())
        },
        INVALID_ARGUMENT
    );

    let mut mask = vec![1u8; count as usize];
    mask[1] = 0; // disable Magenta

    for (view_mode, format) in [
        (
            COLOR_PRINT_VIEW_PRESS_SIMULATION,
            COLOR_PRINT_PROOF_FORMAT_RGB16,
        ),
        (COLOR_PRINT_VIEW_SINGLE_PLATE, COLOR_PRINT_PROOF_FORMAT_RGB8),
        (
            COLOR_PRINT_VIEW_PROCESS_TAC,
            COLOR_PRINT_PROOF_FORMAT_RGB_F16,
        ),
        (
            COLOR_PRINT_VIEW_DISPLAY_GAMUT_WARNING,
            COLOR_PRINT_PROOF_FORMAT_RGB16,
        ),
    ] {
        let view_cfg = ColorPrintPlateViewConfig {
            struct_size: size_of::<ColorPrintPlateViewConfig>(),
            view_mode,
            single_plate_index: 0,
            tac_limit_percent: 300,
            _reserved: 0,
            gamut_threshold_de00: 2.0,
        };
        let mut buf: *mut ColorPrintProofBuffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                color_print_plate_set_render_view(
                    plates,
                    pps,
                    mask.as_ptr(),
                    mask.len(),
                    &view_cfg,
                    format,
                    ptr::null(),
                    &mut buf,
                )
            },
            OK
        );
        assert_eq!(unsafe { color_print_proof_buffer_format(buf) }, format);
        let bpp = if format == COLOR_PRINT_PROOF_FORMAT_RGB8 {
            3
        } else {
            6
        };
        assert_eq!(
            unsafe { color_print_proof_buffer_byte_len(buf) },
            (w as usize) * (h as usize) * bpp
        );
        unsafe { color_print_proof_buffer_free(&mut buf) };
    }

    // NULL session works for SINGLE_PLATE, rejected for PRESS_SIMULATION.
    let mut single_cfg = ColorPrintPlateViewConfig {
        struct_size: size_of::<ColorPrintPlateViewConfig>(),
        view_mode: COLOR_PRINT_VIEW_SINGLE_PLATE,
        single_plate_index: 0,
        tac_limit_percent: 0,
        _reserved: 0,
        gamut_threshold_de00: 2.0,
    };
    let mut sbuf: *mut ColorPrintProofBuffer = ptr::null_mut();
    assert_eq!(
        unsafe {
            color_print_plate_set_render_view(
                plates,
                ptr::null(),
                ptr::null(),
                0,
                &single_cfg,
                COLOR_PRINT_PROOF_FORMAT_RGB16,
                ptr::null(),
                &mut sbuf,
            )
        },
        OK
    );
    unsafe { color_print_proof_buffer_free(&mut sbuf) };

    single_cfg.view_mode = COLOR_PRINT_VIEW_PRESS_SIMULATION;
    assert_eq!(
        unsafe {
            color_print_plate_set_render_view(
                plates,
                ptr::null(),
                ptr::null(),
                0,
                &single_cfg,
                COLOR_PRINT_PROOF_FORMAT_RGB8,
                ptr::null(),
                &mut sbuf,
            )
        },
        INVALID_ARGUMENT
    );

    // Cursor sampling with and without session.
    let mut sample_slot = ColorPrintOwnedBytes {
        data: ptr::null_mut(),
        len: 0,
    };
    assert_eq!(
        unsafe {
            color_print_plate_set_sample_json(
                plates,
                pps,
                mask.as_ptr(),
                mask.len(),
                10,
                14,
                300,
                2.0,
                &mut sample_slot,
            )
        },
        OK
    );
    let sample_text = String::from_utf8(take_owned(&mut sample_slot))?;
    assert!(sample_text.contains("\"process_cmyk_u16\":[65535,65535,0,0]"));
    assert!(sample_text.contains("\"display_rgb8\""));

    assert_eq!(
        unsafe {
            color_print_plate_set_sample_json(
                plates,
                ptr::null(),
                ptr::null(),
                0,
                10,
                14,
                0,
                2.0,
                &mut sample_slot,
            )
        },
        OK
    );
    let raw_sample_text = String::from_utf8(take_owned(&mut sample_slot))?;
    assert!(raw_sample_text.contains("\"process_tac_units\":20000"));

    // Out-of-bounds pixel rejected.
    assert_eq!(
        unsafe {
            color_print_plate_set_sample_json(
                plates,
                pps,
                ptr::null(),
                0,
                w + 1,
                h + 1,
                300,
                2.0,
                &mut sample_slot,
            )
        },
        INVALID_ARGUMENT
    );

    unsafe { color_print_plate_proof_session_free(&mut pps) };
    unsafe { color_print_plate_proof_session_free(&mut pps) };
    unsafe { color_print_plate_set_free(&mut plates) };
    unsafe { color_print_plate_set_free(&mut plates) };
    Ok(())
}
