//! Reusable semantic, equivalence, and resource-limit oracles for fuzz targets.
//!
//! Any failed assertion panics immediately so libFuzzer captures the input as a
//! crash artifact with a minimal reproducer.

use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

use exprim::document::{DocumentSnapshot, PageIndex, ParseContext};
use exprim::image::Jbig2Codec;
use exprim::plates::{NativePagePlates, NativePlateOptions};
use exprim::prepress::{Cancellation, PrintDocument};
use exprim::proof::{ProofConfig, ProofIntent, ProofMode, ProofSession};
use exprim::print::compose::{
    ComposeOptions, compose_sheet_banded_with_report, compose_sheet_with_report,
};
use exprim::print::{Margins, NUp, PrintJob, PrintOptions, impose};
use exprim::print_ir::coverage::{CoveragePrecision, PageCoveragePlan};
use exprim::print_ir::capture_page_print;
use exprim::source::{OwnedBytesSource, PdfSource};
use exprim::{
    DeviceCrop, RasterPlane, RasterProduct, RenderReport, RenderSession, extract_metadata,
    extract_outline, has_text_layer, page_text, page_text_evidence, positioned_words,
};

use crate::limits::{
    coverage_limits, document_limits, inspect_limits, print_retention_limits,
    session_striped_tight_options, session_whole_options,
};

/// Hints about a generated PDF used to enable stricter semantic assertions.
#[derive(Debug, Clone, Copy, Default)]
pub struct OracleHints {
    /// True when the generator built a valid PDF with no intentional corruption.
    pub expect_valid: bool,
    /// Number of draws of a shared image on page 0.
    pub repeat_image_draws: usize,
    /// True when multiple pages share one `/JBIG2Globals` object.
    pub shared_jbig2_globals: bool,
}

fn plane_bytes(plane: &RasterPlane) -> &[u8] {
    match plane {
        RasterPlane::Rgb8(s) => s.as_bytes(),
        RasterPlane::Gray8(s) => {
            let len = s.stride.saturating_mul(s.height as usize);
            s.pixels.get(..len).unwrap_or(&s.pixels)
        }
    }
}

fn builtin_srgb_icc() -> &'static [u8] {
    static BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    BYTES
        .get_or_init(|| exprim::cmm::builtin("srgb").expect("built-in sRGB ICC must construct"))
        .as_slice()
}

fn assert_report_honesty(plane: &RasterPlane, report: &RenderReport, hints: OracleHints, ctx: &str) {
    if report.blank {
        assert!(
            report.has_dropped_content(),
            "{ctx}: report.blank=true without dropped content: {report:?}"
        );
        assert!(
            plane_bytes(plane).iter().all(|&b| b == 255),
            "{ctx}: report.blank=true but raster has non-white pixels"
        );
    }
    if hints.expect_valid {
        assert!(
            !report.has_dropped_content() && !report.limit_reached,
            "{ctx}: valid structured PDF unexpectedly dropped content: {report:?}"
        );
    }
}

fn check_one_product(
    whole: &RenderSession,
    striped: &RenderSession,
    whole_page: &Arc<exprim::CompiledDocumentPage>,
    striped_page: &Arc<exprim::CompiledDocumentPage>,
    product: &RasterProduct,
    hints: OracleHints,
    label: &str,
) {
    let Ok(plain) = whole.render(whole_page, product) else {
        return;
    };
    let in_place = whole
        .render_in_place(whole_page, product)
        .expect("render_in_place must succeed when render succeeded");
    let reported = whole
        .render_with_report(whole_page, product, None)
        .expect("render_with_report must succeed when render succeeded");
    let in_place_rep = whole
        .render_in_place_with_report(whole_page, product, None)
        .expect("render_in_place_with_report must succeed when render succeeded");
    let striped_rep = striped
        .render_with_report(striped_page, product, None)
        .expect("striped render_with_report must succeed when whole succeeded");

    assert_eq!(plane_bytes(&plain), plane_bytes(&in_place), "{label}: render != render_in_place");
    assert_eq!(plane_bytes(&plain), plane_bytes(&reported.plane), "{label}: render != render_with_report");
    assert_eq!(plane_bytes(&plain), plane_bytes(&in_place_rep.plane), "{label}: render != render_in_place_with_report");
    assert_eq!(plane_bytes(&plain), plane_bytes(&striped_rep.plane), "{label}: whole != forced-strip/tight-cache");
    assert_eq!(reported.report, in_place_rep.report, "{label}: report != in_place report");
    assert_eq!(reported.report.dropped_images, striped_rep.report.dropped_images, "{label}: strip dropped_images diverged");
    assert_eq!(reported.report.dropped_operations, striped_rep.report.dropped_operations, "{label}: strip dropped_operations diverged");
    assert_eq!(reported.report.blank, striped_rep.report.blank, "{label}: strip blank diverged");
    assert_report_honesty(&reported.plane, &reported.report, hints, label);
}

/// Exercise `RenderSession` across pages, formats, crops, strips, caches, and reports.
pub fn check_render_session_invariants(bytes: &[u8], password: Option<&str>, hints: OracleHints) {
    let shared: Arc<[u8]> = Arc::from(bytes);
    let src_a: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(Arc::clone(&shared)));
    let src_b: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(shared));
    let Ok(whole) = RenderSession::open_source_with_options(src_a, password, &session_whole_options())
    else {
        return;
    };
    let Ok(striped) =
        RenderSession::open_source_with_options(src_b, password, &session_striped_tight_options())
    else {
        return;
    };

    let pages = whole.page_count().min(3);
    let products = [
        ("rgb64", RasterProduct::rgb8(64, 64)),
        ("gray64", RasterProduct::gray8(64, 64)),
        ("rgb192", RasterProduct::rgb8(192, 192)),
        ("gray192", RasterProduct::gray8(192, 192)),
    ];
    for p in 0..pages {
        let Ok(wp) = whole.compile(p) else {
            continue;
        };
        let Ok(sp) = striped.compile(p) else {
            continue;
        };
        for (name, product) in &products {
            check_one_product(&whole, &striped, &wp, &sp, product, hints, name);
        }
        let cropped = RasterProduct::rgb8(192, 192).with_crop(DeviceCrop {
            x: 16,
            y: 16,
            width: 64,
            height: 64,
            page_width: 192,
            page_height: 192,
        });
        let _ = whole.render_with_report(&wp, &cropped, None);
        let _ = striped.render_with_report(&sp, &cropped, None);
    }

    if hints.repeat_image_draws >= 16 {
        let bytes_used = whole.cached_page_bytes();
        assert!(
            bytes_used < 4 * 1024 * 1024,
            "repeated shared image weighed too much in page cache: {bytes_used} bytes"
        );
    }
    whole.release_idle_memory();
    striped.release_idle_memory();
}

/// Exercise `exprim::print` imposition and verify full vs banded sheet composition.
pub fn check_print_compose_invariants(bytes: &[u8], password: Option<&str>) {
    let shared: Arc<[u8]> = Arc::from(bytes);
    let src: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(shared));
    let Ok(session) =
        RenderSession::open_source_with_options(src, password, &session_whole_options())
    else {
        return;
    };
    if session.page_count() == 0 {
        return;
    }
    for n_up in [NUp::One, NUp::Two] {
        check_compose_for_nup(&session, n_up);
    }
}

fn check_compose_for_nup(session: &RenderSession, n_up: NUp) {
    let opts = PrintOptions {
        n_up,
        ..PrintOptions::default()
    };
    let Ok(job) = PrintJob::from_session(session, opts) else {
        return;
    };
    let Ok(sheets) = impose(&job, Margins::ZERO) else {
        return;
    };
    let compose = ComposeOptions {
        dpi: 24.0,
        grayscale: matches!(n_up, NUp::Two),
        band_rows: 16,
        max_pixels: 1_000_000,
    };
    for sheet in sheets.iter().take(2) {
        let Ok((full, full_rep)) = compose_sheet_with_report(session, sheet, &compose) else {
            continue;
        };
        let mut banded = Vec::with_capacity(full.pixels.len());
        let banded_rep = compose_sheet_banded_with_report(session, sheet, &compose, |band| {
            banded.extend_from_slice(&band.pixels);
            Ok(())
        })
        .expect("banded compose must succeed when full compose succeeded");
        assert_eq!(full.pixels, banded, "print compose full != banded");
        assert_eq!(full_rep.dropped_images, banded_rep.dropped_images);
        assert_eq!(full_rep.dropped_operations, banded_rep.dropped_operations);
        assert_eq!(full_rep.blank, banded_rep.blank);
    }
}

/// Exercise `PrintDocument`, preflight, coverage plans, and native plate strips.
pub fn check_prepress_and_plates_invariants(bytes: &[u8], hints: OracleHints) {
    let shared: Arc<[u8]> = Arc::from(bytes);
    if let Ok(doc) = PrintDocument::open(Arc::clone(&shared), inspect_limits()) {
        let _ = doc.inspect();
        let _ = doc.preflight(None);
        check_proof_session(&doc);
    }

    let source: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(shared));
    let Ok(snapshot) = DocumentSnapshot::open(source, document_limits()) else {
        return;
    };
    let pages = snapshot.page_count().min(3);
    let shared_jbig2 = Jbig2Codec::new();
    let cov_limits = coverage_limits();
    let ret_limits = print_retention_limits();

    for p in 0..pages {
        let mut ctx = ParseContext::new();
        if let Ok(capture) = capture_page_print(&snapshot, PageIndex(p), &mut ctx, &ret_limits) {
            let _ = PageCoveragePlan::prepare_with_caches(
                &snapshot,
                PageIndex(p),
                &capture,
                72.0,
                CoveragePrecision::U8,
                &cov_limits,
                None,
                Some(&shared_jbig2),
                &mut ctx,
            );
        }
        check_native_plates_strip_invariance(&snapshot, p, &shared_jbig2);
    }

    if hints.shared_jbig2_globals && hints.expect_valid && pages >= 2 {
        assert!(
            shared_jbig2.globals_decode_count() <= 1,
            "shared JBIG2 globals decoded {} times across {pages} pages",
            shared_jbig2.globals_decode_count()
        );
    }
}

fn check_native_plates_strip_invariance(
    snapshot: &DocumentSnapshot,
    page: u32,
    shared_jbig2: &Jbig2Codec,
) {
    let mut ctx = ParseContext::new();
    let opts = NativePlateOptions {
        jbig2_codec: Some(shared_jbig2),
        coverage_limits: coverage_limits(),
        ..NativePlateOptions::default()
    };
    let Ok(plates) = NativePagePlates::prepare_with_options(
        snapshot,
        PageIndex(page),
        &mut ctx,
        &print_retention_limits(),
        72,
        &opts,
    ) else {
        return;
    };
    let [w, h] = plates.dimensions();
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > 256 * 256 {
        return;
    }
    let budget = 16 << 20;
    let Ok(full) = plates.render_strip(0, h, budget) else {
        return;
    };
    let step = 8u32;
    let mut row = 0u32;
    while row < h {
        let rows = step.min(h - row);
        let strip = plates
            .render_strip(row, rows, budget)
            .expect("sub-strip must succeed when full plate succeeded");
        assert_strip_rows_match(&full, &strip, row, rows, w);
        row += rows;
    }
    let _ = plates.trace_pixel(0, 0, 8);
    let _ = plates.trace_pixel(w / 2, h / 2, 8);
}

fn assert_strip_rows_match(
    full: &exprim::plates::PlateStrip,
    strip: &exprim::plates::PlateStrip,
    start_row: u32,
    rows: u32,
    width: u32,
) {
    assert_eq!(full.plane_count(), strip.plane_count());
    let row_len = width as usize;
    let start = start_row as usize * row_len;
    let len = rows as usize * row_len;
    for plane in 0..full.plane_count() {
        let full_plane = full.plane(plane).expect("full plate plane index in bounds");
        let strip_plane = strip.plane(plane).expect("strip plate plane index in bounds");
        let expected = &full_plane[start..start + len];
        assert_eq!(
            expected, strip_plane,
            "native plate plane {plane} differed at row {start_row}"
        );
    }
}

fn check_proof_session(doc: &PrintDocument) {
    if doc.page_count() == 0 {
        return;
    }
    let dpi = NonZeroU32::new(36).expect("non-zero dpi");
    let cfg = ProofConfig::new(ProofMode::Relative, ProofIntent::Relative, true, dpi);
    let icc = builtin_srgb_icc();
    let Ok(mut session) = ProofSession::new(doc, cfg, icc, None) else {
        return;
    };
    let cancel = Cancellation::default();
    if let Some(page1) = NonZeroU32::new(1) {
        let _ = session.proof_page_buffer_with_report(page1, &cancel);
    }
}

/// Exercise `exprim::doctor` (with and without image decoding) and text/metadata APIs.
pub fn check_doctor_and_text_invariants(bytes: &[u8], password: Option<&str>, expect_valid: bool) {
    let shared: Arc<[u8]> = Arc::from(bytes);
    let src_quick: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(Arc::clone(&shared)));
    let quick = exprim::doctor::examine_with_options(
        src_quick,
        document_limits(),
        password,
        exprim::doctor::ExamineOptions { decode_images: false },
    );
    let _ = quick.summary();

    let src_full: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(Arc::clone(&shared)));
    let full = exprim::doctor::examine_with_options(
        src_full,
        document_limits(),
        password,
        exprim::doctor::ExamineOptions { decode_images: true },
    );
    let _ = full.summary();

    if expect_valid {
        for status in &full.pages {
            if let Some(check) = &status.image_check {
                assert_eq!(
                    check.undecodable, 0,
                    "valid structured PDF had undecodable image on page {}: {check:?}",
                    status.index
                );
            }
        }
    }

    let src_sess: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(shared));
    let Ok(session) =
        RenderSession::open_source_with_options(src_sess, password, &session_whole_options())
    else {
        return;
    };
    let _ = extract_outline(&session);
    let _ = extract_metadata(&session);
    for p in 0..session.page_count().min(3) {
        let _ = has_text_layer(&session, p);
        let _ = page_text(&session, p);
        let _ = positioned_words(&session, p, 120, 120);
        let _ = page_text_evidence(&session, p, 120, 120);
    }
}

#[cfg(test)]
mod tests {
    use arbitrary::{Arbitrary, Unstructured};

    use super::*;
    use crate::pdf_gen::{PdfDocSpec, StressKind, StressSpec};

    #[test]
    fn structured_pdf_generator_and_oracles_have_zero_false_positives() {
        for seed in 0u64..24 {
            let mut raw = vec![0u8; 256];
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            for slot in &mut raw {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *slot = state as u8;
            }
            let mut u = Unstructured::new(&raw);
            let Ok(spec) = PdfDocSpec::arbitrary(&mut u) else {
                continue;
            };
            let generated = spec.serialize();
            let hints = OracleHints {
                expect_valid: generated.expect_valid,
                repeat_image_draws: generated.repeat_image_draws,
                shared_jbig2_globals: generated.shared_jbig2_globals,
            };
            check_render_session_invariants(&generated.bytes, generated.password.as_deref(), hints);
            check_print_compose_invariants(&generated.bytes, generated.password.as_deref());
            check_prepress_and_plates_invariants(&generated.bytes, hints);
            check_doctor_and_text_invariants(
                &generated.bytes,
                generated.password.as_deref(),
                hints.expect_valid,
            );
        }
    }

    #[test]
    fn stress_specs_satisfy_all_oracles() {
        for kind in [
            StressKind::RepeatedForm,
            StressKind::RepeatedRawImage,
            StressKind::RepeatedJpegImage,
            StressKind::SharedJbig2Pages,
            StressKind::Jp2HighAspect,
            StressKind::DeepTransparencyGroups,
        ] {
            let spec = StressSpec {
                kind,
                repeats: 8,
                pages: 1,
                image_side: 16,
                form_pad_kb: 4,
                seed: 7,
            };
            let generated = spec.serialize();
            let hints = OracleHints {
                expect_valid: generated.expect_valid,
                repeat_image_draws: generated.repeat_image_draws,
                shared_jbig2_globals: generated.shared_jbig2_globals,
            };
            check_render_session_invariants(&generated.bytes, generated.password.as_deref(), hints);
            check_print_compose_invariants(&generated.bytes, generated.password.as_deref());
            check_prepress_and_plates_invariants(&generated.bytes, hints);
            check_doctor_and_text_invariants(
                &generated.bytes,
                generated.password.as_deref(),
                hints.expect_valid,
            );
        }
    }
}
