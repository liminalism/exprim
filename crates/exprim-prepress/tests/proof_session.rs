//! Multipage proof session and background export worker contracts.

mod common;

use exprim_core::test_support::builder::PdfBuilder;
use exprim_prepress::{
    Cancellation, DISPLAY_ICC_ENCODED, Error, ExportJob, ExportWorker, PrintDocument, ProofConfig,
    ProofFormat, ProofIntent, ProofMode, ProofPixels, ProofRequest, ProofSession,
    f16::f16_bits_to_f32,
};
use std::num::NonZeroU32;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;

/// A two-page PDF where every page paints a filled CMYK rectangle.
fn multipage() -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] /Contents 5 0 R >>",
    );
    pdf.add_object(
        4,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] /Contents 6 0 R >>",
    );
    pdf.add_stream(5, "", b"1 0 0 0 k 4 10 8 10 re f");
    pdf.add_stream(6, "", b"0 1 0 0 k 8 10 4 10 re f");
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn dpi(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
}

fn page(value: u32) -> NonZeroU32 {
    NonZeroU32::new(value).unwrap_or(NonZeroU32::MIN)
}

fn document(pdf: &[u8]) -> Result<PrintDocument, Error> {
    PrintDocument::open(Arc::from(pdf), Default::default())
}

fn config() -> ProofConfig {
    ProofConfig::new(ProofMode::Paper, ProofIntent::Relative, false, dpi(72))
}

#[test]
fn session_reuses_one_pipeline_across_pages() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let document = document(&pdf)?;
    let mut session = ProofSession::new(&document, config(), press, None)?;
    assert_eq!(session.config(), config());
    assert!(!session.press_sha256().is_empty());
    assert!(!session.display_sha256().is_empty());
    let scratch = session.scratch_bytes();

    let first = session.proof_page(page(1), &Cancellation::default())?;
    let again = session.proof_page(page(1), &Cancellation::default())?;
    let second = session.proof_page(page(2), &Cancellation::default())?;

    assert_eq!(first.page, 1);
    assert_eq!(second.page, 2);
    assert_eq!(first.rgb8, again.rgb8);
    assert_ne!(first.rgb8, second.rgb8);
    assert_eq!(first.press_sha256, second.press_sha256);
    assert_eq!(session.scratch_bytes(), scratch);
    assert!(first.approximate);
    Ok(())
}

#[test]
fn one_shot_api_matches_the_session() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let document = document(&pdf)?;
    let request = ProofRequest::new(press, page(2), dpi(72));
    let one_shot = document.proof(&request)?;

    let mut session = ProofSession::new(&document, config(), press, None)?;
    let from_session = session.proof_page(page(2), &Cancellation::default())?;

    assert_eq!(one_shot.rgb8, from_session.rgb8);
    assert_eq!(one_shot.dimensions(), from_session.dimensions());
    assert_eq!(one_shot.source_sha256, from_session.source_sha256);
    Ok(())
}

#[test]
fn out_of_range_dpi_is_a_typed_argument_error() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let document = document(&pdf)?;
    let fast = ProofConfig::new(ProofMode::Paper, ProofIntent::Relative, false, dpi(100_000));
    let mut session = ProofSession::new(&document, fast, press, None)?;
    let result = session.proof_page(page(1), &Cancellation::default());
    assert!(
        matches!(
            result,
            Err(Error::InvalidArgument(
                exprim_prepress::ArgumentError::DpiOutOfRange { .. }
            ))
        ),
        "{result:?}"
    );
    Ok(())
}

#[test]
fn worker_measures_memory_and_latency_per_page() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let document = document(&pdf)?;
    let session = ProofSession::new(&document, config(), press, None)?;
    let mut worker = ExportWorker::new(session);
    let jobs = [ExportJob::new(page(1)), ExportJob::new(page(2))];
    let (results, report) = worker.export_all(&jobs, &Cancellation::default());

    assert_eq!(report.pages.len(), 2);
    assert_eq!(report.skipped, 0);
    assert_eq!(report.pages[0].page, 1);
    assert_eq!(report.pages[1].page, 2);
    assert_eq!(
        report.total_micros,
        report.pages.iter().map(|m| m.elapsed_micros).sum::<u64>()
    );
    assert_eq!(
        report.peak_bytes,
        report.pages.iter().map(|m| m.peak_bytes).max().unwrap_or(0)
    );
    for outcome in results {
        let outcome = outcome?;
        assert!(outcome.metrics.output_bytes > 0);
        assert!(outcome.metrics.peak_bytes >= outcome.metrics.output_bytes * 2);
        assert_eq!(outcome.metrics.output_bytes, outcome.image.rgb8.len());
    }
    Ok(())
}

#[test]
fn cancelled_batch_skips_remaining_jobs() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let document = document(&pdf)?;
    let session = ProofSession::new(&document, config(), press, None)?;
    let mut worker = ExportWorker::new(session);
    let token = Arc::new(AtomicBool::new(true));
    let cancellation = Cancellation::new(token);
    let jobs = [ExportJob::new(page(1)), ExportJob::new(page(2))];
    let (results, report) = worker.export_all(&jobs, &cancellation);

    assert_eq!(report.skipped, 2);
    assert!(report.pages.is_empty());
    assert!(
        results
            .iter()
            .all(|result| matches!(result, Err(Error::Cancelled)))
    );
    Ok(())
}

#[test]
fn background_thread_exports_and_stops_on_cancel() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let token = Arc::new(AtomicBool::new(false));
    let worker_token = token.clone();
    let handle = thread::spawn(move || {
        let document = document(&pdf)?;
        let session = ProofSession::new(&document, config(), press, None)?;
        let mut worker = ExportWorker::new(session);
        let cancellation = Cancellation::new(worker_token);
        Ok::<_, Error>(
            worker
                .export(ExportJob::new(page(1)), &cancellation)
                .map(|o| o.metrics),
        )
    });

    token.store(true, Ordering::Relaxed);
    let metrics = handle.join().map_err(|_| "worker thread panicked")??;
    // Either the page finished before the flag was seen, or it was cancelled.
    match metrics {
        Ok(metrics) => assert_eq!(metrics.page, 1),
        Err(Error::Cancelled) => {}
        Err(other) => return Err(other.into()),
    }
    Ok(())
}

#[test]
#[allow(
    clippy::cognitive_complexity,
    reason = "end-to-end integration test comparing RGB8, RGB16, and RGBF16 proof buffers"
)]
fn proof_session_supports_rgb8_rgb16_and_rgb_f16_buffers_with_shared_document()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let pdf = multipage();
    let doc = Arc::new(document(&pdf)?);

    let cfg8 = ProofConfig::new(ProofMode::Paper, ProofIntent::Relative, true, dpi(72))
        .with_format(ProofFormat::Rgb8);
    let cfg16 = cfg8.with_format(ProofFormat::Rgb16);
    let cfg_f16 = cfg8.with_format(ProofFormat::RgbF16);

    let mut s8 = ProofSession::from_shared(Arc::clone(&doc), cfg8, press, None)?;
    let mut s16 = ProofSession::from_shared(Arc::clone(&doc), cfg16, press, None)?;
    let mut sf16 = ProofSession::from_shared(Arc::clone(&doc), cfg_f16, press, None)?;
    // Child sessions retain their own Arc<PrintDocument>.
    drop(doc);

    let b8 = s8.proof_page_buffer(page(1), &Cancellation::default())?;
    let b16 = s16.proof_page_buffer(page(1), &Cancellation::default())?;
    let bf16 = sf16.proof_page_buffer(page(1), &Cancellation::default())?;

    assert_eq!(b8.dimensions(), b16.dimensions());
    assert_eq!(b8.dimensions(), bf16.dimensions());
    let pixel_count = (b8.width as usize) * (b8.height as usize);
    assert_eq!(b8.byte_len(), pixel_count * 3);
    assert_eq!(b16.byte_len(), pixel_count * 6);
    assert_eq!(bf16.byte_len(), pixel_count * 6);
    assert_eq!(b8.row_stride_bytes(), (b8.width as usize) * 3);
    assert_eq!(b16.row_stride_bytes(), (b16.width as usize) * 6);
    assert_eq!(bf16.row_stride_bytes(), (bf16.width as usize) * 6);

    // Every buffer carries the exact display ICC profile bytes (built-in sRGB)
    // and consistent provenance.
    assert!(!b16.display_icc.is_empty());
    assert_eq!(b8.display_icc, b16.display_icc);
    assert_eq!(b16.display_icc, bf16.display_icc);
    assert_eq!(b16.provenance.format, ProofFormat::Rgb16);
    assert_eq!(bf16.provenance.format, ProofFormat::RgbF16);
    assert_eq!(b16.provenance.transfer_encoding, DISPLAY_ICC_ENCODED);
    assert_eq!(bf16.provenance.transfer_encoding, DISPLAY_ICC_ENCODED);

    // RGB16 rounds cleanly to RGB8 and matches RGBF16 within binary16 precision.
    let rgb8 = b8.pixels.as_rgb8().ok_or("expected rgb8")?;
    let rgb16 = b16.pixels.as_rgb16().ok_or("expected rgb16")?;
    let rgb_f16 = bf16.pixels.as_rgb_f16().ok_or("expected rgb_f16")?;
    for ((&c8, &c16), &cf16) in rgb8.iter().zip(rgb16).zip(rgb_f16) {
        assert_eq!(((u32::from(c16) + 128) / 257) as u8, c8);
        let decoded = f16_bits_to_f32(cf16);
        assert!(decoded.is_finite() && (0.0..=1.0).contains(&decoded));
        let expected = f32::from(c16) / 65_535.0;
        assert!(
            (decoded - expected).abs() <= 1e-3,
            "f16 mismatch: {decoded} vs {expected}"
        );
    }

    // Calling legacy RGB8 `proof_page` on an Rgb16 or RgbF16 session returns a
    // typed InvalidArgument rather than silently discarding precision.
    assert!(matches!(
        s16.proof_page(page(1), &Cancellation::default()),
        Err(Error::InvalidArgument(
            exprim_prepress::ArgumentError::ProofFormatMismatch {
                format: ProofFormat::Rgb16
            }
        ))
    ));
    assert!(matches!(
        sf16.proof_page(page(1), &Cancellation::default()),
        Err(Error::InvalidArgument(
            exprim_prepress::ArgumentError::ProofFormatMismatch {
                format: ProofFormat::RgbF16
            }
        ))
    ));

    // Host-byte serialization copies exact byte counts and rejects undersized buffers.
    let mut raw = vec![0u8; b16.byte_len()];
    assert_eq!(b16.pixels.write_host_bytes(&mut raw[..1]), None);
    assert_eq!(b16.pixels.write_host_bytes(&mut raw), Some(b16.byte_len()));
    assert!(matches!(b16.pixels, ProofPixels::Rgb16(_)));
    Ok(())
}

#[cfg(feature = "separation")]
#[test]
fn plate_proof_session_renders_rgb8_rgb16_and_rgb_f16_across_all_view_modes()
-> Result<(), Box<dyn std::error::Error>> {
    use exprim_prepress::plate_proof::{
        DEFAULT_GAMUT_THRESHOLD_DE00, DEFAULT_TAC_LIMIT_PERCENT, MAX_PLATE_PROOF_PIXELS,
        PlateProofSession, PlateSet, PlateViewMode, render_plate_without_press_buffer,
    };
    use exprim_prepress::separation::BackendChoice;

    let fixture: &[u8] = include_bytes!("fixtures/analytical-plates.pdf");
    let doc = document(fixture)?;
    let plates = PlateSet::load_page(
        &doc,
        page(1),
        dpi(72),
        &BackendChoice::NativeOnly,
        MAX_PLATE_PROOF_PIXELS,
        &Cancellation::default(),
    )?;
    let mask = plates.full_mask();
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let session = PlateProofSession::new(press, None, ProofMode::Paper)?;

    let views = [
        PlateViewMode::PressSimulation,
        PlateViewMode::SinglePlate { index: 0 },
        PlateViewMode::ProcessTac {
            limit_percent: DEFAULT_TAC_LIMIT_PERCENT,
        },
        PlateViewMode::DisplayGamutWarning {
            threshold_de00: DEFAULT_GAMUT_THRESHOLD_DE00,
        },
    ];

    for view in views {
        let img8 = session.render(
            &plates,
            &mask,
            view,
            DEFAULT_TAC_LIMIT_PERCENT,
            &Cancellation::default(),
        )?;
        let buf8 = session.render_buffer(
            &plates,
            &mask,
            view,
            DEFAULT_TAC_LIMIT_PERCENT,
            ProofFormat::Rgb8,
            &Cancellation::default(),
        )?;
        let buf16 = session.render_buffer(
            &plates,
            &mask,
            view,
            DEFAULT_TAC_LIMIT_PERCENT,
            ProofFormat::Rgb16,
            &Cancellation::default(),
        )?;
        let buf_f16 = session.render_buffer(
            &plates,
            &mask,
            view,
            DEFAULT_TAC_LIMIT_PERCENT,
            ProofFormat::RgbF16,
            &Cancellation::default(),
        )?;

        assert_eq!(buf8.pixels.as_rgb8(), Some(img8.rgb8.as_slice()));
        assert_eq!(buf16.format(), ProofFormat::Rgb16);
        assert_eq!(buf_f16.format(), ProofFormat::RgbF16);
        assert_eq!(buf16.provenance.format, ProofFormat::Rgb16);
        assert_eq!(buf_f16.provenance.format, ProofFormat::RgbF16);
        assert_eq!(buf16.display_icc.as_ref(), session.display_icc());
        assert_eq!(buf_f16.display_icc.as_ref(), session.display_icc());
        let expected_samples =
            (plates.geometry.width_px as usize) * (plates.geometry.height_px as usize) * 3;
        let samples16 = buf16.pixels.as_rgb16().ok_or("expected rgb16")?;
        let samples_f16 = buf_f16.pixels.as_rgb_f16().ok_or("expected rgb_f16")?;
        assert_eq!(samples16.len(), expected_samples);
        assert_eq!(samples_f16.len(), expected_samples);
        for (&s16, &sf16) in samples16.iter().zip(samples_f16) {
            let v = f16_bits_to_f32(sf16);
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            let expected = f32::from(s16) / 65_535.0;
            assert!((v - expected).abs() <= 1e-3);
        }
    }

    // Without-press buffer helper works for SinglePlate & ProcessTac in Rgb16/RgbF16.
    let single16 = render_plate_without_press_buffer(
        &plates,
        PlateViewMode::SinglePlate { index: 0 },
        ProofFormat::Rgb16,
        &Cancellation::default(),
    )?;
    assert_eq!(single16.format(), ProofFormat::Rgb16);
    assert!(!single16.display_icc.is_empty());
    Ok(())
}

#[test]
fn soft_proof_reports_dropped_images() -> Result<(), Box<dyn std::error::Error>> {
    let Some(press) = common::press_icc_bytes() else {
        return Ok(());
    };
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] \
         /Resources << /XObject << /Bad 5 0 R >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"q 40 0 0 30 0 0 cm /Bad Do Q");
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Image /Width 8 /Height 8 \
         /ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode",
        b"not a jpeg",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    let doc = document(&pdf.into_bytes())?;

    let mut session = ProofSession::new(&doc, config(), press, None)?;
    let (buf, report) = session.proof_page_buffer_with_report(page(1), &Cancellation::default())?;
    assert_eq!(buf.format(), ProofFormat::Rgb8);
    assert_eq!(report.dropped_images, 1);
    assert!(report.blank);
    assert!(!report.notes.is_empty());

    let (img, one_shot_report) = doc.proof_with_report(&ProofRequest {
        press,
        display: None,
        page: page(1),
        dpi: dpi(72),
        mode: ProofMode::Paper,
        intent: ProofIntent::Relative,
        bpc: false,
        cancellation: Cancellation::default(),
    })?;
    assert_eq!(img.width, buf.width);
    assert_eq!(one_shot_report, report);
    Ok(())
}
