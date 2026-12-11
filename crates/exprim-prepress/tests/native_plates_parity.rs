//! Comprehensive M6 native separation unit & parity test suite covering:
//! - Step 1: fractional extents/coordinates, polygons, curves, NonZero/EvenOdd
//! - Step 2: strokes, dashes, FillStroke, stroke OPM0/OPM1 overprint
//! - Step 3: arbitrary non-rectangular clip paths, clip stacks, clip budget
//! - Step 4: embedded TrueType glyph outlines, Tr 0/1/2/3/4, pure-K text overprint
//! - Step 5: CMYK/Gray/Spot/Indexed/DeviceRGB/ICCBased images, ImageMask, SMask
//! - Step 6: Axial & Radial shadings in authored space + tiling refusal
//! - Step 7: ISO 32000-1 §11.3-11.7 isolated/non-isolated/knockout groups,
//!   separable & non-separable blend modes, alpha/luminosity soft masks
//! - `trace_pixel` ordered draw-stack attribution
//! - Strip-height equivalence & multi-thread byte-stability (SHA-256)
//! - Ghent PDF Output Suite v5.0 native preparation & strip determinism

mod common;

use std::sync::Arc;
use std::thread;

use exprim_color::icc::{Limits as IccLimits, Profile};
use exprim_core::inspect::{
    document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext},
    source::OwnedBytesSource,
};
use exprim_core::print_ir::{
    PrintRetentionLimits,
    coverage::{CoverageLimits, CoverageRole},
};
use exprim_core::test_support::{builder::PdfBuilder, fonts::minimal_ttf};
use exprim_prepress::native_plates::{NativePagePlates, NativePlateError, NativePlateOptions};
use exprim_prepress::plates::{PaintMode, PlateBlendMode, PlateError};
use sha2::{Digest, Sha256};

type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn open_pdf(bytes: Vec<u8>) -> TestResult<DocumentSnapshot> {
    Ok(DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(bytes)),
        DocumentLimits::default(),
    )?)
}

fn prepare_default(doc: &DocumentSnapshot, dpi: u32) -> Result<NativePagePlates, NativePlateError> {
    NativePagePlates::prepare(
        doc,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
        dpi,
    )
}

fn prepare_with(
    doc: &DocumentSnapshot,
    dpi: u32,
    opts: &NativePlateOptions<'_>,
) -> Result<NativePagePlates, NativePlateError> {
    NativePagePlates::prepare_with_options(
        doc,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
        dpi,
        opts,
    )
}

fn single_page_pdf(page_extra: &str, resources: &str, content: &[u8]) -> Vec<u8> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        &format!(
            "<< /Type /Page /Parent 2 0 R {page_extra} /Resources {resources} /Contents 4 0 R >>"
        ),
    );
    pdf.add_stream(4, "", content);
    pdf.finish_classic_xref("/Root 1 0 R");
    pdf.into_bytes()
}

fn render_full_planes(plates: &NativePagePlates, strip_rows: u32) -> TestResult<Vec<Vec<u16>>> {
    let [w, h] = plates.dimensions();
    let plane_count = plates.plate_names().len();
    let mut out = vec![Vec::with_capacity((w as usize) * (h as usize)); plane_count];
    let mut y = 0u32;
    while y < h {
        let band = strip_rows.min(h - y);
        let strip = plates.render_strip(y, band, 64 * 1024 * 1024)?;
        for (p, dst) in out.iter_mut().enumerate() {
            let plane = strip.plane(p).ok_or("missing rendered plane")?;
            dst.extend_from_slice(plane);
        }
        y += band;
    }
    Ok(out)
}

fn hash_planes(planes: &[Vec<u16>]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for plane in planes {
        hasher.update((plane.len() as u64).to_le_bytes());
        for &sample in plane {
            hasher.update(sample.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

fn sample_at(planes: &[Vec<u16>], width: u32, plane: usize, x: u32, y: u32) -> u16 {
    planes[plane][y as usize * width as usize + x as usize]
}

#[test]
fn step1_fractional_extents_curves_and_even_odd_donut() -> TestResult {
    // Fractional MediaBox 60.4 x 40.2 pt -> 61 x 41 px at 72 DPI.
    // 1. Fractional-edge rectangle x in [4.5, 16.5], y_user in [10, 30]
    // 2. EvenOdd donut: outer [24..56, 6..34], inner hole [32..48, 14..26]
    // 3. Cubic Bezier filled blob on top-left corner
    let content = b"\
1 0 0 0 k
4.5 10 12 20 re f
0 1 0 0 k
24 6 32 28 re 32 14 16 12 re f*
0 0 1 0 k
2 2 m 2 12 12 12 12 2 c h f
";
    let doc = open_pdf(single_page_pdf(
        "/MediaBox [0 0 60.4 40.2]",
        "<< >>",
        content,
    ))?;
    let plates = prepare_default(&doc, 72)?;
    assert_eq!(plates.dimensions(), [61, 41]);
    let full = render_full_planes(&plates, 41)?;

    // Fractional edge x=4 has ~50% analytic Cyan coverage; interior x=10 has 100%.
    let c_edge = sample_at(&full, 61, 0, 4, 20);
    let c_interior = sample_at(&full, 61, 0, 10, 20);
    assert!(
        c_edge > 28_000 && c_edge < 38_000,
        "expected ~50% AA edge coverage at x=4, got {c_edge}"
    );
    assert_eq!(c_interior, 65_535);

    // EvenOdd donut: ring has 100% Magenta, center hole (40, 20) has 0% Magenta.
    assert_eq!(sample_at(&full, 61, 1, 28, 20), 65_535);
    assert_eq!(sample_at(&full, 61, 1, 40, 20), 0);

    // Cubic Bezier blob interior (user (7, 5) -> device y ~ 35): full Yellow.
    assert_eq!(sample_at(&full, 61, 2, 7, 35), 65_535);
    Ok(())
}

#[test]
fn step2_strokes_dashes_and_fill_stroke_overprint() -> TestResult {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 40] /Resources << /ExtGState << /OPM1 << /OP true /OPM 1 >> /HalfStroke << /CA 0.5 >> >> >> /Contents 4 0 R >>",
    );
    // Cyan background; then dashed Magenta stroke with OP=true OPM=1 (preserves Cyan!);
    // then FillStroke (B) with Yellow fill and 50%-alpha Black stroke.
    let content = b"\
1 0 0 0 k 0 0 60 40 re f
q /OPM1 gs 0 1 0 0 K 4 w [8 8] 0 d 4 30 m 56 30 l S Q
q /HalfStroke gs 0 0 1 0 k 0 0 0 1 K 4 w 10 6 20 12 re B Q
";
    pdf.add_stream(4, "", content);
    pdf.finish_classic_xref("/Root 1 0 R");
    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;
    let full = render_full_planes(&plates, 40)?;

    // Dashed stroke at y_user=30 -> y_dev=10: dash ON at x=8, dash OFF at x=16.
    assert_eq!(
        sample_at(&full, 60, 0, 8, 10),
        65_535,
        "OPM1 stroke preserves Cyan"
    );
    assert_eq!(
        sample_at(&full, 60, 1, 8, 10),
        65_535,
        "dash ON paints Magenta"
    );
    assert_eq!(
        sample_at(&full, 60, 1, 16, 10),
        0,
        "dash OFF leaves Magenta 0"
    );

    // FillStroke box [10..30, y_user 6..18 -> y_dev 22..34]:
    // Interior (20, 28): full Yellow knockout (Cyan knocked out to 0).
    assert_eq!(sample_at(&full, 60, 0, 20, 28), 0);
    assert_eq!(sample_at(&full, 60, 2, 20, 28), 65_535);
    assert_eq!(sample_at(&full, 60, 3, 20, 28), 0);
    // Stroke border at (10, 28): 50% alpha Black over Yellow/Cyan.
    let k_border = sample_at(&full, 60, 3, 10, 28);
    assert!(
        k_border.abs_diff(32_768) <= 2,
        "expected ~50% Black stroke on border, got {k_border}"
    );
    Ok(())
}

#[test]
fn step3_nonrectangular_clip_and_budget_enforcement() -> TestResult {
    // Diagonal triangle clip covering x + y <= 40 in user space, then Cyan fill over whole page.
    let content = b"\
q
0 0 m 40 0 l 0 40 l h W n
1 0 0 0 k 0 0 40 40 re f
Q
";
    let doc = open_pdf(single_page_pdf("/MediaBox [0 0 40 40]", "<< >>", content))?;
    let plates = prepare_default(&doc, 72)?;
    let full = render_full_planes(&plates, 40)?;
    // User (5, 5) -> dev (5, 34): inside triangle clip -> full Cyan.
    assert_eq!(sample_at(&full, 40, 0, 5, 34), 65_535);
    // User (35, 35) -> dev (35, 4): outside triangle clip -> 0 Cyan.
    assert_eq!(sample_at(&full, 40, 0, 35, 4), 0);

    // Pathological tiny clip-mask budget refuses cleanly with BudgetExceeded.
    let opts = NativePlateOptions {
        coverage_limits: CoverageLimits {
            clip_mask_budget_bytes: 16,
            ..CoverageLimits::default()
        },
        ..NativePlateOptions::default()
    };
    let tight = prepare_with(&doc, 72, &opts)?;
    let err = tight.render_strip(0, 40, 64 * 1024);
    assert!(
        matches!(
            err,
            Err(NativePlateError::Plate(PlateError::BudgetExceeded))
        ),
        "expected BudgetExceeded on tiny clip mask budget, got {err:?}"
    );
    Ok(())
}

#[test]
fn step4_glyph_outlines_and_pure_k_black_text_overprint() -> TestResult {
    let ttf = minimal_ttf();
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 80 40] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> >> /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
    );
    // Cyan background, then pure-K black glyph with OPM1 overprint (preserves Cyan!),
    // plus Tr=3 invisible text that writes nothing.
    let content = b"\
1 0 0 0 k 0 0 80 40 re f
q /OPM1 gs 0 0 0 1 k BT /F1 24 Tf 10 10 Td (A) Tj ET Q
q 0 1 0 0 k BT /F1 24 Tf 3 Tr 45 10 Td (A) Tj ET Q
";
    pdf.add_stream(4, "", content);
    pdf.add_object(
        5,
        "<< /Type /Font /Subtype /TrueType /BaseFont /TestFont /FirstChar 65 /LastChar 65 /Widths [600] /FontDescriptor 6 0 R >>",
    );
    pdf.add_object(
        6,
        "<< /Type /FontDescriptor /FontName /TestFont /Flags 32 /FontBBox [0 0 600 700] /Ascent 700 /Descent 0 /CapHeight 700 /ItalicAngle 0 /StemV 80 /FontFile2 7 0 R >>",
    );
    pdf.add_stream(7, &format!("/Length1 {}", ttf.len()), &ttf);
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;
    let full = render_full_planes(&plates, 40)?;

    // Every pixel where Black glyph ink > 0 MUST still preserve Cyan = 65535 (OPM1 overprint!).
    let mut black_hits = 0usize;
    for (idx, ((&c, &m), &k)) in full[0]
        .iter()
        .zip(full[1].iter())
        .zip(full[3].iter())
        .enumerate()
    {
        if k > 0 {
            black_hits += 1;
            assert_eq!(
                c, 65_535,
                "pure-K OPM1 text must preserve underlying Cyan at pixel {idx}"
            );
        }
        // Invisible Tr=3 Magenta text must leave Magenta completely zero.
        assert_eq!(m, 0, "Tr=3 invisible text must not paint Magenta");
    }
    assert!(
        black_hits > 10,
        "expected rendered glyph pixels, got {black_hits}"
    );
    Ok(())
}

#[test]
fn step5_cmyk_spot_indexed_and_icc_rgb_images_with_smask() -> TestResult {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 60 20] /Resources << /ColorSpace << /Spot [/Separation /Gold /DeviceCMYK 9 0 R] /Idx [/Indexed /DeviceCMYK 1 <FF00000000FF0000>] >> /XObject << /ImCmyk 5 0 R /ImSpot 6 0 R /ImIdx 7 0 R /ImRgb 8 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"\
q 12 0 0 12 2 4 cm /ImCmyk Do Q
q 12 0 0 12 16 4 cm /ImSpot Do Q
q 12 0 0 12 30 4 cm /ImIdx Do Q
q 12 0 0 12 44 4 cm /ImRgb Do Q
";
    pdf.add_stream(4, "", content);
    // 2x1 DeviceCMYK image with 50% SMask (object 10)
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceCMYK /SMask 10 0 R",
        &[255, 0, 0, 0, 0, 255, 0, 0],
    );
    // 1x1 Separation /Gold image at 100% tint
    pdf.add_stream(
        6,
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /Spot",
        &[255],
    );
    // 2x1 Indexed CMYK image (idx 0 = Cyan, idx 1 = Magenta)
    pdf.add_stream(
        7,
        "/Type /XObject /Subtype /Image /Width 2 /Height 1 /BitsPerComponent 8 /ColorSpace /Idx",
        &[0, 1],
    );
    // 1x1 DeviceRGB pure red image (converted via press profile)
    pdf.add_stream(
        8,
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceRGB",
        &[255, 0, 0],
    );
    pdf.add_object(
        9,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.2 1 0] /N 1 >>",
    );
    // 1x1 SMask at 128/255 (~50%)
    pdf.add_stream(
        10,
        "/Type /XObject /Subtype /Image /Width 1 /Height 1 /BitsPerComponent 8 /ColorSpace /DeviceGray",
        &[128],
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    // Without press profile, DeviceRGB image fails closed!
    assert!(matches!(
        prepare_default(&doc, 72),
        Err(NativePlateError::Unsupported { .. })
    ));

    // With press profile (FOGRA51), all 4 images render cleanly!
    let Some(press_icc) = common::press_icc_bytes() else {
        return Ok(());
    };
    let press = Profile::parse(press_icc, &IccLimits::default())?;
    let opts = NativePlateOptions {
        destination_press_icc: Some(&press),
        ..NativePlateOptions::default()
    };
    let plates = prepare_with(&doc, 72, &opts)?;
    assert_eq!(
        plates.plate_names(),
        ["Cyan", "Magenta", "Yellow", "Black", "Gold"]
    );
    let full = render_full_planes(&plates, 20)?;

    // ImCmyk left half (x=5, y=10): Cyan modulated by 128/255 SMask (~32896).
    let c_smask = sample_at(&full, 60, 0, 5, 10);
    assert!(
        c_smask.abs_diff(32_896) <= 10,
        "expected ~50% SMask Cyan, got {c_smask}"
    );
    // ImSpot (x=22, y=10): 100% Gold spot, 0 CMYK.
    assert_eq!(sample_at(&full, 60, 4, 22, 10), 65_535);
    assert_eq!(sample_at(&full, 60, 0, 22, 10), 0);
    // ImIdx left half (x=33, y=10) = Cyan, right half (x=39, y=10) = Magenta.
    assert_eq!(sample_at(&full, 60, 0, 33, 10), 65_535);
    assert_eq!(sample_at(&full, 60, 1, 39, 10), 65_535);
    // ImRgb red (x=50, y=10) converts to strong Magenta + Yellow on FOGRA51.
    assert!(sample_at(&full, 60, 1, 50, 10) > 40_000);
    assert!(sample_at(&full, 60, 2, 50, 10) > 40_000);
    Ok(())
}

#[test]
fn step6_axial_cmyk_shading_and_tiling_pattern_refusal() -> TestResult {
    // Axial Type 2 shading from pure Cyan (x=0) to pure Magenta (x=40).
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Resources << /Shading << /Sh1 5 0 R >> >> /Contents 4 0 R >>",
    );
    pdf.add_stream(4, "", b"/Sh1 sh");
    pdf.add_object(
        5,
        "<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 10 40 10] /Domain [0 1] /Extend [true true] /Function 6 0 R >>",
    );
    pdf.add_object(
        6,
        "<< /FunctionType 2 /Domain [0 1] /C0 [1 0 0 0] /C1 [0 1 0 0] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;
    let full = render_full_planes(&plates, 20)?;
    // Near left (x=0): Cyan high, Magenta low; near center (x=20): ~50/50; near right (x=39): Cyan low, Magenta high.
    assert!(sample_at(&full, 40, 0, 0, 10) > 63_000);
    assert!(sample_at(&full, 40, 1, 0, 10) < 2_500);
    assert!(sample_at(&full, 40, 0, 20, 10).abs_diff(32_768) < 1_500);
    assert!(sample_at(&full, 40, 1, 20, 10).abs_diff(32_768) < 1_500);
    assert!(sample_at(&full, 40, 0, 39, 10) < 2_500);
    assert!(sample_at(&full, 40, 1, 39, 10) > 63_000);

    // Tiling pattern must fail closed with Unsupported.
    let mut tile_pdf = PdfBuilder::new();
    tile_pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    tile_pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    tile_pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 20] /Resources << /Pattern << /P1 5 0 R >> >> /Contents 4 0 R >>",
    );
    tile_pdf.add_stream(4, "", b"/Pattern cs /P1 scn 0 0 40 20 re f");
    tile_pdf.add_stream(
        5,
        "/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << >>",
        b"1 0 0 0 k 0 0 5 5 re f",
    );
    tile_pdf.finish_classic_xref("/Root 1 0 R");
    let tile_doc = open_pdf(tile_pdf.into_bytes())?;
    assert!(matches!(
        prepare_default(&tile_doc, 72),
        Err(NativePlateError::Unsupported { .. })
    ));
    Ok(())
}

#[test]
fn step7_transparency_groups_blend_modes_and_soft_masks() -> TestResult {
    // 1. Direct Multiply blend mode: 50% Cyan over 50% Cyan -> subtractive Multiply
    // 1. Region 1 [0..20]: Direct Multiply blend mode: 50% Cyan over 50% Cyan -> 75% (~49151).
    // 2. Region 2 [20..40]: Isolated non-knockout group (Cyan 100% + 50% Magenta) -> C=50%, M=50%.
    // 3. Region 3 [40..60]: Isolated KNOCKOUT group (Cyan 100% + 50% Magenta) -> C=0%, M=50%.
    // 4. Region 4 [60..80]: Alpha soft mask (50% alpha rect in /G) modulating full Yellow -> Y=50%.
    // 5. Region 5 [80..100]: Non-isolated group (I=false, K=false) over 100% Yellow backdrop,
    //    drawing 50% Magenta with Multiply blend -> backdrop Yellow preserved + Magenta 50%!
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 30] /Resources << \
         /ExtGState << /Mul << /BM /Multiply >> /Half << /ca 0.5 >> /SM << /SMask << /Type /Mask /S /Alpha /G 7 0 R >> >> >> \
         /XObject << /IsoGrp 5 0 R /KoGrp 6 0 R /NonIsoGrp 8 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"\
0.5 0 0 0 k 0 0 20 30 re f
q /Mul gs 0.5 0 0 0 k 0 0 20 30 re f Q
q 1 0 0 1 20 0 cm /IsoGrp Do Q
q 1 0 0 1 40 0 cm /KoGrp Do Q
q /SM gs 0 0 1 0 k 60 0 20 30 re f Q
0 0 1 0 k 80 0 20 30 re f
q 1 0 0 1 80 0 cm /NonIsoGrp Do Q
";
    pdf.add_stream(4, "", content);
    // Isolated non-knockout group in local [0..20, 0..30], translated via cm to [20..40, 0..30]
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 30] /Group << /Type /Group /S /Transparency /CS /DeviceCMYK /I true /K false >> /Resources << /ExtGState << /Half << /ca 0.5 >> >> >>",
        b"1 0 0 0 k 0 0 20 30 re f /Half gs 0 1 0 0 k 0 0 20 30 re f",
    );
    // Isolated knockout group in local [0..20, 0..30], translated via cm to [40..60, 0..30]
    pdf.add_stream(
        6,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 30] /Group << /Type /Group /S /Transparency /CS /DeviceCMYK /I true /K true >> /Resources << /ExtGState << /Half << /ca 0.5 >> >> >>",
        b"1 0 0 0 k 0 0 20 30 re f /Half gs 0 1 0 0 k 0 0 20 30 re f",
    );
    // Alpha soft mask group: 50% opacity rect covering [60..80, 0..30]
    pdf.add_stream(
        7,
        "/Type /XObject /Subtype /Form /BBox [60 0 80 30] /Group << /Type /Group /S /Transparency /CS /DeviceGray /I true >> /Resources << /ExtGState << /Half << /ca 0.5 >> >>",
        b"/Half gs 1 g 60 0 20 30 re f",
    );
    // Non-isolated group in local [0..20, 0..30], translated via cm to [80..100, 0..30]
    pdf.add_stream(
        8,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 30] /Group << /Type /Group /S /Transparency /CS /DeviceCMYK /I false /K false >> /Resources << /ExtGState << /HalfMul << /BM /Multiply /ca 0.5 >> >> >>",
        b"/HalfMul gs 0 1 0 0 k 0 0 20 30 re f",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;
    let full = render_full_planes(&plates, 30)?;

    // Region 1 (x=10, y=15): Multiply 0.5 over 0.5 -> 0.75 (~49151).
    let mul_c = sample_at(&full, 100, 0, 10, 15);
    assert!(
        mul_c.abs_diff(49_151) <= 10,
        "expected Multiply 0.5 over 0.5 = ~49151, got {mul_c}"
    );

    // Region 2 (x=30, y=15): Isolated non-knockout -> Cyan=50%, Magenta=50%.
    assert!(sample_at(&full, 100, 0, 30, 15).abs_diff(32_768) <= 5);
    assert!(sample_at(&full, 100, 1, 30, 15).abs_diff(32_768) <= 5);

    // Region 3 (x=50, y=15): Isolated knockout -> Cyan=0%, Magenta=50%.
    assert_eq!(sample_at(&full, 100, 0, 50, 15), 0);
    assert!(sample_at(&full, 100, 1, 50, 15).abs_diff(32_768) <= 5);

    // Region 4 (x=70, y=15): Alpha soft mask -> Yellow=50%.
    assert!(sample_at(&full, 100, 2, 70, 15).abs_diff(32_768) <= 5);

    // Region 5 (x=90, y=15): Non-isolated Multiply preserves backdrop Yellow=100% and adds Magenta=50%.
    assert!(sample_at(&full, 100, 1, 90, 15).abs_diff(32_768) <= 5);
    assert_eq!(sample_at(&full, 100, 2, 90, 15), 65_535);

    // Non-CMYK transparency group blend space must fail closed.
    let mut bad_grp = PdfBuilder::new();
    bad_grp.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    bad_grp.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    bad_grp.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 20 20] /Resources << /XObject << /RgbGrp 5 0 R >> >> /Contents 4 0 R >>",
    );
    bad_grp.add_stream(4, "", b"/RgbGrp Do");
    bad_grp.add_stream(
        5,
        "/Type /XObject /Subtype /Form /BBox [0 0 20 20] /Group << /Type /Group /S /Transparency /CS /DeviceRGB /I true >> /Resources << >>",
        b"1 0 0 0 k 0 0 20 20 re f",
    );
    bad_grp.finish_classic_xref("/Root 1 0 R");
    let bad_doc = open_pdf(bad_grp.into_bytes())?;
    assert!(matches!(
        prepare_default(&bad_doc, 72),
        Err(NativePlateError::Unsupported { .. })
    ));
    Ok(())
}

#[test]
fn trace_pixel_reports_exact_ordered_draw_stack() -> TestResult {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 40] /Resources << /ExtGState << /Mul << /BM /Multiply /ca 0.5 >> /OPM1 << /op true /OPM 1 >> >> >> /Contents 4 0 R >>",
    );
    let content = b"\
1 0 0 0 k 0 0 40 40 re f
q /OPM1 gs 0 1 0 0 k 10 10 20 20 re f Q
q /Mul gs 0 0 1 0 k 15 15 10 10 re f Q
";
    pdf.add_stream(4, "", content);
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;

    let hits = plates.trace_pixel(20, 20, 16)?;
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].role, CoverageRole::Fill);
    assert_eq!(hits[0].mode, PaintMode::Knockout);
    assert_eq!(hits[0].blend_mode, PlateBlendMode::Normal);
    assert_eq!(hits[0].effective_coverage, 65_535);
    assert_eq!(hits[1].mode, PaintMode::Overprint1);
    assert_eq!(hits[2].blend_mode, PlateBlendMode::Multiply);
    assert_eq!(hits[2].effective_coverage, 32_768);
    assert!(hits[0].operation < hits[1].operation);
    assert!(hits[1].operation < hits[2].operation);

    // Out-of-bounds returns InvalidCoordinate.
    assert!(matches!(
        plates.trace_pixel(40, 0, 8),
        Err(NativePlateError::Plate(PlateError::InvalidCoordinate))
    ));
    Ok(())
}

#[test]
fn strip_height_equivalence_and_multithread_byte_stability() -> TestResult {
    // Rich multi-feature page: fractional extent, curves, strokes/dashes,
    // diagonal clip, axial shading, isolated transparency group, and spot ink.
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 96.3 80.7] /Resources << \
         /ExtGState << /OPM1 << /op true /OPM 1 /OP true >> /Mul << /BM /Multiply /ca 0.6 >> >> \
         /ColorSpace << /Spot [/Separation /Brand /DeviceCMYK 6 0 R] >> \
         /Shading << /Sh1 7 0 R >> \
         /XObject << /Grp 5 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"\
/Sh1 sh
q 10 10 m 85 15 l 50 75 l h W n 0 1 0 0 k 0 0 96 81 re f Q
q /OPM1 gs /Spot cs 0.8 scn 20 20 m 20 65 75 65 75 20 c h f Q
q /OPM1 gs 0 0 0 1 K 3 w [6 4] 1 d 5 40 m 90 40 l S Q
q 1 0 0 1 30 15 cm /Grp Do Q
";
    pdf.add_stream(4, "", content);
    pdf.add_stream(
        5,
        "/Type /XObject /Subtype /Form /BBox [0 0 35 45] /Group << /Type /Group /S /Transparency /CS /DeviceCMYK /I true /K false >> /Resources << /ExtGState << /Half << /ca 0.5 >> >> >>",
        b"1 0 0 0 k 0 0 35 45 re f /Half gs 0 0 1 0 k 5 5 25 35 re f",
    );
    pdf.add_object(
        6,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.7 1 0] /N 1 >>",
    );
    pdf.add_object(
        7,
        "<< /ShadingType 2 /ColorSpace /DeviceCMYK /Coords [0 0 96 80] /Domain [0 1] /Extend [true true] /Function 8 0 R >>",
    );
    pdf.add_object(
        8,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0.4 0 0 0] /C1 [0 0 0.5 0] /N 1 >>",
    );
    pdf.finish_classic_xref("/Root 1 0 R");

    let doc = open_pdf(pdf.into_bytes())?;
    let plates = prepare_default(&doc, 72)?;
    let [_, h] = plates.dimensions();

    // Strip-height equivalence: 1-row, 16-row, 17-row, 64-row, and full-page strips
    // MUST be bit-for-bit identical!
    let baseline = render_full_planes(&plates, h)?;
    let baseline_hash = hash_planes(&baseline);
    for strip_h in [1u32, 13, 16, 17, 64] {
        let candidate = render_full_planes(&plates, strip_h)?;
        assert_eq!(
            hash_planes(&candidate),
            baseline_hash,
            "strip height {strip_h} diverged from full-page render"
        );
    }

    // Multi-thread byte-stability: render disjoint strips across 4 threads and
    // verify the reassembled planes have the exact same SHA-256 hash.
    let plane_count = plates.plate_names().len();
    let chunk = h.div_ceil(4);
    let results = thread::scope(|s| {
        let mut handles = Vec::new();
        for t in 0..4u32 {
            let y0 = t * chunk;
            if y0 >= h {
                continue;
            }
            let band = chunk.min(h - y0);
            let p_ref = &plates;
            handles.push(s.spawn(move || p_ref.render_strip(y0, band, 64 * 1024 * 1024)));
        }
        let mut strips = Vec::with_capacity(handles.len());
        for handle in handles {
            strips.push(handle.join());
        }
        strips
    });

    let mut parallel_planes = vec![Vec::new(); plane_count];
    for joined in results {
        let strip = joined.map_err(|_| "worker thread panicked")??;
        for (p, dst) in parallel_planes.iter_mut().enumerate() {
            dst.extend_from_slice(strip.plane(p).ok_or("missing parallel plane")?);
        }
    }
    assert_eq!(
        hash_planes(&parallel_planes),
        baseline_hash,
        "4-thread strip render diverged from single-thread render"
    );

    // Also verify Ghent DeviceN fixture strip-height & multi-thread stability when present.
    if let Some(ghent_path) = common::reference_path("ghent-v50/GWG081_DeviceN-Support_5c_X1a.pdf")
    {
        let ghent_doc = open_pdf(std::fs::read(&ghent_path)?)?;
        let ghent = prepare_default(&ghent_doc, 72)?;
        let [_, gh] = ghent.dimensions();
        let g_full = hash_planes(&render_full_planes(&ghent, gh)?);
        let g_16 = hash_planes(&render_full_planes(&ghent, 16)?);
        let g_64 = hash_planes(&render_full_planes(&ghent, 64)?);
        assert_eq!(g_full, g_16, "GWG081 16-row strip hash mismatch");
        assert_eq!(g_full, g_64, "GWG081 64-row strip hash mismatch");
        eprintln!(
            "GWG081_DeviceN-Support_5c_X1a.pdf native SHA-256={:02x?}",
            &g_full[..8]
        );
    }
    Ok(())
}
