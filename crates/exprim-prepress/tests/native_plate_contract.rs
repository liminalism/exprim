use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext},
    print_ir::PrintRetentionLimits,
    source::OwnedBytesSource,
    test_support::builder::PdfBuilder,
};
use exprim_prepress::native_plates::{NativePlateError, RectanglePlates};
use std::sync::Arc;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn fixture(marking: &[u8]) -> Result<DocumentSnapshot> {
    let mut pdf = PdfBuilder::new();
    pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
    pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    pdf.add_object(3, "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 40 30] /Resources << /ExtGState << /OPM1 << /op true /OPM 1 >> /Half << /ca .5 >> >> /ColorSpace << /Spot [/Separation /Brand /DeviceCMYK 5 0 R] /Multi [/DeviceN [/Cyan /Brand /Orange] /DeviceCMYK 6 0 R] >> >> /Contents 4 0 R >>");
    pdf.add_stream(4, "", marking);
    pdf.add_object(
        5,
        "<< /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 1 0 0] /N 1 >>",
    );
    pdf.add_stream(
        6,
        "/FunctionType 4 /Domain [0 1 0 1 0 1] /Range [0 1 0 1 0 1 0 1]",
        b"{ pop pop pop 0 0 0 0 }",
    );
    pdf.finish_classic_xref("/Root 1 0 R");
    Ok(DocumentSnapshot::open(
        Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
        DocumentLimits::default(),
    )?)
}

fn prepare(pdf: &DocumentSnapshot) -> std::result::Result<RectanglePlates, NativePlateError> {
    RectanglePlates::prepare(
        pdf,
        PageIndex(0),
        &mut ParseContext::new(),
        &PrintRetentionLimits::default(),
        72,
    )
}

#[test]
fn authored_rectangles_match_known_press_plates_across_strip_sizes() -> Result<()> {
    let pdf = fixture(b"1 0 0 0 k 2 5 14 20 re f q /OPM1 gs 0 1 0 0 k 8 5 7 20 re f Q q 1 0 0 1 20 0 cm /Spot cs 1 scn 0 5 8 20 re f Q")?;
    let planned = prepare(&pdf)?;
    assert_eq!(planned.dimensions(), [40, 30]);
    assert_eq!(
        planned.plate_names(),
        ["Cyan", "Magenta", "Yellow", "Black", "Brand"]
    );
    let all = planned.render_strip(0, 30, 12_000)?;
    let upper = planned.render_strip(0, 15, 6_000)?;
    let lower = planned.render_strip(15, 15, 6_000)?;
    for i in 0..5 {
        let plane = all.plane(i).ok_or("missing full plane")?;
        assert_eq!(&plane[..600], upper.plane(i).ok_or("missing upper plane")?);
        assert_eq!(&plane[600..], lower.plane(i).ok_or("missing lower plane")?);
    }
    for (x, inks, tac) in [
        (1, [0, 0, 0, 0, 0], 0),
        (2, [65_535, 0, 0, 0, 0], 65_535),
        (5, [65_535, 0, 0, 0, 0], 65_535),
        (10, [65_535, 65_535, 0, 0, 0], 131_070),
        (21, [0, 0, 0, 0, 65_535], 0),
        (36, [0, 0, 0, 0, 0], 0),
    ] {
        assert_eq!(all.process_tac(x as u32, 14), Some(tac));
        for (i, expected) in inks.into_iter().enumerate() {
            assert_eq!(all.plane(i).ok_or("missing plate")?[14 * 40 + x], expected);
        }
    }
    assert_eq!(all.process_tac(10, 4), Some(0));
    assert_eq!(all.process_tac(10, 5), Some(131_070));
    assert_eq!(all.process_tac(10, 25), Some(0));
    assert!(planned.render_strip(15, 16, usize::MAX).is_err());
    assert!(planned.render_strip(0, 1, 399).is_err());
    Ok(())
}

#[test]
fn nonrectangular_triangle_renders_natively_with_anti_aliased_diagonal() -> Result<()> {
    let pdf = fixture(b"0 0 0 1 k 0 0 m 10 0 l 0 10 l h f")?;
    let planned = prepare(&pdf)?;
    let strip = planned.render_strip(0, 30, 12_000)?;
    let black = strip.plane(3).ok_or("missing black plane")?;
    // Interior of triangle (user (2,2) -> device (2, 27)): full Black.
    assert_eq!(black[27 * 40 + 2], 65_535);
    // Outside triangle (user (8,8) -> device (8, 21)): 0 Black.
    assert_eq!(black[21 * 40 + 8], 0);
    // Diagonal edge pixel (x in [5,6], y_dev in [25,26]): exact 50% analytic coverage.
    let diag = black[25 * 40 + 5];
    assert!(
        diag > 0 && diag < 65_535,
        "expected AA diagonal coverage, got {diag}"
    );
    Ok(())
}

#[test]
fn self_crossing_path_renders_natively_with_nonzero_winding() -> Result<()> {
    let pdf = fixture(b"0 0 0 1 k 1 1 m 11 11 l 1 11 l 11 1 l h f")?;
    let planned = prepare(&pdf)?;
    let strip = planned.render_strip(0, 30, 12_000)?;
    let black = strip.plane(3).ok_or("missing black plane")?;
    // Inside upper lobe (user (6,9) -> device (6, 20)): full Black.
    assert_eq!(black[20 * 40 + 6], 65_535);
    // Outside lobes (user (2,6) -> device (2, 23)): 0 Black.
    assert_eq!(black[23 * 40 + 2], 0);
    Ok(())
}

#[test]
fn untagged_device_rgb_refuses_before_rendering_any_strip() -> Result<()> {
    let pdf = fixture(b"1 0 0 rg 2 5 14 20 re f")?;
    assert!(matches!(
        prepare(&pdf),
        Err(NativePlateError::Unsupported {
            operation: Some(_),
            ..
        })
    ));
    Ok(())
}

#[test]
fn device_n_preserves_absent_channels_and_paints_explicit_zero() -> Result<()> {
    let pdf = fixture(b"1 1 0 0 k 1 5 14 20 re f q /OPM1 gs /Spot cs 1 scn 1 5 14 20 re f /Multi cs 0 0 .5 scn 4 5 5 20 re f Q")?;
    let planned = prepare(&pdf)?;
    assert_eq!(
        planned.plate_names(),
        ["Cyan", "Magenta", "Yellow", "Black", "Brand", "Orange"]
    );
    let strip = planned.render_strip(14, 1, 480)?;
    for (x, expected) in [
        (3, [65_535, 65_535, 0, 0, 65_535, 0]),
        (5, [0, 65_535, 0, 0, 0, 32_768]),
    ] {
        for (plane, ink) in expected.into_iter().enumerate() {
            assert_eq!(strip.plane(plane).ok_or("missing DeviceN plane")?[x], ink);
        }
    }
    Ok(())
}

#[test]
fn clips_hold_device_geometry_through_transform_empty_intersection_and_restore() -> Result<()> {
    let pdf = fixture(b"q 3 5 16 20 re W n q 24 5 2 20 re W* n 0 0 0 1 k 0 0 40 30 re f Q 1 0 0 0 k 0 0 40 30 re f q 1 0 0 1 10 0 cm /OPM1 gs 0 1 0 0 k 0 0 30 30 re f Q Q 0 0 1 0 k 25 5 8 20 re f")?;
    let prepared = prepare(&pdf)?;
    let strip = prepared.render_strip(14, 1, 320)?;
    for (x, expected) in [
        (2, [0, 0, 0, 0]),
        (3, [65_535, 0, 0, 0]),
        (9, [65_535, 0, 0, 0]),
        (10, [65_535, 65_535, 0, 0]),
        (18, [65_535, 65_535, 0, 0]),
        (19, [0, 0, 0, 0]),
        (25, [0, 0, 65_535, 0]),
        (33, [0, 0, 0, 0]),
    ] {
        for (plane, ink) in expected.into_iter().enumerate() {
            assert_eq!(strip.plane(plane).ok_or("missing plane")?[x], ink, "x={x}");
        }
    }
    Ok(())
}

#[test]
fn normal_half_alpha_distinguishes_knockout_and_overprint() -> Result<()> {
    let pdf = fixture(b"1 0 0 0 k 0 0 40 30 re f q /Half gs 0 1 0 0 k 0 0 10 30 re f /OPM1 gs 10 0 10 30 re f Q 0 0 1 0 k 20 0 10 30 re f")?;
    let strip = prepare(&pdf)?.render_strip(14, 1, 320)?;
    for (x, expected) in [
        (5, [32_767, 32_768, 0, 0]),
        (15, [65_535, 32_768, 0, 0]),
        (25, [0, 0, 65_535, 0]),
        (35, [65_535, 0, 0, 0]),
    ] {
        for (plane, ink) in expected.into_iter().enumerate() {
            assert_eq!(strip.plane(plane).ok_or("missing plane")?[x], ink, "x={x}");
        }
    }
    Ok(())
}

#[test]
fn crop_origin_user_unit_and_clockwise_rotation_map_each_plate_pixel() -> Result<()> {
    for (degrees, size, xs, ys) in [
        (0, [12, 8], 2..6, 4..6),
        (90, [8, 12], 2..4, 2..6),
        (180, [12, 8], 6..10, 2..4),
        (270, [8, 12], 4..6, 6..10),
    ] {
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<< /Type /Catalog /Pages 2 0 R >>");
        pdf.add_object(2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
        pdf.add_object(3, format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 30 30] /CropBox [10 20 16 24] /Rotate {degrees} /UserUnit 2 /Resources << >> /Contents 4 0 R >>").as_str());
        pdf.add_stream(4, "", b"1 0 0 0 k 11 21 2 1 re f");
        pdf.finish_classic_xref("/Root 1 0 R");
        let snapshot = DocumentSnapshot::open(
            Arc::new(OwnedBytesSource::new(pdf.into_bytes())),
            DocumentLimits::default(),
        )?;
        let page = prepare(&snapshot)?;
        assert_eq!(page.dimensions(), size, "rotation {degrees}");
        let expected_cyan = |x, y| {
            if xs.contains(&x) && ys.contains(&y) {
                u16::MAX
            } else {
                0
            }
        };
        for y in 0..size[1] {
            let strip = page.render_strip(y, 1, size[0] as usize * 8)?;
            let cyan = strip.plane(0).ok_or("missing cyan")?;
            for x in 0..size[0] {
                assert_eq!(
                    cyan[x as usize],
                    expected_cyan(x, y),
                    "rotation {degrees} at {x},{y}"
                );
            }
        }
    }
    Ok(())
}
