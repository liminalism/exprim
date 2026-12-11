use exprim_prepress::plates::{InkPaint, PaintMode, PlateLayout, PlateStrip};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn strip() -> Result<PlateStrip> {
    Ok(PlateStrip::new(
        PlateLayout::new(vec!["Orange".into()])?,
        2,
        1,
        20,
    )?)
}

fn first_pixel(strip: &PlateStrip) -> Result<[u16; 5]> {
    let mut inks = [0; 5];
    for (index, ink) in inks.iter_mut().enumerate() {
        *ink = *strip
            .plane(index)
            .and_then(|p| p.first())
            .ok_or("missing plane")?;
    }
    Ok(inks)
}

#[test]
fn overprint_distinguishes_zero_from_absent_ink() -> Result<()> {
    for (mode, expected) in [
        (PaintMode::Knockout, [0, 65_535, 0, 0, 0]),
        (PaintMode::Overprint0, [0, 65_535, 0, 0, 51_000]),
        (PaintMode::Overprint1, [65_535, 65_535, 0, 0, 51_000]),
    ] {
        let mut strip = strip()?;
        assert_eq!(first_pixel(&strip)?, [0; 5]);
        strip.paint(
            0,
            0,
            InkPaint::Named(&[Some(65_535), None, None, None, Some(51_000)]),
            PaintMode::Knockout,
            65_535,
        )?;
        assert_eq!(first_pixel(&strip)?, [65_535, 0, 0, 0, 51_000]);
        strip.paint(0, 0, InkPaint::DeviceCmyk([0, 65_535, 0, 0]), mode, 65_535)?;
        assert_eq!(first_pixel(&strip)?, expected);
        assert_eq!(
            strip.process_tac(0, 0),
            Some(u32::from(expected[0]) + 65_535)
        );
        assert_eq!(strip.process_tac(1, 0), Some(0));
    }
    Ok(())
}

#[test]
fn explicit_spot_zero_and_partial_coverage_apply_in_painter_order() -> Result<()> {
    let mut strip = strip()?;
    strip.paint(
        0,
        0,
        InkPaint::Named(&[Some(65_535), None, None, None, Some(65_535)]),
        PaintMode::Knockout,
        65_535,
    )?;
    strip.paint(
        0,
        0,
        InkPaint::Named(&[None, None, None, None, Some(0)]),
        PaintMode::Overprint1,
        32_768,
    )?;
    // The complementary coverage is 65535 - 32768 = 32767. Only Orange updates.
    assert_eq!(first_pixel(&strip)?, [65_535, 0, 0, 0, 32_767]);
    assert_eq!(strip.process_tac(0, 0), Some(65_535));
    Ok(())
}

#[test]
fn budget_and_shape_fail_before_mutation() -> Result<()> {
    assert!(PlateLayout::new(vec!["Cyan".into()]).is_err());
    assert!(PlateLayout::new(vec!["None".into()]).is_err());
    assert!(PlateLayout::new(vec!["Orange".into(), "Orange".into()]).is_err());
    assert!(PlateStrip::new(PlateLayout::new(vec!["Orange".into()])?, 2, 1, 19).is_err());
    assert!(PlateStrip::new(PlateLayout::new(vec![])?, u32::MAX, u32::MAX, usize::MAX).is_err());
    let mut strip = strip()?;
    assert!(
        strip
            .paint(
                0,
                0,
                InkPaint::Named(&[Some(65_535)]),
                PaintMode::Knockout,
                0
            )
            .is_err()
    );
    assert!(
        strip
            .paint(
                2,
                0,
                InkPaint::DeviceCmyk([65_535; 4]),
                PaintMode::Overprint0,
                65_535
            )
            .is_err()
    );
    assert_eq!(first_pixel(&strip)?, [0; 5]);
    Ok(())
}
