use exprim_color::cmm::{self, CmykDeviceLink};
use exprim_color::icc::{Limits, Profile};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Build a minimal valid ICC v4 CMYK->CMYK `link` profile with a 2x2x2x2 u16 CLUT
/// applying an analytical ink limit (clamping total ink sum to `max_tac`).
fn build_synthetic_cmyk_link(in_ch: u8, out_ch: u8, max_tac: f64) -> Vec<u8> {
    let mut lut = Vec::new();
    lut.extend_from_slice(b"mAB ");
    lut.extend_from_slice(&[0u8; 4]);
    lut.push(in_ch);
    lut.push(out_ch);
    lut.extend_from_slice(&[0u8; 2]);
    let b_off = 32u32;
    let b_len = u32::from(out_ch) * 12;
    let a_off = b_off + b_len;
    let a_len = u32::from(in_ch) * 12;
    let clut_off = a_off + a_len;
    lut.extend_from_slice(&b_off.to_be_bytes());
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.extend_from_slice(&0u32.to_be_bytes());
    lut.extend_from_slice(&clut_off.to_be_bytes());
    lut.extend_from_slice(&a_off.to_be_bytes());
    // B-curves (identity)
    for _ in 0..out_ch {
        lut.extend_from_slice(b"curv");
        lut.extend_from_slice(&[0u8; 4]);
        lut.extend_from_slice(&0u32.to_be_bytes());
    }
    // A-curves (identity)
    for _ in 0..in_ch {
        lut.extend_from_slice(b"curv");
        lut.extend_from_slice(&[0u8; 4]);
        lut.extend_from_slice(&0u32.to_be_bytes());
    }
    // CLUT header: 2 points per active input channel, precision = 2 (u16)
    let mut dims = [0u8; 16];
    for slot in dims.iter_mut().take(usize::from(in_ch)) {
        *slot = 2;
    }
    lut.extend_from_slice(&dims);
    lut.push(2); // u16 precision
    lut.extend_from_slice(&[0u8; 3]);
    let vertices = 1usize << usize::from(in_ch);
    for v in 0..vertices {
        let mut coords = [0.0f64; 4];
        for (axis, slot) in coords
            .iter_mut()
            .enumerate()
            .take(usize::from(in_ch).min(4))
        {
            let bit = (v >> (usize::from(in_ch) - 1 - axis)) & 1;
            *slot = bit as f64;
        }
        let sum: f64 = coords.iter().sum();
        if sum > max_tac && sum > 0.0 {
            let k = coords[3];
            let cmy = coords[0] + coords[1] + coords[2];
            if cmy > 0.0 {
                let target_cmy = (max_tac - k).max(0.0);
                let scale = (target_cmy / cmy).min(1.0);
                coords[0] *= scale;
                coords[1] *= scale;
                coords[2] *= scale;
            }
        }
        for c in 0..usize::from(out_ch) {
            let val = coords.get(c).copied().unwrap_or(0.0);
            let code = (val.clamp(0.0, 1.0) * 65535.0).round() as u16;
            lut.extend_from_slice(&code.to_be_bytes());
        }
    }

    let data_off = 128 + 4 + 12;
    let total = data_off + lut.len().next_multiple_of(4);
    let mut prof = vec![0u8; total];
    prof[0..4].copy_from_slice(&(total as u32).to_be_bytes());
    prof[8..12].copy_from_slice(&[4, 0x30, 0, 0]);
    prof[12..16].copy_from_slice(b"link");
    prof[16..20].copy_from_slice(b"CMYK");
    prof[20..24].copy_from_slice(b"CMYK");
    prof[36..40].copy_from_slice(b"acsp");
    prof[128..132].copy_from_slice(&1u32.to_be_bytes());
    prof[132..136].copy_from_slice(b"A2B0");
    prof[136..140].copy_from_slice(&(data_off as u32).to_be_bytes());
    prof[140..144].copy_from_slice(&(lut.len() as u32).to_be_bytes());
    prof[data_off..data_off + lut.len()].copy_from_slice(&lut);
    prof
}

#[test]
fn pure_rust_cmyk_link_evaluates_and_validates_channels() -> TestResult {
    let bytes = build_synthetic_cmyk_link(4, 4, 2.0);
    let profile = Profile::parse(&bytes, &Limits::default())?;
    let link = CmykDeviceLink::compile(&profile)?;
    assert_eq!(link.sha256(), profile.hash());

    let mut row = [
        [0, 0, 0, 0],
        [0, 0, 0, 65535],
        [65535, 65535, 65535, 65535],
        [32768, 0, 0, 0],
    ];
    link.apply(&mut row);
    assert_eq!(row[0], [0, 0, 0, 0]);
    assert_eq!(row[1], [0, 0, 0, 65535]);
    assert_eq!(row[2], [21845, 21845, 21845, 65535]);
    assert_eq!(row[3], [32768, 0, 0, 0]);

    // Non-link profile rejected
    let display = cmm::builtin("srgb")?;
    assert!(CmykDeviceLink::compile(&Profile::parse(&display, &Limits::default())?).is_err());

    // Mismatched LUT channel counts rejected without panicking
    let bad = build_synthetic_cmyk_link(3, 4, 2.0);
    let bad_prof = Profile::parse(&bad, &Limits::default())?;
    assert!(CmykDeviceLink::compile(&bad_prof).is_err());
    Ok(())
}

#[cfg(feature = "oracle-lcms")]
#[test]
fn cmyk_link_maps_complete_strips_and_rejects_display_profiles() -> TestResult {
    let bytes = lcms2::Profile::ink_limiting(lcms2::ColorSpaceSignature::CmykData, 200.0)?.icc()?;
    let profile = Profile::parse(&bytes, &Limits::default())?;
    let transform = CmykDeviceLink::compile(&profile)?;
    assert_eq!(transform.sha256(), profile.hash());
    let mut row = [[0; 4], [0, 0, 0, 65535], [65535; 4]];
    transform.apply(&mut row);
    assert_eq!(
        row,
        [[0; 4], [0, 0, 0, 65535], [21845, 21845, 21845, 65535]]
    );
    let display = cmm::builtin("srgb")?;
    assert!(CmykDeviceLink::compile(&Profile::parse(&display, &Limits::default())?).is_err());
    Ok(())
}
