use jp2lam::{
    ColorEncoding, Component, EncodeOptions, EncodeRequest, ExtendedColorEncoding,
    ExtendedColorSpace, ExtendedIccComponentModel, Image, LinearSrgbTransform, OutputFormat,
    PerceptualEffort, PerceptualTarget, RateControl, Result, decode_jp2, encode_with_request,
    inspect_jp2_extended_with_limits, prepare_jp2,
};

fn write_s15_fixed16(val: f64) -> [u8; 4] {
    let fixed = (val * 65536.0).round() as i32;
    fixed.to_be_bytes()
}

fn build_matrix_shaper_rgb_icc() -> Vec<u8> {
    // 7 tags: rXYZ, gXYZ, bXYZ, rTRC, gTRC, bTRC, wtpt
    let tag_count = 7u32;
    let table_end = 128 + 4 + (tag_count as usize) * 12;
    let mut profile = vec![0u8; table_end];
    profile[8..12].copy_from_slice(&[0x04, 0x30, 0, 0]); // v4.3
    profile[12..16].copy_from_slice(b"mntr");
    profile[16..20].copy_from_slice(b"RGB ");
    profile[20..24].copy_from_slice(b"XYZ ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[128..132].copy_from_slice(&tag_count.to_be_bytes());

    let mut append_tag = |idx: usize, sig: &[u8; 4], data: &[u8]| {
        let offset = profile.len() as u32;
        let size = data.len() as u32;
        profile.extend_from_slice(data);
        while profile.len() % 4 != 0 {
            profile.push(0);
        }
        let rec = 132 + idx * 12;
        profile[rec..rec + 4].copy_from_slice(sig);
        profile[rec + 4..rec + 8].copy_from_slice(&offset.to_be_bytes());
        profile[rec + 8..rec + 12].copy_from_slice(&size.to_be_bytes());
    };

    let make_xyz = |x: f64, y: f64, z: f64| -> Vec<u8> {
        let mut buf = Vec::with_capacity(20);
        buf.extend_from_slice(b"XYZ ");
        buf.extend_from_slice(&[0u8; 4]);
        buf.extend_from_slice(&write_s15_fixed16(x));
        buf.extend_from_slice(&write_s15_fixed16(y));
        buf.extend_from_slice(&write_s15_fixed16(z));
        buf
    };
    let mut gamma_trc = Vec::with_capacity(16);
    gamma_trc.extend_from_slice(b"para");
    gamma_trc.extend_from_slice(&[0u8; 4]);
    gamma_trc.extend_from_slice(&0u16.to_be_bytes());
    gamma_trc.extend_from_slice(&0u16.to_be_bytes());
    gamma_trc.extend_from_slice(&write_s15_fixed16(2.2));

    // Standard sRGB D50-adapted primaries
    append_tag(0, b"rXYZ", &make_xyz(0.436_075, 0.222_504, 0.013_932));
    append_tag(1, b"gXYZ", &make_xyz(0.385_065, 0.716_879, 0.097_105));
    append_tag(2, b"bXYZ", &make_xyz(0.143_080, 0.060_617, 0.714_173));
    append_tag(3, b"rTRC", &gamma_trc);
    append_tag(4, b"gTRC", &gamma_trc);
    append_tag(5, b"bTRC", &gamma_trc);
    append_tag(6, b"wtpt", &make_xyz(0.9642, 1.0, 0.8249));

    let total_len = profile.len() as u32;
    profile[0..4].copy_from_slice(&total_len.to_be_bytes());
    profile
}

fn build_lut_cmyk_icc() -> Vec<u8> {
    let tag_count = 1u32;
    let table_end = 128 + 4 + 12;
    let mut profile = vec![0u8; table_end + 8];
    profile[8..12].copy_from_slice(&[0x04, 0x30, 0, 0]);
    profile[12..16].copy_from_slice(b"prtr");
    profile[16..20].copy_from_slice(b"CMYK");
    profile[20..24].copy_from_slice(b"Lab ");
    profile[36..40].copy_from_slice(b"acsp");
    profile[128..132].copy_from_slice(&tag_count.to_be_bytes());
    profile[132..136].copy_from_slice(b"A2B0");
    profile[136..140].copy_from_slice(&(table_end as u32).to_be_bytes());
    profile[140..144].copy_from_slice(&8u32.to_be_bytes());
    profile[table_end..table_end + 4].copy_from_slice(b"mAB ");
    let len = profile.len() as u32;
    profile[0..4].copy_from_slice(&len.to_be_bytes());
    profile
}

struct SimpleCmykLinearTransform;

impl LinearSrgbTransform for SimpleCmykLinearTransform {
    fn transform_row_to_linear_srgb(
        &self,
        row: &[&[f32]],
        out_r: &mut [f32],
        out_g: &mut [f32],
        out_b: &mut [f32],
    ) -> Result<()> {
        let len = row[0].len();
        for i in 0..len {
            let k = 1.0 - row[3][i];
            out_r[i] = ((1.0 - row[0][i]) * k).clamp(0.0, 1.0).powf(2.2);
            out_g[i] = ((1.0 - row[1][i]) * k).clamp(0.0, 1.0).powf(2.2);
            out_b[i] = ((1.0 - row[2][i]) * k).clamp(0.0, 1.0).powf(2.2);
        }
        Ok(())
    }
}

fn gradient_rgb_image(w: u32, h: u32, precision: u32) -> Image {
    let max_val = (1i32 << precision) - 1;
    let mut r = Vec::with_capacity((w * h) as usize);
    let mut g = Vec::with_capacity((w * h) as usize);
    let mut b = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            r.push(((x * max_val as u32) / w.max(1)) as i32);
            g.push(((y * max_val as u32) / h.max(1)) as i32);
            b.push((((x + y) * max_val as u32) / (w + h).max(1)) as i32);
        }
    }
    Image {
        width: w,
        height: h,
        colorspace: jp2lam::ColorSpace::Srgb,
        components: [r, g, b]
            .into_iter()
            .map(|data| Component {
                data,
                width: w,
                height: h,
                precision,
                signed: false,
                dx: 1,
                dy: 1,
            })
            .collect(),
    }
}

#[test]
fn b2_matrix_shaper_icc_supports_perceptual_and_lut_requires_hook() {
    let rgb_icc = build_matrix_shaper_rgb_icc();
    let image = gradient_rgb_image(32, 32, 8);
    let mut opts = EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::Perceptual(
            PerceptualTarget::new(72.0, PerceptualEffort::Balanced).expect("target"),
        )),
        color_encoding: Some(ColorEncoding::IccProfile {
            bytes: rgb_icc.clone(),
            component_model: jp2lam::IccComponentModel::Rgb,
        }),
        ..Default::default()
    };
    let req = EncodeRequest::new(opts.clone());
    let encoded = encode_with_request(&image, &req).expect("matrix-shaper ICC perceptual");
    let prepared = prepare_jp2(&encoded, &Default::default()).expect("prepare_jp2");
    assert_eq!(prepared.icc_profile_bytes(), Some(rgb_icc.as_slice()));

    // CMYK LUT-based ICC without LinearSrgbTransform must error cleanly under Perceptual
    let cmyk_icc = build_lut_cmyk_icc();
    let mut cmyk_raw = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32u32 {
        for x in 0..32u32 {
            cmyk_raw.push((x * 7) as u8);
            cmyk_raw.push((y * 7) as u8);
            cmyk_raw.push(((x + y) * 3) as u8);
            cmyk_raw.push((x * 2) as u8);
        }
    }
    let cmyk_image = Image::from_cmyk_bytes(32, 32, &cmyk_raw).expect("cmyk image");
    opts.color_encoding = None;
    let cmyk_ext = ExtendedColorEncoding::any_icc(cmyk_icc.clone(), ExtendedIccComponentModel::Cmyk)
        .expect("any_icc");
    let no_hook = EncodeRequest::new(opts.clone()).with_color_encoding(cmyk_ext.clone());
    assert!(encode_with_request(&cmyk_image, &no_hook).is_err());

    let hook = SimpleCmykLinearTransform;
    let with_hook = EncodeRequest::new(opts)
        .with_color_encoding(cmyk_ext)
        .with_linear_transform(&hook);
    let cmyk_encoded = encode_with_request(&cmyk_image, &with_hook).expect("cmyk with hook");
    assert_eq!(&cmyk_encoded[20..24], b"jpx ");
    let ext = inspect_jp2_extended_with_limits(&cmyk_encoded, &Default::default()).expect("ext");
    assert_eq!(ext.extended_colorspace, ExtendedColorSpace::Cmyk);
    assert_eq!(ext.icc_profile_bytes, Some(cmyk_icc));
}

#[test]
fn b6_legacy_jp2_icc_mode_and_icc_retention() {
    let cmyk_icc = build_lut_cmyk_icc();
    let raw = vec![10u8, 20, 30, 40].repeat(16 * 16);
    let image = Image::from_cmyk_bytes(16, 16, &raw).expect("cmyk");
    let enc = ExtendedColorEncoding::legacy_jp2_icc(cmyk_icc.clone(), ExtendedIccComponentModel::Cmyk)
        .expect("legacy_jp2_icc");
    let req = EncodeRequest::new(EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::Lossless),
        ..Default::default()
    })
    .with_color_encoding(enc);
    let encoded = encode_with_request(&image, &req).expect("legacy icc encode");
    assert_eq!(&encoded[20..24], b"jp2 ");
    let prepared = prepare_jp2(&encoded, &Default::default()).expect("prepare_jp2");
    assert_eq!(prepared.icc_profile_bytes(), Some(cmyk_icc.as_slice()));
}

#[test]
fn deep_10_12_16bit_quality_linearizer_roundtrip() {
    for precision in [10u32, 12, 16] {
        let image = gradient_rgb_image(32, 32, precision);
        let encoded = jp2lam::encode(
            &image,
            &EncodeOptions {
                format: OutputFormat::Jp2,
                rate_control: Some(RateControl::Perceptual(
                    PerceptualTarget::new(72.0, PerceptualEffort::Balanced).expect("target"),
                )),
                ..Default::default()
            },
        )
        .unwrap_or_else(|err| panic!("precision {precision} perceptual encode failed: {err}"));
        let decoded = decode_jp2(&encoded).expect("decode deep");
        assert_eq!(decoded.components[0].precision, precision);
    }
}
