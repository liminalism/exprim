use jp2lam::{
    ChannelRole, CodingOptions, ColorSpace, Component, ComponentTransform,
    ComponentWaveletOverride, EncodeOptions, EncodeRequest, Image, OutputFormat, PerceptualEffort,
    RateControl, decode_jp2, encode_with_request, inspect_jp2,
};

fn lossless_opts() -> EncodeOptions {
    EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::Lossless),
        ..Default::default()
    }
}

#[test]
fn b3_mixed_depth_16bit_gray_plus_8bit_alpha_and_cmyk() {
    let (w, h) = (24u32, 24u32);
    let mut gray16 = Vec::with_capacity((w * h) as usize);
    let mut alpha8 = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            gray16.push(((x * 273 + y * 511) & 0xffff) as i32);
            alpha8.push(((x * 9 + y * 7) & 0xff) as i32);
        }
    }
    let gray_alpha = Image {
        width: w,
        height: h,
        colorspace: ColorSpace::Gray,
        components: vec![
            Component {
                data: gray16.clone(),
                width: w,
                height: h,
                precision: 16,
                signed: false,
                dx: 1,
                dy: 1,
            },
            Component {
                data: alpha8.clone(),
                width: w,
                height: h,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            },
        ],
    };
    let req = EncodeRequest::new(lossless_opts())
        .with_channel_roles(vec![ChannelRole::Color(1), ChannelRole::UnassociatedAlpha]);
    let encoded = encode_with_request(&gray_alpha, &req).expect("mixed gray+alpha");
    let meta = inspect_jp2(&encoded).expect("inspect mixed");
    assert_eq!(meta.codestream.siz.components[0].precision, 16);
    assert_eq!(meta.codestream.siz.components[1].precision, 8);
    let decoded = decode_jp2(&encoded).expect("decode mixed gray+alpha");
    assert_eq!(decoded.components[0].data, gray16);
    assert_eq!(decoded.components[1].data, alpha8);

    // Mixed-depth CMYK: 12-bit C/M/Y + 8-bit K
    let mut cmyk_comps = Vec::with_capacity(4);
    for idx in 0..4u32 {
        let precision = if idx < 3 { 12 } else { 8 };
        let mask = (1i32 << precision) - 1;
        let data = (0..(w * h) as i32)
            .map(|i| (i * (idx as i32 + 5)) & mask)
            .collect();
        cmyk_comps.push(Component {
            data,
            width: w,
            height: h,
            precision,
            signed: false,
            dx: 1,
            dy: 1,
        });
    }
    let cmyk_mixed = Image {
        width: w,
        height: h,
        colorspace: ColorSpace::Cmyk,
        components: cmyk_comps.clone(),
    };
    let cmyk_encoded =
        encode_with_request(&cmyk_mixed, &EncodeRequest::new(lossless_opts())).expect("mixed cmyk");
    let cmyk_decoded = decode_jp2(&cmyk_encoded).expect("decode mixed cmyk");
    for idx in 0..4 {
        assert_eq!(cmyk_decoded.components[idx].data, cmyk_comps[idx].data);
    }
}

#[test]
fn lossless_rgb_rct_emits_qcc_and_roundtrips() {
    let (w, h) = (32u32, 32u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.push(((x * 7 + y * 5) & 0xff) as u8);
            rgb.push(((x * 3 + y * 11) & 0xff) as u8);
            rgb.push(((x * 13 + y * 2) & 0xff) as u8);
        }
    }
    let image = Image::from_rgb_bytes(w, h, &rgb).expect("srgb");
    let encoded = jp2lam::encode(&image, &lossless_opts()).expect("lossless rgb");
    let meta = inspect_jp2(&encoded).expect("inspect");
    assert!(meta.codestream.cod.use_mct, "lossless RGB should enable RCT");
    assert_eq!(meta.codestream.qcd.steps[0].exponent, 8);
    assert_eq!(meta.codestream.qcc.len(), 2);
    assert_eq!(meta.codestream.qcc[0].0, 1);
    assert_eq!(meta.codestream.qcc[0].1.steps[0].exponent, 9);
    assert_eq!(meta.codestream.qcc[1].0, 2);
    assert_eq!(meta.codestream.qcc[1].1.steps[0].exponent, 9);

    let decoded = decode_jp2(&encoded).expect("decode rct");
    for c in 0..3 {
        assert_eq!(decoded.components[c].data, image.components[c].data);
    }
}

#[test]
fn hybrid_97_53_cmyk_emits_coc_and_qcc_on_k_plate() {
    let (w, h) = (32u32, 32u32);
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.push(((x * 7 + y * 3) & 0xff) as u8);
            raw.push(((x * 5 + y * 11) & 0xff) as u8);
            raw.push(((x * 13 + y * 2) & 0xff) as u8);
            raw.push(if (x + y) % 3 == 0 { 255 } else { 0 });
        }
    }
    let image = Image::from_cmyk_bytes(w, h, &raw).expect("cmyk");
    let req = EncodeRequest::new(EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::TargetBytes(100_000)),
        ..Default::default()
    })
    .with_component_transforms(vec![
        ComponentWaveletOverride::Default,
        ComponentWaveletOverride::Default,
        ComponentWaveletOverride::Default,
        ComponentWaveletOverride::Reversible53,
    ]);
    let encoded = encode_with_request(&image, &req).expect("hybrid cmyk encode");
    let meta = inspect_jp2(&encoded).expect("inspect hybrid");
    assert_eq!(
        format!("{:?}", meta.codestream.cod.transform),
        "Irreversible97"
    );
    assert_eq!(meta.codestream.coc.len(), 1);
    assert_eq!(meta.codestream.coc[0].0, 3);
    assert_eq!(
        format!("{:?}", meta.codestream.coc[0].1),
        "Reversible53"
    );
    assert!(
        meta.codestream.qcc.iter().any(|(c, _)| *c == 3),
        "expected QCC on K plate"
    );
    let decoded = decode_jp2(&encoded).expect("decode hybrid cmyk");
    assert_eq!(
        decoded.components[3].data, image.components[3].data,
        "K plate with Reversible53 override must roundtrip bit-exact when all passes fit"
    );
}

#[test]
fn b3_mixed_precision_perceptual_preserves_component_quants() {
    let (w, h) = (64u32, 64u32);
    let precisions = [8u32, 12, 10];
    let components: Vec<Component> = precisions
        .iter()
        .enumerate()
        .map(|(c, &precision)| {
            let max_val = (1i32 << precision) - 1;
            let mut data = Vec::with_capacity((w * h) as usize);
            for y in 0..h {
                for x in 0..w {
                    let num = match c {
                        0 => x * 3 + y,
                        1 => x + y * 3,
                        _ => (w - 1 - x) + y * 2,
                    };
                    let val = ((num * max_val as u32) / (w * 4)) as i32;
                    data.push(val.clamp(0, max_val));
                }
            }
            Component {
                data,
                width: w,
                height: h,
                precision,
                signed: false,
                dx: 1,
                dy: 1,
            }
        })
        .collect();
    let image = Image {
        width: w,
        height: h,
        colorspace: ColorSpace::Srgb,
        components: components.clone(),
    };
    let req = EncodeRequest::new(EncodeOptions {
        format: OutputFormat::Jp2,
        coding: CodingOptions {
            component_transform: ComponentTransform::None,
            ..Default::default()
        },
        rate_control: Some(RateControl::Quality {
            level: 85,
            effort: PerceptualEffort::Balanced,
        }),
        ..Default::default()
    });
    let encoded = encode_with_request(&image, &req).expect("mixed perceptual encode");
    let meta = inspect_jp2(&encoded).expect("inspect mixed perceptual");
    assert!(!meta.codestream.cod.use_mct);
    let qcc_g = meta
        .codestream
        .qcc
        .iter()
        .find(|(c, _)| *c == 1)
        .expect("12-bit G must emit QCC");
    let qcc_b = meta
        .codestream
        .qcc
        .iter()
        .find(|(c, _)| *c == 2)
        .expect("10-bit B must emit QCC");
    assert_eq!(
        qcc_g.1.steps[0].exponent,
        meta.codestream.qcd.steps[0].exponent + 4,
        "12-bit component 1 LL exponent must match +4 bit shift over 8-bit component 0"
    );
    assert_eq!(
        qcc_b.1.steps[0].exponent,
        meta.codestream.qcd.steps[0].exponent + 2,
        "10-bit component 2 LL exponent must match +2 bit shift over 8-bit component 0"
    );
    let decoded = decode_jp2(&encoded).expect("decode mixed perceptual");
    for c in 0..3 {
        assert_eq!(decoded.components[c].precision, precisions[c]);
        let max_val = f64::from((1i32 << precisions[c]) - 1);
        let max_err = decoded.components[c]
            .data
            .iter()
            .zip(&components[c].data)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap_or(0);
        let mean_err: f64 = decoded.components[c]
            .data
            .iter()
            .zip(&components[c].data)
            .map(|(a, b)| f64::from((a - b).abs()))
            .sum::<f64>()
            / decoded.components[c].data.len() as f64;
        assert!(
            mean_err / max_val < 0.02 && f64::from(max_err) / max_val < 0.12,
            "component {c} error too high: mean={mean_err:.2} max={max_err} / {max_val}"
        );
    }
}
