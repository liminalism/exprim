use jp2lam::{
    ChannelRole, ColorSpace, ComponentSampleData, ComponentView, EncodeOptions, EncodeRequest,
    ExtendedColorEncoding, ExtendedColorSpace, Image, ImageView, OutputFormat, PerceptualEffort,
    PerceptualTarget, RateControl, decode_jp2, encode, encode_view_with_request,
    encode_with_request, inspect_jp2, inspect_jp2_extended_with_limits,
};

fn jp2_lossless_options() -> EncodeOptions {
    EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::Lossless),
        ..Default::default()
    }
}

fn cmyk_fixture_bytes(width: u32, height: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            out.push(((x * 7 + y * 3) & 0xff) as u8);
            out.push(((x * 5 + y * 11 + 40) & 0xff) as u8);
            out.push(((x * 13 + y * 2 + 80) & 0xff) as u8);
            out.push((((x + y) * 3) & 0x7f) as u8);
        }
    }
    out
}

#[test]
fn b1_cmyk_roundtrip_without_explicit_encoding() {
    let (w, h) = (32u32, 24u32);
    let raw = cmyk_fixture_bytes(w, h);
    let image = Image::from_cmyk_bytes(w, h, &raw).expect("cmyk image");
    let options = jp2_lossless_options();
    assert!(options.color_encoding.is_none());

    let encoded = encode(&image, &options).expect("cmyk encode");
    let meta = inspect_jp2(&encoded).expect("inspect");
    assert_eq!(meta.colorspace, ColorSpace::Cmyk);
    assert_eq!(meta.codestream.siz.components.len(), 4);
    assert!(!meta.codestream.cod.use_mct);

    let decoded = decode_jp2(&encoded).expect("cmyk decode");
    assert_eq!(decoded.colorspace, ColorSpace::Cmyk);
    assert_eq!(decoded.components.len(), 4);
    for (idx, (a, b)) in decoded.components.iter().zip(&image.components).enumerate() {
        assert_eq!(a.data, b.data, "cmyk component {idx}");
    }
}

#[test]
fn cmyk_lossy_and_cmyk_alpha_roundtrip() {
    let (w, h) = (32u32, 24u32);
    let mut raw = Vec::with_capacity((w * h * 5) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.push(((x * 9 + y * 3) & 0xff) as u8);
            raw.push(((x * 4 + y * 12) & 0xff) as u8);
            raw.push(((x * 11 + y * 5) & 0xff) as u8);
            raw.push(((x * 2 + y * 7) & 0x7f) as u8);
            raw.push(if (x + y) % 2 == 0 { 255 } else { 128 });
        }
    }
    let view = ImageView::from_cmyk_alpha8_interleaved(w, h, &raw).expect("cmyka view");
    let request = EncodeRequest::new(jp2_lossless_options()).with_channel_roles(vec![
        ChannelRole::Color(1),
        ChannelRole::Color(2),
        ChannelRole::Color(3),
        ChannelRole::Color(4),
        ChannelRole::UnassociatedAlpha,
    ]);
    let encoded = encode_view_with_request(view, &request).expect("cmyka encode");
    let ext = inspect_jp2_extended_with_limits(&encoded, &Default::default()).expect("inspect ext");
    assert_eq!(ext.metadata.colorspace, ColorSpace::Cmyk);
    assert_eq!(ext.extended_colorspace, ExtendedColorSpace::Cmyk);
    let alpha = ext.metadata.in_data_alpha.expect("in_data_alpha");
    assert_eq!(alpha.component, 4);
    assert!(!alpha.premultiplied);
    assert_eq!(ext.channel_roles.len(), 5);
    assert_eq!(ext.channel_roles[4], ChannelRole::UnassociatedAlpha);

    let decoded = decode_jp2(&encoded).expect("cmyka decode");
    assert_eq!(decoded.components.len(), 5);
    for c in 0..5 {
        let mut expected = Vec::with_capacity((w * h) as usize);
        for px in raw.chunks_exact(5) {
            expected.push(i32::from(px[c]));
        }
        assert_eq!(decoded.components[c].data, expected, "cmyka channel {c}");
    }

    // Lossy CMYK check
    let cmyk = Image::from_cmyk_bytes(w, h, &cmyk_fixture_bytes(w, h)).expect("cmyk");
    let lossy = encode(
        &cmyk,
        &EncodeOptions {
            format: OutputFormat::Jp2,
            rate_control: Some(RateControl::ApproxQuality(80)),
            ..Default::default()
        },
    )
    .expect("cmyk lossy");
    let decoded_lossy = decode_jp2(&lossy).expect("cmyk lossy decode");
    assert_eq!(decoded_lossy.components.len(), 4);
}

#[test]
fn b4_rgba_lossy_uses_mct_and_retains_alpha() {
    let (w, h) = (32u32, 32u32);
    let mut raw = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.push(((x * 8 + y * 3) & 0xff) as u8);
            raw.push(((x * 5 + y * 9) & 0xff) as u8);
            raw.push(((x * 2 + y * 13) & 0xff) as u8);
            raw.push(if x < w / 2 { 255 } else { 100 });
        }
    }
    let image = Image::from_rgba_bytes(w, h, &raw).expect("rgba");
    let encoded = encode(
        &image,
        &EncodeOptions {
            format: OutputFormat::Jp2,
            rate_control: Some(RateControl::ApproxQuality(75)),
            ..Default::default()
        },
    )
    .expect("rgba lossy");
    let meta = inspect_jp2(&encoded).expect("inspect");
    assert!(meta.codestream.cod.use_mct);
    let decoded = decode_jp2(&encoded).expect("decode rgba");
    assert_eq!(decoded.components.len(), 4);
    let max_alpha_err = decoded.components[3]
        .data
        .iter()
        .zip(&image.components[3].data)
        .map(|(a, b)| (a - b).abs())
        .max()
        .unwrap_or(0);
    assert!(max_alpha_err <= 25, "alpha max err {max_alpha_err}");
}

#[test]
fn b5_sycc_roundtrip_disables_mct_and_supports_perceptual() {
    let (w, h) = (32u32, 32u32);
    let mut raw = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            raw.push(((x * 6 + y * 5) & 0xff) as u8);
            raw.push((128i32 + (x as i32 - 16) * 2).clamp(0, 255) as u8);
            raw.push((128i32 + (y as i32 - 16) * 2).clamp(0, 255) as u8);
        }
    }
    let view = ImageView::from_sycc8_interleaved(w, h, &raw).expect("sycc view");
    let lossless_req = EncodeRequest::new(jp2_lossless_options());
    let encoded = encode_view_with_request(view.clone(), &lossless_req).expect("sycc lossless");
    let meta = inspect_jp2(&encoded).expect("inspect sycc");
    assert_eq!(meta.colorspace, ColorSpace::YCbCr);
    assert!(!meta.codestream.cod.use_mct);

    let perc_req = EncodeRequest::new(EncodeOptions {
        format: OutputFormat::Jp2,
        rate_control: Some(RateControl::Perceptual(
            PerceptualTarget::new(70.0, PerceptualEffort::Balanced).expect("target"),
        )),
        ..Default::default()
    });
    let perc_encoded = encode_view_with_request(view, &perc_req).expect("sycc perceptual");
    let perc_meta = inspect_jp2(&perc_encoded).expect("inspect sycc perc");
    assert!(!perc_meta.codestream.cod.use_mct);
    let decoded = decode_jp2(&perc_encoded).expect("decode sycc");
    assert_eq!(decoded.colorspace, ColorSpace::Srgb);
}

#[test]
fn cielab_7byte_and_35byte_ep_roundtrip() {
    let (w, h) = (24u32, 24u32);
    let mut c0 = Vec::with_capacity((w * h) as usize);
    let mut c1 = Vec::with_capacity((w * h) as usize);
    let mut c2 = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            c0.push(((x * 8 + y * 3) & 0xff) as i32);
            c1.push((128 + (x as i32 - 12) * 3).clamp(0, 255));
            c2.push((128 + (y as i32 - 12) * 3).clamp(0, 255));
        }
    }
    let image = Image {
        width: w,
        height: h,
        colorspace: ColorSpace::Rgb,
        components: [c0, c1, c2]
            .into_iter()
            .map(|data| jp2lam::Component {
                data,
                width: w,
                height: h,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            })
            .collect(),
    };
    for default_d50 in [true, false] {
        let req = EncodeRequest::new(jp2_lossless_options())
            .with_color_space(ExtendedColorSpace::CieLab)
            .with_color_encoding(ExtendedColorEncoding::CieLab { default_d50 });
        let encoded = encode_with_request(&image, &req).expect("cielab encode");
        assert_eq!(&encoded[20..24], b"jpx ");
        let ext =
            inspect_jp2_extended_with_limits(&encoded, &Default::default()).expect("inspect lab");
        assert_eq!(ext.extended_colorspace, ExtendedColorSpace::CieLab);
        let decoded = decode_jp2(&encoded).expect("decode lab");
        assert_eq!(decoded.components.len(), 3);
        for c in 0..3 {
            assert_eq!(decoded.components[c].data, image.components[c].data);
        }
    }
}

#[test]
fn devicen_6_channel_with_rich_cdef_roundtrip() {
    let (w, h) = (16u32, 16u32);
    let n = (w * h) as usize;
    let planes: Vec<Vec<u8>> = (0..6u8)
        .map(|ch| (0..n).map(|i| (i as u8).wrapping_mul(ch + 3)).collect())
        .collect();
    let comp_views: Vec<ComponentView<'_>> = planes
        .iter()
        .map(|plane| ComponentView {
            width: w,
            height: h,
            precision: 8,
            signed: false,
            dx: 1,
            dy: 1,
            offset: 0,
            sample_stride: 1,
            row_stride: w as usize,
            samples: ComponentSampleData::U8(plane.as_slice()),
        })
        .collect();
    let view = ImageView::from_device_n_planar(w, h, comp_views).expect("devicen view");
    let req = EncodeRequest::new(jp2_lossless_options()).with_channel_roles(vec![
        ChannelRole::Color(1),
        ChannelRole::Color(2),
        ChannelRole::Color(3),
        ChannelRole::Color(4),
        ChannelRole::UnspecifiedAuxiliary,
        ChannelRole::UnassociatedAlpha,
    ]);
    let encoded = encode_view_with_request(view, &req).expect("devicen encode");
    assert_eq!(&encoded[20..24], b"jpx ");
    let ext = inspect_jp2_extended_with_limits(&encoded, &Default::default()).expect("inspect");
    assert_eq!(ext.extended_colorspace, ExtendedColorSpace::DeviceN(6));
    assert_eq!(ext.channel_roles.len(), 6);
    assert_eq!(ext.channel_roles[4], ChannelRole::UnspecifiedAuxiliary);
    assert_eq!(ext.channel_roles[5], ChannelRole::UnassociatedAlpha);

    let decoded = decode_jp2(&encoded).expect("devicen decode");
    assert_eq!(decoded.components.len(), 6);
    for (c, plane) in planes.iter().enumerate() {
        let expected: Vec<i32> = plane.iter().copied().map(i32::from).collect();
        assert_eq!(decoded.components[c].data, expected, "channel {c}");
    }
}
