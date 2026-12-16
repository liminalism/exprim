//! Integration tests for Milestone 3A Tier-2 & parallel packing/tiling:
//! - Progression early-exit (`RLCP`, `RPCL`, single-layer `LRCP`, multi-layer `LRCP`)
//! - `TLM` marker segment tolerance & malformed `PLT` graceful fallback
//! - Relaxed `stride > w * channels` + ROI parallel pack parity (`Budgeted(4)` vs `Budgeted(1)`)
//! - Multi-tile parallel decode parity (`Budgeted(4)` vs `Budgeted(1)` across formats & ROIs)

use jp2lam::{
    CodingOptions, DecodeConcurrency, DecodeOutputFormat, DecodeRegion, DecodeRequest,
    DecodeResolution, DecodeResult, DecodeTarget, EncodeOptions, Image, Jp2Decoder, OutputFormat,
    ProgressionOrder, QualityLayers, RateControl, TilePolicy, decode_jp2_request, encode,
    prepare_jp2,
};

fn pattern_rgb(w: u32, h: u32) -> Image {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            rgb.push(((x * 7 + y * 11 + (x ^ y)) & 0xff) as u8);
            rgb.push(((x * 13 + y * 5 + (x & y) * 3) & 0xff) as u8);
            rgb.push(((x * 3 + y * 19 + (x | y)) & 0xff) as u8);
        }
    }
    Image::from_rgb_bytes(w, h, &rgb).expect("rgb pattern")
}

fn pattern_gray(w: u32, h: u32) -> Image {
    let data: Vec<u8> = (0..h)
        .flat_map(|y| (0..w).map(move |x| ((x * 11 + y * 17 + (x ^ y) * 3) & 0xff) as u8))
        .collect();
    Image::from_gray_bytes(w, h, &data).expect("gray pattern")
}

fn pattern_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut buf = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            buf.push(((x * 7 + y * 13) & 0xff) as u8);
            buf.push(((x * 11 + y * 5) & 0xff) as u8);
            buf.push(((x * 3 + y * 19) & 0xff) as u8);
            buf.push(((x * 29 + y * 7) & 0xff) as u8);
        }
    }
    buf
}

fn decode_target_bytes(
    bytes: &[u8],
    width: u32,
    height: u32,
    stride: usize,
    format: DecodeOutputFormat,
    resolution: DecodeResolution,
    region: Option<DecodeRegion>,
    concurrency: DecodeConcurrency,
) -> Vec<u8> {
    let mut dec = Jp2Decoder::new();
    let tail_pad = 19usize;
    let mut out = vec![0xA5u8; height as usize * stride + tail_pad];
    dec.decode_into(
        bytes,
        &DecodeRequest {
            output: format,
            resolution,
            region,
            concurrency,
            ..Default::default()
        },
        DecodeTarget {
            data: &mut out,
            width,
            height,
            stride,
            format,
            premultiplied: false,
        },
    )
    .expect("decode_into");
    out
}

fn inject_main_marker_after_siz(j2k: &[u8], segment: &[u8]) -> Vec<u8> {
    assert!(j2k.starts_with(&[0xFF, 0x4F, 0xFF, 0x51]));
    let lsiz = u16::from_be_bytes([j2k[4], j2k[5]]) as usize;
    let insert_at = 4 + lsiz;
    let mut out = Vec::with_capacity(j2k.len() + segment.len());
    out.extend_from_slice(&j2k[..insert_at]);
    out.extend_from_slice(segment);
    out.extend_from_slice(&j2k[insert_at..]);
    out
}

fn inject_tile0_marker_before_sod(j2k: &[u8], marker_seg: &[u8]) -> Vec<u8> {
    let sot_pos = j2k
        .windows(2)
        .position(|w| w == [0xFF, 0x90])
        .expect("SOT marker");
    let sod_pos = j2k[sot_pos..]
        .windows(2)
        .position(|w| w == [0xFF, 0x93])
        .map(|p| sot_pos + p)
        .expect("SOD marker");
    let mut out = Vec::with_capacity(j2k.len() + marker_seg.len());
    out.extend_from_slice(&j2k[..sod_pos]);
    out.extend_from_slice(marker_seg);
    out.extend_from_slice(&j2k[sod_pos..]);
    let old_psot = u32::from_be_bytes([
        out[sot_pos + 6],
        out[sot_pos + 7],
        out[sot_pos + 8],
        out[sot_pos + 9],
    ]);
    if old_psot != 0 {
        let new_psot = old_psot + marker_seg.len() as u32;
        out[sot_pos + 6..sot_pos + 10].copy_from_slice(&new_psot.to_be_bytes());
    }
    out
}

fn assert_reduced_matches_native(encoded: &[u8], reduce: u8) {
    let prepared = prepare_jp2(encoded, &Default::default()).expect("prepare");
    let (rw, rh) = prepared
        .decoded_dimensions(DecodeResolution::ReduceLevels(reduce))
        .expect("dims");
    let packed = decode_target_bytes(
        encoded,
        rw,
        rh,
        rw as usize * 3,
        DecodeOutputFormat::Rgb8,
        DecodeResolution::ReduceLevels(reduce),
        None,
        DecodeConcurrency::Budgeted(2),
    );
    let native = match decode_jp2_request(
        encoded,
        &DecodeRequest {
            resolution: DecodeResolution::ReduceLevels(reduce),
            concurrency: DecodeConcurrency::Budgeted(1),
            ..Default::default()
        },
    )
    .expect("native decode")
    {
        DecodeResult::Native(n) => n,
        _ => unreachable!(),
    };
    assert_eq!(native.width, rw);
    assert_eq!(native.height, rh);
    for y in 0..rh as usize {
        for x in 0..rw as usize {
            let idx = y * rw as usize + x;
            let off = y * (rw as usize * 3) + x * 3;
            assert_eq!(packed[off], native.components[0].data[idx] as u8);
            assert_eq!(packed[off + 1], native.components[1].data[idx] as u8);
            assert_eq!(packed[off + 2], native.components[2].data[idx] as u8);
        }
    }
}

#[test]
fn progression_early_exit_rlcp_rpcl_lrcp_reduced_matches_native() {
    let img = pattern_rgb(193, 149);
    for (order, layers) in [
        (ProgressionOrder::Rlcp, QualityLayers::One),
        (ProgressionOrder::Rlcp, QualityLayers::Count(2)),
        (ProgressionOrder::Rpcl, QualityLayers::One),
        (ProgressionOrder::Rpcl, QualityLayers::Count(2)),
        (ProgressionOrder::Lrcp, QualityLayers::One),
        (ProgressionOrder::Lrcp, QualityLayers::Count(2)),
    ] {
        for rate in [RateControl::ApproxQuality(78), RateControl::Lossless] {
            let encoded = encode(
                &img,
                &EncodeOptions {
                    format: OutputFormat::J2k,
                    rate_control: Some(rate),
                    coding: CodingOptions {
                        decomposition_levels: Some(4),
                        progression_order: order,
                        layers: layers.clone(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            )
            .expect("encode progression");

            for reduce in [1u8, 2u8] {
                assert_reduced_matches_native(&encoded, reduce);
            }
        }
    }
}

#[test]
fn tlm_marker_and_malformed_plt_fallback_preserve_exact_pixels() {
    let img = pattern_rgb(160, 128);
    let base_j2k = encode(
        &img,
        &EncodeOptions {
            format: OutputFormat::J2k,
            rate_control: Some(RateControl::ApproxQuality(80)),
            coding: CodingOptions {
                decomposition_levels: Some(3),
                progression_order: ProgressionOrder::Rlcp,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("encode j2k");

    let reference = decode_target_bytes(
        &base_j2k,
        160,
        128,
        160 * 3,
        DecodeOutputFormat::Rgb8,
        DecodeResolution::Full,
        None,
        DecodeConcurrency::Budgeted(1),
    );

    // Inject a valid TLM marker (Ztlm=0, Stlm=0x50 -> St=1, Sp=4) after SIZ.
    let sot_pos = base_j2k.windows(2).position(|w| w == [0xFF, 0x90]).unwrap();
    let tile_len = (base_j2k.len() - 2 - sot_pos) as u32;
    let mut tlm = vec![0xFF, 0x55, 0x00, 0x09, 0x00, 0x50, 0x00];
    tlm.extend_from_slice(&tile_len.to_be_bytes());
    let with_tlm = inject_main_marker_after_siz(&base_j2k, &tlm);
    let dec_tlm = decode_target_bytes(
        &with_tlm,
        160,
        128,
        160 * 3,
        DecodeOutputFormat::Rgb8,
        DecodeResolution::Full,
        None,
        DecodeConcurrency::Budgeted(2),
    );
    assert_eq!(dec_tlm, reference, "TLM main header must decode identically");

    // Inject a malformed PLT (declared packet length sum does not match payload length
    // / truncated varint) and ensure graceful fallback to sequential PacketBioReader.
    for plt in [
        vec![0xFF, 0x58, 0x00, 0x05, 0x00, 0x01, 0x01],
        vec![0xFF, 0x58, 0x00, 0x04, 0x00, 0x81],
    ] {
        let with_bad_plt = inject_tile0_marker_before_sod(&with_tlm, &plt);
        let dec_bad = decode_target_bytes(
            &with_bad_plt,
            160,
            128,
            160 * 3,
            DecodeOutputFormat::Rgb8,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(1),
        );
        assert_eq!(dec_bad, reference, "malformed PLT must fall back seamlessly");
    }
}

#[test]
fn padded_stride_and_roi_parallel_pack_match_serial() {
    // 640x480 = 307,200 px >= FUSED_PACK_PARALLEL_SAMPLES (262,144).
    let (w, h) = (640u32, 480u32);
    let rgb = pattern_rgb(w, h);
    let rgba_bytes = pattern_rgba(w, h);
    let rgba_img = Image::from_rgba_bytes(w, h, &rgba_bytes).expect("rgba");
    let gray_img = pattern_gray(w, h);

    for &(name, img_ref, rate, fmt, ch) in &[
        ("rgb97", &rgb, RateControl::ApproxQuality(78), DecodeOutputFormat::Rgb8, 3usize),
        ("rgb53", &rgb, RateControl::Lossless, DecodeOutputFormat::Rgb8, 3usize),
        ("rgba97", &rgba_img, RateControl::ApproxQuality(78), DecodeOutputFormat::Rgba8, 4usize),
        ("rgba53", &rgba_img, RateControl::Lossless, DecodeOutputFormat::Rgba8, 4usize),
        ("gray97", &gray_img, RateControl::ApproxQuality(78), DecodeOutputFormat::Gray8, 1usize),
        ("gray53", &gray_img, RateControl::Lossless, DecodeOutputFormat::Gray8, 1usize),
    ] {
        let encoded = encode(
            img_ref,
            &EncodeOptions {
                format: OutputFormat::Jp2,
                rate_control: Some(rate),
                ..Default::default()
            },
        )
        .expect("encode large");

        let padded_stride = w as usize * ch + 37;
        let serial = decode_target_bytes(
            &encoded,
            w,
            h,
            padded_stride,
            fmt,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(1),
        );
        let parallel = decode_target_bytes(
            &encoded,
            w,
            h,
            padded_stride,
            fmt,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(4),
        );
        assert_eq!(parallel, serial, "{name} padded stride serial vs parallel");

        // Tight stride comparison on active columns.
        let tight = decode_target_bytes(
            &encoded,
            w,
            h,
            w as usize * ch,
            fmt,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(4),
        );
        for row in 0..h as usize {
            assert_eq!(
                &parallel[row * padded_stride..row * padded_stride + w as usize * ch],
                &tight[row * w as usize * ch..(row + 1) * w as usize * ch],
                "{name} padded row {row} vs tight"
            );
        }

        // Large ROI (600x450 = 270,000 >= FUSED_PACK_PARALLEL_SAMPLES) with padded stride.
        let region = DecodeRegion {
            x: 17,
            y: 13,
            width: 600,
            height: 450,
        };
        let roi_stride = 600 * ch + 23;
        let roi_serial = decode_target_bytes(
            &encoded,
            600,
            450,
            roi_stride,
            fmt,
            DecodeResolution::Full,
            Some(region),
            DecodeConcurrency::Budgeted(1),
        );
        let roi_parallel = decode_target_bytes(
            &encoded,
            600,
            450,
            roi_stride,
            fmt,
            DecodeResolution::Full,
            Some(region),
            DecodeConcurrency::Budgeted(4),
        );
        assert_eq!(roi_parallel, roi_serial, "{name} ROI parallel pack parity");
    }
}

#[test]
fn multi_tile_parallel_decode_matches_serial_and_roi() {
    let (w, h) = (321u32, 259u32);
    let rgb = pattern_rgb(w, h);
    let gray = pattern_gray(w, h);
    let rgba_bytes = pattern_rgba(w, h);
    let rgba = Image::from_rgba_bytes(w, h, &rgba_bytes).expect("rgba");

    for &(name, img_ref, rate, fmt, ch) in &[
        ("tile_rgb97", &rgb, RateControl::ApproxQuality(78), DecodeOutputFormat::Rgb8, 3usize),
        ("tile_rgb53", &rgb, RateControl::Lossless, DecodeOutputFormat::Rgb8, 3usize),
        ("tile_rgba53", &rgba, RateControl::Lossless, DecodeOutputFormat::Rgba8, 4usize),
        ("tile_gray97", &gray, RateControl::ApproxQuality(78), DecodeOutputFormat::Gray8, 1usize),
    ] {
        let encoded = encode(
            img_ref,
            &EncodeOptions {
                format: OutputFormat::Jp2,
                rate_control: Some(rate),
                tile_policy: TilePolicy::Fixed {
                    width: 160,
                    height: 128,
                },
                ..Default::default()
            },
        )
        .expect("encode tiled");

        let stride = w as usize * ch + 13;
        let serial = decode_target_bytes(
            &encoded,
            w,
            h,
            stride,
            fmt,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(1),
        );
        let parallel = decode_target_bytes(
            &encoded,
            w,
            h,
            stride,
            fmt,
            DecodeResolution::Full,
            None,
            DecodeConcurrency::Budgeted(4),
        );
        assert_eq!(parallel, serial, "{name} multi-tile full parity");

        // Cross-tile ROI covering all 4 tiles.
        let region = DecodeRegion {
            x: 80,
            y: 64,
            width: 180,
            height: 150,
        };
        let roi_serial = decode_target_bytes(
            &encoded,
            180,
            150,
            180 * ch + 7,
            fmt,
            DecodeResolution::Full,
            Some(region),
            DecodeConcurrency::Budgeted(1),
        );
        let roi_parallel = decode_target_bytes(
            &encoded,
            180,
            150,
            180 * ch + 7,
            fmt,
            DecodeResolution::Full,
            Some(region),
            DecodeConcurrency::Budgeted(4),
        );
        assert_eq!(roi_parallel, roi_serial, "{name} multi-tile ROI parity");
    }
}
