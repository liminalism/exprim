//! Integration tests for M1 `WindowedSplitSubbands` ROI decoding across
//! corners, odd offsets, transforms, reduced resolutions, multi-tile boundaries,
//! native planar output, and packed `decode_into`.

use jp2lam::{
    DecodeConcurrency, DecodeLimits, DecodeOutputFormat, DecodeRegion, DecodeRequest,
    DecodeResolution, DecodeResult, DecodeTarget, EncodeOptions, EncodeRequest, Image, ImageView,
    Jp2Decoder, OutputFormat, RateControl, TilePolicy, decode_jp2_request, encode,
    encode_view_with_request, prepare_jp2,
};

fn assert_native_region_matches_full_crop(
    bytes: &[u8],
    region: DecodeRegion,
    resolution: DecodeResolution,
    concurrency: DecodeConcurrency,
) {
    let full = match decode_jp2_request(
        bytes,
        &DecodeRequest {
            resolution,
            concurrency,
            ..Default::default()
        },
    )
    .expect("full decode")
    {
        DecodeResult::Native(img) => img,
        _ => unreachable!(),
    };
    let roi = match decode_jp2_request(
        bytes,
        &DecodeRequest {
            resolution,
            region: Some(region),
            concurrency,
            ..Default::default()
        },
    )
    .expect("region decode")
    {
        DecodeResult::Native(img) => img,
        _ => unreachable!(),
    };

    let shift = match resolution {
        DecodeResolution::Full => 0u32,
        DecodeResolution::ReduceLevels(n) => u32::from(n),
        DecodeResolution::AtLeast { .. } => unreachable!(),
    };
    let rx0 = region.x >> shift;
    let ry0 = region.y >> shift;
    let rx1 = (region.x + region.width).div_ceil(1 << shift).min(full.width);
    let ry1 = (region.y + region.height).div_ceil(1 << shift).min(full.height);
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    assert_eq!(roi.width, rw);
    assert_eq!(roi.height, rh);
    assert_eq!(roi.components.len(), full.components.len());
    for (ci, (rc, fc)) in roi.components.iter().zip(&full.components).enumerate() {
        for y in 0..rh {
            let fs = ((ry0 + y) * full.width + rx0) as usize;
            let rs = (y * rw) as usize;
            assert_eq!(
                &rc.data[rs..rs + rw as usize],
                &fc.data[fs..fs + rw as usize],
                "component {ci} row {y} mismatch for {region:?} {resolution:?}"
            );
        }
    }
}

fn assert_packed_region_matches_full_crop(
    bytes: &[u8],
    region: DecodeRegion,
    format: DecodeOutputFormat,
    resolution: DecodeResolution,
    concurrency: DecodeConcurrency,
) {
    let prepared = prepare_jp2(bytes, &DecodeLimits::default()).expect("prepare");
    let full = match decode_jp2_request(
        bytes,
        &DecodeRequest {
            output: format,
            resolution,
            concurrency,
            ..Default::default()
        },
    )
    .expect("full packed")
    {
        DecodeResult::Raster(r) => r,
        _ => unreachable!(),
    };

    let shift = match resolution {
        DecodeResolution::Full => 0u32,
        DecodeResolution::ReduceLevels(n) => u32::from(n),
        DecodeResolution::AtLeast { .. } => unreachable!(),
    };
    let rx0 = region.x >> shift;
    let ry0 = region.y >> shift;
    let rx1 = (region.x + region.width).div_ceil(1 << shift).min(full.width);
    let ry1 = (region.y + region.height).div_ceil(1 << shift).min(full.height);
    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    let bpp = format.bytes_per_pixel();
    let stride = (rw as usize) * bpp + 11;
    let mut dst = vec![0u8; stride * (rh as usize)];
    let mut dec = Jp2Decoder::new();
    let info = dec
        .decode_prepared_into(
            &prepared,
            &DecodeRequest {
                output: format,
                resolution,
                region: Some(region),
                concurrency,
                ..Default::default()
            },
            DecodeTarget {
                data: &mut dst,
                width: rw,
                height: rh,
                stride,
                format,
                premultiplied: false,
            },
        )
        .expect("decode_prepared_into roi");
    assert_eq!(info.width, rw);
    assert_eq!(info.height, rh);
    for y in 0..rh as usize {
        let f_off = ((ry0 as usize) + y) * full.stride + (rx0 as usize) * bpp;
        let r_off = y * stride;
        assert_eq!(
            &dst[r_off..r_off + (rw as usize) * bpp],
            &full.data[f_off..f_off + (rw as usize) * bpp],
            "packed {format:?} row {y} mismatch for {region:?} {resolution:?}"
        );
    }
}

#[test]
fn region_windowed_matches_full_crop_97_and_53_single_and_multitile() {
    let (w, h) = (173u32, 139u32);
    let rgb_data: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [
                ((x * 5 + y * 9) % 256) as u8,
                ((x * 11 + y * 3) % 256) as u8,
                ((x * 17 + y * 13) % 256) as u8,
            ]
        })
        .collect();
    let rgb = Image::from_rgb_bytes(w, h, &rgb_data).expect("rgb");

    let lossy = encode(
        &rgb,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(78)),
            ..Default::default()
        },
    )
    .expect("encode 97");
    let lossless = encode(
        &rgb,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        },
    )
    .expect("encode 53");
    let tiled = encode(
        &rgb,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(76)),
            tile_policy: TilePolicy::Fixed {
                width: 64,
                height: 64,
            },
            ..Default::default()
        },
    )
    .expect("encode tiled");

    let regions = [
        DecodeRegion {
            x: 0,
            y: 0,
            width: 37,
            height: 29,
        },
        DecodeRegion {
            x: 19,
            y: 23,
            width: 71,
            height: 53,
        },
        DecodeRegion {
            x: w - 41,
            y: h - 37,
            width: 41,
            height: 37,
        },
        DecodeRegion {
            x: 55,
            y: 51,
            width: 80,
            height: 60,
        },
    ];

    for enc in [&lossy, &lossless, &tiled] {
        for &region in &regions {
            assert_native_region_matches_full_crop(
                enc,
                region,
                DecodeResolution::Full,
                DecodeConcurrency::Serial,
            );
            assert_packed_region_matches_full_crop(
                enc,
                region,
                DecodeOutputFormat::Rgb8,
                DecodeResolution::Full,
                DecodeConcurrency::Budgeted(2),
            );
            assert_packed_region_matches_full_crop(
                enc,
                region,
                DecodeOutputFormat::Bgra8,
                DecodeResolution::ReduceLevels(1),
                DecodeConcurrency::Serial,
            );
        }
    }
}

#[test]
fn region_windowed_matches_rgba_mct_and_cmyk() {
    let (w, h) = (128u32, 112u32);
    let rgba: Vec<u8> = (0..w * h * 4).map(|i| ((i * 13 + 5) % 256) as u8).collect();
    let rgba_view = ImageView::from_rgba8_interleaved(w, h, &rgba).expect("rgba");
    let rgba_enc = encode_view_with_request(
        rgba_view,
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(75)),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("rgba enc");
    assert_packed_region_matches_full_crop(
        &rgba_enc,
        DecodeRegion {
            x: 17,
            y: 21,
            width: 79,
            height: 63,
        },
        DecodeOutputFormat::Rgba8,
        DecodeResolution::Full,
        DecodeConcurrency::Budgeted(2),
    );

    let cmyk_view = ImageView::from_cmyk8_interleaved(w, h, &rgba).expect("cmyk");
    let cmyk_enc = encode_view_with_request(
        cmyk_view,
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("cmyk enc");
    assert_packed_region_matches_full_crop(
        &cmyk_enc,
        DecodeRegion {
            x: 11,
            y: 13,
            width: 85,
            height: 71,
        },
        DecodeOutputFormat::Cmyk8,
        DecodeResolution::Full,
        DecodeConcurrency::Serial,
    );
}
