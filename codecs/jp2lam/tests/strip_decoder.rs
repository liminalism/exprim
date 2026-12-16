//! Integration tests for [`jp2lam::Jp2StripDecoder`]: incremental top-to-bottom
//! strip decoding bit-identical to full-frame `decode_into` across transforms,
//! colour spaces, palettes, bit depths, multi-tile layouts, reduced resolution,
//! and regions.

use jp2lam::{
    ColorSpace, Component, DecodeConcurrency, DecodeLimits, DecodeOutputFormat, DecodeRegion,
    DecodeRequest, DecodeResolution, DecodeTarget, EncodeOptions, EncodeRequest, Image, ImageView,
    Jp2BufferPool, Jp2Decoder, Jp2StripDecoder, OutputFormat, RateControl, TilePolicy, encode,
    encode_view_with_request, prepare_jp2,
};
use std::sync::Arc;

fn assert_strips_match_decode_into(
    bytes: &[u8],
    request: &DecodeRequest,
    strip_heights: &[u32],
) {
    let prepared = prepare_jp2(bytes, &DecodeLimits::default()).expect("prepare jp2");
    let (w, h) = prepared
        .decoded_dimensions(request.resolution)
        .expect("dimensions");
    let out_dims = match request.region {
        Some(_) => {
            let tmp = Jp2StripDecoder::new(&prepared, request).expect("strip init");
            let dims = tmp.decoded_dimensions();
            assert!(dims.0 > 0 && dims.1 > 0 && dims.0 <= w && dims.1 <= h);
            let _ = tmp.remaining_rows();
            dims
        }
        None => (w, h),
    };
    let (ow, oh) = out_dims;
    let bpp = request.output.bytes_per_pixel();
    let stride = (ow as usize) * bpp + 7; // include stride padding to exercise strided writes

    let mut full_buf = vec![0xA5u8; stride * (oh as usize)];
    let mut full_dec = Jp2Decoder::new();
    let full_info = full_dec
        .decode_prepared_into(
            &prepared,
            request,
            DecodeTarget {
                data: &mut full_buf,
                width: ow,
                height: oh,
                stride,
                format: request.output,
                premultiplied: false,
            },
        )
        .expect("decode_prepared_into");
    assert_eq!(full_info.width, ow);
    assert_eq!(full_info.height, oh);

    for &max_rows in strip_heights {
        let mut strip_dec =
            Jp2StripDecoder::from_decoder(&prepared, request, &full_dec).expect("from_decoder");
        assert_eq!(strip_dec.decoded_dimensions(), (ow, oh));
        assert_eq!(strip_dec.remaining_rows(), oh);

        let mut assembled = vec![0xA5u8; stride * (oh as usize)];
        let mut row_cursor = 0u32;
        while strip_dec.remaining_rows() > 0 {
            let expected_rows = max_rows.min(oh - row_cursor);
            let start = (row_cursor as usize) * stride;
            let end = start + (expected_rows as usize) * stride;
            let info = strip_dec
                .next_strip_into(
                    max_rows,
                    DecodeTarget {
                        data: &mut assembled[start..end],
                        width: ow,
                        height: expected_rows,
                        stride,
                        format: request.output,
                        premultiplied: false,
                    },
                )
                .expect("next_strip_into")
                .expect("expected Some strip info");
            assert_eq!(info.width, ow);
            assert_eq!(info.height, expected_rows);
            assert_eq!(info.format, request.output);
            assert_eq!(info.stride, stride);
            row_cursor += expected_rows;
            assert_eq!(strip_dec.remaining_rows(), oh - row_cursor);
        }
        let mut tail_buf = vec![0u8; stride];
        let tail = strip_dec
            .next_strip_into(
                max_rows,
                DecodeTarget {
                    data: &mut tail_buf,
                    width: ow,
                    height: 1,
                    stride,
                    format: request.output,
                    premultiplied: false,
                },
            )
            .expect("exhausted strip call");
        assert!(tail.is_none());

        for y in 0..oh as usize {
            let row_start = y * stride;
            let row_bytes = (ow as usize) * bpp;
            assert_eq!(
                &assembled[row_start..row_start + row_bytes],
                &full_buf[row_start..row_start + row_bytes],
                "row {y} mismatch for format {:?} strip_rows={max_rows}",
                request.output
            );
        }
    }
}

fn rgb_image(w: u32, h: u32) -> Image {
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            data.push(((x * 7 + y * 3) % 256) as u8);
            data.push(((x * 5 + y * 11) % 256) as u8);
            data.push(((x * 13 + y * 17) % 256) as u8);
        }
    }
    Image::from_rgb_bytes(w, h, &data).expect("rgb")
}

fn rgba_image(w: u32, h: u32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [
                ((x * 9 + y * 5) % 256) as u8,
                ((x * 3 + y * 13) % 256) as u8,
                ((x * 11 + y * 7) % 256) as u8,
                ((x * 17 + y * 19) % 256) as u8,
            ]
        })
        .collect()
}

fn splice_palette(jp2: &[u8], columns: usize, entry: impl Fn(usize, usize) -> u8) -> Vec<u8> {
    let mut pclr = Vec::new();
    pclr.extend_from_slice(&256u16.to_be_bytes());
    pclr.push(columns as u8);
    pclr.extend(std::iter::repeat_n(7u8, columns));
    for index in 0..256 {
        for column in 0..columns {
            pclr.push(entry(index, column));
        }
    }
    let mut cmap = Vec::new();
    for column in 0..columns {
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.push(1);
        cmap.push(column as u8);
    }
    let boxed = |kind: &[u8; 4], payload: &[u8]| {
        let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend_from_slice(kind);
        out.extend_from_slice(payload);
        out
    };
    let extra = [boxed(b"pclr", &pclr), boxed(b"cmap", &cmap)].concat();
    let mut out = Vec::new();
    let mut i = 0;
    while i + 8 <= jp2.len() {
        let len = u32::from_be_bytes(jp2[i..i + 4].try_into().expect("box len")) as usize;
        let kind = &jp2[i + 4..i + 8];
        let len = if len == 0 { jp2.len() - i } else { len };
        if kind == b"jp2h" {
            out.extend_from_slice(&((len + extra.len()) as u32).to_be_bytes());
            out.extend_from_slice(&jp2[i + 4..i + len]);
            out.extend_from_slice(&extra);
        } else {
            out.extend_from_slice(&jp2[i..i + len]);
        }
        i += len;
    }
    out
}

#[test]
fn strip_decoder_matches_gray_and_rgb_97_and_53() {
    let gray_data: Vec<u8> = (0..131 * 97)
        .map(|i| ((i * 19 + i / 131 * 7) % 256) as u8)
        .collect();
    let gray = Image::from_gray_bytes(131, 97, &gray_data).expect("gray");
    let gray_53 = encode(
        &gray,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        },
    )
    .expect("encode gray 53");
    let gray_97 = encode(
        &gray,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(75)),
            ..Default::default()
        },
    )
    .expect("encode gray 97");
    for encoded in [&gray_53, &gray_97] {
        assert_strips_match_decode_into(
            encoded,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
            &[1, 17, 64, 256],
        );
    }

    let rgb = rgb_image(149, 113);
    for (rc, concurrency) in [
        (RateControl::Lossless, DecodeConcurrency::Serial),
        (RateControl::ApproxQuality(80), DecodeConcurrency::Budgeted(2)),
    ] {
        let enc = encode(
            &rgb,
            &EncodeOptions {
                rate_control: Some(rc),
                ..Default::default()
            },
        )
        .expect("encode rgb");
        for fmt in [
            DecodeOutputFormat::Rgb8,
            DecodeOutputFormat::Rgbx8,
            DecodeOutputFormat::Bgra8,
        ] {
            assert_strips_match_decode_into(
                &enc,
                &DecodeRequest {
                    output: fmt,
                    concurrency,
                    ..Default::default()
                },
                &[1, 13, 64],
            );
        }
    }
}

#[test]
fn strip_decoder_matches_rgba_mct_graya_and_cmyk() {
    let (w, h) = (96u32, 83u32);
    let rgba = rgba_image(w, h);
    let view = ImageView::from_rgba8_interleaved(w, h, &rgba).expect("rgba view");
    for rc in [RateControl::Lossless, RateControl::ApproxQuality(72)] {
        let enc = encode_view_with_request(
            view.clone(),
            &EncodeRequest::new(EncodeOptions {
                rate_control: Some(rc),
                format: OutputFormat::Jp2,
                ..Default::default()
            }),
        )
        .expect("encode rgba");
        assert_strips_match_decode_into(
            &enc,
            &DecodeRequest {
                output: DecodeOutputFormat::Rgba8,
                concurrency: DecodeConcurrency::Budgeted(2),
                ..Default::default()
            },
            &[17, 64],
        );
    }

    let graya: Vec<u8> = (0..w * h * 2).map(|i| ((i * 23) % 256) as u8).collect();
    let ga_view = ImageView::from_gray_alpha8_interleaved(w, h, &graya).expect("graya view");
    let ga_enc = encode_view_with_request(
        ga_view,
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("encode graya");
    assert_strips_match_decode_into(
        &ga_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::GrayA8,
            ..Default::default()
        },
        &[19, 64],
    );

    let cmyk_bytes: Vec<u8> = (0..w * h * 4).map(|i| ((i * 11) % 256) as u8).collect();
    let cmyk_view = ImageView::from_cmyk8_interleaved(w, h, &cmyk_bytes).expect("cmyk view");
    let cmyk_enc = encode_view_with_request(
        cmyk_view,
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(82)),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("encode cmyk");
    assert_strips_match_decode_into(
        &cmyk_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::Cmyk8,
            ..Default::default()
        },
        &[17, 256],
    );
}

#[test]
fn strip_decoder_matches_sycc_palette_high_bit_multitile_and_region() {
    let (w, h) = (72u32, 66u32);
    let mut sycc_raw = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            sycc_raw.push(((x * 5 + y * 3) & 0xff) as u8);
            sycc_raw.push((128 + ((x as i32 - 36) * 2)).clamp(0, 255) as u8);
            sycc_raw.push((128 + ((y as i32 - 33) * 2)).clamp(0, 255) as u8);
        }
    }
    let sycc_view = ImageView::from_sycc8_interleaved(w, h, &sycc_raw).expect("sycc");
    let sycc_enc = encode_view_with_request(
        sycc_view,
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("encode sycc");
    assert_strips_match_decode_into(
        &sycc_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        },
        &[1, 17, 64],
    );

    // Palette (pclr + cmap)
    let idx_samples: Vec<u8> = (0..64 * 50).map(|i| ((i * 7) % 256) as u8).collect();
    let idx_img = Image::from_gray_bytes(64, 50, &idx_samples).expect("idx img");
    let base_jp2 = encode(
        &idx_img,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            format: OutputFormat::Jp2,
            ..Default::default()
        },
    )
    .expect("encode idx");
    let pal_jp2 = splice_palette(&base_jp2, 3, |idx, col| ((idx * (col + 1) + 17) & 0xff) as u8);
    assert_strips_match_decode_into(
        &pal_jp2,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ignore_container_palette: false,
            ..Default::default()
        },
        &[13, 64],
    );
    assert_strips_match_decode_into(
        &pal_jp2,
        &DecodeRequest {
            output: DecodeOutputFormat::Gray8,
            ignore_container_palette: true,
            ..Default::default()
        },
        &[13],
    );

    // 10-bit RGB
    let p10 = 10u32;
    let comps: Vec<Component> = (0..3)
        .map(|c| Component {
            data: (0..80 * 60)
                .map(|i| ((i * (c + 3) * 17) % 1024) as i32)
                .collect(),
            width: 80,
            height: 60,
            precision: p10,
            signed: false,
            dx: 1,
            dy: 1,
        })
        .collect();
    let img10 = Image {
        width: 80,
        height: 60,
        colorspace: ColorSpace::Srgb,
        components: comps,
    };
    let enc10 = encode(
        &img10,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            format: OutputFormat::Jp2,
            ..Default::default()
        },
    )
    .expect("encode 10bit");
    assert_strips_match_decode_into(
        &enc10,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        },
        &[17, 64],
    );

    // Multi-tile + Reduced resolution + Region
    let big_rgb = rgb_image(195, 163);
    let tiled_enc = encode(
        &big_rgb,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(78)),
            tile_policy: TilePolicy::Fixed {
                width: 64,
                height: 64,
            },
            ..Default::default()
        },
    )
    .expect("encode tiled");
    assert_strips_match_decode_into(
        &tiled_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        },
        &[17, 64],
    );
    assert_strips_match_decode_into(
        &tiled_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            resolution: DecodeResolution::ReduceLevels(1),
            ..Default::default()
        },
        &[17],
    );
    assert_strips_match_decode_into(
        &tiled_enc,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            region: Some(DecodeRegion {
                x: 23,
                y: 19,
                width: 120,
                height: 99,
            }),
            ..Default::default()
        },
        &[17, 64],
    );
}

#[test]
fn strip_decoder_error_edges_and_pool_ctor() {
    let img = rgb_image(32, 24);
    let enc = encode(&img, &EncodeOptions::default()).expect("encode");
    let prepared = prepare_jp2(&enc, &DecodeLimits::default()).expect("prepare");
    let pool = Arc::new(Jp2BufferPool::new(4 * 1024 * 1024));
    let mut dec = Jp2StripDecoder::with_buffer_pool(
        &prepared,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        },
        pool,
    )
    .expect("with_buffer_pool");

    let mut buf = vec![0u8; 32 * 24 * 3];
    assert!(
        dec.next_strip_into(
            0,
            DecodeTarget {
                data: &mut buf,
                width: 32,
                height: 24,
                stride: 32 * 3,
                format: DecodeOutputFormat::Rgb8,
                premultiplied: false,
            }
        )
        .is_err()
    );
    assert!(
        dec.next_strip_into(
            8,
            DecodeTarget {
                data: &mut buf,
                width: 32,
                height: 8,
                stride: 32 * 4,
                format: DecodeOutputFormat::Rgba8,
                premultiplied: false,
            }
        )
        .is_err()
    );
    assert!(Jp2StripDecoder::new(&prepared, &DecodeRequest::default()).is_err());
}
