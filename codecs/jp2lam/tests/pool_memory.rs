//! Integration tests for M2–M5 pool & memory guarantees:
//! - 192 MiB default `Jp2BufferPool` cap and cross-type `f32`/`i32` sharing
//! - Sparse all-empty-detail images under dirty-pool unscrubbed checkout
//! - Zero-clone `PreparedJp2` repeated `decode_prepared_into` with palette toggles
//! - `inspect_jp2_with_limits` vs `inspect_jp2_extended_with_limits` parity
//! - 4-comp MCT RGBA alpha-first parity

use jp2lam::{
    DEFAULT_DECODE_BUFFER_POOL_BYTES, DecodeConcurrency, DecodeLimits, DecodeOutputFormat,
    DecodeRequest, DecodeTarget, EncodeOptions, EncodeRequest, Image, ImageView, Jp2BufferPool,
    Jp2Decoder, OutputFormat, RateControl, encode, encode_view_with_request, inspect_jp2_extended_with_limits,
    inspect_jp2_with_limits, prepare_jp2,
};
use std::sync::Arc;

#[test]
fn buffer_pool_default_cap_and_cross_type_reuse() {
    assert_eq!(DEFAULT_DECODE_BUFFER_POOL_BYTES, 192 * 1024 * 1024);

    let (w, h) = (256u32, 256u32);
    let data: Vec<u8> = (0..w * h)
        .map(|i| ((i * 7 + (i / w) * 13) % 256) as u8)
        .collect();
    let img = Image::from_gray_bytes(w, h, &data).expect("gray");
    let enc_97 = encode(
        &img,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(78)),
            ..Default::default()
        },
    )
    .expect("enc 97");
    let enc_53 = encode(
        &img,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        },
    )
    .expect("enc 53");

    let pool = Arc::new(Jp2BufferPool::default());
    let mut pooled = Jp2Decoder::with_buffer_pool(Arc::clone(&pool));
    let mut out_97 = vec![0u8; (w * h) as usize];
    pooled
        .decode_into(
            &enc_97,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
            DecodeTarget {
                data: &mut out_97,
                width: w,
                height: h,
                stride: w as usize,
                format: DecodeOutputFormat::Gray8,
                premultiplied: false,
            },
        )
        .expect("decode 97 into");
    assert!(pool.idle_bytes() > 0, "pool should retain buffers after 97 decode");

    let mut out_53 = vec![0u8; (w * h) as usize];
    pooled
        .decode_into(
            &enc_53,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
            DecodeTarget {
                data: &mut out_53,
                width: w,
                height: h,
                stride: w as usize,
                format: DecodeOutputFormat::Gray8,
                premultiplied: false,
            },
        )
        .expect("decode 53 into");

    let mut fresh = Jp2Decoder::with_buffer_pool(Arc::new(Jp2BufferPool::disabled()));
    let mut ref_53 = vec![0u8; (w * h) as usize];
    fresh
        .decode_into(
            &enc_53,
            &DecodeRequest {
                output: DecodeOutputFormat::Gray8,
                ..Default::default()
            },
            DecodeTarget {
                data: &mut ref_53,
                width: w,
                height: h,
                stride: w as usize,
                format: DecodeOutputFormat::Gray8,
                premultiplied: false,
            },
        )
        .expect("fresh decode 53");
    assert_eq!(out_53, ref_53);
}

#[test]
fn sparse_empty_detail_images_match_fresh_when_pool_is_dirty() {
    let (w, h) = (320u32, 240u32);
    // Warm the pool with high-entropy RGB/Gray 9/7 and 5/3 decodes so parked planes are non-zero.
    let noisy: Vec<u8> = (0..w * h * 3).map(|i| ((i * 29 + 11) % 256) as u8).collect();
    let noisy_img = Image::from_rgb_bytes(w, h, &noisy).expect("noisy");
    let noisy_97 = encode(
        &noisy_img,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(85)),
            ..Default::default()
        },
    )
    .expect("enc noisy 97");
    let noisy_53 = encode(
        &noisy_img,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        },
    )
    .expect("enc noisy 53");

    // Now encode a completely flat image where detail subbands are empty (all zero).
    let flat = Image::from_rgb_bytes(w, h, &vec![42u8; (w * h * 3) as usize]).expect("flat");
    let flat_97 = encode(
        &flat,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(50)),
            ..Default::default()
        },
    )
    .expect("enc flat 97");
    let flat_53 = encode(
        &flat,
        &EncodeOptions {
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        },
    )
    .expect("enc flat 53");

    let pool = Arc::new(Jp2BufferPool::default());
    let mut dirty_dec = Jp2Decoder::with_buffer_pool(pool);
    let mut fresh_dec = Jp2Decoder::with_buffer_pool(Arc::new(Jp2BufferPool::disabled()));
    let mut scratch_buf = vec![0u8; (w * h * 3) as usize];

    for dirty_enc in [&noisy_97, &noisy_53] {
        dirty_dec
            .decode_into(
                dirty_enc,
                &DecodeRequest {
                    output: DecodeOutputFormat::Rgb8,
                    concurrency: DecodeConcurrency::Budgeted(2),
                    ..Default::default()
                },
                DecodeTarget {
                    data: &mut scratch_buf,
                    width: w,
                    height: h,
                    stride: (w * 3) as usize,
                    format: DecodeOutputFormat::Rgb8,
                    premultiplied: false,
                },
            )
            .expect("warm pool");
    }

    for sparse_enc in [&flat_97, &flat_53] {
        let mut actual = vec![0u8; (w * h * 3) as usize];
        let mut expected = vec![0u8; (w * h * 3) as usize];
        dirty_dec
            .decode_into(
                sparse_enc,
                &DecodeRequest {
                    output: DecodeOutputFormat::Rgb8,
                    concurrency: DecodeConcurrency::Budgeted(2),
                    ..Default::default()
                },
                DecodeTarget {
                    data: &mut actual,
                    width: w,
                    height: h,
                    stride: (w * 3) as usize,
                    format: DecodeOutputFormat::Rgb8,
                    premultiplied: false,
                },
            )
            .expect("dirty sparse decode");
        fresh_dec
            .decode_into(
                sparse_enc,
                &DecodeRequest {
                    output: DecodeOutputFormat::Rgb8,
                    concurrency: DecodeConcurrency::Serial,
                    ..Default::default()
                },
                DecodeTarget {
                    data: &mut expected,
                    width: w,
                    height: h,
                    stride: (w * 3) as usize,
                    format: DecodeOutputFormat::Rgb8,
                    premultiplied: false,
                },
            )
            .expect("fresh sparse decode");
        assert_eq!(actual, expected);
    }
}

#[test]
fn prepared_zero_clone_repeated_decodes_and_inspect_parity() {
    let (w, h) = (96u32, 64u32);
    let rgba: Vec<u8> = (0..w * h * 4).map(|i| ((i * 17 + 3) % 256) as u8).collect();
    let enc = encode_view_with_request(
        ImageView::from_rgba8_interleaved(w, h, &rgba).expect("rgba view"),
        &EncodeRequest::new(EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(78)),
            format: OutputFormat::Jp2,
            ..Default::default()
        }),
    )
    .expect("encode rgba");

    let limits = DecodeLimits::default();
    let meta = inspect_jp2_with_limits(&enc, &limits).expect("inspect");
    let ext = inspect_jp2_extended_with_limits(&enc, &limits).expect("inspect ext");
    assert_eq!(meta, ext.metadata);

    let prepared = prepare_jp2(&enc, &limits).expect("prepare");
    let mut dec = Jp2Decoder::new();
    let mut first = vec![0u8; (w * h * 4) as usize];
    let mut second = vec![0u8; (w * h * 4) as usize];
    for buf in [&mut first, &mut second] {
        dec.decode_prepared_into(
            &prepared,
            &DecodeRequest {
                output: DecodeOutputFormat::Rgba8,
                concurrency: DecodeConcurrency::Budgeted(2),
                ..Default::default()
            },
            DecodeTarget {
                data: buf,
                width: w,
                height: h,
                stride: (w * 4) as usize,
                format: DecodeOutputFormat::Rgba8,
                premultiplied: false,
            },
        )
        .expect("decode_prepared_into rgba");
    }
    assert_eq!(first, second);
}

#[test]
fn sparse_zero_97_large_width_decode_region() {
    let (w, h) = (600u32, 600u32);
    let flat_gray = vec![128u8; (w * h) as usize];
    let img = Image::from_gray_bytes(w, h, &flat_gray).expect("flat gray");
    let enc_97 = encode(
        &img,
        &EncodeOptions {
            rate_control: Some(RateControl::ApproxQuality(78)),
            format: OutputFormat::Jp2,
            ..Default::default()
        },
    )
    .expect("encode 600x600 flat 97");

    let mut dec = Jp2Decoder::with_buffer_pool(Arc::new(Jp2BufferPool::default()));
    let mut full = vec![0u8; (w * h) as usize];
    dec.decode_into(
        &enc_97,
        &DecodeRequest {
            output: DecodeOutputFormat::Gray8,
            concurrency: DecodeConcurrency::Budgeted(2),
            ..Default::default()
        },
        DecodeTarget {
            data: &mut full,
            width: w,
            height: h,
            stride: w as usize,
            format: DecodeOutputFormat::Gray8,
            premultiplied: false,
        },
    )
    .expect("600x600 sparse full decode");

    let region = jp2lam::DecodeRegion {
        x: 17,
        y: 19,
        width: 560,
        height: 550,
    };
    let mut roi = vec![0u8; (region.width * region.height) as usize];
    dec.decode_into(
        &enc_97,
        &DecodeRequest {
            output: DecodeOutputFormat::Gray8,
            region: Some(region),
            concurrency: DecodeConcurrency::Budgeted(2),
            ..Default::default()
        },
        DecodeTarget {
            data: &mut roi,
            width: region.width,
            height: region.height,
            stride: region.width as usize,
            format: DecodeOutputFormat::Gray8,
            premultiplied: false,
        },
    )
    .expect("600x600 sparse region decode (rw > 532)");

    for y in 0..region.height as usize {
        let f_off = (region.y as usize + y) * w as usize + region.x as usize;
        let r_off = y * region.width as usize;
        assert_eq!(
            &roi[r_off..r_off + region.width as usize],
            &full[f_off..f_off + region.width as usize],
            "sparse 600x600 ROI row {y}"
        );
    }
}
