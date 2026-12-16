use jp2lam::{
    CodingOptions, DecodeConcurrency, DecodeLimits, DecodeOutputFormat, DecodeRegion,
    DecodeRequest, DecodeResolution, DecodeTarget, EncodeOptions, EncodeRequest,
    ExtendedColorEncoding, ExtendedIccComponentModel, Image, ImageView, Jp2BufferPool,
    Jp2Decoder, OutputFormat, ProgressionOrder, QualityLayers, RateControl, TilePolicy, encode,
    encode_view_with_request, encode_with_request, prepare_jp2,
};
use std::sync::Arc;

#[test]
fn sycc_decode_region_matches_full_crop() {
    let (w, h) = (131u32, 137u32);
    let sycc_raw: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            [
                ((x * 5 + y * 3) & 0xff) as u8,
                (128 + ((x as i32 - 65) * 2)).clamp(0, 255) as u8,
                (128 + ((y as i32 - 68) * 2)).clamp(0, 255) as u8,
            ]
        })
        .collect();
    let encoded = encode_view_with_request(
        ImageView::from_sycc8_interleaved(w, h, &sycc_raw).expect("sycc view"),
        &EncodeRequest::new(EncodeOptions {
            format: OutputFormat::Jp2,
            rate_control: Some(RateControl::ApproxQuality(76)),
            ..Default::default()
        }),
    )
    .expect("encode sycc");

    let mut dec = Jp2Decoder::new();
    let mut full = vec![0u8; (w * h * 3) as usize];
    dec.decode_into(
        &encoded,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            ..Default::default()
        },
        DecodeTarget {
            data: &mut full,
            width: w,
            height: h,
            stride: w as usize * 3,
            format: DecodeOutputFormat::Rgb8,
            premultiplied: false,
        },
    )
    .expect("full sycc decode");

    let region = DecodeRegion {
        x: 13,
        y: 17,
        width: 97,
        height: 103,
    };
    let mut roi = vec![0u8; (region.width * region.height * 3) as usize];
    dec.decode_into(
        &encoded,
        &DecodeRequest {
            output: DecodeOutputFormat::Rgb8,
            region: Some(region),
            ..Default::default()
        },
        DecodeTarget {
            data: &mut roi,
            width: region.width,
            height: region.height,
            stride: region.width as usize * 3,
            format: DecodeOutputFormat::Rgb8,
            premultiplied: false,
        },
    )
    .expect("sYCC DecodeRegion must succeed");

    for y in 0..region.height as usize {
        let f_off = ((region.y as usize + y) * w as usize + region.x as usize) * 3;
        let r_off = y * region.width as usize * 3;
        assert_eq!(
            &roi[r_off..r_off + region.width as usize * 3],
            &full[f_off..f_off + region.width as usize * 3],
            "sYCC ROI row {y}"
        );
    }
}

fn inject_tile0_plt(j2k: &[u8], plt: &[u8]) -> Vec<u8> {
    let sot0 = j2k.windows(2).position(|w| w == [0xFF, 0x90]).expect("SOT0");
    let psot0 = u32::from_be_bytes([j2k[sot0 + 6], j2k[sot0 + 7], j2k[sot0 + 8], j2k[sot0 + 9]]) as usize;
    let sod_rel = j2k[sot0..sot0 + psot0]
        .windows(2)
        .position(|w| w == [0xFF, 0x93])
        .expect("SOD0");
    let mut out = Vec::with_capacity(j2k.len() + plt.len());
    out.extend_from_slice(&j2k[..sot0 + sod_rel]);
    out.extend_from_slice(plt);
    out.extend_from_slice(&j2k[sot0 + sod_rel..]);
    let new_psot = (psot0 + plt.len()) as u32;
    out[sot0 + 6..sot0 + 10].copy_from_slice(&new_psot.to_be_bytes());
    out
}

fn encode_plt_segment(zplt: u8, lengths: &[u32]) -> Vec<u8> {
    let mut body = vec![zplt];
    for &len in lengths {
        let mut val = len;
        let mut chunks = [0u8; 5];
        let mut count = 0usize;
        loop {
            chunks[count] = (val & 0x7f) as u8;
            count += 1;
            val >>= 7;
            if val == 0 {
                break;
            }
        }
        for idx in (0..count).rev() {
            let mut b = chunks[idx];
            if idx > 0 {
                b |= 0x80;
            }
            body.push(b);
        }
    }
    let lplt = (body.len() + 2) as u16;
    let mut seg = vec![0xFF, 0x58];
    seg.extend_from_slice(&lplt.to_be_bytes());
    seg.extend_from_slice(&body);
    seg
}

#[test]
fn plt_fewer_entries_with_matching_sum_falls_back_to_sequential() {
    let (w, h) = (160u32, 128u32);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| ((i * 17 + 9) & 0xff) as u8).collect();
    let img = Image::from_rgb_bytes(w, h, &rgb).expect("rgb");
    let j2k = encode(
        &img,
        &EncodeOptions {
            format: OutputFormat::J2k,
            rate_control: Some(RateControl::ApproxQuality(80)),
            tile_policy: TilePolicy::Fixed {
                width: 80,
                height: 64,
            },
            coding: CodingOptions {
                decomposition_levels: Some(3),
                progression_order: ProgressionOrder::Rlcp,
                layers: QualityLayers::Count(2),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .expect("encode j2k");

    let req = DecodeRequest {
        output: DecodeOutputFormat::Rgb8,
        resolution: DecodeResolution::ReduceLevels(1),
        region: Some(DecodeRegion {
            x: 20,
            y: 16,
            width: 100,
            height: 80,
        }),
        concurrency: DecodeConcurrency::Budgeted(2),
        ..Default::default()
    };
    let mut dec = Jp2Decoder::with_buffer_pool(Arc::new(Jp2BufferPool::disabled()));
    let mut expected = vec![0u8; 50 * 40 * 3];
    dec.decode_into(
        &j2k,
        &req,
        DecodeTarget {
            data: &mut expected,
            width: 50,
            height: 40,
            stride: 50 * 3,
            format: DecodeOutputFormat::Rgb8,
            premultiplied: false,
        },
    )
    .expect("reference decode");

    let sot0 = j2k.windows(2).position(|w| w == [0xFF, 0x90]).expect("SOT0");
    let psot0 = u32::from_be_bytes([j2k[sot0 + 6], j2k[sot0 + 7], j2k[sot0 + 8], j2k[sot0 + 9]]) as usize;
    let sod0 = j2k[sot0..sot0 + psot0]
        .windows(2)
        .position(|w| w == [0xFF, 0x93])
        .expect("SOD0");
    let payload0_len = psot0 - (sod0 + 2);

    // Malformed PLT: 1 entry whose length equals payload0_len on a multi-packet tile.
    let bad_plt = encode_plt_segment(0, &[payload0_len as u32]);
    let bad_j2k = inject_tile0_plt(&j2k, &bad_plt);
    let mut got = vec![0u8; 50 * 40 * 3];
    dec.decode_into(
        &bad_j2k,
        &req,
        DecodeTarget {
            data: &mut got,
            width: 50,
            height: 40,
            stride: 50 * 3,
            format: DecodeOutputFormat::Rgb8,
            premultiplied: false,
        },
    )
    .expect("malformed PLT must fall back to sequential PacketBioReader");
    assert_eq!(got, expected);
}

#[test]
fn meth2_rgb_icc_with_lab_pcs_roundtrip() {
    let tag_count = 1u32;
    let table_end = 128 + 4 + 12;
    let mut rgb_lab_icc = vec![0u8; table_end + 8];
    rgb_lab_icc[8..12].copy_from_slice(&[0x04, 0x30, 0, 0]);
    rgb_lab_icc[12..16].copy_from_slice(b"mntr");
    rgb_lab_icc[16..20].copy_from_slice(b"RGB ");
    rgb_lab_icc[20..24].copy_from_slice(b"Lab ");
    rgb_lab_icc[36..40].copy_from_slice(b"acsp");
    rgb_lab_icc[128..132].copy_from_slice(&tag_count.to_be_bytes());
    rgb_lab_icc[132..136].copy_from_slice(b"A2B0");
    rgb_lab_icc[136..140].copy_from_slice(&(table_end as u32).to_be_bytes());
    rgb_lab_icc[140..144].copy_from_slice(&8u32.to_be_bytes());
    rgb_lab_icc[table_end..table_end + 4].copy_from_slice(b"mAB ");
    let len = rgb_lab_icc.len() as u32;
    rgb_lab_icc[0..4].copy_from_slice(&len.to_be_bytes());

    let rgb = Image::from_rgb_bytes(16, 16, &vec![100u8; 16 * 16 * 3]).expect("rgb");
    let enc = ExtendedColorEncoding::legacy_jp2_icc(
        rgb_lab_icc.clone(),
        ExtendedIccComponentModel::Rgb,
    )
    .expect("legacy_jp2_icc rgb lab");
    let encoded = encode_with_request(
        &rgb,
        &EncodeRequest::new(EncodeOptions {
            format: OutputFormat::Jp2,
            rate_control: Some(RateControl::Lossless),
            ..Default::default()
        })
        .with_color_encoding(enc),
    )
    .expect("encode legacy_jp2_icc rgb+Lab");
    assert_eq!(&encoded[20..24], b"jp2 ");

    let prep = prepare_jp2(&encoded, &DecodeLimits::default())
        .expect("prepare_jp2 must accept METH=2 RGB ICC with Lab PCS");
    assert_eq!(prep.icc_profile_bytes(), Some(rgb_lab_icc.as_slice()));
}
