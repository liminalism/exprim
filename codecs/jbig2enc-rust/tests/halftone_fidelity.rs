#![cfg(all(feature = "encode", feature = "decode"))]

use jbig2enc_rust::Polarity;
use jbig2enc_rust::decode::file::parse_embedded_with;
use jbig2enc_rust::decode::generic::GenericScratch;
use jbig2enc_rust::decode::halftone_region::parse_halftone_region;
use jbig2enc_rust::decode::pattern_dictionary::decode_pattern_dictionary;
use jbig2enc_rust::decode::{DecodeLimits, DecodeOptions, DecodeStrictness, decode_embedded, decode_file};
use jbig2enc_rust::jbig2halftone::{
    HalftoneOptions, HalftonePreset, HalftoneScreen, ToneCurve, build_sparse_edge_overlay,
    encode_halftone_gray8, encode_halftone_gray8_parts, halftone_gray8_preview,
};
use jbig2enc_rust::jbig2sym::BitImage;
use jbig2enc_rust::shared::mq_table::MqContext;
use jbig2enc_rust::shared::segment::SegmentType;

fn decode_pattern_dict(globals: &[u8]) -> jbig2enc_rust::decode::pattern_dictionary::PatternDictionary {
    let limits = DecodeLimits::default();
    let doc = parse_embedded_with(globals, &limits, DecodeStrictness::Strict).unwrap();
    let pat_seg = doc
        .segments
        .iter()
        .find(|s| s.header.segment_type() == Some(SegmentType::PatternDictionary))
        .expect("pattern dictionary segment");
    let mut ctx = vec![MqContext::default(); 1 << 16];
    let mut scratch = GenericScratch::default();
    decode_pattern_dictionary(pat_seg.data, &limits, &mut ctx, &mut scratch).unwrap()
}

/// B14 & H1: `M=4` level 8 (`8/16`) and `M=8` DualDot45 level 32 (`32/64`)
/// must exhibit zero directional bias (balanced top/bottom/left/right counts).
#[test]
fn b14_and_dual_dot_8x8_midtone_patterns_are_symmetric() {
    let gray_4x4 = vec![128u8; 32 * 32];
    let opts_4x4 = HalftoneOptions::from_preset(HalftonePreset::Default4x4);
    let parts_4x4 = encode_halftone_gray8_parts(32, 32, &gray_4x4, 32, &opts_4x4).unwrap();
    let mut g_4 = Vec::new();
    jbig2enc_rust::jbig2structs::Segment {
        number: 0,
        seg_type: SegmentType::PatternDictionary,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 2,
        referred_to: vec![],
        page: None,
        payload: parts_4x4.pattern_dict_payload,
    }
    .write_into(&mut g_4)
    .unwrap();
    let dict_4 = decode_pattern_dict(&g_4);
    assert_eq!(dict_4.len(), 17);
    let mid_4 = &dict_4.patterns[8];
    let (mut top4, mut bot4, mut left4, mut right4) = (0usize, 0usize, 0usize, 0usize);
    for y in 0..4u32 {
        for x in 0..4u32 {
            let on = usize::from(mid_4.get(x, y));
            top4 += on * usize::from(y < 2);
            bot4 += on * usize::from(y >= 2);
            left4 += on * usize::from(x < 2);
            right4 += on * usize::from(x >= 2);
        }
    }
    assert_eq!((top4, bot4, left4, right4), (4, 4, 4, 4));

    let opts_8x8 = HalftoneOptions::from_preset(HalftonePreset::DualDot8x8);
    let split_8 = encode_halftone_gray8(32, 32, &gray_4x4, 32, &opts_8x8, true).unwrap();
    let dict_8 = decode_pattern_dict(split_8.global_data.as_deref().unwrap());
    assert_eq!(dict_8.len(), 65);
    let mid_8 = &dict_8.patterns[32];
    let mut row_sums = [0usize; 8];
    let mut col_sums = [0usize; 8];
    for y in 0..8u32 {
        for x in 0..8u32 {
            if mid_8.get(x, y) {
                row_sums[y as usize] += 1;
                col_sums[x as usize] += 1;
            }
        }
    }
    assert_eq!(row_sums, [4; 8], "8x8 dual-dot 50% row balance");
    assert_eq!(col_sums, [4; 8], "8x8 dual-dot 50% col balance");
}

/// H2: ToneCurve polarity (`ZeroIsBlack` vs `OneIsBlack`) and sRGB/gamma tone response.
#[test]
fn h2_tone_curve_and_grayscale_polarity() {
    let linear_zero = ToneCurve::LinearInk.map_byte_to_ink(0, Polarity::ZeroIsBlack);
    let linear_255 = ToneCurve::LinearInk.map_byte_to_ink(255, Polarity::ZeroIsBlack);
    assert!((linear_zero - 1.0).abs() < 1e-6);
    assert!(linear_255.abs() < 1e-6);

    // sRGB luminance 188 (~0.50 linear light) -> ~0.50 ink, whereas byte 128 (~0.216 linear light) -> ~0.784 ink.
    let srgb_mid_byte = ToneCurve::SrgbLuminance.map_byte_to_ink(128, Polarity::ZeroIsBlack);
    assert!(srgb_mid_byte > 0.75 && srgb_mid_byte < 0.82);

    // Solid black (0 in ZeroIsBlack Gray8) vs solid white (255 in ZeroIsBlack Gray8).
    let (w, h) = (32u32, 32u32);
    let black_gray = vec![0u8; (w * h) as usize];
    let white_gray = vec![255u8; (w * h) as usize];
    let opts = HalftoneOptions::from_preset(HalftonePreset::DualDot8x8)
        .with_tone_curve(ToneCurve::SrgbLuminance);

    let res_b = encode_halftone_gray8(w, h, &black_gray, w as usize, &opts, false).unwrap();
    let doc_b = decode_file(&res_b.page_data, &DecodeOptions::default()).unwrap();
    let bm_b = doc_b.first_page().unwrap();
    for y in 0..h {
        for x in 0..w {
            assert!(bm_b.get(x, y), "ZeroIsBlack 0 must decode black at ({x},{y})");
        }
    }

    let res_w = encode_halftone_gray8(w, h, &white_gray, w as usize, &opts, false).unwrap();
    let doc_w = decode_file(&res_w.page_data, &DecodeOptions::default()).unwrap();
    let bm_w = doc_w.first_page().unwrap();
    for y in 0..h {
        for x in 0..w {
            assert!(!bm_w.get(x, y), "ZeroIsBlack 255 must decode white at ({x},{y})");
        }
    }
}

/// H3: `EdgeVq8x8` populates 65 tone + 63 free-slot edge VQ patterns in `HBPP=7`
/// (128 patterns total) and sharpens high-contrast edges over tone-only `DualDot8x8`.
#[test]
fn h3_edge_vq_8x8_uses_128_slots_and_preserves_sharp_edges() {
    let (w, h) = (64u32, 64u32);
    // Crisp high-contrast diagonal + vertical/horizontal edge test image (ZeroIsBlack).
    let mut gray = vec![255u8; (w * h) as usize];
    for y in 0..h {
        for x in 0..w {
            if x + 4 < y || (x >= 40 && x < 48) || (y >= 12 && y < 20) {
                gray[(y * w + x) as usize] = 0;
            }
        }
    }

    let opts_vq = HalftoneOptions::from_preset(HalftonePreset::EdgeVq8x8);
    let split = encode_halftone_gray8(w, h, &gray, w as usize, &opts_vq, true).unwrap();
    let dict = decode_pattern_dict(split.global_data.as_deref().unwrap());
    assert_eq!(dict.len(), 128, "EdgeVq8x8 must pack 65 tone + 63 VQ slots into HBPP=7");

    let bm_vq = decode_embedded(
        split.global_data.as_deref(),
        &split.page_data,
        &DecodeOptions::default(),
    )
    .unwrap();
    let preview_vq = halftone_gray8_preview(w, h, &gray, w as usize, &opts_vq).unwrap();
    for y in 0..h {
        for x in 0..w {
            assert_eq!(bm_vq.get(x, y), preview_vq.get(x, y), "preview vs decoded ({x},{y})");
        }
    }

    let opts_tone = HalftoneOptions::from_preset(HalftonePreset::DualDot8x8);
    let split_tone = encode_halftone_gray8(w, h, &gray, w as usize, &opts_tone, true).unwrap();
    let bm_tone = decode_embedded(
        split_tone.global_data.as_deref(),
        &split_tone.page_data,
        &DecodeOptions::default(),
    )
    .unwrap();

    let err_vq: usize = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| bm_vq.get(x, y) != (gray[(y * w + x) as usize] < 128))
        .count();
    let err_tone: usize = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| bm_tone.get(x, y) != (gray[(y * w + x) as usize] < 128))
        .count();
    assert!(
        err_vq <= err_tone,
        "EdgeVq8x8 error ({err_vq}) should be <= tone-only DualDot8x8 ({err_tone})"
    );
}

fn assert_uniform_bitmap(
    bm: &jbig2enc_rust::MonoBitmap,
    w: u32,
    h: u32,
    expected: bool,
    label: &str,
) {
    for y in 0..h {
        for x in 0..w {
            assert_eq!(bm.get(x, y), expected, "{label} at ({x},{y})");
        }
    }
}

/// H4: Rotated integer-lattice screens `(3,3)`, `(2,2)`, and `(3,1)` with
/// `HCOMBOP=OR`, `HRY > 0`, and `HENABLESKIP=1` tile with zero gaps/pinholes
/// on solid ink and track tonal ramps accurately.
#[test]
fn h4_rotated_integer_lattice_screens_roundtrip_solid_and_midtone() {
    let screens = [
        (3u16 << 8, 3u16 << 8, 19u32), // (3,3) 45 deg, 18 px
        (2u16 << 8, 2u16 << 8, 9u32),  // (2,2) 45 deg, 8 px
        (3u16 << 8, 1u16 << 8, 11u32), // (3,1) 18.4 deg, 10 px
    ];

    for &(hrx_q8, hry_q8, n) in &screens {
        let opts = HalftoneOptions::new()
            .with_quant_levels_n(n)
            .with_polarity(Polarity::OneIsBlack)
            .with_screen(HalftoneScreen::RotatedLattice {
                hrx_q8,
                hry_q8,
                enable_skip: true,
            });

        for &(w, h) in &[(33u32, 29u32), (64, 64), (65, 47)] {
            // Solid black: must have zero gaps (every pixel true).
            let solid = vec![255u8; (w * h) as usize];
            let split = encode_halftone_gray8(w, h, &solid, w as usize, &opts, true).unwrap();

            // Verify header flags: HRY > 0, HENABLESKIP = 1, HCOMBOP = 0 (OR).
            let parsed_doc = parse_embedded_with(
                &split.page_data,
                &DecodeLimits::default(),
                DecodeStrictness::Strict,
            )
            .unwrap();
            let ht_seg = parsed_doc
                .segments
                .iter()
                .find(|s| {
                    matches!(
                        s.header.segment_type(),
                        Some(SegmentType::ImmediateHalftoneRegion | SegmentType::ImmediateLosslessHalftoneRegion)
                    )
                })
                .expect("halftone segment");
            let parsed_ht = parse_halftone_region(ht_seg.data).unwrap();
            assert!(parsed_ht.enable_skip, "HENABLESKIP must be set");
            assert_eq!(parsed_ht.grid_vector_x, hrx_q8);
            assert_eq!(parsed_ht.grid_vector_y, hry_q8);
            assert_eq!(parsed_ht.halftone_comb_operator, 0);

            let bm_solid = decode_embedded(
                split.global_data.as_deref(),
                &split.page_data,
                &DecodeOptions::default(),
            )
            .unwrap();
            assert_uniform_bitmap(
                &bm_solid,
                w,
                h,
                true,
                &format!("rotated ({},{}) {w}x{h} solid", hrx_q8 >> 8, hry_q8 >> 8),
            );

            // Solid white: must have zero stray pixels.
            let white = vec![0u8; (w * h) as usize];
            let split_w = encode_halftone_gray8(w, h, &white, w as usize, &opts, true).unwrap();
            let bm_w = decode_embedded(
                split_w.global_data.as_deref(),
                &split_w.page_data,
                &DecodeOptions::default(),
            )
            .unwrap();
            assert_uniform_bitmap(
                &bm_w,
                w,
                h,
                false,
                &format!("rotated ({},{}) {w}x{h} white", hrx_q8 >> 8, hry_q8 >> 8),
            );
        }

        // Midtone accuracy check (~40% ink).
        let (w, h) = (64u32, 64u32);
        let mid = vec![102u8; (w * h) as usize];
        let split_m = encode_halftone_gray8(w, h, &mid, w as usize, &opts, true).unwrap();
        let bm_m = decode_embedded(
            split_m.global_data.as_deref(),
            &split_m.page_data,
            &DecodeOptions::default(),
        )
        .unwrap();
        let bm_ref = &bm_m;
        let black: usize = (0..h)
            .flat_map(|y| (0..w).map(move |x| bm_ref.get(x, y) as usize))
            .sum();
        let got = black as f64 / (w * h) as f64;
        assert!(
            (got - 0.4).abs() <= 0.035,
            "rotated ({},{}) 40% tone got {got:.4}",
            hrx_q8 >> 8,
            hry_q8 >> 8
        );
    }
}

/// H5: Sparse `XOR`/`OR` edge-overlay helper reconstructs exact masked edges,
/// and `edge_overlay = true` encodes/decodes cleanly with `PageInfo.operator_override`.
#[test]
fn h5_sparse_edge_overlay_helper_and_roundtrip() {
    let (w, h) = (48u32, 48u32);
    let mut target = BitImage::new(w, h).unwrap();
    let mut halftone = BitImage::new(w, h).unwrap();
    let mut edge_mask = BitImage::new(w, h).unwrap();
    for y in 0..h {
        for x in 0..w {
            if (x + y) % 2 == 0 {
                halftone.set(x, y, true);
            }
            if x == 20 || y == 24 {
                target.set(x, y, true);
                edge_mask.set(x, y, true);
            }
        }
    }

    let xor_ov = build_sparse_edge_overlay(&target, &halftone, &edge_mask, true)
        .unwrap()
        .expect("non-empty XOR overlay");
    assert_eq!(xor_ov.comb_operator, 2);
    for y in 0..h {
        for x in 0..w {
            if edge_mask.get(x, y) {
                assert_eq!(halftone.get(x, y) ^ xor_ov.bitmap.get(x, y), target.get(x, y));
            } else {
                assert!(!xor_ov.bitmap.get(x, y));
            }
        }
    }

    let or_ov = build_sparse_edge_overlay(&target, &halftone, &edge_mask, false)
        .unwrap()
        .expect("non-empty OR overlay");
    assert_eq!(or_ov.comb_operator, 0);
    for y in 0..h {
        for x in 0..w {
            if edge_mask.get(x, y) {
                assert_eq!(halftone.get(x, y) | or_ov.bitmap.get(x, y), target.get(x, y));
            } else {
                assert!(!or_ov.bitmap.get(x, y));
            }
        }
    }

    // End-to-end grayscale encode + decode with edge_overlay enabled.
    let mut gray = vec![192u8; (w * h) as usize];
    for y in 0..h {
        gray[(y * w + 24) as usize] = 0; // sharp 1px black vertical line
    }
    let opts = HalftoneOptions::from_preset(HalftonePreset::DualDot8x8).with_edge_overlay(true);
    let standalone = encode_halftone_gray8(w, h, &gray, w as usize, &opts, false).unwrap();
    let doc = decode_file(&standalone.page_data, &DecodeOptions::default()).unwrap();
    let bm = doc.first_page().unwrap();
    for y in 0..h {
        assert!(bm.get(24, y), "1px edge stroke lost at y={y}");
    }
}

#[test]
fn h5_document_encoder_add_halftone_gray8_and_root_reexports() {
    use jbig2enc_rust::decode::{DecodeOptions, DecodedGlobals, DecoderContext, decode_embedded_with_globals_into, decode_file, decode_globals};
    use jbig2enc_rust::decode::file::parse_auto;
    use jbig2enc_rust::decode::page::parse_page_info;
    use jbig2enc_rust::jbig2structs::Jbig2Config;
    use jbig2enc_rust::shared::bitmap::MonoBitmap;
    use jbig2enc_rust::shared::segment::SegmentType;
    use jbig2enc_rust::{
        DocumentEncoder, HalftoneOptions as RootOpts, HalftonePreset as RootPreset,
        HalftoneScreen as RootScreen, Preset, ToneCurve as RootCurve, encode_halftone_gray8 as root_encode,
    };

    assert_eq!(Preset::ALL.len(), 8);
    let _ = RootScreen::DualDot45;
    let _ = RootCurve::SrgbLuminance;

    let (w, h) = (96u32, 96u32);
    let mut gray = vec![192u8; (w * h) as usize];
    for y in 0..h {
        gray[(y * w + 12) as usize] = 0;
        gray[(y * w + 84) as usize] = 0;
    }

    let opts = RootOpts::from_preset(RootPreset::DualDot8x8).with_edge_overlay(true);
    let single = root_encode(w, h, &gray, w as usize, &opts, false).unwrap();
    assert!(single.global_data.is_none());

    // Standalone multi-page DocumentEncoder::add_halftone_gray8
    let mut enc = DocumentEncoder::new(Jbig2Config::default()).unwrap();
    enc.add_halftone_gray8(w, h, &gray, w as usize, &opts).unwrap();
    enc.add_halftone_gray8(w, h, &gray, w as usize, &opts).unwrap();
    assert_eq!(enc.page_count(), 2);
    let file_bytes = enc.finish_file().unwrap();

    let parsed = parse_auto(&file_bytes, &Default::default()).unwrap();
    for (idx, seg) in parsed.segments.iter().enumerate() {
        assert_eq!(seg.header.number, idx as u32 + 1, "dense segment numbering");
        if matches!(seg.header.segment_type(), Some(SegmentType::PageInformation)) {
            let info = parse_page_info(seg.data).unwrap();
            assert!(info.operator_may_be_overridden, "PageInfo.operator_override must be true");
        }
    }
    let decoded = decode_file(&file_bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(decoded.pages.len(), 2);
    for page in &decoded.pages {
        for y in 0..h {
            assert!(page.bitmap.get(12, y));
            assert!(page.bitmap.get(84, y));
        }
    }

    // PDF split DocumentEncoder::add_halftone_gray8 + decode_embedded_with_globals_into
    let mut pdf_enc = DocumentEncoder::new(Jbig2Config::default()).unwrap();
    pdf_enc.add_halftone_gray8(w, h, &gray, w as usize, &opts).unwrap();
    let split = pdf_enc.finish_pdf().unwrap();
    let globals: DecodedGlobals =
        decode_globals(split.global_segments.as_deref().unwrap(), &DecodeOptions::default()).unwrap();
    let mut ctx = DecoderContext::new();
    let mut target = MonoBitmap::default();
    decode_embedded_with_globals_into(
        &mut target,
        Some(&globals),
        &split.page_streams[0],
        &DecodeOptions::default(),
        &mut ctx,
    )
    .unwrap();
    for y in 0..h {
        assert!(target.get(12, y));
        assert!(target.get(84, y));
    }
}
