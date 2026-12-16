mod common;

use common::pbm::{Pbm, assert_pixels_eq};
use jbig2enc_rust::decode::{DecodeOptions, decode_embedded, decode_file};
use jbig2enc_rust::jbig2classify::{FamilyBucketKey, family_bucket_neighbors};
use jbig2enc_rust::jbig2enc::Jbig2Encoder;
use jbig2enc_rust::jbig2structs::{HalftoneConfig, SegmentType, SymbolDictParams};
use jbig2enc_rust::{Array2, Jbig2Config};

fn to_array(pbm: &Pbm) -> Array2<u8> {
    Array2::from_shape_vec((pbm.height as usize, pbm.width as usize), pbm.pixels.clone()).unwrap()
}

fn assert_decoded_exact(source: &Pbm, globals: Option<&[u8]>, stream: &[u8], label: &str) {
    let decoded = decode_embedded(globals, stream, &DecodeOptions::default()).unwrap();
    let decoded_ref = &decoded;
    let pixels = (0..source.height)
        .flat_map(|y| (0..source.width).map(move |x| u8::from(decoded_ref.get(x, y))))
        .collect();
    assert_pixels_eq(source, &Pbm::new(decoded.width(), decoded.height(), pixels), label);
    if let Some(oracle) = common::oracle::decode_embedded(globals, stream) {
        assert_pixels_eq(source, &oracle.unwrap(), &format!("{label} jbig2dec"));
    }
}

fn assert_standalone_exact(sources: &[Pbm], bytes: &[u8], label: &str) {
    let decoded = decode_file(bytes, &DecodeOptions::default()).unwrap();
    assert_eq!(decoded.pages.len(), sources.len());
    for (idx, (source, page)) in sources.iter().zip(&decoded.pages).enumerate() {
        let pixels = (0..source.height)
            .flat_map(|y| (0..source.width).map(move |x| u8::from(page.bitmap.get(x, y))))
            .collect();
        assert_pixels_eq(
            source,
            &Pbm::new(page.bitmap.width(), page.bitmap.height(), pixels),
            &format!("{label} page {idx}"),
        );
    }
    if let Some(oracle) = common::oracle::decode_standalone(bytes) {
        assert_pixels_eq(&sources[0], &oracle.unwrap(), &format!("{label} jbig2dec"));
    }
}

struct ParsedHeaderSeg<'a> {
    number: u32,
    seg_type: u8,
    referred_to: Vec<u32>,
    payload: &'a [u8],
}

fn parse_segments(mut bytes: &[u8], has_file_header: bool) -> Vec<ParsedHeaderSeg<'_>> {
    if has_file_header {
        assert!(bytes.len() >= 13);
        let flags = bytes[8];
        let header_len = if flags & 0x02 != 0 { 9 } else { 13 };
        bytes = &bytes[header_len..];
    }
    let mut out = Vec::new();
    while bytes.len() >= 6 {
        let number = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let flags1 = bytes[4];
        let seg_type = flags1 & 0x3F;
        let page_assoc_4b = (flags1 & 0x40) != 0;
        let flags2 = bytes[5];
        let ref_count = (flags2 >> 5) as usize;
        assert!(ref_count <= 4);
        let ref_size = if number <= 256 {
            1
        } else if number <= 65_536 {
            2
        } else {
            4
        };
        let mut pos = 6;
        let mut referred_to = Vec::with_capacity(ref_count);
        for _ in 0..ref_count {
            let r = match ref_size {
                1 => u32::from(bytes[pos]),
                2 => u32::from(u16::from_be_bytes([bytes[pos], bytes[pos + 1]])),
                _ => u32::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]),
            };
            referred_to.push(r);
            pos += ref_size;
        }
        pos += if page_assoc_4b { 4 } else { 1 };
        let data_len = u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]) as usize;
        pos += 4;
        let payload = &bytes[pos..pos + data_len];
        out.push(ParsedHeaderSeg {
            number,
            seg_type,
            referred_to,
            payload,
        });
        bytes = &bytes[pos + data_len..];
        if seg_type == SegmentType::EndOfFile as u8 {
            break;
        }
    }
    out
}

fn draw_pattern_glyph(pixels: &mut [u8], page_w: u32, ox: u32, oy: u32, gw: u32, gh: u32, id: u32) {
    let hash = id.wrapping_mul(2654435761);
    for y in 0..gh {
        let row_fill = ((hash >> ((y * 3) % 24)) & 0x7) + 1;
        for x in 0..gw {
            let border = x == 0 || y == 0 || x + 1 == gw || y + 1 == gh;
            let bar = x <= row_fill && x + 1 < gw;
            if border || bar {
                pixels[((oy + y) * page_w + (ox + x)) as usize] = 1;
            }
        }
    }
}

#[test]
fn b7_symbol_dict_params_bits_and_at_bytes() {
    let mut p0 = SymbolDictParams {
        sd_template: 0,
        at: [(3, -1), (-3, -1), (2, -2), (-2, -2)],
        refine_aggregate: false,
        refine_template: 0,
        refine_at: [(0, 0), (0, 0)],
        exsyms: 5,
        newsyms: 5,
    };
    let b0 = p0.to_bytes();
    assert_eq!(b0.len(), 2 + 8 + 4 + 4);
    assert_eq!(u16::from_be_bytes([b0[0], b0[1]]) >> 10, 0);

    p0.sd_template = 2;
    let b2 = p0.to_bytes();
    assert_eq!(b2.len(), 2 + 2 + 4 + 4);
    let flags2 = u16::from_be_bytes([b2[0], b2[1]]);
    assert_eq!((flags2 >> 10) & 0x03, 2);
    assert_eq!((flags2 >> 2) & 0x03, 0);
}

#[test]
fn b7_and_s6_sd_templates_1_and_2_roundtrip() {
    let (w, h) = (180, 100);
    let mut pixels = vec![0u8; (w * h) as usize];
    for i in 0..18u32 {
        draw_pattern_glyph(
            &mut pixels,
            w,
            4 + (i % 6) * 28,
            4 + (i / 6) * 28,
            12,
            14,
            i + 1,
        );
    }
    let source = Pbm::new(w, h, pixels);
    for template in [1u8, 2u8] {
        let mut cfg = Jbig2Config::text_lossless();
        cfg.sd_template = template;
        let mut enc = Jbig2Encoder::new(&cfg);
        enc.add_page(&to_array(&source)).unwrap();
        let bytes = enc.flush().unwrap();
        let segs = parse_segments(&bytes, true);
        let dict = segs
            .iter()
            .find(|s| s.seg_type == SegmentType::SymbolDictionary as u8)
            .expect("symbol dict segment");
        let flags = u16::from_be_bytes([dict.payload[0], dict.payload[1]]);
        assert_eq!(((flags >> 10) & 0x03) as u8, template);
        assert_standalone_exact(std::slice::from_ref(&source), &bytes, &format!("t{template}"));
    }
}

#[test]
fn b10_no_forced_sbrefine_and_b13_halftone_default() {
    assert_eq!(HalftoneConfig::default().quant_levels_n, 17);

    let (w, h) = (140, 80);
    let mut pixels = vec![0u8; (w * h) as usize];
    for rep in 0..6u32 {
        draw_pattern_glyph(&mut pixels, w, 4 + rep * 20, 10, 10, 14, 42);
    }
    let source = Pbm::new(w, h, pixels);
    let mut cfg = Jbig2Config::text_lossless();
    cfg.refine = true;
    cfg.text_refine = true;

    let mut enc = Jbig2Encoder::new(&cfg);
    enc.add_page(&to_array(&source)).unwrap();
    let split = enc.flush_pdf_split().unwrap();
    let segs = parse_segments(&split.page_streams[0], false);
    let text_seg = segs
        .iter()
        .find(|s| {
            s.seg_type == SegmentType::ImmediateTextRegion as u8
                || s.seg_type == SegmentType::ImmediateLosslessTextRegion as u8
        })
        .expect("text region");
    // TextRegionParams: 16 bytes rect + 1 comb_op + 1 flags0 + 1 flags1.
    let flags1 = text_seg.payload[18];
    assert_eq!(flags1 & 0x02, 0, "SBREFINE must be 0 when 0 instances refine");
    assert_decoded_exact(&source, split.global_segments.as_deref(), &split.page_streams[0], "b10");
}

#[test]
fn s1_intra_dictionary_sdrefagg_exports_directly_and_keeps_sbrefine_zero() {
    let (w, h) = (320, 180);
    let mut pixels = vec![0u8; (w * h) as usize];
    let mut base = vec![0u8; 24 * 24];
    for y in 0..24 {
        for x in 0..24 {
            if x == 0 || x == 23 || y == 0 || y == 23 || y == 12 || (x == 12 && y > 4) {
                base[y * 24 + x] = 1;
            }
        }
    }
    for idx in 0..16u32 {
        let mut glyph = base.clone();
        if idx >= 4 {
            // Single pixel variation inside the glyph border -> near-match family.
            let px = 2 + ((idx - 4) as usize);
            glyph[4 * 24 + px] ^= 1;
        }
        let ox = 6 + (idx % 8) * 36;
        let oy = 6 + (idx / 8) * 40;
        for y in 0..24u32 {
            for x in 0..24u32 {
                pixels[((oy + y) * w + (ox + x)) as usize] = glyph[(y * 24 + x) as usize];
            }
        }
    }
    let source = Pbm::new(w, h, pixels);
    let cfg = Jbig2Config::text_lossless();
    let mut enc = Jbig2Encoder::new(&cfg);
    enc.add_page(&to_array(&source)).unwrap();
    let bytes = enc.flush().unwrap();

    let segs = parse_segments(&bytes, true);
    let dict_segs: Vec<_> = segs
        .iter()
        .filter(|s| s.seg_type == SegmentType::SymbolDictionary as u8)
        .collect();
    assert!(
        dict_segs.iter().any(|s| {
            let flags = u16::from_be_bytes([s.payload[0], s.payload[1]]);
            (flags & 0x02) != 0
        }),
        "expected SDREFAGG=1 dictionary segment"
    );
    for s in segs.iter().filter(|s| {
        s.seg_type == SegmentType::ImmediateTextRegion as u8
            || s.seg_type == SegmentType::ImmediateLosslessTextRegion as u8
    }) {
        assert_eq!(s.payload[18] & 0x02, 0, "text region must emit SBREFINE=0");
    }
    assert_standalone_exact(std::slice::from_ref(&source), &bytes, "s1");
}

#[test]
fn s4_hot_cold_split_zero_global_omission_and_iaex_subsetting() {
    let (w, h) = (360, 320);

    // Build 80 distinct shared symbols (40 hot used 4x on pages 0..1, 40 cold used on pages 0..1).
    let mut page0 = vec![0u8; (w * h) as usize];
    let mut page1 = vec![0u8; (w * h) as usize];
    let mut page2 = vec![0u8; (w * h) as usize]; // uses only 2 globals many times -> IAEX subsetting
    let mut page3 = vec![0u8; (w * h) as usize]; // uses 0 globals (only local repeated glyph)

    for id in 0..80u32 {
        let ox = 4 + (id % 10) * 34;
        let oy = 4 + (id / 10) * 34;
        draw_pattern_glyph(&mut page0, w, ox, oy, 14, 16, id + 100);
        draw_pattern_glyph(&mut page1, w, ox, oy, 14, 16, id + 100);
    }
    // Make first 40 symbols hotter on page 0/1? Already 2x each; give 0..32 extra copies on page 0.
    for id in 0..32u32 {
        let ox = 4 + (id % 16) * 20;
        let oy = 280 + (id / 16) * 18;
        draw_pattern_glyph(&mut page0, w, ox, oy, 14, 16, id + 100);
    }
    // Page 2 repeats only 2 globals 80 times each (160 instances) -> huge IAID savings via IAEX subsetting (SDNUMNEWSYMS == 0).
    for rep in 0..160u32 {
        let ox = 4 + (rep % 16) * 20;
        let oy = 4 + (rep / 16) * 20;
        draw_pattern_glyph(&mut page2, w, ox, oy, 14, 16, 100 + (rep % 2));
    }
    // Page 3 repeats a page-local glyph (ID not in globals).
    for rep in 0..12u32 {
        let ox = 4 + (rep % 6) * 36;
        let oy = 4 + (rep / 6) * 36;
        draw_pattern_glyph(&mut page3, w, ox, oy, 18, 20, 9999);
    }

    let sources = [
        Pbm::new(w, h, page0),
        Pbm::new(w, h, page1),
        Pbm::new(w, h, page2),
        Pbm::new(w, h, page3),
    ];

    let cfg = Jbig2Config::text_lossless();
    let mut enc = Jbig2Encoder::new(&cfg);
    for s in &sources {
        enc.add_page(&to_array(s)).unwrap();
    }
    let split = enc.flush_pdf_split().unwrap();
    let globals = split.global_segments.as_deref().expect("globals present");
    let global_segs = parse_segments(globals, false);
    let global_dict_segs: Vec<u32> = global_segs
        .iter()
        .filter(|s| s.seg_type == SegmentType::SymbolDictionary as u8)
        .map(|s| s.number)
        .collect();
    assert!(
        global_dict_segs.len() >= 2,
        "expected hot/cold global dictionary split for > 64 globals, got {}",
        global_dict_segs.len()
    );

    // Page 3 uses 0 globals: its text region must not refer to any global dictionary segment.
    let p3_segs = parse_segments(&split.page_streams[3], false);
    let p3_text = p3_segs
        .iter()
        .find(|s| {
            s.seg_type == SegmentType::ImmediateTextRegion as u8
                || s.seg_type == SegmentType::ImmediateLosslessTextRegion as u8
        })
        .expect("page 3 text region");
    assert!(
        p3_text
            .referred_to
            .iter()
            .all(|r| !global_dict_segs.contains(r)),
        "page 3 with 0 global symbols must omit global dicts from text region"
    );

    // Page 2 has 0 local symbols and uses 2/80 globals 160x -> IAEX subsetting emits a local dict with SDNUMNEWSYMS == 0.
    let p2_segs = parse_segments(&split.page_streams[2], false);
    let p2_local_dict = p2_segs
        .iter()
        .find(|s| s.seg_type == SegmentType::SymbolDictionary as u8);
    assert!(p2_local_dict.is_some(), "expected IAEX subset local dict on page 2");

    for (idx, (source, stream)) in sources.iter().zip(&split.page_streams).enumerate() {
        assert_decoded_exact(source, Some(globals), stream, &format!("s4 page {idx}"));
    }
}

#[test]
fn s7_neighbors_zero_first_and_cliff_eviction() {
    let key = FamilyBucketKey {
        w_bin: 8,
        h_bin: 10,
        density_bin: 6,
        aspect_bin: 5,
        centroid_y_bin: 7,
        lr_balance_bin: 4,
    };
    let neighbors = family_bucket_neighbors(key);
    assert_eq!(neighbors[0], key, "(0,0,0) bucket must be visited first");

    // 64 repeated distinct-size glyphs + 1 tiny singleton -> crossing 65 -> 64 IAID cliff in optimizer.
    let (w, h) = (520, 320);
    let mut pixels = vec![0u8; (w * h) as usize];
    for id in 0..64u32 {
        let ox = 4 + (id % 8) * 62;
        let oy = 4 + (id / 8) * 34;
        let gw = 8 + (id % 8) * 2;
        let gh = 10 + (id / 8) * 2;
        for rep in 0..2u32 {
            draw_pattern_glyph(&mut pixels, w, ox + rep * 28, oy, gw, gh, id + 1);
        }
    }
    // 65th singleton 3x3 glyph.
    for dy in 0..3 {
        for dx in 0..3 {
            pixels[(290 + dy) * w as usize + 10 + dx] = 1;
        }
    }
    let source = Pbm::new(w, h, pixels);
    let mut cfg = Jbig2Config::text_lossless_max_compression();
    cfg.symbol_trial_limit = 32;
    let mut enc = Jbig2Encoder::new(&cfg);
    enc.add_page(&to_array(&source)).unwrap();
    let bytes = enc.flush().unwrap();
    let report = enc.metrics_snapshot().optimization;
    assert!(
        report
            .trials
            .iter()
            .any(|t| t.representation == "IAID 2^b cliff eviction"),
        "expected IAID 2^b cliff eviction trial"
    );
    assert_standalone_exact(std::slice::from_ref(&source), &bytes, "s7 cliff");
}

#[test]
fn b8_ds_offset_non_zero_in_text_region_and_refine() {
    use jbig2enc_rust::jbig2enc::{
        SymbolInstance, encode_symbol_dict_with_order, encode_text_region,
        encode_text_region_with_refinement,
    };
    use jbig2enc_rust::jbig2structs::{PageInfo, Segment};
    use jbig2enc_rust::jbig2sym::{BitImage, Rect};

    let mut sym_a = BitImage::new(7, 9).unwrap();
    let mut sym_b = BitImage::new(7, 9).unwrap();
    for y in 0..9u32 {
        sym_a.set(0, y, true);
        sym_a.set(6, y, true);
        sym_b.set(0, y, true);
        sym_b.set(6, y, true);
    }
    for x in 0..7u32 {
        sym_a.set(x, 0, true);
        sym_a.set(x, 8, true);
        sym_b.set(x, 4, true);
    }
    let mut sym_b_pert = sym_b.clone();
    sym_b_pert.set(3, 1, true);

    let dict_syms = vec![&sym_a, &sym_b];
    let dict_owned = vec![sym_a.clone(), sym_b.clone()];
    let mut cfg_dict = Jbig2Config::text();
    let (dict_payload, order) = encode_symbol_dict_with_order(&dict_syms, &cfg_dict, 0).unwrap();
    let mut sym_to_pos = vec![u32::MAX; 2];
    for (pos, &orig) in order.iter().enumerate() {
        sym_to_pos[orig] = pos as u32;
    }

    let instances_plain = vec![
        SymbolInstance {
            symbol_index: 0,
            position: Rect {
                x: 4,
                y: 5,
                width: 7,
                height: 9,
            },
            instance_bitmap: sym_a.clone(),
            needs_refinement: false,
            refinement_dx: 0,
            refinement_dy: 0,
        },
        SymbolInstance {
            symbol_index: 1,
            position: Rect {
                x: 20,
                y: 5,
                width: 7,
                height: 9,
            },
            instance_bitmap: sym_b.clone(),
            needs_refinement: false,
            refinement_dx: 0,
            refinement_dy: 0,
        },
        SymbolInstance {
            symbol_index: 0,
            position: Rect {
                x: 34,
                y: 5,
                width: 7,
                height: 9,
            },
            instance_bitmap: sym_a.clone(),
            needs_refinement: false,
            refinement_dx: 0,
            refinement_dy: 0,
        },
    ];
    let mut instances_ref = instances_plain.clone();
    instances_ref[1].instance_bitmap = sym_b_pert.clone();
    instances_ref[1].needs_refinement = true;

    let (pw, ph) = (64u32, 32u32);
    let expected_plain = rasterize_test_instances(&instances_plain, pw, ph);
    let expected_ref = rasterize_test_instances(&instances_ref, pw, ph);

    for offset in [-5i8, 6i8] {
        cfg_dict.text_ds_offset = offset;
        let plain_payload =
            encode_text_region(&instances_plain, &cfg_dict, &dict_syms, &[order[0], order[1]], &[])
                .unwrap();
        let ref_payload = encode_text_region_with_refinement(
            &instances_ref,
            &cfg_dict,
            &dict_owned,
            &sym_to_pos,
            2,
            &[],
            0,
        )
        .unwrap();

        for (label, payload, expected) in [
            ("plain", plain_payload, &expected_plain),
            ("refine", ref_payload, &expected_ref),
        ] {
            let mut stream = Vec::new();
            Segment {
                number: 1,
                seg_type: SegmentType::PageInformation,
                page: Some(1),
                payload: PageInfo {
                    width: pw,
                    height: ph,
                    ..Default::default()
                }
                .to_bytes(),
                ..Default::default()
            }
            .write_into(&mut stream)
            .unwrap();
            Segment {
                number: 2,
                seg_type: SegmentType::SymbolDictionary,
                page: Some(1),
                payload: dict_payload.clone(),
                ..Default::default()
            }
            .write_into(&mut stream)
            .unwrap();
            Segment {
                number: 3,
                seg_type: SegmentType::ImmediateTextRegion,
                referred_to: vec![2],
                page: Some(1),
                payload,
                ..Default::default()
            }
            .write_into(&mut stream)
            .unwrap();
            assert_decoded_exact(
                &Pbm::new(pw, ph, expected.clone()),
                None,
                &stream,
                &format!("b8 {label} ds_offset={offset}"),
            );
        }
    }
}

#[test]
fn b9_refined_glyph_non_zero_rdw_rdh_aligns_without_shift() {
    use jbig2enc_rust::jbig2enc::{
        SymbolInstance, encode_symbol_dict_with_order, encode_text_region_with_refinement,
    };
    use jbig2enc_rust::jbig2structs::{PageInfo, Segment};
    use jbig2enc_rust::jbig2sym::{BitImage, Rect};

    let mut proto = BitImage::new(10, 10).unwrap();
    for y in 2..8u32 {
        proto.set(2, y, true);
        proto.set(7, y, true);
    }
    for x in 2..8u32 {
        proto.set(x, 2, true);
        proto.set(x, 7, true);
    }

    // Target narrower & shorter by 4px (`rdw = -4`, `rdh = -4`) with `dx = 1, dy = -1`.
    let mut small = BitImage::new(6, 6).unwrap();
    for y in 0..6u32 {
        small.set(0, y, true);
        small.set(5, y, true);
    }
    for x in 0..6u32 {
        small.set(x, 0, true);
        small.set(x, 5, true);
    }

    // Target wider & taller by 4px (`rdw = +4`, `rdh = +4`) with `dx = -1, dy = 2`.
    let mut large = BitImage::new(14, 14).unwrap();
    for y in 0..14u32 {
        large.set(0, y, true);
        large.set(13, y, true);
    }
    for x in 0..14u32 {
        large.set(x, 0, true);
        large.set(x, 13, true);
    }
    large.set(7, 7, true);

    let cfg = Jbig2Config::text();
    let (dict_payload, _) = encode_symbol_dict_with_order(&[&proto], &cfg, 0).unwrap();

    let instances = vec![
        SymbolInstance {
            symbol_index: 0,
            position: Rect {
                x: 4,
                y: 6,
                width: 6,
                height: 6,
            },
            instance_bitmap: small.clone(),
            needs_refinement: true,
            refinement_dx: 1,
            refinement_dy: -1,
        },
        SymbolInstance {
            symbol_index: 0,
            position: Rect {
                x: 20,
                y: 4,
                width: 14,
                height: 14,
            },
            instance_bitmap: large.clone(),
            needs_refinement: true,
            refinement_dx: -1,
            refinement_dy: 2,
        },
    ];

    let region_payload = encode_text_region_with_refinement(
        &instances,
        &cfg,
        &[proto],
        &[0],
        1,
        &[],
        0,
    )
    .unwrap();

    let (pw, ph) = (48u32, 24u32);
    let expected = rasterize_test_instances(&instances, pw, ph);

    let mut stream = Vec::new();
    Segment {
        number: 1,
        seg_type: SegmentType::PageInformation,
        page: Some(1),
        payload: PageInfo {
            width: pw,
            height: ph,
            ..Default::default()
        }
        .to_bytes(),
        ..Default::default()
    }
    .write_into(&mut stream)
    .unwrap();
    Segment {
        number: 2,
        seg_type: SegmentType::SymbolDictionary,
        page: Some(1),
        payload: dict_payload,
        ..Default::default()
    }
    .write_into(&mut stream)
    .unwrap();
    Segment {
        number: 3,
        seg_type: SegmentType::ImmediateTextRegion,
        referred_to: vec![2],
        page: Some(1),
        payload: region_payload,
        ..Default::default()
    }
    .write_into(&mut stream)
    .unwrap();

    assert_decoded_exact(&Pbm::new(pw, ph, expected), None, &stream, "b9 rdw/rdh");
}

fn rasterize_test_instances(
    instances: &[jbig2enc_rust::jbig2enc::SymbolInstance],
    pw: u32,
    ph: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (pw * ph) as usize];
    for inst in instances {
        for y in 0..inst.instance_bitmap.height {
            for x in 0..inst.instance_bitmap.width {
                let dst = (inst.position.y as usize + y) * pw as usize + inst.position.x as usize + x;
                out[dst] |= u8::from(inst.instance_bitmap.get_usize(x, y));
            }
        }
    }
    out
}

#[test]
fn s2_s3_s5_ref_corners_transposed_cjk_ds_offset_and_dense_600dpi_residuals() {
    // 1) All 4 REFCORNER modes and TRANSPOSED = 1 + SBRTEMPLATE = 1 in text_lossless.
    let (w, h) = (180, 120);
    let mut pixels = vec![0u8; (w * h) as usize];
    for i in 0..12u32 {
        draw_pattern_glyph(
            &mut pixels,
            w,
            10 + (i % 6) * 26,
            10 + (i / 6) * 40 + (i % 3),
            10,
            12 + (i % 4),
            10 + (i % 3),
        );
    }
    let source = Pbm::new(w, h, pixels);
    for corner in 0..=3u8 {
        for transposed in [false, true] {
            let mut cfg = Jbig2Config::text_lossless();
            cfg.text_ref_corner = corner;
            cfg.text_transposed = transposed;
            cfg.text_log_strips = 2;
            cfg.text_refine_template = 1;
            let mut enc = Jbig2Encoder::new(&cfg);
            enc.add_page(&to_array(&source)).unwrap();
            let bytes = enc.flush().unwrap();
            assert_standalone_exact(
                std::slice::from_ref(&source),
                &bytes,
                &format!("s2 corner={corner} transposed={transposed}"),
            );
        }
    }

    // 2) Vertical CJK column auto-detection (`TRANSPOSED = 1`) and `REFCORNER = BOTTOMLEFT` (`0`)
    //    plus auto-optimized `SBDSOFFSET != 0` on default `text_lossless()`.
    let (cw, ch) = (220, 320);
    let mut cjk_px = vec![0u8; (cw * ch) as usize];
    for col in 0..3u32 {
        for row in 0..10u32 {
            draw_pattern_glyph(
                &mut cjk_px,
                cw,
                20 + col * 64,
                12 + row * 22,
                14,
                14,
                1 + (row % 3),
            );
        }
    }
    let cjk_src = Pbm::new(cw, ch, cjk_px);
    let cjk_cfg = Jbig2Config::text_lossless();
    let mut enc = Jbig2Encoder::new(&cjk_cfg);
    enc.add_page(&to_array(&cjk_src)).unwrap();
    let cjk_bytes = enc.flush().unwrap();
    let cjk_segs = parse_segments(&cjk_bytes, true);
    let text_seg = cjk_segs
        .iter()
        .find(|s| {
            s.seg_type == SegmentType::ImmediateTextRegion as u8
                || s.seg_type == SegmentType::ImmediateLosslessTextRegion as u8
        })
        .expect("cjk text region");
    let flags0 = text_seg.payload[17];
    let flags1 = text_seg.payload[18];
    assert_ne!(flags1 & 0x40, 0, "vertical columns should select TRANSPOSED=1");
    let ds_raw = (flags0 >> 2) & 0x1F;
    assert_ne!(ds_raw, 0, "auto SBDSOFFSET should pick non-zero spacing offset");
    assert_standalone_exact(std::slice::from_ref(&cjk_src), &cjk_bytes, "s2/s3 cjk");

    // 3) 600-DPI-scale tall page with > 64 singleton residual bands (`y = 0..4600`),
    //    verifying agglomerative packing (`<= 64` regions), dense segment numbers,
    //    and exact lossless roundtrip.
    let (rw, rh) = (400u32, 4600u32);
    let mut res_px = vec![0u8; (rw * rh) as usize];
    for rep in 0..4u32 {
        draw_pattern_glyph(&mut res_px, rw, 10 + rep * 30, 10, 12, 14, 777);
    }
    for band in 0..80u32 {
        draw_pattern_glyph(
            &mut res_px,
            rw,
            40 + (band % 5) * 60,
            40 + band * 56,
            8 + (band % 5),
            10 + (band % 7),
            1000 + band,
        );
    }
    let res_src = Pbm::new(rw, rh, res_px);
    let mut res_cfg = Jbig2Config::text_lossless();
    res_cfg.pdf_dictionary_policy = jbig2enc_rust::jbig2structs::PdfDictionaryPolicy::SharedGlobal;
    let mut pdf_enc = Jbig2Encoder::new(&res_cfg);
    pdf_enc.add_page(&to_array(&res_src)).unwrap();
    let split = pdf_enc.flush_pdf_split().unwrap();
    let page_segs = parse_segments(&split.page_streams[0], false);
    let residual_count = page_segs
        .iter()
        .filter(|s| {
            s.seg_type == SegmentType::ImmediateGenericRegion as u8
                || s.seg_type == SegmentType::ImmediateLosslessGenericRegion as u8
        })
        .count();
    assert!((1..=64).contains(&residual_count), "residual_count={residual_count}");
    let min_num = page_segs.first().map_or(0, |s| s.number);
    for (idx, seg) in page_segs.iter().enumerate() {
        assert_eq!(seg.number, min_num + idx as u32, "segment numbers must be strictly dense");
    }
    assert_decoded_exact(
        &res_src,
        split.global_segments.as_deref(),
        &split.page_streams[0],
        "s5 600dpi residuals",
    );

    // Also verify standalone multi-page dense numbering with `text_symbol_unify_safe`.
    let unify_cfg = Jbig2Config::text_symbol_unify_safe();
    let mut sa_enc = Jbig2Encoder::new(&unify_cfg);
    sa_enc.add_page(&to_array(&cjk_src)).unwrap();
    sa_enc.add_page(&to_array(&res_src)).unwrap();
    let sa_bytes = sa_enc.flush().unwrap();
    let sa_segs = parse_segments(&sa_bytes, true);
    for (idx, seg) in sa_segs.iter().enumerate() {
        assert_eq!(seg.number, idx as u32 + 1, "standalone multi-page segment numbers must be dense");
    }
}
