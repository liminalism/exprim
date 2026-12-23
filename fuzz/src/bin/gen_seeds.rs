//! Deterministic, compact seed corpus generator for all `exprim` fuzz targets.
//!
//! Run with:
//! `cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin gen_seeds`

use std::fs;
use std::path::{Path, PathBuf};

use arbitrary::{Arbitrary, Unstructured};
use exprim_fuzz::pdf_gen::{
    BlendModeSpec, ColorSpaceOp, ContentOpSpec, CorruptionSpec, EncryptionSpec, ImageMaskSpec,
    PdfDocSpec, RotationSpec, StressKind, StressSpec, XrefMode,
};
use exprim_fuzz::stream_enc::{ImageCodecSpec, StreamEncoding, build_image};

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let corpus_root = manifest_dir.join("corpus");

    let mut total = 0usize;
    total += write_structured_raw_seeds(&corpus_root);
    total += write_pdf_corpora(&corpus_root);
    total += write_codec_and_font_seeds(&corpus_root);
    println!("gen_seeds: wrote {total} seed files under {}", corpus_root.display());
}

fn write_seed(dir: &Path, name: &str, bytes: &[u8]) -> usize {
    fs::create_dir_all(dir).expect("create corpus dir");
    let path = dir.join(name);
    fs::write(&path, bytes).expect("write seed file");
    1
}

fn prng_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    for b in &mut out {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *b = s as u8;
    }
    out
}

fn write_structured_raw_seeds(corpus_root: &Path) -> usize {
    let mut count = 0;
    let full_dir = corpus_root.join("structured_pdf_full");
    for i in 0u64..20 {
        let raw = prng_bytes(100 + i, 192);
        let mut u = Unstructured::new(&raw);
        if PdfDocSpec::arbitrary(&mut u).is_ok() {
            count += write_seed(&full_dir, &format!("seed_{i:02}.bin"), &raw);
        }
    }

    let stress_dir = corpus_root.join("structured_limits_stress");
    for kind_byte in 0u8..6 {
        let raw = vec![kind_byte, 8, 1, 16, 4, kind_byte.wrapping_mul(17)];
        count += write_seed(&stress_dir, &format!("stress_{kind_byte:02}.bin"), &raw);
    }
    count
}

fn base_doc(ops: Vec<ContentOpSpec>) -> PdfDocSpec {
    PdfDocSpec {
        xref: XrefMode::Classic,
        encryption: EncryptionSpec::None,
        stream_encoding: StreamEncoding::Flate,
        leading_garbage: false,
        incremental_update: false,
        page_count_raw: 0,
        rotation: RotationSpec::R0,
        use_crop_box: false,
        user_unit_idx: 0,
        include_outlines: false,
        include_page_labels: false,
        include_annotations: false,
        include_xmp: false,
        blend_mode: BlendModeSpec::Normal,
        alpha_raw: 255,
        overprint: false,
        soft_mask_luminosity: false,
        soft_mask_transfer: false,
        form_is_group: false,
        form_isolated: false,
        form_knockout: false,
        form_self_cycle: false,
        image_codec: ImageCodecSpec::RawGray8,
        image_width: 16,
        image_height: 16,
        image_seed: 1,
        image_mask: ImageMaskSpec::None,
        ops,
        corruption: CorruptionSpec::None,
    }
}

fn curated_docs() -> Vec<(&'static str, PdfDocSpec)> {
    let mut list: Vec<(&'static str, PdfDocSpec)> = Vec::new();
    push_structural_docs(&mut list);
    push_graphics_docs(&mut list);
    push_image_docs(&mut list);
    push_corrupt_docs(&mut list);
    list
}

fn push_structural_docs(list: &mut Vec<(&'static str, PdfDocSpec)>) {
    list.push((
        "minimal_text_vector.pdf",
        base_doc(vec![
            ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::DeviceRgb(30, 80, 180) },
            ContentOpSpec::FillRect { x: 10, y: 10, w: 60, h: 40, even_odd: false },
            ContentOpSpec::DrawText { font_idx: 0, render_mode: 0, size: 14, x: 10, y: 80, use_tj_array: false },
        ]),
    ));

    let mut objstm = base_doc(vec![
        ContentOpSpec::OptionalContentBlock { hidden: false },
        ContentOpSpec::OptionalContentBlock { hidden: true },
        ContentOpSpec::DrawText { font_idx: 2, render_mode: 0, size: 12, x: 12, y: 40, use_tj_array: true },
    ]);
    objstm.xref = XrefMode::WithObjectStream;
    objstm.incremental_update = true;
    objstm.page_count_raw = 1;
    objstm.include_outlines = true;
    objstm.include_page_labels = true;
    objstm.include_annotations = true;
    objstm.include_xmp = true;
    list.push(("objstm_incremental_ocg.pdf", objstm));

    let mut hybrid = base_doc(vec![
        ContentOpSpec::StrokeCurve { x0: 10, y0: 10, x1: 60, y1: 50, line_width: 2, dashed: true },
        ContentOpSpec::DrawText { font_idx: 1, render_mode: 0, size: 16, x: 20, y: 60, use_tj_array: false },
    ]);
    hybrid.xref = XrefMode::Hybrid;
    hybrid.leading_garbage = true;
    hybrid.use_crop_box = true;
    hybrid.rotation = RotationSpec::R90;
    hybrid.user_unit_idx = 2;
    list.push(("hybrid_rot90_type3.pdf", hybrid));

    let mut enc_empty = base_doc(vec![
        ContentOpSpec::FillRect { x: 12, y: 12, w: 40, h: 40, even_odd: true },
        ContentOpSpec::DrawText { font_idx: 0, render_mode: 0, size: 12, x: 12, y: 70, use_tj_array: false },
    ]);
    enc_empty.encryption = EncryptionSpec::Rc4EmptyPassword;
    list.push(("rc4_empty_pw.pdf", enc_empty));

    let mut enc_secret = base_doc(vec![
        ContentOpSpec::FillRect { x: 12, y: 12, w: 40, h: 40, even_odd: false },
    ]);
    enc_secret.encryption = EncryptionSpec::Rc4SecretPassword;
    list.push(("rc4_secret_pw.pdf", enc_secret));

    let mut chained = base_doc(vec![
        ContentOpSpec::FillRect { x: 15, y: 15, w: 90, h: 90, even_odd: false },
    ]);
    chained.stream_encoding = StreamEncoding::ChainedA85Flate;
    list.push(("chained_a85_flate.pdf", chained));
}

fn push_graphics_docs(list: &mut Vec<(&'static str, PdfDocSpec)>) {
    let mut prepress = base_doc(vec![
        ContentOpSpec::ApplyExtGState { use_soft_mask: true },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::DeviceCmyk(200, 50, 0, 20) },
        ContentOpSpec::FillRect { x: 10, y: 10, w: 80, h: 80, even_odd: false },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::Separation(180) },
        ContentOpSpec::FillRect { x: 30, y: 30, w: 70, h: 70, even_odd: false },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::DeviceN(120, 200) },
        ContentOpSpec::FillRect { x: 50, y: 50, w: 60, h: 60, even_odd: false },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::IccRgb(200, 100, 50) },
        ContentOpSpec::FillRect { x: 70, y: 70, w: 50, h: 50, even_odd: false },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::SeparationAll(128) },
        ContentOpSpec::FillRect { x: 20, y: 20, w: 40, h: 40, even_odd: false },
    ]);
    prepress.page_count_raw = 1;
    prepress.blend_mode = BlendModeSpec::Multiply;
    prepress.alpha_raw = 180;
    prepress.overprint = true;
    prepress.soft_mask_luminosity = true;
    prepress.soft_mask_transfer = true;
    list.push(("prepress_cmyk_spot_smask.pdf", prepress));

    let pat = base_doc(vec![
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::ColoredPattern },
        ContentOpSpec::FillRect { x: 10, y: 10, w: 80, h: 80, even_odd: false },
        ContentOpSpec::SetColor { stroke: false, space: ColorSpaceOp::UncoloredPattern(200, 40, 20) },
        ContentOpSpec::FillRect { x: 40, y: 40, w: 60, h: 60, even_odd: false },
        ContentOpSpec::PaintShading { kind: 0 },
        ContentOpSpec::PaintShading { kind: 1 },
        ContentOpSpec::PaintShading { kind: 2 },
    ]);
    list.push(("patterns_and_shadings.pdf", pat));

    let mut form = base_doc(vec![
        ContentOpSpec::InvokeForm { nested: true, repeats: 4 },
        ContentOpSpec::InlineImage { bpc_1: true },
        ContentOpSpec::InlineImage { bpc_1: false },
    ]);
    form.form_is_group = true;
    form.form_isolated = true;
    form.form_knockout = true;
    list.push(("transparency_group_form.pdf", form));

    let mut cyclic = base_doc(vec![ContentOpSpec::InvokeForm { nested: false, repeats: 1 }]);
    cyclic.form_self_cycle = true;
    list.push(("cyclic_form.pdf", cyclic));
}

fn push_image_docs(list: &mut Vec<(&'static str, PdfDocSpec)>) {
    let cases: &[(&str, ImageCodecSpec, ImageMaskSpec)] = &[
        ("img_jpeg_rgb.pdf", ImageCodecSpec::JpegRgb, ImageMaskSpec::None),
        ("img_jpeg_cmyk.pdf", ImageCodecSpec::JpegCmyk, ImageMaskSpec::None),
        ("img_jp2_gray.pdf", ImageCodecSpec::Jp2GrayLossless, ImageMaskSpec::None),
        ("img_jp2_rgb_lossy.pdf", ImageCodecSpec::Jp2RgbLossy, ImageMaskSpec::None),
        ("img_jbig2_globals.pdf", ImageCodecSpec::Jbig2WithGlobals, ImageMaskSpec::None),
        ("img_ccitt_g4.pdf", ImageCodecSpec::CcittG4, ImageMaskSpec::None),
        ("img_indexed.pdf", ImageCodecSpec::IndexedRgb8, ImageMaskSpec::None),
        ("img_with_smask.pdf", ImageCodecSpec::FlateRgb8, ImageMaskSpec::SoftMaskGray),
        ("img_with_colorkey.pdf", ImageCodecSpec::FlateRgb8, ImageMaskSpec::ColorKey),
        ("img_stencil_mask.pdf", ImageCodecSpec::ImageMask1, ImageMaskSpec::StencilMask),
    ];
    for &(name, codec, mask) in cases {
        let mut doc = base_doc(vec![ContentOpSpec::DrawImage {
            x: 10,
            y: 10,
            w: 64,
            h: 64,
            repeats: 2,
        }]);
        doc.image_codec = codec;
        doc.image_mask = mask;
        list.push((name, doc));
    }
}

fn push_corrupt_docs(list: &mut Vec<(&'static str, PdfDocSpec)>) {
    let mut trunc = base_doc(vec![
        ContentOpSpec::FillRect { x: 5, y: 5, w: 30, h: 30, even_odd: false },
    ]);
    trunc.corruption = CorruptionSpec::TruncatePercent(80);
    list.push(("corrupt_truncated.pdf", trunc));

    let mut bad_xref = base_doc(vec![
        ContentOpSpec::FillRect { x: 5, y: 5, w: 30, h: 30, even_odd: false },
    ]);
    bad_xref.corruption = CorruptionSpec::CorruptStartXref;
    list.push(("corrupt_startxref.pdf", bad_xref));

    let mut bad_codec = base_doc(vec![ContentOpSpec::DrawImage {
        x: 5,
        y: 5,
        w: 32,
        h: 32,
        repeats: 1,
    }]);
    bad_codec.image_codec = ImageCodecSpec::JpegRgb;
    bad_codec.corruption = CorruptionSpec::CorruptImageCodec;
    list.push(("corrupt_image_codec.pdf", bad_codec));
}

fn stress_docs() -> Vec<(&'static str, StressSpec)> {
    vec![
        (
            "stress_repeated_form.pdf",
            StressSpec { kind: StressKind::RepeatedForm, repeats: 16, pages: 1, image_side: 16, form_pad_kb: 4, seed: 1 },
        ),
        (
            "stress_repeated_raw_image.pdf",
            StressSpec { kind: StressKind::RepeatedRawImage, repeats: 24, pages: 1, image_side: 16, form_pad_kb: 1, seed: 2 },
        ),
        (
            "stress_repeated_jpeg_image.pdf",
            StressSpec { kind: StressKind::RepeatedJpegImage, repeats: 24, pages: 1, image_side: 16, form_pad_kb: 1, seed: 3 },
        ),
        (
            "stress_shared_jbig2_pages.pdf",
            StressSpec { kind: StressKind::SharedJbig2Pages, repeats: 4, pages: 3, image_side: 32, form_pad_kb: 1, seed: 4 },
        ),
        (
            "stress_jp2_high_aspect.pdf",
            StressSpec { kind: StressKind::Jp2HighAspect, repeats: 2, pages: 1, image_side: 16, form_pad_kb: 1, seed: 5 },
        ),
        (
            "stress_deep_groups.pdf",
            StressSpec { kind: StressKind::DeepTransparencyGroups, repeats: 8, pages: 1, image_side: 16, form_pad_kb: 1, seed: 6 },
        ),
    ]
}

fn write_pdf_corpora(corpus_root: &Path) -> usize {
    let mut count = 0;
    let docs = curated_docs();
    let stresses = stress_docs();

    let session_dir = corpus_root.join("session_multipage");
    let prepress_dir = corpus_root.join("print_and_prepress");
    let doctor_dir = corpus_root.join("doctor_full");
    let open_render_dir = corpus_root.join("open_render");
    let structure_dir = corpus_root.join("structure_load");
    let text_dir = corpus_root.join("text_extract");

    for (name, spec) in &docs {
        let generated = spec.serialize();
        count += write_seed(&session_dir, name, &generated.bytes);
        count += write_seed(&doctor_dir, name, &generated.bytes);
        if generated.expect_valid {
            count += write_seed(&prepress_dir, name, &generated.bytes);
        }
        if name.contains("minimal")
            || name.contains("objstm")
            || name.contains("hybrid")
            || name.contains("corrupt")
        {
            count += write_seed(&open_render_dir, name, &generated.bytes);
            count += write_seed(&structure_dir, name, &generated.bytes);
            count += write_seed(&text_dir, name, &generated.bytes);
        }
    }

    for (name, spec) in &stresses {
        let generated = spec.serialize();
        count += write_seed(&session_dir, name, &generated.bytes);
        count += write_seed(&prepress_dir, name, &generated.bytes);
        count += write_seed(&doctor_dir, name, &generated.bytes);
    }

    count
}

fn write_codec_and_font_seeds(corpus_root: &Path) -> usize {
    let mut count = 0;

    let jpx_dir = corpus_root.join("image_jpx");
    let jpx_specs = [
        ("jp2_gray.bin", 0x01u8, 16u16, 16u16, ImageCodecSpec::Jp2GrayLossless),
        ("jp2_rgb_lossy.bin", 0x0Au8, 32u16, 32u16, ImageCodecSpec::Jp2RgbLossy),
        ("jp2_aspect.bin", 0x12u8, 64u16, 8u16, ImageCodecSpec::Jp2GrayLossless),
    ];
    for (name, flags, w, h, spec) in jpx_specs {
        let img = build_image(spec, w, h, 7, None);
        let mut payload = vec![flags, w as u8, h as u8, 16];
        payload.extend_from_slice(&img.data);
        count += write_seed(&jpx_dir, name, &payload);
    }

    let jpeg_dir = corpus_root.join("image_jpeg");
    for (name, spec) in [
        ("seed_gray.jpg", ImageCodecSpec::JpegGray),
        ("seed_rgb.jpg", ImageCodecSpec::JpegRgb),
        ("seed_cmyk.jpg", ImageCodecSpec::JpegCmyk),
    ] {
        let img = build_image(spec, 16, 16, 11, None);
        count += write_seed(&jpeg_dir, name, &img.data);
    }

    let jbig2_dir = corpus_root.join("image_jbig2");
    let jbig2_img = build_image(ImageCodecSpec::Jbig2Standalone, 32, 32, 13, None);
    count += write_seed(&jbig2_dir, "seed_standalone.jb2", &jbig2_img.data);

    let font_dir = corpus_root.join("font_parse");
    let tounicode = b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n\
        1 begincodespacerange\n<00> <FF>\nendcodespacerange\n\
        2 beginbfchar\n<41> <0041>\n<42> <D83DDE00>\nendbfchar\n\
        1 beginbfrange\n<61> <63> <0061>\nendbfrange\n\
        endcmap\nend\nend\n";
    count += write_seed(&font_dir, "tounicode.cmap", tounicode);

    let embedded_cmap = b"/CIDInit /ProcSet findresource begin\nbegincmap\n\
        1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n\
        1 begincidrange\n<0020> <007E> 1\nendcidrange\n\
        1 begincidchar\n<0001> 10\nendcidchar\n\
        endcmap\n";
    count += write_seed(&font_dir, "embedded.cmap", embedded_cmap);

    let type1_pfa = b"%!PS-AdobeFont-1.0: FuzzFont 001.000\n\
        11 dict begin\n/FontName /FuzzFont def\n/FontMatrix [0.001 0 0 0.001 0 0] def\n\
        /Encoding StandardEncoding def\ncurrentdict end\ncurrentfile eexec\n\
        00112233445566778899AABBCCDDEEFF\n";
    count += write_seed(&font_dir, "minimal_type1.pfa", type1_pfa);

    let bare_cff_stub: &[u8] = &[
        1, 0, 4, 1,
        0, 1, 1, 1, 6, b'F', b'u', b'z', b'z', b'F',
        0, 1, 1, 1, 2, 15,
        0, 0,
        0, 0,
    ];
    count += write_seed(&font_dir, "bare_cff_stub.cff", bare_cff_stub);

    count
}
