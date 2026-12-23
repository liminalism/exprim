//! Structure-aware PDF generator (`arbitrary::Arbitrary` -> serialized PDF).
//!
//! Produces valid-by-construction PDFs spanning xref variants, object streams,
//! incremental updates, encryption, multi-page geometry/rotation, annotations,
//! optional content, ExtGState blend modes & soft masks, Form XObjects
//! (nested/repeated/transparency groups), all image codecs, patterns, shadings,
//! Type 1 / Type 3 / Type 0 fonts, and optional controlled corruptions.

use std::fmt::Write as _;

use arbitrary::Arbitrary;
use exprim::test_support::builder::PdfBuilder;

use crate::stream_enc::{ImageCodecSpec, StreamEncoding, build_image, zlib_encode};

/// Output of generating one structured PDF, with metadata for semantic oracles.
#[derive(Debug, Clone)]
pub struct GeneratedPdf {
    pub bytes: Vec<u8>,
    pub password: Option<String>,
    /// True when the generator introduced no intentional corruption or
    /// undecodable stream, so `RenderSession` should report zero dropped content.
    pub expect_valid: bool,
    /// Number of times `/Im0` is drawn on page 0 (for shared-image cache checks).
    pub repeat_image_draws: usize,
    /// Number of times `/Fm0` is invoked on page 0 (for form-stream cache checks).
    pub repeat_form_draws: usize,
    /// True when multiple pages share one `/JBIG2Globals` object.
    pub shared_jbig2_globals: bool,
    /// True when the PDF uses only plate-native features (no Type 3 visible text
    /// or unsupported constructs) so native plate checks are informative.
    pub page_count: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum XrefMode {
    Classic,
    XrefStream,
    Hybrid,
    WithObjectStream,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum EncryptionSpec {
    None,
    Rc4EmptyPassword,
    Rc4SecretPassword,
    Aes256Declined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum RotationSpec {
    R0,
    R90,
    R180,
    R270,
}

impl RotationSpec {
    fn degrees(self) -> u16 {
        match self {
            Self::R0 => 0,
            Self::R90 => 90,
            Self::R180 => 180,
            Self::R270 => 270,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum BlendModeSpec {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

impl BlendModeSpec {
    fn pdf_name(self) -> &'static str {
        match self {
            Self::Normal => "/Normal",
            Self::Multiply => "/Multiply",
            Self::Screen => "/Screen",
            Self::Overlay => "/Overlay",
            Self::Darken => "/Darken",
            Self::Lighten => "/Lighten",
            Self::ColorDodge => "/ColorDodge",
            Self::ColorBurn => "/ColorBurn",
            Self::HardLight => "/HardLight",
            Self::SoftLight => "/SoftLight",
            Self::Difference => "/Difference",
            Self::Exclusion => "/Exclusion",
            Self::Hue => "/Hue",
            Self::Saturation => "/Saturation",
            Self::Color => "/Color",
            Self::Luminosity => "/Luminosity",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum ColorSpaceOp {
    DeviceGray(u8),
    DeviceRgb(u8, u8, u8),
    DeviceCmyk(u8, u8, u8, u8),
    Lab(u8, u8, u8),
    CalRgb(u8, u8, u8),
    Indexed(u8),
    IccRgb(u8, u8, u8),
    Separation(u8),
    SeparationAll(u8),
    DeviceN(u8, u8),
    ColoredPattern,
    UncoloredPattern(u8, u8, u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum ImageMaskSpec {
    None,
    SoftMaskGray,
    ColorKey,
    StencilMask,
    InvertDecode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum CorruptionSpec {
    None,
    TruncatePercent(u8),
    LyingLength(i8),
    CorruptStartXref,
    CorruptImageCodec,
    CorruptFormStream,
    MalformedContentTail,
}

#[derive(Debug, Clone, Arbitrary)]
pub enum ContentOpSpec {
    FillRect {
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        even_odd: bool,
    },
    StrokeCurve {
        x0: u8,
        y0: u8,
        x1: u8,
        y1: u8,
        line_width: u8,
        dashed: bool,
    },
    PushClipRect {
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        even_odd: bool,
    },
    SetColor {
        stroke: bool,
        space: ColorSpaceOp,
    },
    ApplyExtGState {
        use_soft_mask: bool,
    },
    Transform {
        scale_x: u8,
        scale_y: u8,
        tx: u8,
        ty: u8,
        skew: bool,
    },
    DrawText {
        font_idx: u8,
        render_mode: u8,
        size: u8,
        x: u8,
        y: u8,
        use_tj_array: bool,
    },
    InvokeForm {
        nested: bool,
        repeats: u8,
    },
    DrawImage {
        x: u8,
        y: u8,
        w: u8,
        h: u8,
        repeats: u8,
    },
    PaintShading {
        kind: u8,
    },
    InlineImage {
        bpc_1: bool,
    },
    OptionalContentBlock {
        hidden: bool,
    },
}

/// Complete structure-aware specification of an arbitrary PDF document.
#[derive(Debug, Clone, Arbitrary)]
pub struct PdfDocSpec {
    pub xref: XrefMode,
    pub encryption: EncryptionSpec,
    pub stream_encoding: StreamEncoding,
    pub leading_garbage: bool,
    pub incremental_update: bool,
    pub page_count_raw: u8,
    pub rotation: RotationSpec,
    pub use_crop_box: bool,
    pub user_unit_idx: u8,
    pub include_outlines: bool,
    pub include_page_labels: bool,
    pub include_annotations: bool,
    pub include_xmp: bool,
    pub blend_mode: BlendModeSpec,
    pub alpha_raw: u8,
    pub overprint: bool,
    pub soft_mask_luminosity: bool,
    pub soft_mask_transfer: bool,
    pub form_is_group: bool,
    pub form_isolated: bool,
    pub form_knockout: bool,
    pub form_self_cycle: bool,
    pub image_codec: ImageCodecSpec,
    pub image_width: u8,
    pub image_height: u8,
    pub image_seed: u8,
    pub image_mask: ImageMaskSpec,
    pub ops: Vec<ContentOpSpec>,
    pub corruption: CorruptionSpec,
}

impl PdfDocSpec {
    /// Serialize this spec into a PDF byte stream plus oracle metadata.
    pub fn serialize(&self) -> GeneratedPdf {
        // Object numbers are fixed by role so references stay clean and flat.
        const OBJ_CATALOG: u32 = 1;
        const OBJ_PAGES: u32 = 2;
        const OBJ_RESOURCES: u32 = 3;
        const OBJ_FONT_T1: u32 = 4;
        const OBJ_FONT_T3: u32 = 5;
        const OBJ_T3_CHARPROC: u32 = 6;
        const OBJ_FONT_T0: u32 = 7;
        const OBJ_CID_FONT: u32 = 8;
        const OBJ_TO_UNICODE: u32 = 9;
        const OBJ_GS0: u32 = 10;
        const OBJ_GS1: u32 = 11;
        const OBJ_SMASK_FORM: u32 = 12;
        const OBJ_ICC_SRGB: u32 = 13;
        const OBJ_PAT_COLORED: u32 = 14;
        const OBJ_PAT_UNCOLORED: u32 = 15;
        const OBJ_SH1: u32 = 16;
        const OBJ_SH2: u32 = 17;
        const OBJ_SH3: u32 = 18;
        const OBJ_FORM0: u32 = 19;
        const OBJ_FORM1: u32 = 20;
        const OBJ_IMAGE0: u32 = 21;
        const OBJ_IMAGE_SMASK: u32 = 22;
        const OBJ_JBIG2_GLOBALS: u32 = 23;
        const OBJ_OCG_ON: u32 = 24;
        const OBJ_OCG_OFF: u32 = 25;
        const OBJ_OUTLINES: u32 = 26;
        const OBJ_OUTLINE_ITEM: u32 = 27;
        const OBJ_ANNOT_LINK: u32 = 28;
        const OBJ_ANNOT_HIGHLIGHT: u32 = 29;
        const OBJ_ANNOT_WIDGET: u32 = 30;
        const OBJ_ANNOT_AP: u32 = 31;
        const OBJ_XMP: u32 = 32;
        const OBJ_INFO: u32 = 33;
        const OBJ_ENCRYPT: u32 = 34;
        const OBJ_OBJSTM: u32 = 35;
        const OBJ_XREF_STM: u32 = 36;
        const OBJ_DEVN_FN: u32 = 37;
        const OBJ_PAGE_BASE: u32 = 40;
        const OBJ_CONTENT_BASE: u32 = 50;

        let page_count = u32::from(self.page_count_raw % 3) + 1;
        let mut builder = PdfBuilder::new();
        let (content_str, repeat_img, repeat_form) = self.build_content_stream();

        let (enc_handler, password, encrypt_trailer) =
            build_encryption(self.encryption, &mut builder, OBJ_ENCRYPT);

        // Build fonts, graphics states, color spaces, patterns, shadings, forms, images.
        self.add_fonts(&mut builder, OBJ_FONT_T1, OBJ_FONT_T3, OBJ_T3_CHARPROC, OBJ_FONT_T0, OBJ_CID_FONT, OBJ_TO_UNICODE, enc_handler.as_ref());
        self.add_extgstates(&mut builder, OBJ_GS0, OBJ_GS1, OBJ_SMASK_FORM, enc_handler.as_ref());
        add_icc_and_patterns(&mut builder, OBJ_ICC_SRGB, OBJ_PAT_COLORED, OBJ_PAT_UNCOLORED, enc_handler.as_ref());
        let mut devn_fn = b"{ dup 0 }".to_vec();
        encrypt_if(enc_handler.as_ref(), OBJ_DEVN_FN, &mut devn_fn);
        builder.add_stream(
            OBJ_DEVN_FN,
            "/FunctionType 4/Domain[0 1 0 1]/Range[0 1 0 1 0 1 0 1]",
            &devn_fn,
        );
        add_shadings(&mut builder, OBJ_SH1, OBJ_SH2, OBJ_SH3, enc_handler.as_ref());
        self.add_forms(&mut builder, OBJ_FORM0, OBJ_FORM1, OBJ_RESOURCES, enc_handler.as_ref());
        let shared_jbig2_globals = self.add_images(
            &mut builder,
            OBJ_IMAGE0,
            OBJ_IMAGE_SMASK,
            OBJ_JBIG2_GLOBALS,
            page_count,
            enc_handler.as_ref(),
        );
        self.add_optional_extras(
            &mut builder,
            OBJ_OCG_ON,
            OBJ_OCG_OFF,
            OBJ_OUTLINES,
            OBJ_OUTLINE_ITEM,
            OBJ_ANNOT_LINK,
            OBJ_ANNOT_HIGHLIGHT,
            OBJ_ANNOT_WIDGET,
            OBJ_ANNOT_AP,
            OBJ_XMP,
            OBJ_INFO,
            OBJ_PAGE_BASE,
            enc_handler.as_ref(),
        );

        let resources_dict = format!(
            "<<\
             /Font<</F1 {OBJ_FONT_T1} 0 R/F2 {OBJ_FONT_T3} 0 R/F3 {OBJ_FONT_T0} 0 R>>\
             /ExtGState<</GS0 {OBJ_GS0} 0 R/GS1 {OBJ_GS1} 0 R>>\
             /ColorSpace<<\
               /CSLab[/Lab<</WhitePoint[0.9505 1.0 1.089]/Range[-100 100 -100 100]>>]\
               /CSCal[/CalRGB<</WhitePoint[0.9505 1.0 1.089]/Gamma[2.2 2.2 2.2]>>]\
               /CSIdx[/Indexed/DeviceRGB 3 <000000 FF0000 00FF00 0000FF>]\
               /CSIcc[/ICCBased {OBJ_ICC_SRGB} 0 R]\
               /CSSep[/Separation/SpotRed/DeviceCMYK<</FunctionType 2/Domain[0 1]/C0[0 0 0 0]/C1[0 1 1 0]/N 1>>]\
               /CSAll[/Separation/All/DeviceCMYK<</FunctionType 2/Domain[0 1]/C0[0 0 0 0]/C1[1 1 1 1]/N 1>>]\
               /CSDevN[/DeviceN[/Cyan/SpotRed]/DeviceCMYK {OBJ_DEVN_FN} 0 R]\
               /CSPatUncol[/Pattern/DeviceRGB]\
             >>\
             /Pattern<</P1 {OBJ_PAT_COLORED} 0 R/P2 {OBJ_PAT_UNCOLORED} 0 R>>\
             /Shading<</Sh1 {OBJ_SH1} 0 R/Sh2 {OBJ_SH2} 0 R/Sh3 {OBJ_SH3} 0 R>>\
             /XObject<</Fm0 {OBJ_FORM0} 0 R/Fm1 {OBJ_FORM1} 0 R/Im0 {OBJ_IMAGE0} 0 R>>\
             /Properties<</OC1 {OBJ_OCG_ON} 0 R/OC2 {OBJ_OCG_OFF} 0 R>>\
             >>"
        );

        let mut kids = String::new();
        for p in 0..page_count {
            let page_obj = OBJ_PAGE_BASE + p;
            let content_obj = OBJ_CONTENT_BASE + p;
            let _ = write!(kids, "{page_obj} 0 R ");
            self.add_page_stream(&mut builder, content_obj, content_str.as_bytes(), enc_handler.as_ref());
            let page_dict = self.page_dict(OBJ_PAGES, OBJ_RESOURCES, content_obj, OBJ_ANNOT_LINK, OBJ_ANNOT_HIGHLIGHT, OBJ_ANNOT_WIDGET);
            builder.add_object(page_obj, &page_dict);
        }

        let catalog_body = self.catalog_dict(OBJ_PAGES, OBJ_OCG_ON, OBJ_OCG_OFF, OBJ_OUTLINES, OBJ_XMP);
        let pages_body = format!("<</Type/Pages/Kids[{kids}]/Count {page_count}>>");

        if matches!(self.xref, XrefMode::WithObjectStream) && enc_handler.is_none() {
            builder.add_object_stream(
                OBJ_OBJSTM,
                &[
                    (OBJ_CATALOG, &catalog_body),
                    (OBJ_PAGES, &pages_body),
                    (OBJ_RESOURCES, &resources_dict),
                ],
            );
        } else {
            builder.add_object(OBJ_CATALOG, &catalog_body);
            builder.add_object(OBJ_PAGES, &pages_body);
            builder.add_object(OBJ_RESOURCES, &resources_dict);
        }

        let trailer_extra = format!("/Root {OBJ_CATALOG} 0 R/Info {OBJ_INFO} 0 R{encrypt_trailer}");
        finish_revision(&mut builder, self.xref, OBJ_XREF_STM, &trailer_extra);

        if self.incremental_update && enc_handler.is_none() {
            builder.add_object(OBJ_INFO, "<</Title(Fuzzed Rev 2)/Producer(exprim-fuzz)>>");
            builder.finish_classic_xref(&trailer_extra);
        }

        let mut bytes = builder.into_bytes();
        if self.leading_garbage {
            let mut prefixed = b"LEADING-NOISE\n".to_vec();
            prefixed.extend_from_slice(&bytes);
            bytes = prefixed;
        }
        apply_corruption(&mut bytes, self.corruption);

        let expect_valid = matches!(self.corruption, CorruptionSpec::None)
            && !matches!(self.encryption, EncryptionSpec::Aes256Declined)
            && !self.leading_garbage;

        GeneratedPdf {
            bytes,
            password,
            expect_valid,
            repeat_image_draws: repeat_img,
            repeat_form_draws: repeat_form,
            shared_jbig2_globals,
            page_count,
        }
    }

    fn catalog_dict(
        &self,
        pages: u32,
        ocg_on: u32,
        ocg_off: u32,
        outlines: u32,
        xmp: u32,
    ) -> String {
        let mut s = format!("<</Type/Catalog/Pages {pages} 0 R");
        let _ = write!(
            s,
            "/OCProperties<</OCGs[{ocg_on} 0 R {ocg_off} 0 R]\
             /D<</ON[{ocg_on} 0 R]/OFF[{ocg_off} 0 R]>>>>"
        );
        if self.include_outlines {
            let _ = write!(s, "/Outlines {outlines} 0 R");
        }
        if self.include_page_labels {
            s.push_str("/PageLabels<</Nums[0<</S/r>>]>>");
        }
        if self.include_xmp {
            let _ = write!(s, "/Metadata {xmp} 0 R");
        }
        s.push_str(">>");
        s
    }

    fn page_dict(
        &self,
        parent: u32,
        resources: u32,
        contents: u32,
        annot_link: u32,
        annot_hl: u32,
        annot_widget: u32,
    ) -> String {
        let mut s = format!(
            "<</Type/Page/Parent {parent} 0 R/MediaBox[0 0 120 120]\
             /Resources {resources} 0 R/Contents {contents} 0 R"
        );
        if self.use_crop_box {
            s.push_str("/CropBox[10 10 110 110]");
        }
        let rot = self.rotation.degrees();
        if rot != 0 {
            let _ = write!(s, "/Rotate {rot}");
        }
        match self.user_unit_idx % 3 {
            1 => s.push_str("/UserUnit 1.5"),
            2 => s.push_str("/UserUnit 2.0"),
            _ => {}
        }
        if self.include_annotations {
            let _ = write!(
                s,
                "/Annots[{annot_link} 0 R {annot_hl} 0 R {annot_widget} 0 R]"
            );
        }
        s.push_str(">>");
        s
    }

    fn add_page_stream(
        &self,
        builder: &mut PdfBuilder,
        obj: u32,
        raw: &[u8],
        enc: Option<&exprim::security::StandardHandler>,
    ) {
        let (filter_dict, mut encoded) = self.stream_encoding.encode(raw);
        encrypt_if(enc, obj, &mut encoded);
        if let CorruptionSpec::LyingLength(delta) = self.corruption {
            let declared = (encoded.len() as i64 + i64::from(delta)).max(0);
            builder.add_stream_with_length(obj, filter_dict, &encoded, declared);
        } else {
            builder.add_stream(obj, filter_dict, &encoded);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_fonts(
        &self,
        builder: &mut PdfBuilder,
        t1: u32,
        t3: u32,
        t3_proc: u32,
        t0: u32,
        cid: u32,
        to_uni: u32,
        enc: Option<&exprim::security::StandardHandler>,
    ) {
        builder.add_object(t1, "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>");
        let mut proc_bytes = b"500 0 d0 50 50 400 400 re f".to_vec();
        encrypt_if(enc, t3_proc, &mut proc_bytes);
        builder.add_stream(t3_proc, "", &proc_bytes);
        builder.add_object(
            t3,
            &format!(
                "<</Type/Font/Subtype/Type3/FontBBox[0 0 1000 1000]\
                 /FontMatrix[0.001 0 0 0.001 0 0]/CharProcs<</a {t3_proc} 0 R>>\
                 /Encoding<</Type/Encoding/Differences[65/a]>>\
                 /FirstChar 65/LastChar 65/Widths[500]>>"
            ),
        );
        let mut cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
            1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
            1 beginbfchar <0041> <0041> endbfchar\n\
            endcmap end end"
            .to_vec();
        encrypt_if(enc, to_uni, &mut cmap);
        builder.add_stream(to_uni, "", &cmap);
        builder.add_object(
            cid,
            "<</Type/Font/Subtype/CIDFontType2/BaseFont/Helvetica\
             /CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>/DW 500>>",
        );
        builder.add_object(
            t0,
            &format!(
                "<</Type/Font/Subtype/Type0/BaseFont/Helvetica\
                 /Encoding/Identity-H/DescendantFonts[{cid} 0 R]/ToUnicode {to_uni} 0 R>>"
            ),
        );
    }

    fn add_extgstates(
        &self,
        builder: &mut PdfBuilder,
        gs0: u32,
        gs1: u32,
        smask_form: u32,
        enc: Option<&exprim::security::StandardHandler>,
    ) {
        let alpha = (f64::from(self.alpha_raw) / 255.0).clamp(0.1, 1.0);
        let bm = self.blend_mode.pdf_name();
        let op = if self.overprint { "true" } else { "false" };
        builder.add_object(
            gs0,
            &format!("<</Type/ExtGState/ca {alpha:.3}/CA {alpha:.3}/BM{bm}/OP {op}/op {op}>>"),
        );
        let mut mask_stream = b"0.5 g 0 0 120 120 re f".to_vec();
        encrypt_if(enc, smask_form, &mut mask_stream);
        builder.add_stream(
            smask_form,
            "/Type/XObject/Subtype/Form/BBox[0 0 120 120]\
             /Group<</S/Transparency/CS/DeviceGray/I true>>",
            &mask_stream,
        );
        let subtype = if self.soft_mask_luminosity {
            "/Luminosity"
        } else {
            "/Alpha"
        };
        let tr = if self.soft_mask_transfer {
            "/TR<</FunctionType 2/Domain[0 1]/C0[1]/C1[0]/N 1>>"
        } else {
            ""
        };
        builder.add_object(
            gs1,
            &format!("<</Type/ExtGState/SMask<</Type/Mask/S{subtype}/G {smask_form} 0 R{tr}>>>>"),
        );
    }

    fn add_forms(
        &self,
        builder: &mut PdfBuilder,
        form0: u32,
        form1: u32,
        resources: u32,
        enc: Option<&exprim::security::StandardHandler>,
    ) {
        let group = if self.form_is_group {
            let iso = if self.form_isolated { "true" } else { "false" };
            let ko = if self.form_knockout { "true" } else { "false" };
            format!("/Group<</S/Transparency/I {iso}/K {ko}/CS/DeviceRGB>>")
        } else {
            String::new()
        };
        if matches!(self.corruption, CorruptionSpec::CorruptFormStream) {
            builder.add_stream(
                form0,
                &format!("/Type/XObject/Subtype/Form/BBox[0 0 40 40]/Filter/FlateDecode{group}"),
                b"not valid flate bytes",
            );
        } else {
            let body = b"0.2 0.4 0.7 rg 2 2 30 30 re f";
            let (flt, mut data) = self.stream_encoding.encode(body);
            encrypt_if(enc, form0, &mut data);
            builder.add_stream(
                form0,
                &format!("/Type/XObject/Subtype/Form/BBox[0 0 40 40]{flt}{group}"),
                &data,
            );
        }
        let body1: &[u8] = if self.form_self_cycle {
            b"/Fm0 Do /Fm1 Do"
        } else {
            b"q 0.5 0 0 0.5 5 5 cm /Fm0 Do Q"
        };
        let mut data1 = zlib_encode(body1);
        encrypt_if(enc, form1, &mut data1);
        builder.add_stream(
            form1,
            &format!(
                "/Type/XObject/Subtype/Form/BBox[0 0 60 60]\
                 /Resources {resources} 0 R/Filter/FlateDecode"
            ),
            &data1,
        );
    }

    fn add_images(
        &self,
        builder: &mut PdfBuilder,
        img_obj: u32,
        smask_obj: u32,
        globals_obj: u32,
        page_count: u32,
        enc: Option<&exprim::security::StandardHandler>,
    ) -> bool {
        if matches!(self.corruption, CorruptionSpec::CorruptImageCodec) {
            builder.add_stream(
                img_obj,
                "/Type/XObject/Subtype/Image/Width 8/Height 8\
                 /BitsPerComponent 8/ColorSpace/DeviceGray/Filter/DCTDecode",
                b"corrupted jpeg payload",
            );
            return false;
        }
        let w = 4 + u16::from(self.image_width % 28);
        let h = 4 + u16::from(self.image_height % 28);
        let wants_globals = matches!(self.image_codec, ImageCodecSpec::Jbig2WithGlobals);
        let encoded = build_image(
            self.image_codec,
            w,
            h,
            self.image_seed,
            wants_globals.then_some(globals_obj),
        );
        let mut shared_globals = false;
        if let Some(mut gbytes) = encoded.globals {
            encrypt_if(enc, globals_obj, &mut gbytes);
            builder.add_stream(globals_obj, "", &gbytes);
            shared_globals = page_count > 1 && wants_globals;
        }
        let mask_extra = self.build_image_mask_extra(builder, smask_obj, w, h, encoded.is_bilevel, enc);
        let mut img_bytes = encoded.data;
        encrypt_if(enc, img_obj, &mut img_bytes);
        builder.add_stream(img_obj, &format!("{}{mask_extra}", encoded.dict), &img_bytes);
        shared_globals
    }

    fn build_image_mask_extra(
        &self,
        builder: &mut PdfBuilder,
        smask_obj: u32,
        w: u16,
        h: u16,
        is_bilevel: bool,
        enc: Option<&exprim::security::StandardHandler>,
    ) -> String {
        if is_bilevel || matches!(self.image_codec, ImageCodecSpec::ImageMask1) {
            return String::new();
        }
        match self.image_mask {
            ImageMaskSpec::None => String::new(),
            ImageMaskSpec::SoftMaskGray => {
                let mut raw = zlib_encode(&vec![180u8; usize::from(w) * usize::from(h)]);
                encrypt_if(enc, smask_obj, &mut raw);
                builder.add_stream(
                    smask_obj,
                    &format!(
                        "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
                         /BitsPerComponent 8/ColorSpace/DeviceGray/Filter/FlateDecode"
                    ),
                    &raw,
                );
                format!("/SMask {smask_obj} 0 R")
            }
            ImageMaskSpec::StencilMask => {
                let mut raw = zlib_encode(&vec![0xAAu8; usize::from(w).div_ceil(8) * usize::from(h)]);
                encrypt_if(enc, smask_obj, &mut raw);
                builder.add_stream(
                    smask_obj,
                    &format!(
                        "/Type/XObject/Subtype/Image/Width {w}/Height {h}\
                         /BitsPerComponent 1/ImageMask true/Filter/FlateDecode"
                    ),
                    &raw,
                );
                format!("/Mask {smask_obj} 0 R")
            }
            ImageMaskSpec::ColorKey => match self.image_codec {
                ImageCodecSpec::RawGray8
                | ImageCodecSpec::FlateGray4
                | ImageCodecSpec::IndexedRgb8
                | ImageCodecSpec::JpegGray
                | ImageCodecSpec::Jp2GrayLossless => "/Mask[0 8]".to_owned(),
                ImageCodecSpec::FlateCmyk8 | ImageCodecSpec::JpegCmyk => {
                    "/Mask[0 8 0 8 0 8 0 8]".to_owned()
                }
                _ => "/Mask[0 8 0 8 0 8]".to_owned(),
            },
            ImageMaskSpec::InvertDecode => match self.image_codec {
                ImageCodecSpec::RawGray8
                | ImageCodecSpec::JpegGray
                | ImageCodecSpec::Jp2GrayLossless => "/Decode[1 0]".to_owned(),
                _ => String::new(),
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_optional_extras(
        &self,
        builder: &mut PdfBuilder,
        ocg_on: u32,
        ocg_off: u32,
        outlines: u32,
        outline_item: u32,
        annot_link: u32,
        annot_hl: u32,
        annot_widget: u32,
        annot_ap: u32,
        xmp: u32,
        info: u32,
        first_page: u32,
        enc: Option<&exprim::security::StandardHandler>,
    ) {
        builder.add_object(ocg_on, "<</Type/OCG/Name(Visible)>>");
        builder.add_object(ocg_off, "<</Type/OCG/Name(Hidden)>>");
        builder.add_object(info, "<</Title(Fuzz Doc)/Author(exprim-fuzz)>>");
        if self.include_outlines {
            builder.add_object(
                outlines,
                &format!("<</Type/Outlines/First {outline_item} 0 R/Last {outline_item} 0 R/Count 1>>"),
            );
            builder.add_object(
                outline_item,
                &format!("<</Title(Page 1)/Parent {outlines} 0 R/Dest[{first_page} 0 R/Fit]>>"),
            );
        }
        if self.include_annotations {
            builder.add_object(
                annot_link,
                "<</Type/Annot/Subtype/Link/Rect[5 5 45 25]/A<</S/URI/URI(https://example.invalid)>>>>",
            );
            builder.add_object(
                annot_hl,
                "<</Type/Annot/Subtype/Highlight/Rect[10 40 80 55]\
                 /QuadPoints[10 55 80 55 10 40 80 40]/C[1 1 0]>>",
            );
            let mut ap_bytes = b"0 0 1 rg 0 0 20 12 re f".to_vec();
            encrypt_if(enc, annot_ap, &mut ap_bytes);
            builder.add_stream(
                annot_ap,
                "/Type/XObject/Subtype/Form/BBox[0 0 20 12]",
                &ap_bytes,
            );
            builder.add_object(
                annot_widget,
                &format!(
                    "<</Type/Annot/Subtype/Widget/Rect[60 10 80 22]/AP<</N {annot_ap} 0 R>>>>"
                ),
            );
        }
        if self.include_xmp {
            let mut xmp_bytes = br#"<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
<rdf:Description xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/" xmpMM:DocumentID="uuid:1111" xmpMM:InstanceID="uuid:2222"/>
</rdf:RDF></x:xmpmeta><?xpacket end="w"?>"#
                .to_vec();
            encrypt_if(enc, xmp, &mut xmp_bytes);
            builder.add_stream(xmp, "/Type/Metadata/Subtype/XML", &xmp_bytes);
        }
    }

    fn build_content_stream(&self) -> (String, usize, usize) {
        let mut out = String::from("0.1 0.1 0.1 rg\n");
        let mut img_draws = 0usize;
        let mut form_draws = 0usize;
        for op in self.ops.iter().take(20) {
            emit_content_op(op, &mut out, &mut img_draws, &mut form_draws);
        }
        if img_draws == 0 && matches!(self.corruption, CorruptionSpec::CorruptImageCodec) {
            out.push_str("q 40 0 0 40 10 10 cm /Im0 Do Q\n");
            img_draws = 1;
        }
        if form_draws == 0 && matches!(self.corruption, CorruptionSpec::CorruptFormStream) {
            out.push_str("/Fm0 Do\n");
            form_draws = 1;
        }
        if matches!(self.corruption, CorruptionSpec::MalformedContentTail) {
            out.push_str("Q Q Q /NoSuchXObj Do 1e999 NaN m f\n");
        }
        (out, img_draws, form_draws)
    }
}

fn emit_content_op(
    op: &ContentOpSpec,
    out: &mut String,
    img_draws: &mut usize,
    form_draws: &mut usize,
) {
    match *op {
        ContentOpSpec::FillRect { x, y, w, h, even_odd } => {
            let paint = if even_odd { "f*" } else { "f" };
            let _ = writeln!(out, "{} {} {} {} re {paint}", x % 100, y % 100, 1 + w % 40, 1 + h % 40);
        }
        ContentOpSpec::StrokeCurve { x0, y0, x1, y1, line_width, dashed } => {
            let dash = if dashed { "[3 2] 0 d " } else { "[] 0 d " };
            let lw = 0.5 + f64::from(line_width % 6);
            let _ = writeln!(
                out,
                "{lw:.1} w {dash}{} {} m {} {} {} {} {} {} c S",
                x0 % 100, y0 % 100, x0 % 100, y1 % 100, x1 % 100, y0 % 100, x1 % 100, y1 % 100
            );
        }
        ContentOpSpec::PushClipRect { x, y, w, h, even_odd } => {
            let clip = if even_odd { "W*" } else { "W" };
            let _ = writeln!(out, "q {} {} {} {} re {clip} n 10 10 40 40 re f Q", x % 60, y % 60, 20 + w % 60, 20 + h % 60);
        }
        ContentOpSpec::SetColor { stroke, space } => emit_color_op(out, stroke, space),
        ContentOpSpec::ApplyExtGState { use_soft_mask } => {
            let gs = if use_soft_mask { "/GS1" } else { "/GS0" };
            let _ = writeln!(out, "{gs} gs");
        }
        ContentOpSpec::Transform { scale_x, scale_y, tx, ty, skew } => {
            let sx = 0.5 + f64::from(scale_x % 15) * 0.1;
            let sy = 0.5 + f64::from(scale_y % 15) * 0.1;
            let sk = if skew { 0.15 } else { 0.0 };
            let _ = writeln!(out, "q {sx:.2} {sk:.2} 0 {sy:.2} {} {} cm 0 0 15 15 re f Q", tx % 40, ty % 40);
        }
        ContentOpSpec::DrawText { font_idx, render_mode, size, x, y, use_tj_array } => {
            let font = match font_idx % 3 {
                0 => "/F1",
                1 => "/F2",
                _ => "/F3",
            };
            let tr = render_mode % 8;
            let sz = 6 + size % 18;
            let show = if font == "/F3" {
                "<00410041> Tj"
            } else if use_tj_array {
                "[(A) -50 (B)] TJ"
            } else {
                "(AA) Tj"
            };
            let _ = writeln!(out, "q BT {font} {sz} Tf {tr} Tr {} {} Td {show} ET Q", x % 80, y % 80);
        }
        ContentOpSpec::InvokeForm { nested, repeats } => {
            let name = if nested { "/Fm1" } else { "/Fm0" };
            let count = usize::from(repeats % 12) + 1;
            for i in 0..count {
                let _ = writeln!(out, "q 1 0 0 1 {} {} cm {name} Do Q", (i * 3) % 60, (i * 5) % 60);
                *form_draws += 1;
            }
        }
        ContentOpSpec::DrawImage { x, y, w, h, repeats } => {
            let count = usize::from(repeats % 12) + 1;
            for i in 0..count {
                let _ = writeln!(
                    out,
                    "q {} 0 0 {} {} {} cm /Im0 Do Q",
                    8 + w % 40,
                    8 + h % 40,
                    (usize::from(x) + i * 2) % 80,
                    (usize::from(y) + i * 3) % 80
                );
                *img_draws += 1;
            }
        }
        ContentOpSpec::PaintShading { kind } => {
            let sh = match kind % 3 {
                0 => "/Sh1",
                1 => "/Sh2",
                _ => "/Sh3",
            };
            let _ = writeln!(out, "q 10 10 60 60 re W n {sh} sh Q");
        }
        ContentOpSpec::InlineImage { bpc_1 } => {
            if bpc_1 {
                out.push_str(
                    "q 16 0 0 16 4 4 cm BI /W 8 /H 2 /BPC 1 /IM true /F /AHx ID AA55> EI Q\n",
                );
            } else {
                out.push_str(
                    "q 16 0 0 16 4 4 cm BI /W 2 /H 2 /BPC 8 /CS /G /F /AHx ID 1080C0F0> EI Q\n",
                );
            }
        }
        ContentOpSpec::OptionalContentBlock { hidden } => {
            let oc = if hidden { "/OC2" } else { "/OC1" };
            let _ = writeln!(out, "/OC {oc} BDC 5 5 20 20 re f EMC");
        }
    }
}

fn emit_color_op(out: &mut String, stroke: bool, space: ColorSpaceOp) {
    let (cs, sc) = if stroke { ("CS", "SCN") } else { ("cs", "scn") };
    let u = |v: u8| f64::from(v) / 255.0;
    match space {
        ColorSpaceOp::DeviceGray(g) => {
            let op = if stroke { "G" } else { "g" };
            let _ = writeln!(out, "{:.3} {op}", u(g));
        }
        ColorSpaceOp::DeviceRgb(r, g, b) => {
            let op = if stroke { "RG" } else { "rg" };
            let _ = writeln!(out, "{:.3} {:.3} {:.3} {op}", u(r), u(g), u(b));
        }
        ColorSpaceOp::DeviceCmyk(c, m, y, k) => {
            let op = if stroke { "K" } else { "k" };
            let _ = writeln!(out, "{:.3} {:.3} {:.3} {:.3} {op}", u(c), u(m), u(y), u(k));
        }
        ColorSpaceOp::Lab(l, a, b) => {
            let _ = writeln!(out, "/CSLab {cs} {:.1} {:.1} {:.1} {sc}", u(l) * 100.0, f64::from(a) - 128.0, f64::from(b) - 128.0);
        }
        ColorSpaceOp::CalRgb(r, g, b) => {
            let _ = writeln!(out, "/CSCal {cs} {:.3} {:.3} {:.3} {sc}", u(r), u(g), u(b));
        }
        ColorSpaceOp::Indexed(idx) => {
            let _ = writeln!(out, "/CSIdx {cs} {} {sc}", idx % 4);
        }
        ColorSpaceOp::IccRgb(r, g, b) => {
            let _ = writeln!(out, "/CSIcc {cs} {:.3} {:.3} {:.3} {sc}", u(r), u(g), u(b));
        }
        ColorSpaceOp::Separation(t) => {
            let _ = writeln!(out, "/CSSep {cs} {:.3} {sc}", u(t));
        }
        ColorSpaceOp::SeparationAll(t) => {
            let _ = writeln!(out, "/CSAll {cs} {:.3} {sc}", u(t));
        }
        ColorSpaceOp::DeviceN(a, b) => {
            let _ = writeln!(out, "/CSDevN {cs} {:.3} {:.3} {sc}", u(a), u(b));
        }
        ColorSpaceOp::ColoredPattern => {
            let _ = writeln!(out, "/Pattern {cs} /P1 {sc}");
        }
        ColorSpaceOp::UncoloredPattern(r, g, b) => {
            let _ = writeln!(out, "/CSPatUncol {cs} {:.3} {:.3} {:.3} /P2 {sc}", u(r), u(g), u(b));
        }
    }
}

fn add_icc_and_patterns(
    builder: &mut PdfBuilder,
    icc_obj: u32,
    pat_col: u32,
    pat_uncol: u32,
    enc: Option<&exprim::security::StandardHandler>,
) {
    let srgb = exprim::cmm::builtin("srgb").unwrap_or_default();
    let mut icc_data = zlib_encode(&srgb);
    encrypt_if(enc, icc_obj, &mut icc_data);
    builder.add_stream(icc_obj, "/N 3/Filter/FlateDecode", &icc_data);

    let mut p1 = b"0.8 0.2 0.2 rg 0 0 6 6 re f".to_vec();
    encrypt_if(enc, pat_col, &mut p1);
    builder.add_stream(
        pat_col,
        "/Type/Pattern/PatternType 1/PaintType 1/TilingType 1\
         /BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>",
        &p1,
    );

    let mut p2 = b"0 0 5 5 re f".to_vec();
    encrypt_if(enc, pat_uncol, &mut p2);
    builder.add_stream(
        pat_uncol,
        "/Type/Pattern/PatternType 1/PaintType 2/TilingType 1\
         /BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>",
        &p2,
    );
}

fn add_shadings(
    builder: &mut PdfBuilder,
    sh1: u32,
    sh2: u32,
    sh3: u32,
    enc: Option<&exprim::security::StandardHandler>,
) {
    // Type 2 Axial with Type 3 stitching function.
    builder.add_object(
        sh1,
        "<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 100 100]/Extend[true true]\
         /Function<</FunctionType 3/Domain[0 1]/Bounds[0.5]/Encode[0 1 0 1]\
           /Functions[\
             <</FunctionType 2/Domain[0 1]/C0[1 0 0]/C1[0 1 0]/N 1>>\
             <</FunctionType 2/Domain[0 1]/C0[0 1 0]/C1[0 0 1]/N 1>>\
           ]>>>>",
    );
    // Type 3 Radial with Type 2 exponential function.
    builder.add_object(
        sh2,
        "<</ShadingType 3/ColorSpace/DeviceCMYK/Coords[50 50 5 50 50 50]/Extend[true true]\
         /Function<</FunctionType 2/Domain[0 1]/C0[1 0 0 0]/C1[0 1 1 0]/N 1>>>>",
    );
    // Type 4 Free-Form Gouraud triangle (3 vertices, flag=0, 8-bit coords/components).
    let mut mesh = vec![
        0, 10, 10, 255, 0, 0, // v0
        0, 200, 10, 0, 255, 0, // v1
        0, 100, 200, 0, 0, 255, // v2
    ];
    encrypt_if(enc, sh3, &mut mesh);
    builder.add_stream(
        sh3,
        "/ShadingType 4/ColorSpace/DeviceRGB/BitsPerCoordinate 8\
         /BitsPerComponent 8/BitsPerFlag 8/Decode[0 120 0 120 0 1 0 1 0 1]",
        &mesh,
    );
}

fn build_encryption(
    spec: EncryptionSpec,
    builder: &mut PdfBuilder,
    enc_obj: u32,
) -> (Option<exprim::security::StandardHandler>, Option<String>, String) {
    match spec {
        EncryptionSpec::None => (None, None, String::new()),
        EncryptionSpec::Rc4EmptyPassword | EncryptionSpec::Rc4SecretPassword => {
            let pwd = if matches!(spec, EncryptionSpec::Rc4SecretPassword) {
                "secret"
            } else {
                ""
            };
            let mut enc = exprim::security::EncryptDict {
                v: 2,
                r: 3,
                o: b"fuzz-owner-pad-32bytes-012345678".to_vec(),
                u: vec![],
                ue: vec![],
                oe: vec![],
                p: -44,
                perms: vec![],
                key_bytes: 16,
                encrypt_metadata: true,
                cipher: exprim::security::Cipher::Rc4,
                file_id: vec![0x01, 0x02, 0x03, 0x04],
            };
            let u = exprim::security::StandardHandler::compute_user_entry(&enc, pwd);
            enc.u = u.clone();
            let u_hex: String = u.iter().map(|b| format!("{b:02x}")).collect();
            let o_hex: String = enc.o.iter().map(|b| format!("{b:02x}")).collect();
            builder.add_object(
                enc_obj,
                &format!(
                    "<</Filter/Standard/V 2/R 3/Length 128/P -44/O<{o_hex}>/U<{u_hex}>>>"
                ),
            );
            let handler = exprim::security::StandardHandler::with_password(&enc, pwd).map(|(h, _)| h);
            let pass_opt = (!pwd.is_empty()).then(|| pwd.to_owned());
            (
                handler,
                pass_opt,
                format!("/Encrypt {enc_obj} 0 R/ID[<01020304><05060708>]"),
            )
        }
        EncryptionSpec::Aes256Declined => {
            builder.add_object(
                enc_obj,
                "<</Filter/Standard/V 5/R 6/Length 256/P -44\
                 /CF<</StdCF<</CFM/AESV3>>>>/StmF/StdCF/StrF/StdCF/O(o)/U(u)>>",
            );
            (None, None, format!("/Encrypt {enc_obj} 0 R/ID[<01><02>]"))
        }
    }
}

fn encrypt_if(handler: Option<&exprim::security::StandardHandler>, obj: u32, buf: &mut Vec<u8>) {
    if let Some(h) = handler {
        h.decrypt(obj, 0, buf);
    }
}

fn finish_revision(builder: &mut PdfBuilder, mode: XrefMode, xref_obj: u32, trailer_extra: &str) {
    match mode {
        XrefMode::Classic => builder.finish_classic_xref(trailer_extra),
        XrefMode::XrefStream | XrefMode::WithObjectStream => {
            builder.finish_xref_stream(xref_obj, trailer_extra)
        }
        XrefMode::Hybrid => builder.finish_hybrid_revision(xref_obj, trailer_extra),
    }
}

fn apply_corruption(bytes: &mut Vec<u8>, corruption: CorruptionSpec) {
    match corruption {
        CorruptionSpec::None
        | CorruptionSpec::LyingLength(_)
        | CorruptionSpec::CorruptImageCodec
        | CorruptionSpec::CorruptFormStream
        | CorruptionSpec::MalformedContentTail => {}
        CorruptionSpec::TruncatePercent(pct) => {
            let keep = (bytes.len() * usize::from(pct.clamp(5, 95))) / 100;
            bytes.truncate(keep.max(8));
        }
        CorruptionSpec::CorruptStartXref => {
            if let Some(pos) = bytes.windows(9).rposition(|w| w == b"startxref") {
                bytes.truncate(pos);
                bytes.extend_from_slice(b"startxref\n99999999\n%%EOF\n");
            }
        }
    }
}

/// Targeted stress-case generator for resource-limit and accounting edge cases.
#[derive(Debug, Clone, Arbitrary)]
pub struct StressSpec {
    pub kind: StressKind,
    pub repeats: u8,
    pub pages: u8,
    pub image_side: u8,
    pub form_pad_kb: u8,
    pub seed: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
pub enum StressKind {
    RepeatedForm,
    RepeatedRawImage,
    RepeatedJpegImage,
    SharedJbig2Pages,
    Jp2HighAspect,
    DeepTransparencyGroups,
}

impl StressSpec {
    /// Materialize a bounded stress PDF targeting resource-accounting regressions.
    pub fn serialize(&self) -> GeneratedPdf {
        match self.kind {
            StressKind::RepeatedForm => self.build_repeated_form(),
            StressKind::RepeatedRawImage => self.build_repeated_image(ImageCodecSpec::FlateRgb8),
            StressKind::RepeatedJpegImage => self.build_repeated_image(ImageCodecSpec::JpegRgb),
            StressKind::SharedJbig2Pages => self.build_shared_jbig2(),
            StressKind::Jp2HighAspect => self.build_jp2_high_aspect(),
            StressKind::DeepTransparencyGroups => self.build_deep_groups(),
        }
    }

    fn build_repeated_form(&self) -> GeneratedPdf {
        let draws = usize::from(self.repeats % 48) + 16;
        let pad_bytes = (usize::from(self.form_pad_kb % 24) + 8) * 1024;
        let mut form_body = vec![b'%'; pad_bytes];
        form_body.extend_from_slice(b"\n0 0 0 1 k 1 1 8 8 re f\n");
        let content: String = (0..draws)
            .map(|i| format!("q 1 0 0 1 {} {} cm /Fm0 Do Q\n", (i * 2) % 90, (i * 3) % 90))
            .collect();
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        pdf.add_object(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>");
        pdf.add_object(
            3,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 120 120]\
             /Resources<</XObject<</Fm0 5 0 R>>>>/Contents 4 0 R>>",
        );
        pdf.add_stream(4, "/Filter/FlateDecode", &zlib_encode(content.as_bytes()));
        pdf.add_stream(
            5,
            "/Type/XObject/Subtype/Form/BBox[0 0 12 12]/Filter/FlateDecode",
            &zlib_encode(&form_body),
        );
        pdf.finish_classic_xref("/Root 1 0 R");
        GeneratedPdf {
            bytes: pdf.into_bytes(),
            password: None,
            expect_valid: true,
            repeat_image_draws: 0,
            repeat_form_draws: draws,
            shared_jbig2_globals: false,
            page_count: 1,
        }
    }

    fn build_repeated_image(&self, codec: ImageCodecSpec) -> GeneratedPdf {
        let draws = usize::from(self.repeats % 48) + 16;
        let side = 32 + u16::from(self.image_side % 64);
        let img = build_image(codec, side, side, self.seed, None);
        let content: String = (0..draws)
            .map(|i| format!("q 24 0 0 24 {} {} cm /Im0 Do Q\n", (i * 3) % 90, (i * 2) % 90))
            .collect();
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        pdf.add_object(2, "<</Type/Pages/Kids[3 0 R 6 0 R]/Count 2>>");
        pdf.add_object(
            3,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 120 120]\
             /Resources<</XObject<</Im0 5 0 R>>>>/Contents 4 0 R>>",
        );
        pdf.add_stream(4, "/Filter/FlateDecode", &zlib_encode(content.as_bytes()));
        pdf.add_stream(5, &img.dict, &img.data);
        pdf.add_object(
            6,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 120 120]/Contents 7 0 R>>",
        );
        pdf.add_stream(7, "", b"0 0 0 1 k 5 5 30 30 re f");
        pdf.finish_classic_xref("/Root 1 0 R");
        GeneratedPdf {
            bytes: pdf.into_bytes(),
            password: None,
            expect_valid: true,
            repeat_image_draws: draws,
            repeat_form_draws: 0,
            shared_jbig2_globals: false,
            page_count: 2,
        }
    }

    fn build_shared_jbig2(&self) -> GeneratedPdf {
        let page_count = u32::from(self.pages % 3) + 2;
        let side = 16 + u16::from(self.image_side % 32);
        let img = build_image(ImageCodecSpec::Jbig2WithGlobals, side, side, self.seed, Some(8));
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        let mut kids = String::new();
        for p in 0..page_count {
            let p_obj = 10 + p * 2;
            let c_obj = 11 + p * 2;
            let _ = write!(kids, "{p_obj} 0 R ");
            pdf.add_object(
                p_obj,
                &format!(
                    "<</Type/Page/Parent 2 0 R/MediaBox[0 0 64 64]\
                     /Resources<</XObject<</Im0 7 0 R>>>>/Contents {c_obj} 0 R>>"
                ),
            );
            pdf.add_stream(c_obj, "", b"q 64 0 0 64 0 0 cm /Im0 Do Q");
        }
        pdf.add_object(2, &format!("<</Type/Pages/Kids[{kids}]/Count {page_count}>>"));
        pdf.add_stream(7, &img.dict, &img.data);
        if let Some(g) = img.globals {
            pdf.add_stream(8, "", &g);
        }
        pdf.finish_classic_xref("/Root 1 0 R");
        GeneratedPdf {
            bytes: pdf.into_bytes(),
            password: None,
            expect_valid: true,
            repeat_image_draws: 1,
            repeat_form_draws: 0,
            shared_jbig2_globals: true,
            page_count,
        }
    }

    fn build_jp2_high_aspect(&self) -> GeneratedPdf {
        let wide = self.seed & 1 == 0;
        let (w, h) = if wide { (96, 8) } else { (8, 96) };
        let img = build_image(ImageCodecSpec::Jp2RgbLossy, w, h, self.seed, None);
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        pdf.add_object(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>");
        pdf.add_object(
            3,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 120 120]\
             /Resources<</XObject<</Im0 5 0 R>>>>/Contents 4 0 R>>",
        );
        pdf.add_stream(4, "", b"q 100 0 0 100 10 10 cm /Im0 Do Q");
        pdf.add_stream(5, &img.dict, &img.data);
        pdf.finish_classic_xref("/Root 1 0 R");
        GeneratedPdf {
            bytes: pdf.into_bytes(),
            password: None,
            expect_valid: true,
            repeat_image_draws: 1,
            repeat_form_draws: 0,
            shared_jbig2_globals: false,
            page_count: 1,
        }
    }

    fn build_deep_groups(&self) -> GeneratedPdf {
        let depth = u32::from(self.repeats % 5) + 2;
        let mut pdf = PdfBuilder::new();
        pdf.add_object(1, "<</Type/Catalog/Pages 2 0 R>>");
        pdf.add_object(2, "<</Type/Pages/Kids[3 0 R]/Count 1>>");
        pdf.add_object(
            3,
            "<</Type/Page/Parent 2 0 R/MediaBox[0 0 120 120]\
             /Resources<</XObject<</Fm0 10 0 R>>/ExtGState<</GS0 5 0 R>>>>/Contents 4 0 R>>",
        );
        pdf.add_stream(4, "", b"/GS0 gs /Fm0 Do");
        pdf.add_object(5, "<</Type/ExtGState/ca 0.7/CA 0.7/BM/Multiply>>");
        for i in 0..depth {
            let obj = 10 + i;
            let body = if i + 1 < depth {
                format!("/GS0 gs /Fm{} Do 0.2 0.6 0.4 rg {} {} 20 20 re f", i + 1, i * 6, i * 6)
            } else {
                "0.8 0.2 0.2 rg 10 10 50 50 re f".to_owned()
            };
            let res = if i + 1 < depth {
                format!("/Resources<</XObject<</Fm{} {} 0 R>>/ExtGState<</GS0 5 0 R>>>>", i + 1, obj + 1)
            } else {
                String::new()
            };
            pdf.add_stream(
                obj,
                &format!(
                    "/Type/XObject/Subtype/Form/BBox[0 0 100 100]\
                     /Group<</S/Transparency/I true/K false/CS/DeviceRGB>>{res}"
                ),
                body.as_bytes(),
            );
        }
        pdf.finish_classic_xref("/Root 1 0 R");
        GeneratedPdf {
            bytes: pdf.into_bytes(),
            password: None,
            expect_valid: true,
            repeat_image_draws: 0,
            repeat_form_draws: depth as usize,
            shared_jbig2_globals: false,
            page_count: 1,
        }
    }
}
