//! JBIG2 Halftone Region Encoder
//!
//! Implements halftone encoding with:
//! - Axis-aligned (`M×M`) clustered-dot screens with symmetric 45° diamond tie-breaking,
//! - `8×8` 45° dual-dot supercell screen (`M=8, N=65, HBPP=7`),
//! - Rotated integer-lattice screens (`HRX, HRY`, `HCOMBOP=OR`, `HENABLESKIP=1`),
//! - Direct `Gray8` intake with `ToneCurve` (`LinearInk`, `SrgbLuminance`, `Gamma`)
//!   and no unconditional 3×3 blur on grayscale inputs,
//! - Ostromoukhov variable-coefficient error diffusion with gradient damping,
//! - Hybrid tone-ramp + free-slot HVS edge/VQ pattern dictionary with Gray-code TSP ordering,
//! - Sparse `XOR`/`OR` edge-overlay bitmap construction helper (T.88 §8.2).

use std::collections::HashMap;

use crate::jbig2arith::Jbig2ArithCoder;
use crate::jbig2shared::usize_to_u32;
use crate::jbig2structs::{
    FileHeader, GenericRegionParams, HalftoneParams, Jbig2Config, PageInfo,
    PatternDictionaryParams, Segment, SegmentType,
};
use crate::jbig2sym::BitImage;
use crate::shared::bitmap::Polarity;
use crate::{Jbig2EncodeResult, Jbig2Error, trace};
use anyhow::{Result, anyhow};
use fax::encoder::Encoder as FaxEncoder;
use fax::{Color as FaxColor, VecWriter as FaxVecWriter};
use ndarray::Array2;

/// Tone-mapping curve applied to 8-bit grayscale inputs before halftone quantization.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum ToneCurve {
    /// Linear ink coverage (no gamma/EOTF adjustment).
    #[default]
    LinearInk,
    /// IEC 61966-2-1 sRGB luminance converted to linear light before ink inversion.
    SrgbLuminance,
    /// Power-law gamma response (`lum^gamma`) before ink inversion.
    Gamma(f32),
}

impl ToneCurve {
    /// Convert an 8-bit grayscale sample to linear ink coverage in `[0.0, 1.0]`
    /// (`0.0` = white paper, `1.0` = solid black ink).
    #[inline]
    pub fn map_byte_to_ink(self, value: u8, polarity: Polarity) -> f32 {
        let v = value as f32 / 255.0;
        let lum = match polarity {
            Polarity::ZeroIsBlack => v,
            Polarity::OneIsBlack => 1.0 - v,
        };
        let linear_lum = match self {
            ToneCurve::LinearInk => lum,
            ToneCurve::SrgbLuminance => srgb_to_linear(lum),
            ToneCurve::Gamma(gamma) => {
                let g = if gamma.is_finite() {
                    gamma.clamp(0.05, 10.0)
                } else {
                    1.0
                };
                lum.powf(g)
            }
        };
        (1.0 - linear_lum).clamp(0.0, 1.0)
    }
}

#[inline]
fn srgb_to_linear(u: f32) -> f32 {
    if u <= 0.04045 {
        u / 12.92
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    }
}

/// Halftone screen geometry and dot growth topology.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HalftoneScreen {
    /// Axis-aligned `M×M` grid with symmetric diamond-ordered dot growth.
    #[default]
    AxisAligned,
    /// `M×M` 45° dual-dot supercell (two 45°-offset dot centers meeting at 50% checkerboard).
    DualDot45,
    /// Integer-lattice rotated screen using `(HRX, HRY)` in 8.8 fixed point,
    /// `HCOMBOP = OR`, and optional `HENABLESKIP`.
    RotatedLattice {
        hrx_q8: u16,
        hry_q8: u16,
        enable_skip: bool,
    },
}

/// Named halftone encoding presets for grayscale imagery.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HalftonePreset {
    /// `4×4` axis-aligned screen with 17 levels (including exact `8/16` midtone).
    #[default]
    Default4x4,
    /// `8×8` 45° dual-dot screen with 65 levels (`HBPP = 7`, exact `32/64` midtone).
    DualDot8x8,
    /// `8×8` 45° dual-dot screen with 65 tone levels + 63 HVS edge VQ slots in `HBPP = 7`.
    EdgeVq8x8,
    /// `45°` rotated integer-lattice `(3, 3)` screen (18-px fundamental domain, `HENABLESKIP = 1`).
    Rotated45,
}

impl HalftonePreset {
    /// Every halftone preset in declaration order.
    pub const ALL: [HalftonePreset; 4] = [
        HalftonePreset::Default4x4,
        HalftonePreset::DualDot8x8,
        HalftonePreset::EdgeVq8x8,
        HalftonePreset::Rotated45,
    ];

    /// Construct [`HalftoneOptions`] preconfigured for this preset.
    pub fn options(self) -> HalftoneOptions {
        let base = HalftoneOptions::new();
        match self {
            HalftonePreset::Default4x4 => base,
            HalftonePreset::DualDot8x8 => base
                .with_grid_size_m(8)
                .with_quant_levels_n(65)
                .with_screen(HalftoneScreen::DualDot45),
            HalftonePreset::EdgeVq8x8 => base
                .with_grid_size_m(8)
                .with_quant_levels_n(65)
                .with_screen(HalftoneScreen::DualDot45)
                .with_edge_vq_slots(63),
            HalftonePreset::Rotated45 => base
                .with_grid_size_m(4)
                .with_quant_levels_n(19)
                .with_screen(HalftoneScreen::RotatedLattice {
                    hrx_q8: 3 << 8,
                    hry_q8: 3 << 8,
                    enable_skip: true,
                }),
        }
    }

    /// Stable snake_case name for CLI and binding configuration.
    pub fn name(self) -> &'static str {
        match self {
            HalftonePreset::Default4x4 => "default_4x4",
            HalftonePreset::DualDot8x8 => "dual_dot_8x8",
            HalftonePreset::EdgeVq8x8 => "edge_vq_8x8",
            HalftonePreset::Rotated45 => "rotated_45",
        }
    }

    /// Look up a preset by its [`name`](Self::name).
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }
}

/// Configuration for direct grayscale halftone encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalftoneOptions {
    pub grid_size_m: u32,
    pub quant_levels_n: u32,
    pub screen: HalftoneScreen,
    pub tone_curve: ToneCurve,
    pub polarity: Polarity,
    pub edge_vq_slots: usize,
    pub edge_overlay: bool,
    pub sharpening_l: f32,
    pub template: u8,
    pub lossless: bool,
    pub gray_mmr: bool,
    pub dict_mmr: bool,
    pub dpi: u32,
    pub canonical_arithmetic_termination: bool,
}

impl Default for HalftoneOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl HalftoneOptions {
    /// Default `4×4` options (`N=17` exact midtone, `Polarity::ZeroIsBlack` for `Gray8`).
    pub fn new() -> Self {
        Self {
            grid_size_m: 4,
            quant_levels_n: 17,
            screen: HalftoneScreen::AxisAligned,
            tone_curve: ToneCurve::LinearInk,
            polarity: Polarity::ZeroIsBlack,
            edge_vq_slots: 0,
            edge_overlay: false,
            sharpening_l: 0.0,
            template: 0,
            lossless: false,
            gray_mmr: false,
            dict_mmr: true,
            dpi: 300,
            canonical_arithmetic_termination: true,
        }
    }

    /// Build options from a named [`HalftonePreset`].
    pub fn from_preset(preset: HalftonePreset) -> Self {
        preset.options()
    }

    pub fn with_grid_size_m(mut self, grid_size_m: u32) -> Self {
        self.grid_size_m = grid_size_m;
        self
    }

    pub fn with_quant_levels_n(mut self, quant_levels_n: u32) -> Self {
        self.quant_levels_n = quant_levels_n;
        self
    }

    pub fn with_screen(mut self, screen: HalftoneScreen) -> Self {
        self.screen = screen;
        self
    }

    pub fn with_tone_curve(mut self, tone_curve: ToneCurve) -> Self {
        self.tone_curve = tone_curve;
        self
    }

    pub fn with_polarity(mut self, polarity: Polarity) -> Self {
        self.polarity = polarity;
        self
    }

    pub fn with_edge_vq_slots(mut self, edge_vq_slots: usize) -> Self {
        self.edge_vq_slots = edge_vq_slots;
        self
    }

    pub fn with_edge_overlay(mut self, edge_overlay: bool) -> Self {
        self.edge_overlay = edge_overlay;
        self
    }

    pub fn with_sharpening_l(mut self, sharpening_l: f32) -> Self {
        self.sharpening_l = sharpening_l;
        self
    }

    pub fn with_template(mut self, template: u8) -> Self {
        self.template = template;
        self
    }

    pub fn with_lossless(mut self, lossless: bool) -> Self {
        self.lossless = lossless;
        self
    }

    pub fn with_gray_mmr(mut self, gray_mmr: bool) -> Self {
        self.gray_mmr = gray_mmr;
        self
    }

    pub fn with_dict_mmr(mut self, dict_mmr: bool) -> Self {
        self.dict_mmr = dict_mmr;
        self
    }

    pub fn with_dpi(mut self, dpi: u32) -> Self {
        self.dpi = dpi;
        self
    }

    pub fn with_canonical_arithmetic_termination(mut self, canonical: bool) -> Self {
        self.canonical_arithmetic_termination = canonical;
        self
    }

    /// Validate all fields before encoding.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if self.quant_levels_n < 2 || self.quant_levels_n > 256 {
            return Err(format!(
                "quant_levels_n must be between 2 and 256, got {}",
                self.quant_levels_n
            ));
        }
        if self.template > 3 {
            return Err(format!("halftone template must be 0..=3, got {}", self.template));
        }
        if !self.sharpening_l.is_finite() {
            return Err("sharpening_l must be finite".to_string());
        }
        match self.screen {
            HalftoneScreen::RotatedLattice { hrx_q8, hry_q8, .. } => {
                if hrx_q8 == 0 && hry_q8 == 0 {
                    return Err("rotated lattice vector (HRX, HRY) must be non-zero".to_string());
                }
            }
            HalftoneScreen::AxisAligned | HalftoneScreen::DualDot45 => {
                if self.grid_size_m == 0 || self.grid_size_m > 64 {
                    return Err(format!(
                        "grid_size_m must be between 1 and 64, got {}",
                        self.grid_size_m
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Sparse edge-refinement overlay bitmap for compound T.88 §8.2 halftone pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HalftoneEdgeOverlay {
    pub bitmap: BitImage,
    /// Combination operator (`2` = XOR, `0` = OR).
    pub comb_operator: u8,
}

/// Segment payloads produced by encoding a single 8-bit grayscale halftone page.
#[derive(Clone, Debug)]
pub struct EncodedHalftonePage {
    pub pattern_dict_payload: Vec<u8>,
    pub halftone_region_payload: Vec<u8>,
    pub halftone_seg_type: SegmentType,
    pub edge_overlay: Option<HalftoneEdgeOverlay>,
}

/// Main entry point for encoding a halftone region from a bilevel image.
pub fn encode_halftone_region(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    pattern_dict_segment_number: u32,
    halftone_segment_number: u32,
    page_number: Option<u32>,
) -> Result<(Segment, Segment)> {
    let ht_config = &config.halftone;
    if ht_config.grid_size_m == 0 {
        return Err(anyhow!("halftone grid_size_m must be > 0"));
    }

    trace!("Halftone: Preparing grayscale source...");
    let filtered_image = prefilter(image);

    trace!("Halftone: Decimating with M={}...", ht_config.grid_size_m);
    let decimated_image = decimate(&filtered_image, ht_config.grid_size_m as usize);

    trace!(
        "Halftone: Quantizing with N={} and L={}...",
        ht_config.quant_levels_n, ht_config.sharpening_l
    );
    let quantized_gray_image = quantize_with_error_diffusion(
        &decimated_image,
        ht_config.quant_levels_n,
        ht_config.sharpening_l,
        ht_config.grid_size_m,
    );

    trace!("Halftone: Generating pattern dictionary...");
    let pattern_dictionary = generate_pattern_dictionary(
        ht_config.grid_size_m as usize,
        ht_config.quant_levels_n as usize,
        HalftoneScreen::AxisAligned,
    )?;

    let dict_template = if ht_config.dict_mmr {
        0
    } else {
        ht_config.template
    };
    let dict_payload = encode_pattern_dictionary_payload(
        &pattern_dictionary,
        dict_template,
        ht_config.dict_mmr,
        config.canonical_arithmetic_termination,
    )?;

    let effective_template = if ht_config.gray_mmr {
        0
    } else {
        ht_config.template
    };
    let gray_image_payload = if ht_config.gray_mmr {
        encode_grayscale_image_mmr(&quantized_gray_image, pattern_dictionary.len())?
    } else {
        encode_grayscale_image_annex_c(
            &quantized_gray_image,
            effective_template,
            pattern_dictionary.len(),
            None,
            config.canonical_arithmetic_termination,
        )?
    };

    let ht_params = HalftoneParams {
        width: region_params.width,
        height: region_params.height,
        x: region_params.x,
        y: region_params.y,
        region_comb_operator: region_params.comb_operator,
        mmr: ht_config.gray_mmr,
        skip_enabled: false,
        halftone_comb_operator: 0,
        default_pixel: false,
        grid_width: quantized_gray_image.ncols() as u32,
        grid_height: quantized_gray_image.nrows() as u32,
        grid_x: 0,
        grid_y: 0,
        grid_vector_x: ht_config.grid_size_m as u16 * 256,
        grid_vector_y: 0,
        template: effective_template,
        ..Default::default()
    };

    let mut halftone_payload = ht_params.to_bytes();
    halftone_payload.extend(gray_image_payload);

    let pattern_dict_segment = Segment {
        number: pattern_dict_segment_number,
        seg_type: SegmentType::PatternDictionary,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: if page_number.is_some() { 0 } else { 2 },
        referred_to: Vec::new(),
        page: page_number,
        payload: dict_payload,
    };

    let halftone_seg_type = if ht_config.lossless {
        SegmentType::ImmediateLosslessHalftoneRegion
    } else {
        SegmentType::ImmediateHalftoneRegion
    };

    let halftone_segment = Segment {
        number: halftone_segment_number,
        seg_type: halftone_seg_type,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: if page_number.is_some() { 0 } else { 2 },
        referred_to: vec![pattern_dict_segment_number],
        page: page_number,
        payload: halftone_payload,
    };

    Ok((pattern_dict_segment, halftone_segment))
}

/// Convenience function for encoding a halftone region with automatic segment numbering.
pub fn encode_halftone_region_auto(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<(Segment, Segment)> {
    encode_halftone_region(
        image,
        config,
        region_params,
        base_segment_number,
        base_segment_number + 1,
        page_number,
    )
}

/// Encodes a halftone region into a JBIG2 segment stream containing:
/// 1) Page Information segment
/// 2) Pattern Dictionary segment
/// 3) Halftone Region segment
/// 4) End of Page segment
pub fn encode_halftone_region_stream_auto(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<Vec<u8>> {
    let page_num = page_number.unwrap_or(1);
    let page_info = Segment {
        number: base_segment_number,
        seg_type: SegmentType::PageInformation,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: PageInfo {
            width: region_params.width,
            height: region_params.height,
            xres: config.generic.dpi,
            yres: config.generic.dpi,
            default_pixel: false,
            ..Default::default()
        }
        .to_bytes(),
    };

    let (pattern_dict, halftone_region) = encode_halftone_region(
        image,
        config,
        region_params,
        base_segment_number + 1,
        base_segment_number + 2,
        Some(page_num),
    )?;

    let end_page = Segment {
        number: base_segment_number + 3,
        seg_type: SegmentType::EndOfPage,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: Vec::new(),
    };

    let mut stream = Vec::new();
    page_info.write_into(&mut stream)?;
    pattern_dict.write_into(&mut stream)?;
    halftone_region.write_into(&mut stream)?;
    end_page.write_into(&mut stream)?;
    Ok(stream)
}

/// Encodes a single-page JBIG2 fragment suitable for PDF embedding.
pub fn encode_halftone_pdf_fragment_auto(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<Vec<u8>> {
    let page_num = page_number.unwrap_or(1);
    let page_info = Segment {
        number: base_segment_number,
        seg_type: SegmentType::PageInformation,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: PageInfo {
            width: region_params.width,
            height: region_params.height,
            xres: config.generic.dpi,
            yres: config.generic.dpi,
            default_pixel: false,
            ..Default::default()
        }
        .to_bytes(),
    };

    let (pattern_dict, halftone_region) = encode_halftone_region(
        image,
        config,
        region_params,
        base_segment_number + 1,
        base_segment_number + 2,
        Some(page_num),
    )?;

    let mut stream = Vec::new();
    page_info.write_into(&mut stream)?;
    pattern_dict.write_into(&mut stream)?;
    halftone_region.write_into(&mut stream)?;
    Ok(stream)
}

/// Encodes halftone data as a PDF-style split stream:
/// global pattern dictionary plus page-local page info and halftone region.
pub fn encode_halftone_pdf_split_auto(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let page_num = page_number.unwrap_or(1);
    let page_info = Segment {
        number: base_segment_number + 1,
        seg_type: SegmentType::PageInformation,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: PageInfo {
            width: region_params.width,
            height: region_params.height,
            xres: config.generic.dpi,
            yres: config.generic.dpi,
            default_pixel: false,
            ..Default::default()
        }
        .to_bytes(),
    };

    let (pattern_dict, halftone_region) = encode_halftone_region(
        image,
        config,
        region_params,
        base_segment_number,
        base_segment_number + 2,
        Some(page_num),
    )?;

    let mut globals = Vec::new();
    let mut dict_segment = pattern_dict;
    dict_segment.page = None;
    dict_segment.page_association_type = 2;
    dict_segment.write_into(&mut globals)?;

    let mut page_stream = Vec::new();
    page_info.write_into(&mut page_stream)?;
    halftone_region.write_into(&mut page_stream)?;

    Ok((globals, page_stream))
}

fn ink_from_gray8_buffer(
    width: u32,
    height: u32,
    gray: &[u8],
    stride: usize,
    curve: ToneCurve,
    polarity: Polarity,
) -> Result<Array2<f32>> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 {
        return Err(anyhow!("grayscale halftone dimensions must be non-zero"));
    }
    if stride < w {
        return Err(anyhow!(
            "grayscale stride {} is smaller than width {}",
            stride,
            w
        ));
    }
    let required = stride
        .checked_mul(h - 1)
        .and_then(|s| s.checked_add(w))
        .ok_or_else(|| anyhow!("grayscale buffer dimensions overflow"))?;
    if gray.len() < required {
        return Err(anyhow!(
            "grayscale buffer size mismatch: got {}, expected at least {}",
            gray.len(),
            required
        ));
    }

    let mut src = Array2::<f32>::zeros((h, w));
    for y in 0..h {
        let row = &gray[y * stride..y * stride + w];
        for (x, &byte) in row.iter().enumerate() {
            src[[y, x]] = curve.map_byte_to_ink(byte, polarity);
        }
    }
    Ok(src)
}

fn quantized_from_grayscale_input(
    gray: &[u8],
    width: u32,
    height: u32,
    config: &Jbig2Config,
) -> Result<Array2<u8>> {
    let ht_config = &config.halftone;
    if ht_config.grid_size_m == 0 {
        return Err(anyhow!("halftone grid_size_m must be > 0"));
    }

    // Preserve legacy `0 = no ink, 255 = full ink` contract without the
    // unconditional 3x3 pre-blur that previously degraded sharp edges.
    let src = ink_from_gray8_buffer(
        width,
        height,
        gray,
        width as usize,
        ToneCurve::LinearInk,
        Polarity::OneIsBlack,
    )?;

    let decimated = decimate(&src, ht_config.grid_size_m as usize);
    Ok(quantize_with_error_diffusion(
        &decimated,
        ht_config.quant_levels_n,
        ht_config.sharpening_l,
        ht_config.grid_size_m,
    ))
}

pub fn encode_halftone_pdf_split_auto_from_grayscale(
    gray: &[u8],
    width: u32,
    height: u32,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let quantized = quantized_from_grayscale_input(gray, width, height, config)?;
    let ht_config = &config.halftone;

    let pattern_dictionary = generate_pattern_dictionary(
        ht_config.grid_size_m as usize,
        ht_config.quant_levels_n as usize,
        HalftoneScreen::AxisAligned,
    )?;
    let dict_template = if ht_config.dict_mmr {
        0
    } else {
        ht_config.template
    };
    let dict_payload = encode_pattern_dictionary_payload(
        &pattern_dictionary,
        dict_template,
        ht_config.dict_mmr,
        config.canonical_arithmetic_termination,
    )?;

    let effective_template = if ht_config.gray_mmr {
        0
    } else {
        ht_config.template
    };
    let gray_image_payload = if ht_config.gray_mmr {
        encode_grayscale_image_mmr(&quantized, pattern_dictionary.len())?
    } else {
        encode_grayscale_image_annex_c(
            &quantized,
            effective_template,
            pattern_dictionary.len(),
            None,
            config.canonical_arithmetic_termination,
        )?
    };

    let page_num = page_number.unwrap_or(1);
    let page_info = Segment {
        number: base_segment_number + 1,
        seg_type: SegmentType::PageInformation,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: PageInfo {
            width: region_params.width,
            height: region_params.height,
            xres: config.generic.dpi,
            yres: config.generic.dpi,
            default_pixel: false,
            ..Default::default()
        }
        .to_bytes(),
    };

    let ht_params = HalftoneParams {
        width: region_params.width,
        height: region_params.height,
        x: region_params.x,
        y: region_params.y,
        region_comb_operator: region_params.comb_operator,
        mmr: ht_config.gray_mmr,
        skip_enabled: false,
        halftone_comb_operator: 0,
        default_pixel: false,
        grid_width: quantized.ncols() as u32,
        grid_height: quantized.nrows() as u32,
        grid_x: 0,
        grid_y: 0,
        grid_vector_x: ht_config.grid_size_m as u16 * 256,
        grid_vector_y: 0,
        template: effective_template,
        ..Default::default()
    };

    let mut halftone_payload = ht_params.to_bytes();
    halftone_payload.extend(gray_image_payload);

    let pattern_dict = Segment {
        number: base_segment_number,
        seg_type: SegmentType::PatternDictionary,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: Vec::new(),
        page: Some(page_num),
        payload: dict_payload,
    };
    let halftone_region = Segment {
        number: base_segment_number + 2,
        seg_type: if ht_config.lossless {
            SegmentType::ImmediateLosslessHalftoneRegion
        } else {
            SegmentType::ImmediateHalftoneRegion
        },
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![base_segment_number],
        page: Some(page_num),
        payload: halftone_payload,
    };

    let mut globals = Vec::new();
    let mut dict_segment = pattern_dict;
    dict_segment.page = None;
    dict_segment.page_association_type = 2;
    dict_segment.write_into(&mut globals)?;

    let mut page_stream = Vec::new();
    page_info.write_into(&mut page_stream)?;
    halftone_region.write_into(&mut page_stream)?;

    Ok((globals, page_stream))
}

/// Encode an 8-bit grayscale image using [`HalftoneOptions`] into raw JBIG2
/// pattern-dictionary and halftone-region segment payloads plus optional sparse
/// edge overlay.
pub fn encode_halftone_gray8_parts(
    width: u32,
    height: u32,
    gray: &[u8],
    stride: usize,
    options: &HalftoneOptions,
) -> std::result::Result<EncodedHalftonePage, Jbig2Error> {
    options.validate().map_err(Jbig2Error::invalid_config)?;
    let ink = ink_from_gray8_buffer(
        width,
        height,
        gray,
        stride,
        options.tone_curve,
        options.polarity,
    )
    .map_err(Jbig2Error::invalid_input)?;

    build_halftone_gray8_parts(&ink, width, height, options)
        .map_err(|e| Jbig2Error::EncodingFailed { message: e.to_string() })
}

/// Encode an 8-bit grayscale image into a standalone JBIG2 file (`pdf_mode = false`)
/// or PDF split streams (`pdf_mode = true`).
pub fn encode_halftone_gray8(
    width: u32,
    height: u32,
    gray: &[u8],
    stride: usize,
    options: &HalftoneOptions,
    pdf_mode: bool,
) -> std::result::Result<Jbig2EncodeResult, Jbig2Error> {
    let parts = encode_halftone_gray8_parts(width, height, gray, stride, options)?;
    serialize_halftone_page(&parts, width, height, options, pdf_mode)
        .map_err(|e| Jbig2Error::EncodingFailed { message: e.to_string() })
}

/// Reconstruct the bilevel preview bitmap for an 8-bit grayscale image under
/// [`HalftoneOptions`].
pub fn halftone_gray8_preview(
    width: u32,
    height: u32,
    gray: &[u8],
    stride: usize,
    options: &HalftoneOptions,
) -> std::result::Result<BitImage, Jbig2Error> {
    options.validate().map_err(Jbig2Error::invalid_config)?;
    let ink = ink_from_gray8_buffer(
        width,
        height,
        gray,
        stride,
        options.tone_curve,
        options.polarity,
    )
    .map_err(Jbig2Error::invalid_input)?;

    build_halftone_preview_from_ink(&ink, width, height, options)
        .map_err(|e| Jbig2Error::EncodingFailed { message: e.to_string() })
}

struct PreparedHalftoneGrid {
    patterns: Vec<BitImage>,
    quantized: Array2<u8>,
    grid_x_q8: i32,
    grid_y_q8: i32,
    hrx_q8: u16,
    hry_q8: u16,
    skip_bitmap: Option<BitImage>,
}

fn prepare_halftone_grid_from_ink(
    ink: &Array2<f32>,
    width: u32,
    height: u32,
    options: &HalftoneOptions,
) -> Result<PreparedHalftoneGrid> {
    match options.screen {
        HalftoneScreen::RotatedLattice {
            hrx_q8,
            hry_q8,
            enable_skip,
        } => prepare_rotated_halftone_grid(ink, width, height, hrx_q8, hry_q8, enable_skip, options),
        HalftoneScreen::AxisAligned | HalftoneScreen::DualDot45 => {
            prepare_axis_halftone_grid(ink, options)
        }
    }
}

fn prepare_axis_halftone_grid(
    ink: &Array2<f32>,
    options: &HalftoneOptions,
) -> Result<PreparedHalftoneGrid> {
    let m = options.grid_size_m as usize;
    let n_tone = options.quant_levels_n as usize;
    let decimated = decimate(ink, m);
    let mut patterns = generate_pattern_dictionary(m, n_tone, options.screen)?;

    let hbpp_tone = bits_per_value(n_tone);
    let max_codes = 1usize << hbpp_tone;
    let free_slots = max_codes.saturating_sub(n_tone).min(options.edge_vq_slots);

    let quantized = if free_slots > 0 && (2..=8).contains(&m) {
        quantize_hybrid_edge_vq(
            ink,
            &decimated,
            &mut patterns,
            m,
            n_tone,
            free_slots,
            options.sharpening_l,
        )
    } else {
        quantize_with_error_diffusion(
            &decimated,
            options.quant_levels_n,
            options.sharpening_l,
            options.grid_size_m,
        )
    };

    Ok(PreparedHalftoneGrid {
        patterns,
        quantized,
        grid_x_q8: 0,
        grid_y_q8: 0,
        hrx_q8: (options.grid_size_m as u16).saturating_mul(256),
        hry_q8: 0,
        skip_bitmap: None,
    })
}

fn prepare_rotated_halftone_grid(
    ink: &Array2<f32>,
    width: u32,
    height: u32,
    hrx_q8: u16,
    hry_q8: u16,
    enable_skip: bool,
    options: &HalftoneOptions,
) -> Result<PreparedHalftoneGrid> {
    let domain = build_rotated_domain(width, height, hrx_q8, hry_q8)?;
    let n = options.quant_levels_n as usize;
    let patterns = generate_rotated_pattern_dictionary(&domain, n)?;
    let decimated = decimate_rotated(ink, &domain);
    let quantized = quantize_with_populations(
        &decimated,
        &rotated_populations(domain.coords.len(), n),
        domain.coords.len() as f32,
        options.sharpening_l,
    );

    let skip_bitmap = if enable_skip && !options.gray_mmr {
        Some(compute_halftone_skip(
            width,
            height,
            domain.grid_w as u32,
            domain.grid_h as u32,
            domain.grid_x_q8,
            domain.grid_y_q8,
            hrx_q8,
            hry_q8,
            domain.pat_w as u32,
            domain.pat_h as u32,
        )?)
    } else {
        None
    };

    Ok(PreparedHalftoneGrid {
        patterns,
        quantized,
        grid_x_q8: domain.grid_x_q8,
        grid_y_q8: domain.grid_y_q8,
        hrx_q8,
        hry_q8,
        skip_bitmap,
    })
}

fn build_halftone_preview_from_ink(
    ink: &Array2<f32>,
    width: u32,
    height: u32,
    options: &HalftoneOptions,
) -> Result<BitImage> {
    let grid = prepare_halftone_grid_from_ink(ink, width, height, options)?;
    let mut out = render_halftone_bitmap(
        &grid.patterns,
        &grid.quantized,
        width,
        height,
        grid.grid_x_q8,
        grid.grid_y_q8,
        grid.hrx_q8,
        grid.hry_q8,
        0,
    )?;

    if options.edge_overlay
        && let Some(overlay) = build_gray8_edge_overlay(ink, &out, true)?
    {
        apply_overlay_to_bitmap(&mut out, &overlay);
    }
    Ok(out)
}

fn build_halftone_gray8_parts(
    ink: &Array2<f32>,
    width: u32,
    height: u32,
    options: &HalftoneOptions,
) -> Result<EncodedHalftonePage> {
    let grid = prepare_halftone_grid_from_ink(ink, width, height, options)?;

    let dict_template = if options.dict_mmr {
        0
    } else {
        options.template
    };
    let pattern_dict_payload = encode_pattern_dictionary_payload(
        &grid.patterns,
        dict_template,
        options.dict_mmr,
        options.canonical_arithmetic_termination,
    )?;

    let effective_template = if options.gray_mmr {
        0
    } else {
        options.template
    };
    let gray_payload = if options.gray_mmr {
        encode_grayscale_image_mmr(&grid.quantized, grid.patterns.len())?
    } else {
        encode_grayscale_image_annex_c(
            &grid.quantized,
            effective_template,
            grid.patterns.len(),
            grid.skip_bitmap.as_ref(),
            options.canonical_arithmetic_termination,
        )?
    };

    let ht_params = HalftoneParams {
        width,
        height,
        x: 0,
        y: 0,
        region_comb_operator: 0,
        mmr: options.gray_mmr,
        skip_enabled: grid.skip_bitmap.is_some(),
        halftone_comb_operator: 0,
        default_pixel: false,
        grid_width: grid.quantized.ncols() as u32,
        grid_height: grid.quantized.nrows() as u32,
        grid_x: grid.grid_x_q8,
        grid_y: grid.grid_y_q8,
        grid_vector_x: grid.hrx_q8,
        grid_vector_y: grid.hry_q8,
        template: effective_template,
        ..Default::default()
    };

    let mut halftone_region_payload = ht_params.to_bytes();
    halftone_region_payload.extend(gray_payload);

    let edge_overlay = if options.edge_overlay {
        let halftone_bm = render_halftone_bitmap(
            &grid.patterns,
            &grid.quantized,
            width,
            height,
            grid.grid_x_q8,
            grid.grid_y_q8,
            grid.hrx_q8,
            grid.hry_q8,
            0,
        )?;
        build_gray8_edge_overlay(ink, &halftone_bm, true)?
    } else {
        None
    };

    let halftone_seg_type = if options.lossless {
        SegmentType::ImmediateLosslessHalftoneRegion
    } else {
        SegmentType::ImmediateHalftoneRegion
    };

    Ok(EncodedHalftonePage {
        pattern_dict_payload,
        halftone_region_payload,
        halftone_seg_type,
        edge_overlay,
    })
}

fn serialize_halftone_page(
    parts: &EncodedHalftonePage,
    width: u32,
    height: u32,
    options: &HalftoneOptions,
    pdf_mode: bool,
) -> Result<Jbig2EncodeResult> {
    let page_num = 1u32;
    let dict_seg_num = 0u32;
    let page_info_seg_num = 1u32;
    let ht_seg_num = 2u32;

    let page_info = Segment {
        number: page_info_seg_num,
        seg_type: SegmentType::PageInformation,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![],
        page: Some(page_num),
        payload: PageInfo {
            width,
            height,
            xres: options.dpi,
            yres: options.dpi,
            default_pixel: false,
            operator_override: parts.edge_overlay.is_some(),
            ..Default::default()
        }
        .to_bytes(),
    };

    let pattern_dict = Segment {
        number: dict_seg_num,
        seg_type: SegmentType::PatternDictionary,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: if pdf_mode { 2 } else { 0 },
        referred_to: Vec::new(),
        page: if pdf_mode { None } else { Some(page_num) },
        payload: parts.pattern_dict_payload.clone(),
    };

    let halftone_region = Segment {
        number: ht_seg_num,
        seg_type: parts.halftone_seg_type,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: vec![dict_seg_num],
        page: Some(page_num),
        payload: parts.halftone_region_payload.clone(),
    };

    let mut next_seg = 3u32;
    let overlay_seg = match &parts.edge_overlay {
        Some(overlay) => encode_sparse_overlay_segment(
            overlay,
            next_seg,
            page_num,
            options.lossless,
            options.canonical_arithmetic_termination,
        )?,
        None => None,
    };
    if overlay_seg.is_some() {
        next_seg += 1;
    }

    if pdf_mode {
        let mut globals = Vec::new();
        pattern_dict.write_into(&mut globals)?;
        let mut page_stream = Vec::new();
        page_info.write_into(&mut page_stream)?;
        halftone_region.write_into(&mut page_stream)?;
        if let Some(seg) = overlay_seg {
            seg.write_into(&mut page_stream)?;
        }
        return Ok(Jbig2EncodeResult {
            global_data: Some(globals),
            page_data: page_stream,
        });
    }

    let mut document = FileHeader {
        organisation_type: false,
        unknown_n_pages: false,
        n_pages: 1,
    }
    .to_bytes();
    page_info.write_into(&mut document)?;
    pattern_dict.write_into(&mut document)?;
    halftone_region.write_into(&mut document)?;
    if let Some(seg) = overlay_seg {
        seg.write_into(&mut document)?;
    }
    Segment {
        number: next_seg,
        seg_type: SegmentType::EndOfFile,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 2,
        referred_to: vec![],
        page: None,
        payload: Vec::new(),
    }
    .write_into(&mut document)?;

    Ok(Jbig2EncodeResult {
        global_data: None,
        page_data: document,
    })
}

fn encode_sparse_overlay_segment(
    overlay: &HalftoneEdgeOverlay,
    seg_number: u32,
    page_num: u32,
    lossless: bool,
    canonical: bool,
) -> Result<Option<Segment>> {
    let Some((x0, y0, crop)) = crop_non_zero_bbox(&overlay.bitmap)? else {
        return Ok(None);
    };
    let mut coder = Jbig2ArithCoder::new();
    let at = [(3i16, -1i8), (-3, -1), (2, -2), (-2, -2)];
    coder.encode_generic_region_with_options(
        crop.packed_words(),
        crop.width,
        crop.height,
        0,
        &at,
        true,
    )?;
    coder.flush_with_termination(true, canonical);

    let mut payload = Vec::with_capacity(18 + 8 + coder.as_bytes().len());
    payload.extend_from_slice(&usize_to_u32(crop.width).to_be_bytes());
    payload.extend_from_slice(&usize_to_u32(crop.height).to_be_bytes());
    payload.extend_from_slice(&usize_to_u32(x0).to_be_bytes());
    payload.extend_from_slice(&usize_to_u32(y0).to_be_bytes());
    payload.push(overlay.comb_operator & 0x07);
    payload.push(0x08); // TPGDON = 1, template = 0, MMR = 0
    for &(ax, ay) in &at {
        payload.push(ax as i8 as u8);
        payload.push(ay as u8);
    }
    payload.extend_from_slice(coder.as_bytes());

    Ok(Some(Segment {
        number: seg_number,
        seg_type: if lossless {
            SegmentType::ImmediateLosslessGenericRegion
        } else {
            SegmentType::ImmediateGenericRegion
        },
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 0,
        referred_to: Vec::new(),
        page: Some(page_num),
        payload,
    }))
}

fn crop_non_zero_bbox(bitmap: &BitImage) -> Result<Option<(usize, usize, BitImage)>> {
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    for y in 0..bitmap.height {
        for x in 0..bitmap.width {
            if bitmap.get_usize(x, y) {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    if min_x == usize::MAX {
        return Ok(None);
    }
    let cw = max_x - min_x + 1;
    let ch = max_y - min_y + 1;
    let mut crop = BitImage::new(usize_to_u32(cw), usize_to_u32(ch)).map_err(|e| anyhow!(e))?;
    for y in 0..ch {
        for x in 0..cw {
            if bitmap.get_usize(min_x + x, min_y + y) {
                crop.set_usize(x, y, true);
            }
        }
    }
    Ok(Some((min_x, min_y, crop)))
}

/// Encodes a standalone one-page JBIG2 document containing a halftone region.
pub fn encode_halftone_document_auto(
    image: &BitImage,
    config: &Jbig2Config,
    region_params: &GenericRegionParams,
    base_segment_number: u32,
    page_number: Option<u32>,
) -> Result<Vec<u8>> {
    let mut document = FileHeader {
        organisation_type: false,
        unknown_n_pages: false,
        n_pages: 1,
    }
    .to_bytes();
    document.extend(encode_halftone_region_stream_auto(
        image,
        config,
        region_params,
        base_segment_number,
        page_number,
    )?);
    Segment {
        number: base_segment_number + 4,
        seg_type: SegmentType::EndOfFile,
        deferred_non_retain: false,
        retain_flags: 0,
        page_association_type: 2,
        referred_to: vec![],
        page: None,
        payload: vec![],
    }
    .write_into(&mut document)?;
    Ok(document)
}

/// Render a halftone bitmap from pattern dictionary and quantized cell grid
/// identically to T.88 §6.6.5.2 (supporting rotated `(HRX, HRY)` and `comb_op`).
#[allow(clippy::too_many_arguments)]
pub fn render_halftone_bitmap(
    patterns: &[BitImage],
    quantized: &Array2<u8>,
    width: u32,
    height: u32,
    grid_x_q8: i32,
    grid_y_q8: i32,
    hrx_q8: u16,
    hry_q8: u16,
    comb_op: u8,
) -> Result<BitImage> {
    if width == 0 || height == 0 {
        return Err(anyhow!("halftone bitmap dimensions must be non-zero"));
    }
    if patterns.is_empty() {
        return Err(anyhow!("pattern dictionary cannot be empty"));
    }
    let mut out = BitImage::new(width, height).map_err(|e| anyhow!(e))?;
    let (hgh, hgw) = quantized.dim();
    let last_idx = patterns.len() - 1;
    let hgx = grid_x_q8 as i64;
    let hgy = grid_y_q8 as i64;
    let hrx = hrx_q8 as i64;
    let hry = hry_q8 as i64;

    for mg in 0..hgh {
        let mg_i = mg as i64;
        let mut x_fp = hgx + mg_i * hry;
        let mut y_fp = hgy + mg_i * hrx;
        for ng in 0..hgw {
            let idx = (quantized[[mg, ng]] as usize).min(last_idx);
            let x0 = (x_fp >> 8) as isize;
            let y0 = (y_fp >> 8) as isize;
            x_fp += hrx;
            y_fp -= hry;
            combine_pattern(&mut out, &patterns[idx], x0, y0, comb_op);
        }
    }

    Ok(out)
}

#[inline]
fn combine_pattern(out: &mut BitImage, pat: &BitImage, x0: isize, y0: isize, comb_op: u8) {
    let w = out.width as isize;
    let h = out.height as isize;
    let pw = pat.width as isize;
    let ph = pat.height as isize;
    let sx0 = (-x0).max(0);
    let sx1 = pw.min(w - x0);
    let sy0 = (-y0).max(0);
    let sy1 = ph.min(h - y0);
    if sx0 >= sx1 || sy0 >= sy1 {
        return;
    }
    for py in sy0..sy1 {
        let oy = (y0 + py) as usize;
        for px in sx0..sx1 {
            let ox = (x0 + px) as usize;
            let s = pat.get_usize(px as usize, py as usize);
            let d = out.get_usize(ox, oy);
            let res = match comb_op {
                0 => d | s,
                1 => d & s,
                2 => d ^ s,
                3 => !(d ^ s),
                _ => s,
            };
            out.set_usize(ox, oy, res);
        }
    }
}

/// Build a standalone sparse edge-overlay bitmap (`R = (T ^ H) & edge_mask` when
/// `use_xor` is true, or `R = (T & !H) & edge_mask` for `OR`) for compound T.88
/// §8.2 halftone pages.
pub fn build_sparse_edge_overlay(
    target: &BitImage,
    halftone: &BitImage,
    edge_mask: &BitImage,
    use_xor: bool,
) -> Result<Option<HalftoneEdgeOverlay>> {
    let (w, h) = (target.width, target.height);
    if halftone.width != w
        || halftone.height != h
        || edge_mask.width != w
        || edge_mask.height != h
    {
        return Err(anyhow!("edge overlay input dimensions do not match"));
    }
    let mut overlay = BitImage::new(usize_to_u32(w), usize_to_u32(h)).map_err(|e| anyhow!(e))?;
    let mut any_black = false;

    for y in 0..h {
        for x in 0..w {
            if !edge_mask.get_usize(x, y) {
                continue;
            }
            let t = target.get_usize(x, y);
            let h_bit = halftone.get_usize(x, y);
            let r = if use_xor { t ^ h_bit } else { t && !h_bit };
            if r {
                overlay.set_usize(x, y, true);
                any_black = true;
            }
        }
    }

    if !any_black {
        return Ok(None);
    }
    Ok(Some(HalftoneEdgeOverlay {
        bitmap: overlay,
        comb_operator: if use_xor { 2 } else { 0 },
    }))
}

/// Derive a sharp edge target and dilated gradient edge mask from continuous
/// ink values and compute the sparse edge overlay against `halftone`.
pub fn build_gray8_edge_overlay(
    ink: &Array2<f32>,
    halftone: &BitImage,
    use_xor: bool,
) -> Result<Option<HalftoneEdgeOverlay>> {
    let (h, w) = ink.dim();
    if halftone.width != w || halftone.height != h {
        return Err(anyhow!("halftone bitmap size does not match ink array"));
    }
    let mut target = BitImage::new(usize_to_u32(w), usize_to_u32(h)).map_err(|e| anyhow!(e))?;
    let mut raw_edge = Array2::<bool>::from_elem((h, w), false);

    for y in 0..h {
        for x in 0..w {
            let v = ink[[y, x]];
            if v >= 0.5 {
                target.set_usize(x, y, true);
            }
            let left = ink[[y, x.saturating_sub(1)]];
            let right = ink[[y, (x + 1).min(w - 1)]];
            let up = ink[[y.saturating_sub(1), x]];
            let down = ink[[(y + 1).min(h - 1), x]];
            let grad = (right - left).abs().max((down - up).abs());
            if grad >= 0.35 {
                raw_edge[[y, x]] = true;
            }
        }
    }

    let mut edge_mask = BitImage::new(usize_to_u32(w), usize_to_u32(h)).map_err(|e| anyhow!(e))?;
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            if raw_edge[[y, x]] {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                mark_edge_box(&mut edge_mask, x0, y0, x1, y1);
            }
        }
    }

    build_sparse_edge_overlay(&target, halftone, &edge_mask, use_xor)
}

#[inline]
fn mark_edge_box(mask: &mut BitImage, x0: usize, y0: usize, x1: usize, y1: usize) {
    for yy in y0..=y1 {
        for xx in x0..=x1 {
            mask.set_usize(xx, yy, true);
        }
    }
}

fn apply_overlay_to_bitmap(base: &mut BitImage, overlay: &HalftoneEdgeOverlay) {
    for y in 0..base.height {
        for x in 0..base.width {
            let s = overlay.bitmap.get_usize(x, y);
            if !s {
                continue;
            }
            let d = base.get_usize(x, y);
            let res = match overlay.comb_operator {
                2 => d ^ s,
                _ => d | s,
            };
            base.set_usize(x, y, res);
        }
    }
}

/// Runs the JBIG2 halftone pipeline and reconstructs a bilevel image by tiling
/// generated dictionary patterns according to quantized gray levels.
pub fn halftone_bilevel_preview(image: &BitImage, config: &Jbig2Config) -> Result<BitImage> {
    let ht_config = &config.halftone;
    if ht_config.grid_size_m == 0 {
        return Err(anyhow!("halftone grid_size_m must be > 0"));
    }

    let filtered_image = prefilter(image);
    let decimated_image = decimate(&filtered_image, ht_config.grid_size_m as usize);
    let quantized_gray_image = quantize_with_error_diffusion(
        &decimated_image,
        ht_config.quant_levels_n,
        ht_config.sharpening_l,
        ht_config.grid_size_m,
    );
    let pattern_dictionary = generate_pattern_dictionary(
        ht_config.grid_size_m as usize,
        ht_config.quant_levels_n as usize,
        HalftoneScreen::AxisAligned,
    )?;

    render_halftone_bitmap(
        &pattern_dictionary,
        &quantized_gray_image,
        usize_to_u32(image.width),
        usize_to_u32(image.height),
        0,
        0,
        (ht_config.grid_size_m as u16).saturating_mul(256),
        0,
        0,
    )
}

/// Convert a bilevel image to a `0.0/1.0` ink array without blurring sharp artwork.
fn prefilter(image: &BitImage) -> Array2<f32> {
    let (w, h) = (image.width, image.height);
    let mut out = Array2::<f32>::zeros((h, w));

    for y in 0..h {
        for x in 0..w {
            out[[y, x]] = if image.get_usize(x, y) { 1.0 } else { 0.0 };
        }
    }
    out
}

#[inline]
fn cell_sum(gray_image: &Array2<f32>, y: usize, x: usize, m: usize) -> f32 {
    let (h, w) = gray_image.dim();
    let mut sum = 0.0f32;
    for dy in 0..m {
        let sy = (y * m + dy).min(h - 1);
        for dx in 0..m {
            let sx = (x * m + dx).min(w - 1);
            sum += gray_image[[sy, sx]];
        }
    }
    sum
}

/// Decimates (downsamples) the grayscale image by summing M x M blocks with
/// edge replication so partial trailing cells keep full ink density.
fn decimate(gray_image: &Array2<f32>, m: usize) -> Array2<f32> {
    let (h, w) = gray_image.dim();
    if h == 0 || w == 0 || m == 0 {
        return Array2::<f32>::zeros((0, 0));
    }
    let (out_h, out_w) = (h.div_ceil(m), w.div_ceil(m));
    let mut out = Array2::<f32>::zeros((out_h, out_w));

    for y in 0..out_h {
        for x in 0..out_w {
            out[[y, x]] = cell_sum(gray_image, y, x, m);
        }
    }
    out
}

#[inline]
fn box_sum_3x3(image: &Array2<f32>, y: usize, x: usize) -> (f32, f32) {
    let (h, w) = image.dim();
    let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
    let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
    let mut sum = 0.0f32;
    let mut cnt = 0.0f32;
    for yy in y0..=y1 {
        for xx in x0..=x1 {
            sum += image[[yy, xx]];
            cnt += 1.0;
        }
    }
    (sum, cnt)
}

#[inline]
fn nearest_level(populations: &[f32], pixel_val: f32) -> usize {
    let mut level = 0usize;
    let mut best = f32::INFINITY;
    for (i, &cov) in populations.iter().enumerate() {
        let d = (pixel_val - cov).abs();
        if d < best {
            best = d;
            level = i;
        }
    }
    level
}

/// Ostromoukhov variable-coefficient diffusion weights `(w_right, w_down_left, w_down)`
/// normalized to sum to 1.0 and symmetric around midtone `127.5`.
#[inline]
fn ostromoukhov_weights(level_255: usize) -> (f32, f32, f32) {
    const ANCHORS: [(u16, f32, f32, f32); 9] = [
        (0, 13.0 / 18.0, 0.0 / 18.0, 5.0 / 18.0),
        (16, 16.0 / 23.0, 0.0 / 23.0, 7.0 / 23.0),
        (32, 28.0 / 46.0, 3.0 / 46.0, 15.0 / 46.0),
        (48, 48.0 / 84.0, 12.0 / 84.0, 24.0 / 84.0),
        (64, 73.0 / 140.0, 27.0 / 140.0, 40.0 / 140.0),
        (85, 70.0 / 130.0, 35.0 / 130.0, 25.0 / 130.0),
        (96, 65.0 / 125.0, 38.0 / 125.0, 22.0 / 125.0),
        (112, 62.0 / 122.0, 42.0 / 122.0, 18.0 / 122.0),
        (127, 60.0 / 121.0, 44.0 / 121.0, 17.0 / 121.0),
    ];

    let idx = if level_255 > 127 {
        255 - level_255.min(255)
    } else {
        level_255
    } as u16;

    for pair in ANCHORS.windows(2) {
        let (x0, a0, b0, c0) = pair[0];
        let (x1, a1, b1, c1) = pair[1];
        if idx <= x1 {
            let t = (idx - x0) as f32 / (x1 - x0) as f32;
            return (
                a0 + (a1 - a0) * t,
                b0 + (b1 - b0) * t,
                c0 + (c1 - c0) * t,
            );
        }
    }
    let last = ANCHORS[ANCHORS.len() - 1];
    (last.1, last.2, last.3)
}

#[inline]
fn cell_gradient_damping(decimated: &Array2<f32>, y: usize, x: usize, cell_area: f32) -> f32 {
    if cell_area <= 0.0 {
        return 1.0;
    }
    let (h, w) = decimated.dim();
    let left = decimated[[y, x.saturating_sub(1)]];
    let right = decimated[[y, (x + 1).min(w - 1)]];
    let up = decimated[[y.saturating_sub(1), x]];
    let down = decimated[[(y + 1).min(h - 1), x]];
    let grad = (right - left).abs().max((down - up).abs()) / cell_area;
    if grad <= 0.12 {
        return 1.0;
    }
    let excess = (grad - 0.12) / 0.25;
    (1.0 / (1.0 + excess * excess)).max(0.15)
}

/// Spreads quantization error using Ostromoukhov 3-neighbor coefficients,
/// mirrored on right-to-left serpentine rows.
#[inline]
fn diffuse_error_ostromoukhov(
    temp_image: &mut Array2<f32>,
    y: usize,
    x: usize,
    error: f32,
    tone_idx_255: usize,
    left_to_right: bool,
) {
    let (h, w) = temp_image.dim();
    let (w_right, w_down_opp, w_down) = ostromoukhov_weights(tone_idx_255);
    let nx = if left_to_right {
        x.checked_add(1).filter(|&xx| xx < w)
    } else {
        x.checked_sub(1)
    };
    if let Some(xx) = nx {
        temp_image[[y, xx]] += error * w_right;
    }
    if y + 1 >= h {
        return;
    }
    temp_image[[y + 1, x]] += error * w_down;
    let diag_x = if left_to_right {
        x.checked_sub(1)
    } else {
        x.checked_add(1).filter(|&xx| xx < w)
    };
    if let Some(xx) = diag_x {
        temp_image[[y + 1, xx]] += error * w_down_opp;
    }
}

fn apply_unsharp_mask(decimated: &Array2<f32>, l: f32, max_val: f32) -> Array2<f32> {
    let mut temp_image = decimated.clone();
    let (h, w) = decimated.dim();
    if l == 0.0 || h == 0 || w == 0 {
        return temp_image;
    }
    for y in 0..h {
        for x in 0..w {
            let (sum, cnt) = box_sum_3x3(decimated, y, x);
            let blur = sum / cnt;
            let v = decimated[[y, x]];
            temp_image[[y, x]] = (v + l * (v - blur)).clamp(0.0, max_val);
        }
    }
    temp_image
}

fn quantize_with_error_diffusion(
    decimated_image: &Array2<f32>,
    n: u32,
    l: f32,
    m: u32,
) -> Array2<u8> {
    let populations: Vec<f32> = pattern_populations(m as usize, n as usize)
        .into_iter()
        .map(|p| p as f32)
        .collect();
    quantize_with_populations(decimated_image, &populations, (m * m) as f32, l)
}

fn quantize_with_populations(
    decimated_image: &Array2<f32>,
    populations: &[f32],
    cell_area: f32,
    l: f32,
) -> Array2<u8> {
    let (h, w) = decimated_image.dim();
    let mut out = Array2::<u8>::zeros((h, w));
    let mut temp_image = apply_unsharp_mask(decimated_image, l, cell_area);

    for y in 0..h {
        let left_to_right = y % 2 == 0;
        for step in 0..w {
            let x = if left_to_right { step } else { w - 1 - step };
            let pixel_val = temp_image[[y, x]];
            let level = nearest_level(populations, pixel_val);
            out[[y, x]] = level as u8;

            let tone_255 = if cell_area > 0.0 {
                ((decimated_image[[y, x]] / cell_area).clamp(0.0, 1.0) * 255.0).round() as usize
            } else {
                0
            };
            let damp = cell_gradient_damping(decimated_image, y, x, cell_area);
            let error = (pixel_val - populations[level]) * damp;
            diffuse_error_ostromoukhov(&mut temp_image, y, x, error, tone_255, left_to_right);
        }
    }
    out
}

/// Hybrid tone-ramp + free-slot HVS edge/VQ pattern dictionary with Gray-code
/// TSP ordering for `M <= 8`.
fn quantize_hybrid_edge_vq(
    ink: &Array2<f32>,
    decimated: &Array2<f32>,
    patterns: &mut Vec<BitImage>,
    m: usize,
    n_tone: usize,
    free_slots: usize,
    l: f32,
) -> Array2<u8> {
    let (gh, gw) = decimated.dim();
    let cell_area = (m * m) as f32;
    let populations: Vec<f32> = pattern_populations(m, n_tone)
        .into_iter()
        .map(|p| p as f32)
        .collect();

    let mut high_grad_mask = Array2::<bool>::from_elem((gh, gw), false);
    let mut cell_masks = Vec::new();
    collect_high_gradient_cells(ink, decimated, m, &mut high_grad_mask, &mut cell_masks);

    let edge_masks = select_edge_vq_masks(&cell_masks, patterns, m, free_slots);
    let edge_count = edge_masks.len();
    if edge_count == 0 {
        return quantize_with_populations(decimated, &populations, cell_area, l);
    }

    let mut tone_psf = Vec::with_capacity(patterns.len());
    for pat in patterns.iter() {
        tone_psf.push(compute_mask_hvs_psf(bitimage_to_mask(pat, m), m));
    }

    let mut edge_psf = Vec::with_capacity(edge_count);
    for &mask in &edge_masks {
        edge_psf.push(compute_mask_hvs_psf(mask, m));
    }

    let mut out = Array2::<u8>::zeros((gh, gw));
    let mut temp_image = apply_unsharp_mask(decimated, l, cell_area);
    let mut cell_target_psf = [0.0f32; 64];

    for y in 0..gh {
        let left_to_right = y % 2 == 0;
        for step in 0..gw {
            let x = if left_to_right { step } else { gw - 1 - step };
            let pixel_val = temp_image[[y, x]];
            let tone_lvl = nearest_level(&populations, pixel_val);
            let tone_pop = populations[tone_lvl];

            let (chosen_idx, chosen_pop) = if high_grad_mask[[y, x]] {
                extract_global_cell_psf(ink, y, x, m, &mut cell_target_psf);
                choose_tone_or_edge_slot(
                    &cell_target_psf,
                    decimated[[y, x]],
                    pixel_val,
                    cell_area,
                    (tone_lvl, tone_pop, &tone_psf[tone_lvl]),
                    n_tone,
                    &edge_masks,
                    &edge_psf,
                    m,
                )
            } else {
                (tone_lvl, tone_pop)
            };

            out[[y, x]] = chosen_idx as u8;
            let tone_255 = ((decimated[[y, x]] / cell_area).clamp(0.0, 1.0) * 255.0).round() as usize;
            let damp = cell_gradient_damping(decimated, y, x, cell_area);
            let error = (pixel_val - chosen_pop) * damp;
            diffuse_error_ostromoukhov(&mut temp_image, y, x, error, tone_255, left_to_right);
        }
    }

    let ordered_masks = optimize_edge_slot_gray_tsp(&mut out, &edge_masks, n_tone);
    for mask in ordered_masks {
        if let Ok(pat) = mask_to_bitimage(mask, m) {
            patterns.push(pat);
        }
    }
    out
}

fn collect_high_gradient_cells(
    ink: &Array2<f32>,
    decimated: &Array2<f32>,
    m: usize,
    high_grad: &mut Array2<bool>,
    masks: &mut Vec<u64>,
) {
    let (gh, gw) = decimated.dim();
    let mut psf = [0.0f32; 64];
    for cy in 0..gh {
        for cx in 0..gw {
            extract_global_cell_psf(ink, cy, cx, m, &mut psf);
            if let Some(mask) = classify_and_mask_psf(&psf, m) {
                high_grad[[cy, cx]] = true;
                masks.push(mask);
            }
        }
    }
}

fn classify_and_mask_psf(psf: &[f32; 64], m: usize) -> Option<u64> {
    let len = m * m;
    let mut min_v = 1.0f32;
    let mut max_v = 0.0f32;
    let mut sum = 0.0f32;
    for &v in &psf[..len] {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        sum += v;
    }
    if max_v - min_v < 0.44 {
        return None;
    }
    let mean = sum / (len as f32);
    let mut var_sum = 0.0f32;
    for &v in &psf[..len] {
        let d = v - mean;
        var_sum += d * d;
    }
    let std_dev = (var_sum / (len as f32)).sqrt();
    if std_dev < 0.14 {
        return None;
    }

    let thresh = (0.5 * (min_v + max_v)).clamp(0.32, 0.68);
    let mut mask = 0u64;
    for (idx, &v) in psf[..len].iter().enumerate() {
        if v >= thresh {
            mask |= 1u64 << idx;
        }
    }
    if mask == 0 || (len < 64 && mask == ((1u64 << len) - 1)) || mask == u64::MAX {
        return None;
    }
    Some(mask)
}

#[inline]
fn structural_signature_16(mask: u64, m: usize) -> u16 {
    if m <= 4 {
        return mask as u16;
    }
    let mut sig = 0u16;
    for qy in 0..4usize {
        let y0 = (qy * m) / 4;
        let y1 = (((qy + 1) * m) / 4).max(y0 + 1);
        for qx in 0..4usize {
            let x0 = (qx * m) / 4;
            let x1 = (((qx + 1) * m) / 4).max(x0 + 1);
            let (on, area) = count_subblock_bits(mask, m, x0, x1, y0, y1);
            if on * 2 >= area {
                sig |= 1u16 << (qy * 4 + qx);
            }
        }
    }
    sig
}

#[inline]
fn count_subblock_bits(
    mask: u64,
    m: usize,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
) -> (usize, usize) {
    let mut on = 0usize;
    let mut area = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            area += 1;
            if ((mask >> (y * m + x)) & 1) != 0 {
                on += 1;
            }
        }
    }
    (on, area)
}

fn select_edge_vq_masks(
    observed: &[u64],
    tone_patterns: &[BitImage],
    m: usize,
    free_slots: usize,
) -> Vec<u64> {
    let mut tone_masks = Vec::with_capacity(tone_patterns.len());
    for pat in tone_patterns {
        tone_masks.push(bitimage_to_mask(pat, m));
    }

    // Group observed denoised edge cells by 4x4 structural archetype so 8x8 glyph/edge
    // shapes cluster instead of fragmenting into unique 64-bit singletons.
    let mut clusters: HashMap<u16, (usize, u64)> = HashMap::new();
    for &mask in observed {
        if tone_masks.contains(&mask) {
            continue;
        }
        let sig = structural_signature_16(mask, m);
        let entry = clusters.entry(sig).or_insert((0, mask));
        entry.0 += 1;
    }

    let mut ranked: Vec<(usize, u16, u64)> = clusters
        .into_iter()
        .map(|(sig, (cnt, rep))| (cnt, sig, rep))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let canonical = canonical_edge_bank(m);
    let adaptive_cap = free_slots.saturating_sub(free_slots / 3).max(1);
    let mut selected = Vec::with_capacity(free_slots);

    for (_, _, mask) in ranked {
        if selected.len() >= adaptive_cap {
            break;
        }
        if !selected.contains(&mask) {
            selected.push(mask);
        }
    }

    for cand in canonical {
        if selected.len() >= free_slots {
            break;
        }
        if !tone_masks.contains(&cand) && !selected.contains(&cand) {
            selected.push(cand);
        }
    }
    selected
}

fn canonical_edge_bank(m: usize) -> Vec<u64> {
    let mut bank = Vec::new();
    let half = m / 2;
    // Horizontal & vertical half-planes at varied offsets.
    for split in 1..m {
        bank.push(build_cell_mask(m, |_, y| y < split));
        bank.push(build_cell_mask(m, |_, y| y >= split));
        bank.push(build_cell_mask(m, |x, _| x < split));
        bank.push(build_cell_mask(m, |x, _| x >= split));
    }
    // 45° and 135° diagonal half-planes.
    for offset in -(m as isize - 1)..=(m as isize - 1) {
        bank.push(build_cell_mask(m, |x, y| {
            (x as isize + y as isize) <= (m as isize - 1 + offset)
        }));
        bank.push(build_cell_mask(m, |x, y| {
            (x as isize - y as isize) <= offset
        }));
    }
    // Thin horizontal, vertical, and diagonal strokes (1..2 px).
    for pos in 0..m {
        bank.push(build_cell_mask(m, |_, y| y == pos));
        bank.push(build_cell_mask(m, |x, _| x == pos));
    }
    bank.push(build_cell_mask(m, |x, y| x.abs_diff(y) <= 1));
    bank.push(build_cell_mask(m, |x, y| (x + y).abs_diff(m - 1) <= 1));
    // Corners.
    bank.push(build_cell_mask(m, |x, y| x < half && y < half));
    bank.push(build_cell_mask(m, |x, y| x >= half && y < half));
    bank.push(build_cell_mask(m, |x, y| x < half && y >= half));
    bank.push(build_cell_mask(m, |x, y| x >= half && y >= half));
    bank
}

#[inline]
fn build_cell_mask(m: usize, pred: impl Fn(usize, usize) -> bool) -> u64 {
    let mut mask = 0u64;
    for y in 0..m {
        for x in 0..m {
            if pred(x, y) {
                mask |= 1u64 << (y * m + x);
            }
        }
    }
    mask
}

#[inline]
fn bitimage_to_mask(pat: &BitImage, m: usize) -> u64 {
    let mut mask = 0u64;
    for y in 0..m {
        for x in 0..m {
            if pat.get_usize(x, y) {
                mask |= 1u64 << (y * m + x);
            }
        }
    }
    mask
}

fn mask_to_bitimage(mask: u64, m: usize) -> Result<BitImage> {
    let mut pat = BitImage::new(usize_to_u32(m), usize_to_u32(m)).map_err(|e| anyhow!(e))?;
    for y in 0..m {
        for x in 0..m {
            if ((mask >> (y * m + x)) & 1) != 0 {
                pat.set_usize(x, y, true);
            }
        }
    }
    Ok(pat)
}

fn extract_global_cell_psf(
    ink: &Array2<f32>,
    cy: usize,
    cx: usize,
    m: usize,
    out: &mut [f32; 64],
) {
    let (h, w) = ink.dim();
    for dy in 0..m {
        let sy = (cy * m + dy).min(h - 1);
        for dx in 0..m {
            let sx = (cx * m + dx).min(w - 1);
            out[dy * m + dx] = global_psf_sample(ink, sx, sy, w, h);
        }
    }
}

#[inline]
fn global_psf_sample(ink: &Array2<f32>, x: usize, y: usize, w: usize, h: usize) -> f32 {
    let mut sum = 0.0f32;
    for ky in 0..3usize {
        let yy = (y + ky).saturating_sub(1).min(h - 1);
        let wy = if ky == 1 { 2.0 } else { 1.0 };
        for kx in 0..3usize {
            let xx = (x + kx).saturating_sub(1).min(w - 1);
            let wx = if kx == 1 { 2.0 } else { 1.0 };
            sum += ink[[yy, xx]] * (wy * wx);
        }
    }
    sum * (1.0 / 16.0)
}

fn blur_cell_3x3(src: &[f32; 64], m: usize, out: &mut [f32; 64]) {
    for y in 0..m {
        for x in 0..m {
            out[y * m + x] = psf_sample(src, m, x, y);
        }
    }
}

#[inline]
fn psf_sample(src: &[f32; 64], m: usize, x: usize, y: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut wsum = 0.0f32;
    for ky in 0..3usize {
        let yy = (y + ky).saturating_sub(1).min(m - 1);
        let wy = if ky == 1 { 2.0 } else { 1.0 };
        for kx in 0..3usize {
            let xx = (x + kx).saturating_sub(1).min(m - 1);
            let w = wy * if kx == 1 { 2.0 } else { 1.0 };
            sum += src[yy * m + xx] * w;
            wsum += w;
        }
    }
    sum / wsum
}

fn compute_mask_hvs_psf(mask: u64, m: usize) -> [f32; 64] {
    let mut raw = [0.0f32; 64];
    for idx in 0..(m * m) {
        if ((mask >> idx) & 1) != 0 {
            raw[idx] = 1.0;
        }
    }
    let mut psf = [0.0f32; 64];
    blur_cell_3x3(&raw, m, &mut psf);
    psf
}

#[inline]
fn hvs_psf_cost(
    target_psf: &[f32; 64],
    target_pop: f32,
    cand_psf: &[f32; 64],
    cand_pop: f32,
    len: usize,
) -> f32 {
    let mut psf_err = 0.0f32;
    for i in 0..len {
        let d = cand_psf[i] - target_psf[i];
        psf_err += d * d;
    }
    let mean_diff = (cand_pop - target_pop) / (len as f32);
    (psf_err / (len as f32)) + 1.5 * mean_diff * mean_diff
}

#[allow(clippy::too_many_arguments)]
fn choose_tone_or_edge_slot(
    target_psf: &[f32; 64],
    raw_cell_pop: f32,
    diffused_pop: f32,
    cell_area: f32,
    tone_choice: (usize, f32, &[f32; 64]),
    n_tone: usize,
    edge_masks: &[u64],
    edge_psf: &[[f32; 64]],
    m: usize,
) -> (usize, f32) {
    let len = m * m;
    let (tone_lvl, tone_pop, tone_psf) = tone_choice;
    let desired_pop = diffused_pop.clamp(0.0, cell_area);
    let tone_err = hvs_psf_cost(target_psf, raw_cell_pop, tone_psf, tone_pop, len);
    let max_pop_drift = 0.28 * cell_area;

    let mut best_idx = None;
    let mut best_pop = tone_pop;
    let mut best_err = tone_err * 0.85;

    for (idx, (&mask, psf)) in edge_masks.iter().zip(edge_psf.iter()).enumerate() {
        let pop = mask.count_ones() as f32;
        if (pop - desired_pop).abs() > max_pop_drift {
            continue;
        }
        let err = hvs_psf_cost(target_psf, raw_cell_pop, psf, pop, len);
        if err < best_err {
            best_err = err;
            best_idx = Some(idx);
            best_pop = pop;
        }
    }

    match best_idx {
        Some(edge_slot) => (n_tone + edge_slot, best_pop),
        None => (tone_lvl, tone_pop),
    }
}

#[inline]
fn gray_code_u32(v: usize) -> u32 {
    let u = v as u32;
    u ^ (u >> 1)
}

fn optimize_edge_slot_gray_tsp(
    out: &mut Array2<u8>,
    edge_masks: &[u64],
    n_tone: usize,
) -> Vec<u64> {
    let k = edge_masks.len();
    if k <= 2 {
        return edge_masks.to_vec();
    }
    let (h, w) = out.dim();
    let mut adj = vec![0u32; k * k];
    for y in 0..h {
        for x in 0..w {
            let cur = out[[y, x]] as usize;
            if cur < n_tone {
                continue;
            }
            let u = cur - n_tone;
            if x + 1 < w && out[[y, x + 1]] as usize >= n_tone {
                let v = out[[y, x + 1]] as usize - n_tone;
                adj[u * k + v] += 1;
                adj[v * k + u] += 1;
            }
            if y + 1 < h && out[[y + 1, x]] as usize >= n_tone {
                let v = out[[y + 1, x]] as usize - n_tone;
                adj[u * k + v] += 1;
                adj[v * k + u] += 1;
            }
        }
    }

    let mut order: Vec<usize> = (0..k).collect();
    // Precompute Gray distances between slot codes (n_tone + pos).
    let mut gray_dist = vec![0u32; k * k];
    for a in 0..k {
        let ga = gray_code_u32(n_tone + a);
        for b in 0..k {
            gray_dist[a * k + b] = (ga ^ gray_code_u32(n_tone + b)).count_ones();
        }
    }

    let mut pos_of = vec![0usize; k];
    for (p, &item) in order.iter().enumerate() {
        pos_of[item] = p;
    }

    let mut cost = tsp_gray_cost(&adj, &gray_dist, &pos_of, k);
    for _pass in 0..4 {
        let improved = run_tsp_2opt_pass(&mut order, &mut pos_of, &adj, &gray_dist, k, &mut cost);
        if !improved {
            break;
        }
    }

    let mut remap = vec![0u8; k];
    for (new_slot, &old_slot) in order.iter().enumerate() {
        remap[old_slot] = (n_tone + new_slot) as u8;
    }
    for val in out.iter_mut() {
        let idx = *val as usize;
        if idx >= n_tone {
            *val = remap[idx - n_tone];
        }
    }

    order.into_iter().map(|idx| edge_masks[idx]).collect()
}

fn run_tsp_2opt_pass(
    order: &mut [usize],
    pos_of: &mut [usize],
    adj: &[u32],
    gray_dist: &[u32],
    k: usize,
    cost: &mut u64,
) -> bool {
    let mut improved = false;
    for i in 0..k {
        for j in (i + 1)..k {
            order.swap(i, j);
            pos_of[order[i]] = i;
            pos_of[order[j]] = j;
            let cand = tsp_gray_cost(adj, gray_dist, pos_of, k);
            if cand < *cost {
                *cost = cand;
                improved = true;
            } else {
                order.swap(i, j);
                pos_of[order[i]] = i;
                pos_of[order[j]] = j;
            }
        }
    }
    improved
}

fn tsp_gray_cost(adj: &[u32], gray_dist: &[u32], pos_of: &[usize], k: usize) -> u64 {
    let mut total = 0u64;
    for u in 0..k {
        let pu = pos_of[u];
        for v in (u + 1)..k {
            let w = adj[u * k + v];
            if w != 0 {
                total += u64::from(w) * u64::from(gray_dist[pu * k + pos_of[v]]);
            }
        }
    }
    total
}

struct RotatedDomain {
    pat_w: usize,
    pat_h: usize,
    min_dx: i32,
    min_dy: i32,
    coords: Vec<(i32, i32)>,
    ng_min: i64,
    mg_min: i64,
    grid_w: usize,
    grid_h: usize,
    grid_x_q8: i32,
    grid_y_q8: i32,
    hrx_q8: u16,
    hry_q8: u16,
}

fn build_rotated_domain(
    width: u32,
    height: u32,
    hrx_q8: u16,
    hry_q8: u16,
) -> Result<RotatedDomain> {
    let rx_q8 = i64::from(hrx_q8);
    let ry_q8 = i64::from(hry_q8);
    let d_q16 = rx_q8 * rx_q8 + ry_q8 * ry_q8;
    if d_q16 == 0 {
        return Err(anyhow!("rotated lattice vector cannot be zero"));
    }
    let reach = ((hrx_q8 as i32 + hry_q8 as i32) / 256) + 2;
    let mut raw = Vec::new();
    for ly in -reach..=reach {
        for lx in -reach..=reach {
            let s = (lx as i64) * 256 * rx_q8 - (ly as i64) * 256 * ry_q8;
            let t = (lx as i64) * 256 * ry_q8 + (ly as i64) * 256 * rx_q8;
            if s >= 0 && s < d_q16 && t >= 0 && t < d_q16 {
                raw.push((lx, ly));
            }
        }
    }
    if raw.is_empty() {
        return Err(anyhow!("rotated fundamental domain is empty"));
    }

    let min_dx = raw.iter().map(|&(x, _)| x).min().unwrap_or(0);
    let max_dx = raw.iter().map(|&(x, _)| x).max().unwrap_or(0);
    let min_dy = raw.iter().map(|&(_, y)| y).min().unwrap_or(0);
    let max_dy = raw.iter().map(|&(_, y)| y).max().unwrap_or(0);
    let pat_w = (max_dx - min_dx + 1) as usize;
    let pat_h = (max_dy - min_dy + 1) as usize;
    if pat_w > 255 || pat_h > 255 {
        return Err(anyhow!("rotated pattern dimensions exceed T.88 255px limit"));
    }

    let mut coords: Vec<(i32, i32)> = raw
        .into_iter()
        .map(|(x, y)| (x - min_dx, y - min_dy))
        .collect();
    sort_domain_clustered(&mut coords);

    let (ng_min, ng_max, mg_min, mg_max) =
        rotated_grid_bounds(width, height, pat_w, pat_h, min_dx, min_dy, rx_q8, ry_q8);
    let grid_w = usize::try_from(ng_max - ng_min + 1)
        .map_err(|_| anyhow!("rotated grid width overflow"))?;
    let grid_h = usize::try_from(mg_max - mg_min + 1)
        .map_err(|_| anyhow!("rotated grid height overflow"))?;

    let gx_fp = ng_min * rx_q8 + mg_min * ry_q8 + (min_dx as i64) * 256;
    let gy_fp = mg_min * rx_q8 - ng_min * ry_q8 + (min_dy as i64) * 256;
    let grid_x_q8 = i32::try_from(gx_fp).map_err(|_| anyhow!("HGX fixed-point overflow"))?;
    let grid_y_q8 = i32::try_from(gy_fp).map_err(|_| anyhow!("HGY fixed-point overflow"))?;

    Ok(RotatedDomain {
        pat_w,
        pat_h,
        min_dx,
        min_dy,
        coords,
        ng_min,
        mg_min,
        grid_w,
        grid_h,
        grid_x_q8,
        grid_y_q8,
        hrx_q8,
        hry_q8,
    })
}

fn rotated_grid_bounds(
    width: u32,
    height: u32,
    pat_w: usize,
    pat_h: usize,
    min_dx: i32,
    min_dy: i32,
    rx_q8: i64,
    ry_q8: i64,
) -> (i64, i64, i64, i64) {
    let rx = rx_q8 as f64 / 256.0;
    let ry = ry_q8 as f64 / 256.0;
    let det = rx * rx + ry * ry;
    let x_lo = -(pat_w as f64 - 1.0) - min_dx as f64;
    let x_hi = (width as f64 - 1.0) - min_dx as f64;
    let y_lo = -(pat_h as f64 - 1.0) - min_dy as f64;
    let y_hi = (height as f64 - 1.0) - min_dy as f64;

    let mut ng_min = i64::MAX;
    let mut ng_max = i64::MIN;
    let mut mg_min = i64::MAX;
    let mut mg_max = i64::MIN;
    for &(px, py) in &[(x_lo, y_lo), (x_hi, y_lo), (x_lo, y_hi), (x_hi, y_hi)] {
        let s = (px * rx - py * ry) / det;
        let t = (px * ry + py * rx) / det;
        ng_min = ng_min.min(s.floor() as i64 - 1);
        ng_max = ng_max.max(s.ceil() as i64 + 1);
        mg_min = mg_min.min(t.floor() as i64 - 1);
        mg_max = mg_max.max(t.ceil() as i64 + 1);
    }
    (ng_min, ng_max, mg_min, mg_max)
}

fn sort_domain_clustered(coords: &mut [(i32, i32)]) {
    let n = coords.len() as f32;
    let cx = coords.iter().map(|&(x, _)| x as f32).sum::<f32>() / n;
    let cy = coords.iter().map(|&(_, y)| y as f32).sum::<f32>() / n;
    coords.sort_by(|&(ax, ay), &(bx, by)| {
        let ka = fill_order_key(ax as f32 - cx, ay as f32 - cy, ax as usize, ay as usize);
        let kb = fill_order_key(bx as f32 - cx, by as f32 - cy, bx as usize, by as usize);
        cmp_fill_keys(ka, kb)
    });
}

fn rotated_populations(domain_area: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            if n <= 1 {
                0.0
            } else {
                (((2 * i * domain_area + (n - 1)) / (2 * (n - 1))).min(domain_area)) as f32
            }
        })
        .collect()
}

fn generate_rotated_pattern_dictionary(
    domain: &RotatedDomain,
    n: usize,
) -> Result<Vec<BitImage>> {
    let area = domain.coords.len();
    let mut dict = Vec::with_capacity(n);
    for i in 0..n {
        let on_pixels = if n <= 1 {
            0
        } else {
            ((2 * i * area + (n - 1)) / (2 * (n - 1))).min(area)
        };
        let mut pat = BitImage::new(usize_to_u32(domain.pat_w), usize_to_u32(domain.pat_h))
            .map_err(|e| anyhow!(e))?;
        for &(px, py) in domain.coords.iter().take(on_pixels) {
            pat.set_usize(px as usize, py as usize, true);
        }
        dict.push(pat);
    }
    Ok(dict)
}

fn decimate_rotated(ink: &Array2<f32>, domain: &RotatedDomain) -> Array2<f32> {
    let (h, w) = ink.dim();
    let mut out = Array2::<f32>::zeros((domain.grid_h, domain.grid_w));
    let hrx = i64::from(domain.hrx_q8);
    let hry = i64::from(domain.hry_q8);

    for mg in 0..domain.grid_h {
        let mg_g = domain.mg_min + mg as i64;
        for ng in 0..domain.grid_w {
            let ng_g = domain.ng_min + ng as i64;
            let origin_x = ((ng_g * hrx + mg_g * hry) >> 8) as i32 + domain.min_dx;
            let origin_y = ((mg_g * hrx - ng_g * hry) >> 8) as i32 + domain.min_dy;
            let mut sum = 0.0f32;
            for &(px, py) in &domain.coords {
                let sx = (origin_x + px).clamp(0, w as i32 - 1) as usize;
                let sy = (origin_y + py).clamp(0, h as i32 - 1) as usize;
                sum += ink[[sy, sx]];
            }
            out[[mg, ng]] = sum;
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn compute_halftone_skip(
    region_w: u32,
    region_h: u32,
    hgw: u32,
    hgh: u32,
    hgx: i32,
    hgy: i32,
    hrx_q8: u16,
    hry_q8: u16,
    hpw: u32,
    hph: u32,
) -> Result<BitImage> {
    let mut skip = BitImage::new(hgw, hgh).map_err(|e| anyhow!(e))?;
    let hpw = i64::from(hpw);
    let hph = i64::from(hph);
    let hbw = i64::from(region_w);
    let hbh = i64::from(region_h);
    let hrx = i64::from(hrx_q8);
    let hry = i64::from(hry_q8);

    for mg in 0..hgh {
        let mg_i = i64::from(mg);
        for ng in 0..hgw {
            let ng_i = i64::from(ng);
            let x = (i64::from(hgx) + mg_i * hry + ng_i * hrx) >> 8;
            let y = (i64::from(hgy) + mg_i * hrx - ng_i * hry) >> 8;
            if x + hpw <= 0 || x >= hbw || y + hph <= 0 || y >= hbh {
                skip.set(ng, mg, true);
            }
        }
    }
    Ok(skip)
}

/// Black-pixel population of each of the N dictionary patterns.
fn pattern_populations(m: usize, n: usize) -> Vec<u32> {
    let cell = m * m;
    (0..n)
        .map(|i| {
            if n <= 1 {
                0
            } else {
                (((2 * i * cell + (n - 1)) / (2 * (n - 1))).min(cell)) as u32
            }
        })
        .collect()
}

/// Generates an ideal pattern dictionary with N patterns of size M x M.
fn generate_pattern_dictionary(
    m: usize,
    n: usize,
    screen: HalftoneScreen,
) -> Result<Vec<BitImage>> {
    let mut dict = Vec::with_capacity(n);
    let fill_order = match screen {
        HalftoneScreen::DualDot45 if m >= 4 && m.is_multiple_of(2) => dual_dot_45_fill_order(m),
        _ => clustered_fill_order(m),
    };

    for on_pixels in pattern_populations(m, n) {
        let mut pattern =
            BitImage::new(usize_to_u32(m), usize_to_u32(m)).map_err(|e| anyhow!(e))?;
        let on_pixels = on_pixels as usize;
        for &(x, y) in fill_order.iter().take(on_pixels.min(fill_order.len())) {
            pattern.set(usize_to_u32(x), usize_to_u32(y), true);
        }
        dict.push(pattern);
    }
    Ok(dict)
}

/// `M×M` 45° dual-dot supercell fill order: grows two 45°-offset dot centers
/// symmetrically to a 50% checkerboard at `M*M/2` and inverts smoothly to `M*M`.
fn dual_dot_45_fill_order(m: usize) -> Vec<(usize, usize)> {
    let half = m / 2;
    let sub = clustered_fill_order(half);
    let mut order = Vec::with_capacity(m * m);

    for &(sx, sy) in &sub {
        order.push((sx, sy));
        order.push((sx + half, sy + half));
    }
    for &(sx, sy) in sub.iter().rev() {
        order.push((sx + half, sy));
        order.push((sx, sy + half));
    }
    order
}

#[derive(Clone, Copy)]
struct FillSortKey {
    radius_sq: f32,
    parity: usize,
    axis_diff: f32,
    octant: u8,
    y: usize,
    x: usize,
}

#[inline]
fn fill_order_key(dx: f32, dy: f32, x: usize, y: usize) -> FillSortKey {
    let radius_sq = dx * dx + dy * dy;
    let parity = (x + y) & 1;
    let axis_diff = (dx.abs() - dy.abs()).abs();
    // Opposite-pair octant order so equal-radius ties expand symmetrically
    // across all four sides without directional bias.
    let octant = match (dx >= 0.0, dy >= 0.0, dx.abs() >= dy.abs()) {
        (false, false, true) => 0,
        (true, true, true) => 1,
        (true, false, false) => 2,
        (false, true, false) => 3,
        (false, false, false) => 4,
        (true, true, false) => 5,
        (true, false, true) => 6,
        (false, true, true) => 7,
    };
    FillSortKey {
        radius_sq,
        parity,
        axis_diff,
        octant,
        y,
        x,
    }
}

#[inline]
fn cmp_fill_keys(a: FillSortKey, b: FillSortKey) -> std::cmp::Ordering {
    a.radius_sq
        .total_cmp(&b.radius_sq)
        .then_with(|| a.parity.cmp(&b.parity))
        .then_with(|| a.axis_diff.total_cmp(&b.axis_diff))
        .then_with(|| a.octant.cmp(&b.octant))
        .then_with(|| a.y.cmp(&b.y))
        .then_with(|| a.x.cmp(&b.x))
}

fn clustered_fill_order(m: usize) -> Vec<(usize, usize)> {
    let center = (m as f32 - 1.0) / 2.0;
    let mut coords = Vec::with_capacity(m * m);
    for y in 0..m {
        let dy = y as f32 - center;
        for x in 0..m {
            let dx = x as f32 - center;
            coords.push((x, y, fill_order_key(dx, dy, x, y)));
        }
    }

    coords.sort_by(|a, b| cmp_fill_keys(a.2, b.2));
    coords.into_iter().map(|(x, y, _)| (x, y)).collect()
}

fn set_pattern_pixels(
    collective_bitmap: &mut BitImage,
    pattern: &BitImage,
    x_offset: usize,
    p_w: usize,
    p_h: usize,
) {
    for y in 0..p_h {
        for x in 0..p_w {
            if pattern.get_usize(x, y) {
                collective_bitmap.set(usize_to_u32(x_offset + x), usize_to_u32(y), true);
            }
        }
    }
}

/// Encodes the pattern dictionary by concatenating all patterns into a single
/// collective bitmap and using MMR or arithmetic generic-region coding.
fn encode_pattern_dictionary_payload(
    patterns: &[BitImage],
    template: u8,
    mmr: bool,
    canonical: bool,
) -> Result<Vec<u8>> {
    if patterns.is_empty() {
        return Ok(Vec::new());
    }

    let p_h = patterns[0].height;
    let p_w = patterns[0].width;
    let total_width = p_w * patterns.len();

    let mut collective_bitmap =
        BitImage::new(usize_to_u32(total_width), usize_to_u32(p_h)).map_err(|e| anyhow!(e))?;

    for (i, pattern) in patterns.iter().enumerate() {
        set_pattern_pixels(&mut collective_bitmap, pattern, i * p_w, p_w, p_h);
    }

    let params = PatternDictionaryParams {
        mmr,
        template,
        pattern_width: p_w as u8,
        pattern_height: p_h as u8,
        gray_max: (patterns.len() - 1) as u32,
    };

    let mut payload = params.to_bytes();
    if mmr {
        payload.extend(encode_bitmap_mmr(&collective_bitmap)?);
    } else {
        let at1_x = -(i16::try_from(p_w).map_err(|_| anyhow!("pattern width exceeds i16"))?);
        let at = [(at1_x, 0i8), (-3, -1), (2, -2), (-2, -2)];
        let mut coder = Jbig2ArithCoder::new();
        coder.encode_generic_region_with_options(
            collective_bitmap.packed_words(),
            collective_bitmap.width,
            collective_bitmap.height,
            template,
            &at,
            false,
        )?;
        coder.flush_with_termination(true, canonical);
        payload.extend(coder.as_bytes());
    }
    Ok(payload)
}

/// Encodes the grayscale image according to JBIG2 Annex C (bitplane decomposition,
/// Gray coding, and one continuous arithmetic stream across all planes).
fn encode_grayscale_image_annex_c(
    gray_image: &Array2<u8>,
    template: u8,
    num_patterns: usize,
    skip: Option<&BitImage>,
    canonical: bool,
) -> Result<Vec<u8>> {
    let bitplanes = gray_coded_bitplanes(gray_image, num_patterns)?;
    let (h, w) = gray_image.dim();

    let mut coder = Jbig2ArithCoder::new();
    let at_pixels = match template {
        0 | 1 => [(3i8, -1i8), (-3, -1), (2, -2), (-2, -2)],
        _ => [(2i8, -1i8), (-3, -1), (2, -2), (-2, -2)],
    };

    for plane_to_encode in bitplanes.iter().rev() {
        let packed_data = plane_to_encode.packed_words();
        if let Some(skip_bm) = skip {
            coder.encode_generic_region_skip(packed_data, w, h, template, &at_pixels, skip_bm)?;
        } else {
            coder.encode_generic_region_inner(packed_data, w, h, template, &at_pixels)?;
        }
    }

    coder.flush_with_termination(true, canonical);
    Ok(coder.as_bytes().to_vec())
}

fn encode_grayscale_image_mmr(gray_image: &Array2<u8>, num_patterns: usize) -> Result<Vec<u8>> {
    let bitplanes = gray_coded_bitplanes(gray_image, num_patterns)?;
    let mut out = Vec::new();

    for plane in bitplanes.iter().rev() {
        out.extend(encode_bitmap_mmr(plane)?);
    }

    Ok(out)
}

fn encode_bitmap_mmr(image: &BitImage) -> Result<Vec<u8>> {
    let width = u16::try_from(image.width)
        .map_err(|_| anyhow!("bitmap width too large for fax encoder"))?;
    let mut encoder = FaxEncoder::new(FaxVecWriter::new());

    for y in 0..image.height {
        let row = (0..image.width).map(|x| {
            if image.get_usize(x, y) {
                FaxColor::Black
            } else {
                FaxColor::White
            }
        });
        encoder
            .encode_line(row, u32::from(width))
            .map_err(|e| anyhow!("fax encoder failed: {:?}", e))?;
    }

    let writer = encoder
        .finish()
        .map_err(|e| anyhow!("fax encoder finalization failed: {:?}", e))?;
    Ok(writer.finish())
}

#[inline]
fn set_value_bits(raw_bitplanes: &mut [BitImage], x: usize, y: usize, val: u8) {
    for (b, plane) in raw_bitplanes.iter_mut().enumerate() {
        if (val >> b) & 1 == 1 {
            plane.set(usize_to_u32(x), usize_to_u32(y), true);
        }
    }
}

#[inline]
fn bits_per_value(num_patterns: usize) -> usize {
    if num_patterns <= 1 {
        1
    } else {
        (32 - ((num_patterns - 1) as u32).leading_zeros()) as usize
    }
}

/// `HBPP = ceil(log2(HNUMPATS))` (T.88 §6.6.5 step 3, Annex C.5).
fn gray_coded_bitplanes(gray_image: &Array2<u8>, num_patterns: usize) -> Result<Vec<BitImage>> {
    let (h, w) = gray_image.dim();
    let num_bits = bits_per_value(num_patterns);

    let mut raw_bitplanes = Vec::with_capacity(num_bits);
    for _ in 0..num_bits {
        raw_bitplanes
            .push(BitImage::new(usize_to_u32(w), usize_to_u32(h)).map_err(|e| anyhow!(e))?);
    }

    for y in 0..h {
        for x in 0..w {
            set_value_bits(&mut raw_bitplanes, x, y, gray_image[[y, x]]);
        }
    }

    let mut gray_planes = raw_bitplanes.clone();
    for i in 0..num_bits.saturating_sub(1) {
        for y in 0..h {
            for x in 0..w {
                let current_bit = raw_bitplanes[i].get_usize(x, y);
                let higher_bit = raw_bitplanes[i + 1].get_usize(x, y);
                gray_planes[i].set(usize_to_u32(x), usize_to_u32(y), current_bit ^ higher_bit);
            }
        }
    }

    Ok(gray_planes)
}
