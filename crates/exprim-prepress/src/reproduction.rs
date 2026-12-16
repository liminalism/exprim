use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, atomic::Ordering};

use exprim_color::cie::{IccD50, Lab, WhitePoint, Xyz, metrics::delta_e_2000, raster};
use exprim_color::cmm::{ColorManagementModule, Intent, Options, Transform, production_backend};
use exprim_color::icc::{Limits, Profile};
use exprim_core::{
    color::{ColorSpaceDesc, ColorSpaceFamily},
    document::{DocumentSnapshot, ParseContext},
    image::{
        DecodeLimits, DecodeParameters, DecodedFormat, DecodedImage, ImageCodec, ImageDescriptor,
        JpegCodec, JpxCodec,
    },
    object::PdfObject,
    page_ir::ImageCodecKind,
    print_ir::{
        ColorSpaceDeclaration, ColorSpaceId, ImagePrintMetadata, RetainedPagePrint,
        sample_shading_colors,
    },
};
use serde::Serialize;

use crate::{InspectError as Error, InspectLimits, ObjectRef};

/// Settings for a static press prediction. An absent destination uses the
/// document's first embedded PDF/X output-intent profile.
pub struct SimulationTarget<'a> {
    pub destination_profile: Option<&'a Profile<'a>>,
    pub cmm: &'a dyn ColorManagementModule,
    pub primary_intent: Intent,
    pub bpc: bool,
    pub compare_intents: bool,
}

impl std::fmt::Debug for SimulationTarget<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SimulationTarget")
            .field(
                "has_destination_profile",
                &self.destination_profile.is_some(),
            )
            .field("primary_intent", &self.primary_intent)
            .field("bpc", &self.bpc)
            .field("compare_intents", &self.compare_intents)
            .finish_non_exhaustive()
    }
}

impl Default for SimulationTarget<'_> {
    fn default() -> Self {
        Self {
            destination_profile: None,
            cmm: production_backend(),
            primary_intent: Intent::RelativeColorimetric,
            bpc: false,
            compare_intents: false,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct ReproductionLocation {
    pub page: u32,
    pub obj_ref: ObjectRef,
    pub resource_obj: Option<ObjectRef>,
    pub bbox_pt: [f64; 4],
    pub bbox_is_page_fallback: bool,
}

#[derive(Debug, Serialize)]
pub struct ColorShift {
    pub source_space: String,
    pub raw_components: Vec<f32>,
    pub source_lab_d50: [f64; 3],
    pub predicted_press_lab_d50: [f64; 3],
    pub delta_e00: f64,
    pub by_intent_delta_e00: BTreeMap<&'static str, f64>,
    pub spot_colorants: Vec<String>,
    pub first_seen: ReproductionLocation,
}

#[derive(Debug, Serialize)]
pub struct RasterShift {
    pub source_space: String,
    pub samples: usize,
    pub mean_delta_e00: f64,
    pub p95_delta_e00: f64,
    pub p99_delta_e00: f64,
    pub max_delta_e00: f64,
    pub first_seen: ReproductionLocation,
}

#[derive(Debug, Serialize)]
pub struct ReproductionReport {
    pub target_sha256: String,
    pub backend: String,
    pub primary_intent: &'static str,
    pub black_point_compensation: bool,
    pub precision: &'static str,
    pub interpolation: &'static str,
    pub source_profile_hashes: BTreeSet<String>,
    pub assumptions: BTreeSet<&'static str>,
    /// Coverage gaps and error descriptions for unmeasurable samples or intents.
    pub limitations: BTreeSet<String>,
    /// True when some primary-intent predictions could not be made.
    pub incomplete: bool,
    pub unique_vector_colors_tested: usize,
    pub max_delta_e00: Option<f64>,
    pub p95_delta_e00: Option<f64>,
    pub vector_shifts: Vec<ColorShift>,
    pub image_shifts: Vec<RasterShift>,
}

struct Source<'a> {
    profile: &'a [u8],
    hash: [u8; 32],
    samples: Vec<u16>,
    exact_lab: Option<Lab<IccD50>>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct VectorKey {
    source: [u8; 32],
    samples: Vec<u16>,
    lab: Option<[u64; 3]>,
    family: String,
    raw: Vec<i64>,
    spots: Vec<String>,
}

pub(crate) struct Predictor<'a> {
    settings: &'a SimulationTarget<'a>,
    target: Profile<'a>,
    document_profile: Option<&'a Profile<'a>>,
    document_profile_hash: Option<[u8; 32]>,
    lab: Profile<'a>,
    lab_hash: [u8; 32],
    srgb: Profile<'a>,
    srgb_hash: [u8; 32],
    target_channels: usize,
    source_to_lab: BTreeMap<[u8; 32], Result<Transform, String>>,
    to_press: BTreeMap<([u8; 32], &'static str), Result<Transform, String>>,
    readback: BTreeMap<&'static str, Result<Transform, String>>,
    source_profiles: BTreeSet<[u8; 32]>,
    max_profiles: usize,
    vector: BTreeMap<VectorKey, Option<ColorShift>>,
    report: ReproductionReport,
    max_paints: usize,
    image_cap: usize,
    image_budget: usize,
    codec_pixels: u64,
    codec_limits: DecodeLimits,
    jpeg: JpegCodec,
    jpx: JpxCodec,
}

impl<'a> Predictor<'a> {
    pub(crate) fn new(
        settings: &'a SimulationTarget<'a>,
        doc_profile: Option<&'a Profile<'a>>,
        lab_bytes: &'a [u8],
        rgb_bytes: &'a [u8],
        limits: &InspectLimits,
    ) -> Result<Option<Self>, Error> {
        let Some(target) = settings.destination_profile.or(doc_profile) else {
            return Ok(None);
        };
        let target = Profile::parse(target.bytes(), &Limits::default())?;
        let lab = Profile::parse(lab_bytes, &Limits::default())?;
        let srgb = Profile::parse(rgb_bytes, &Limits::default())?;
        let validation = settings.cmm.compile(
            &target,
            &lab,
            Options {
                intent: readback_intent(settings.primary_intent),
                ..Options::default()
            },
        )?;
        let provenance = &validation.provenance;
        let report = ReproductionReport {
            target_sha256: provenance.input_hash.clone(),
            backend: provenance.backend.clone(),
            primary_intent: intent_name(settings.primary_intent),
            black_point_compensation: settings.bpc,
            precision: provenance.precision,
            interpolation: provenance.interpolation,
            source_profile_hashes: BTreeSet::new(),
            assumptions: BTreeSet::new(),
            limitations: BTreeSet::new(),
            incomplete: false,
            unique_vector_colors_tested: 0,
            max_delta_e00: None,
            p95_delta_e00: None,
            vector_shifts: Vec::new(),
            image_shifts: Vec::new(),
        };
        Ok(Some(Self {
            settings,
            document_profile: doc_profile,
            document_profile_hash: doc_profile.map(|profile| digest(profile.bytes())),
            target_channels: exprim_color::cmm::channels(target.space)?,
            lab_hash: digest(lab.bytes()),
            srgb_hash: digest(srgb.bytes()),
            target,
            lab,
            srgb,
            source_to_lab: BTreeMap::new(),
            to_press: BTreeMap::new(),
            readback: BTreeMap::from([(
                intent_name(readback_intent(settings.primary_intent)),
                Ok(validation),
            )]),
            source_profiles: BTreeSet::new(),
            max_profiles: limits.max_simulation_profiles,
            vector: BTreeMap::new(),
            report,
            max_paints: limits.max_unique_paints_evaluated,
            image_cap: limits.max_image_samples_per_xobject,
            image_budget: limits.max_image_samples,
            codec_pixels: limits.max_codec_pixels,
            codec_limits: DecodeLimits {
                max_input_bytes: limits.retention.max_sample_bytes as u64,
                max_pixels: limits.max_codec_pixels.min(16_000_000),
                max_output_bytes: 64 * 1024 * 1024,
                max_working_bytes: 128 * 1024 * 1024,
                should_cancel: limits.cancellation.clone().map(|flag| {
                    Arc::new(move || flag.load(Ordering::Acquire))
                        as Arc<dyn Fn() -> bool + Send + Sync>
                }),
            },
            jpeg: JpegCodec,
            jpx: JpxCodec::default(),
        }))
    }

    pub(crate) fn vector(
        &mut self,
        page: &SamplePage<'_>,
        space: &ColorSpaceDeclaration,
        raw: &[f32],
        spots: Vec<String>,
        location: ReproductionLocation,
        ctx: &mut ParseContext,
    ) {
        let source = match self.source(page, space, raw, ctx) {
            Ok(source) => source,
            Err(error) => {
                self.note_limit(error, true);
                return;
            }
        };
        let key = VectorKey {
            source: source.hash,
            lab: source
                .exact_lab
                .map(|lab| lab.components().map(f64::to_bits)),
            family: String::from_utf8_lossy(&space.family).into_owned(),
            samples: source.samples.clone(),
            raw: raw
                .iter()
                .map(|n| (f64::from(*n) * 65535.0).round() as i64)
                .collect(),
            spots,
        };
        if self.vector.contains_key(&key) {
            return;
        }
        if self.vector.len() >= self.max_paints {
            self.note_limit("Vector colour budget exhausted".into(), true);
            return;
        }
        let result = self.evaluate_vector(&source, &key, raw, location);
        self.vector.insert(key, result);
    }

    fn evaluate_vector(
        &mut self,
        source: &Source<'_>,
        key: &VectorKey,
        raw: &[f32],
        first_seen: ReproductionLocation,
    ) -> Option<ColorShift> {
        let primary = self.settings.primary_intent;
        let reference = self.attempt(source, None, true)?;
        let predicted = self.attempt(source, Some(primary), true)?;
        let delta_e00 = delta_e_2000(reference, predicted, [1.0; 3]).ok()?;
        let mut by_intent_delta_e00 = BTreeMap::new();
        if self.settings.compare_intents {
            for intent in [
                Intent::Perceptual,
                Intent::RelativeColorimetric,
                Intent::Saturation,
                Intent::AbsoluteColorimetric,
            ] {
                if intent == primary {
                    by_intent_delta_e00.insert(intent_name(intent), delta_e00);
                } else if let Some(lab) = self.attempt(source, Some(intent), false)
                    && let Ok(distance) = delta_e_2000(reference, lab, [1.0; 3])
                {
                    by_intent_delta_e00.insert(intent_name(intent), distance);
                }
            }
        }
        Some(ColorShift {
            source_space: key.family.clone(),
            raw_components: raw.to_vec(),
            source_lab_d50: reference.components(),
            predicted_press_lab_d50: predicted.components(),
            delta_e00,
            by_intent_delta_e00,
            spot_colorants: key.spots.clone(),
            first_seen,
        })
    }

    pub(crate) fn image(
        &mut self,
        page: &SamplePage<'_>,
        space: &ColorSpaceDeclaration,
        image: &ImagePrintMetadata,
        location: ReproductionLocation,
        ctx: &mut ParseContext,
    ) {
        let cap = self.image_cap.min(self.image_budget);
        if cap == 0 {
            self.unsampled("Raster sample budget exhausted");
            return;
        }
        let coded = if image.original_samples.is_none() && image.encoded_samples.is_some() {
            match self.decode_image(page, image, space, ctx) {
                Ok(decoded) => Some(decoded),
                Err(error) => {
                    self.note_limit(format!("Codec raster samples unavailable: {error}"), true);
                    return;
                }
            }
        } else {
            None
        };
        let Some(sample_points) = image_samples(page, image, space, coded, cap, ctx) else {
            self.note_limit(
                format!(
                    "Raster samples unavailable for {}",
                    String::from_utf8_lossy(&space.family)
                ),
                true,
            );
            return;
        };
        let mut distances = Vec::new();
        for raw in sample_points {
            if ctx.is_cancelled() {
                return;
            }
            self.image_budget -= 1;
            let source = match self.source(page, space, &raw, ctx) {
                Ok(source) => source,
                Err(error) => {
                    self.note_limit(error, true);
                    continue;
                }
            };
            if let (Some(reference), Some(predicted)) = (
                self.attempt(&source, None, true),
                self.attempt(&source, Some(self.settings.primary_intent), true),
            ) && let Ok(distance) = delta_e_2000(reference, predicted, [1.0; 3])
            {
                distances.push(distance);
            }
        }
        let samples = distances.len();
        if let Ok(stats) = raster::summarize(
            distances.into_iter().map(Ok),
            samples,
            1,
            0.0,
            raster::Quantiles::Exact,
        ) {
            self.report.image_shifts.push(RasterShift {
                source_space: String::from_utf8_lossy(&space.family).into_owned(),
                samples,
                mean_delta_e00: stats.mean,
                p95_delta_e00: stats.p95,
                p99_delta_e00: stats.p99,
                max_delta_e00: stats.maximum,
                first_seen: location,
            });
        }
    }

    pub(crate) fn shading(
        &mut self,
        page: &SamplePage<'_>,
        space: Option<ColorSpaceId>,
        shading: &PdfObject,
        location: ReproductionLocation,
        ctx: &mut ParseContext,
    ) {
        let Some(space) = space.and_then(|id| page.retained.color_space(id)) else {
            self.unsampled("Shading has no resolved colour space");
            return;
        };
        if self.vector.len() >= self.max_paints {
            self.unsampled("Vector colour budget exhausted");
            return;
        }
        let space = space.device_default.as_ref().unwrap_or(&space.declared);
        let colors = match sample_shading_colors(page.document, ctx, shading, 5) {
            Ok(Some(colors)) => colors,
            Ok(None) => {
                self.unsampled("Mesh shading colours were not sampled");
                return;
            }
            Err(error) => {
                self.note_limit(format!("Shading colours unavailable: {error}"), true);
                return;
            }
        };
        self.report
            .assumptions
            .insert("Shading functions sampled at five points along each domain axis");
        let spots: Vec<_> = space
            .spot_colorants(page.document, ctx)
            .ok()
            .flatten()
            .unwrap_or_default()
            .iter()
            .map(|spot| String::from_utf8_lossy(spot).into_owned())
            .collect();
        for color in colors {
            if ctx.is_cancelled() {
                return;
            }
            self.vector(page, space, &color, spots.clone(), location.clone(), ctx);
        }
    }

    fn decode_image(
        &mut self,
        page: &SamplePage<'_>,
        image: &ImagePrintMetadata,
        space: &ColorSpaceDeclaration,
        ctx: &mut ParseContext,
    ) -> Result<DecodedImage, String> {
        let encoded = image
            .encoded_samples
            .as_ref()
            .ok_or("no original codec payload")?;
        if image.smask_in_data == 2 {
            return Err("premultiplied JPEG 2000 colour samples".into());
        }
        let channels =
            numeric_components(page.document, space, ctx).ok_or("unknown source channel count")?;
        if image.bits_per_component != 8 && !(image.bits_per_component == 16 && channels == 1) {
            return Err("codec cannot preserve authored sample precision".into());
        }
        let family = match space.family.as_ref() {
            b"DeviceGray" => ColorSpaceFamily::DeviceGray,
            b"DeviceRGB" => ColorSpaceFamily::DeviceRgb,
            b"DeviceCMYK" => ColorSpaceFamily::DeviceCmyk,
            b"CalGray" => ColorSpaceFamily::CalGray,
            b"CalRGB" => ColorSpaceFamily::CalRgb,
            b"Lab" => ColorSpaceFamily::Lab,
            b"ICCBased" => ColorSpaceFamily::IccBased,
            _ => return Err("unknown source colour space".into()),
        };
        let codec: &dyn ImageCodec = match encoded.kind {
            ImageCodecKind::Dct => &self.jpeg,
            ImageCodecKind::Jpx => &self.jpx,
            _ => return Err("unsupported source codec".into()),
        };
        let [width, height] = image.pixels;
        let mut limits = self.codec_limits.clone();
        limits.max_pixels = limits.max_pixels.min(self.codec_pixels);
        let pixels = u64::from(width) * u64::from(height);
        if pixels > limits.max_pixels || pixels == 0 {
            return Err("codec pixel budget exhausted".into());
        }
        self.codec_pixels -= pixels;
        let decoded = codec
            .decode(
                encoded.data.as_slice(),
                &ImageDescriptor {
                    width,
                    height,
                    bits_per_component: image.bits_per_component,
                    color_space: Some(ColorSpaceDesc {
                        family,
                        components: channels as u8,
                        object: space.object,
                    }),
                    is_mask: image.is_mask,
                    interpolate: image.interpolate,
                    filters: vec![codec.filter()],
                    object: image.object,
                },
                &DecodeParameters {
                    ignore_alpha: true,
                    ..Default::default()
                },
                &limits,
            )
            .map_err(display)?;
        decoded.validate(&limits).map_err(display)?;
        let agrees = match image.bits_per_component {
            8 => matches!(
                (decoded.format, channels),
                (DecodedFormat::Gray8, 1) | (DecodedFormat::Rgb8, 3) | (DecodedFormat::Cmyk8, 4)
            ),
            16 => decoded.format == DecodedFormat::Gray16 && channels == 1,
            _ => false,
        };
        if !agrees || (decoded.width, decoded.height) != (width, height) {
            return Err(
                "codec output differs from authored image geometry or channel count".into(),
            );
        }
        Ok(decoded)
    }

    pub(crate) fn finish(mut self) -> ReproductionReport {
        self.report.vector_shifts = self.vector.into_values().flatten().collect();
        self.report
            .vector_shifts
            .sort_by(|a, b| b.delta_e00.total_cmp(&a.delta_e00));
        let count = self.report.vector_shifts.len();
        self.report.unique_vector_colors_tested = count;
        self.report.max_delta_e00 = self.report.vector_shifts.first().map(|item| item.delta_e00);
        if count > 0 {
            self.report.p95_delta_e00 =
                Some(self.report.vector_shifts[count - (95 * count).div_ceil(100)].delta_e00);
        }
        self.report
    }

    fn note_limit(&mut self, detail: String, primary: bool) {
        self.report.incomplete |= primary;
        if self.report.limitations.len() < 128 {
            self.report.limitations.insert(detail);
        }
    }

    pub(crate) fn unsampled(&mut self, detail: &str) {
        self.note_limit(detail.into(), true);
    }

    fn attempt(
        &mut self,
        source: &Source<'_>,
        intent: Option<Intent>,
        primary: bool,
    ) -> Option<Lab<IccD50>> {
        match self.transform(source, intent) {
            Ok(lab) => Some(lab),
            Err(error) => {
                let stage = intent.map_or("Source to Lab", intent_name);
                self.note_limit(format!("{stage}: {error}"), primary);
                None
            }
        }
    }

    fn transform(
        &mut self,
        source: &Source<'_>,
        intent: Option<Intent>,
    ) -> Result<Lab<IccD50>, String> {
        let mut lab = [0u16; 3];
        let cmm = self.settings.cmm;
        if self.source_profiles.len() >= self.max_profiles
            && !self.source_profiles.contains(&source.hash)
        {
            return Err("Simulation source profile budget exhausted".into());
        }
        self.source_profiles.insert(source.hash);
        if let Some(intent) = intent {
            let to_press = self
                .to_press
                .entry((source.hash, intent_name(intent)))
                .or_insert_with(|| {
                    let from =
                        Profile::parse(source.profile, &Limits::default()).map_err(display)?;
                    let to_device = cmm
                        .compile(
                            &from,
                            &self.target,
                            Options {
                                intent,
                                bpc: self.settings.bpc,
                                ..Options::default()
                            },
                        )
                        .map_err(display)?;
                    self.report
                        .source_profile_hashes
                        .insert(to_device.provenance.input_hash.clone());
                    Ok(to_device)
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let readback_intent = readback_intent(intent);
            let readback = self
                .readback
                .entry(intent_name(readback_intent))
                .or_insert_with(|| {
                    cmm.compile(
                        &self.target,
                        &self.lab,
                        Options {
                            intent: readback_intent,
                            ..Options::default()
                        },
                    )
                    .map_err(display)
                })
                .as_ref()
                .map_err(Clone::clone)?;
            let mut device = [0u16; 4];
            let device = &mut device[..self.target_channels];
            to_press.apply(&source.samples, device).map_err(display)?;
            readback.apply(device, &mut lab).map_err(display)?;
        } else if let Some(exact) = source.exact_lab {
            return Ok(exact);
        } else {
            let transform = self
                .source_to_lab
                .entry(source.hash)
                .or_insert_with(|| {
                    let from =
                        Profile::parse(source.profile, &Limits::default()).map_err(display)?;
                    cmm.compile(
                        &from,
                        &self.lab,
                        Options {
                            intent: Intent::RelativeColorimetric,
                            ..Options::default()
                        },
                    )
                    .map_err(display)
                })
                .as_ref()
                .map_err(Clone::clone)?;
            transform
                .apply(&source.samples, &mut lab)
                .map_err(display)?;
        }
        Lab::new(
            f64::from(lab[0]) * 100.0 / 65535.0,
            f64::from(lab[1]) / 257.0 - 128.0,
            f64::from(lab[2]) / 257.0 - 128.0,
        )
        .map_err(display)
    }
}

pub(crate) struct SamplePage<'a> {
    pub document: &'a DocumentSnapshot,
    pub retained: &'a RetainedPagePrint,
}

impl<'a> Predictor<'a> {
    #[allow(
        clippy::excessive_nesting,
        reason = "PDF color-space alternate chain resolution state machine"
    )]
    fn source<'p>(
        &mut self,
        page: &SamplePage<'p>,
        space: &ColorSpaceDeclaration,
        raw: &[f32],
        ctx: &mut ParseContext,
    ) -> Result<Source<'p>, String>
    where
        'a: 'p,
    {
        let mut remaining = 8;
        let mut declaration = space.clone();
        let mut values = raw.to_vec();
        while remaining > 0 {
            remaining -= 1;
            let unsupported = || {
                format!(
                    "No source conversion for {}",
                    String::from_utf8_lossy(&declaration.family)
                )
            };
            let (profile, hash, components) = match (declaration.family.as_ref(), values.as_slice())
            {
                (b"DeviceRGB", [r, g, b]) => {
                    self.report
                        .assumptions
                        .insert("sRGB for untagged DeviceRGB");
                    (self.srgb.bytes(), self.srgb_hash, vec![*r, *g, *b])
                }
                (b"DeviceGray", [g]) => {
                    self.report
                        .assumptions
                        .insert("Neutral sRGB for untagged DeviceGray");
                    (self.srgb.bytes(), self.srgb_hash, vec![*g; 3])
                }
                (b"DeviceCMYK", [_, _, _, _]) => {
                    let profile = self
                        .document_profile
                        .filter(|profile| profile.space == *b"CMYK")
                        .ok_or(
                            "DeviceCMYK needs an embedded CMYK output intent or a scoped default",
                        )?;
                    (
                        profile.bytes(),
                        self.document_profile_hash.ok_or_else(unsupported)?,
                        values,
                    )
                }
                (b"ICCBased", _) => {
                    let profile = declaration
                        .icc_object()
                        .and_then(|id| page.retained.icc_profile(id))
                        .ok_or_else(unsupported)?;
                    (profile.bytes.as_ref(), profile.sha256, values)
                }
                (b"Lab" | b"CalRGB" | b"CalGray", _) => {
                    let lab = calibrated(page.document, &declaration, &values, ctx)
                        .ok_or_else(unsupported)?;
                    let [l, a, b] = lab.components();
                    let samples =
                        [l / 100.0, (a + 128.0) / 255.0, (b + 128.0) / 255.0].map(sample16);
                    return Ok(Source {
                        profile: self.lab.bytes(),
                        hash: self.lab_hash,
                        samples: samples.to_vec(),
                        exact_lab: Some(lab),
                    });
                }
                (b"Separation" | b"DeviceN" | b"Indexed", _) => {
                    let alternate = declaration
                        .alternate(page.document, ctx)
                        .map_err(display)?
                        .ok_or_else(unsupported)?;
                    values = if declaration.family.as_ref() == b"Indexed" {
                        indexed(page.document, &declaration, &alternate, &values, ctx)
                            .ok_or_else(unsupported)?
                    } else {
                        let has_special_spot = declaration
                            .spot_colorants(page.document, ctx)
                            .map_err(display)?
                            .is_some_and(|names| {
                                names
                                    .iter()
                                    .any(|name| matches!(name.as_ref(), b"All" | b"None"))
                            });
                        if has_special_spot {
                            return Err(
                                "Special spot colourants do not have a process-colour prediction"
                                    .into(),
                            );
                        }
                        let tint = declaration
                            .tint_function(page.document, ctx)
                            .ok_or_else(unsupported)?;
                        tint.eval_n(&values)
                    };
                    declaration = alternate;
                    continue;
                }
                (b"Pattern", _) if !values.is_empty() => {
                    declaration = declaration
                        .alternate(page.document, ctx)
                        .map_err(display)?
                        .ok_or_else(unsupported)?;
                    continue;
                }
                _ => return Err(unsupported()),
            };
            if components.iter().any(|value| !value.is_finite()) {
                return Err("Source colour contains a nonfinite component".into());
            }
            return Ok(Source {
                profile,
                hash,
                samples: components
                    .into_iter()
                    .map(|x| sample16(f64::from(x)))
                    .collect(),
                exact_lab: None,
            });
        }
        Err("Source colour alternate tree exceeded depth limit".into())
    }
}

fn sample16(component: f64) -> u16 {
    (component.clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).into()
}

fn display(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn indexed(
    document: &DocumentSnapshot,
    indexed: &ColorSpaceDeclaration,
    alternate: &ColorSpaceDeclaration,
    raw: &[f32],
    ctx: &mut ParseContext,
) -> Option<Vec<f32>> {
    let [index] = *raw else { return None };
    let components = numeric_components(document, alternate, ctx)?;
    let (max, lookup) = indexed.indexed_lookup(document, ctx, 256 * 32).ok()??;
    let start = (index.round().clamp(0.0, f32::from(max)) as usize) * components;
    let values = lookup.get(start..start + components)?;
    let mut values: Vec<_> = values.iter().map(|n| f32::from(*n) / 255.0).collect();
    if alternate.family.as_ref() == b"Lab" {
        let range = calibration_numbers(document, alternate, b"Range", ctx)
            .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
        values[0] *= 100.0;
        values[1] = values[1] * (range[1] - range[0]) as f32 + range[0] as f32;
        values[2] = values[2] * (range[3] - range[2]) as f32 + range[2] as f32;
    }
    Some(values)
}

fn numeric_components(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    ctx: &mut ParseContext,
) -> Option<usize> {
    match space.family.as_ref() {
        b"DeviceRGB" | b"CalRGB" | b"Lab" => Some(3),
        b"DeviceGray" | b"CalGray" => Some(1),
        b"DeviceCMYK" => Some(4),
        b"ICCBased" => {
            let stream = document
                .objects()
                .resolve(document, space.icc_object()?, ctx)
                .ok()?;
            let n = stream
                .as_dict()?
                .get(document.names().lookup(b"N")?)?
                .as_number()?;
            (matches!(n, 1.0 | 3.0 | 4.0)).then_some(n as usize)
        }
        _ => None,
    }
}

fn image_samples(
    page: &SamplePage<'_>,
    image: &ImagePrintMetadata,
    space: &ColorSpaceDeclaration,
    decoded: Option<DecodedImage>,
    cap: usize,
    ctx: &mut ParseContext,
) -> Option<impl Iterator<Item = Vec<f32>> + use<>> {
    let depth = usize::from(image.bits_per_component);
    let [width, height] = image.pixels.map(|n| n as usize);
    let channels = numeric_components(page.document, space, ctx)?;
    let pixels = width.checked_mul(height)?;
    if !matches!(depth, 1 | 2 | 4 | 8 | 16) || pixels == 0 || cap == 0 {
        return None;
    }
    let (data, row_bytes) = if let Some(decoded) = decoded {
        (decoded.data, decoded.stride)
    } else {
        (
            image.original_samples.as_ref()?.clone(),
            width.checked_mul(depth * channels)?.div_ceil(8),
        )
    };
    if row_bytes.checked_mul(height)? > data.len() {
        return None;
    }
    let default = if space.family.as_ref() == b"Lab" {
        let [a0, a1, b0, b1] = calibration_numbers(page.document, space, b"Range", ctx)
            .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
        vec![[0.0, 100.0], [a0 as f32, a1 as f32], [b0 as f32, b1 as f32]]
    } else {
        vec![[0.0, 1.0]; channels]
    };
    let decode = image
        .decode
        .as_ref()
        .filter(|ranges| ranges.len() == channels)
        .cloned()
        .unwrap_or(default);
    let stride = pixels.div_ceil(cap);
    let max = ((1u32 << depth) - 1) as f32;
    Some((0..pixels).step_by(stride).map(move |pixel| {
        let row = (pixel / width) * row_bytes;
        let first = (pixel % width) * depth * channels;
        decode
            .iter()
            .enumerate()
            .map(|(channel, &[low, high])| {
                let offset = first + channel * depth;
                let encoded = (0..depth).fold(0u32, |sample, i| {
                    let bit = offset + i;
                    let value = data[row + bit / 8] >> (7 - bit % 8);
                    (sample << 1) | u32::from(value & 1)
                });
                low + (high - low) * encoded as f32 / max
            })
            .collect()
    }))
}

fn resolve_value(
    document: &DocumentSnapshot,
    value: &PdfObject,
    ctx: &mut ParseContext,
) -> Option<std::sync::Arc<PdfObject>> {
    if let Some(id) = value.as_reference() {
        document.objects().resolve(document, id, ctx).ok()
    } else {
        Some(std::sync::Arc::new(value.clone()))
    }
}

fn calibration_entry(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    key: &[u8],
    ctx: &mut ParseContext,
) -> Option<std::sync::Arc<PdfObject>> {
    let PdfObject::Array(items) = space.definition.as_ref() else {
        return None;
    };
    let dictionary = resolve_value(document, items.get(1)?, ctx)?;
    let value = dictionary.as_dict()?.get(document.names().lookup(key)?)?;
    resolve_value(document, value, ctx)
}

fn calibration_numbers<const N: usize>(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    key: &[u8],
    ctx: &mut ParseContext,
) -> Option<[f64; N]> {
    let value = calibration_entry(document, space, key, ctx)?;
    let PdfObject::Array(items) = value.as_ref() else {
        return None;
    };
    if items.len() != N {
        return None;
    }
    let mut numbers = [0.0; N];
    for (out, item) in numbers.iter_mut().zip(items.iter()) {
        *out = resolve_value(document, item, ctx)?.as_number()?;
    }
    numbers.iter().all(|n| n.is_finite()).then_some(numbers)
}

fn calibrated(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    raw: &[f32],
    ctx: &mut ParseContext,
) -> Option<Lab<IccD50>> {
    let white = calibration_numbers::<3>(document, space, b"WhitePoint", ctx)?;
    let components: Vec<_> = raw.iter().copied().map(f64::from).collect();
    if components.iter().any(|n| !n.is_finite())
        || calibration_numbers::<3>(document, space, b"BlackPoint", ctx)
            .is_some_and(|black| black != [0.0; 3])
    {
        return None;
    }
    let xyz = match (space.family.as_ref(), components.as_slice()) {
        (b"CalGray", [a]) => {
            let gamma = calibration_entry(document, space, b"Gamma", ctx)
                .and_then(|value| value.as_number())
                .unwrap_or(1.0);
            if !gamma.is_finite() || gamma <= 0.0 {
                return None;
            }
            white.map(|n| n * a.clamp(0.0, 1.0).powf(gamma))
        }
        (b"CalRGB", [r, g, b]) => {
            let gamma = calibration_numbers(document, space, b"Gamma", ctx).unwrap_or([1.0; 3]);
            let matrix = calibration_numbers::<9>(document, space, b"Matrix", ctx)
                .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            if gamma.iter().any(|n| *n <= 0.0) {
                return None;
            }
            let input: [f64; 3] =
                std::array::from_fn(|i| [*r, *g, *b][i].clamp(0.0, 1.0).powf(gamma[i]));
            std::array::from_fn(|i| {
                matrix[i] * input[0] + matrix[i + 3] * input[1] + matrix[i + 6] * input[2]
            })
        }
        (b"Lab", [l, a, b]) => {
            let [a0, a1, b0, b1] = calibration_numbers(document, space, b"Range", ctx)
                .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
            if a1 < a0 || b1 < b0 {
                return None;
            }
            let normalized =
                Lab::<IccD50>::new(l.clamp(0.0, 100.0), a.clamp(a0, a1), b.clamp(b0, b1))
                    .ok()?
                    .to_xyz()
                    .ok()?
                    .components();
            std::array::from_fn(|i| normalized[i] * white[i] / IccD50::XYZ[i])
        }
        _ => return None,
    };
    Xyz::<IccD50>::adapt_from(xyz, white).ok()?.to_lab().ok()
}

fn readback_intent(intent: Intent) -> Intent {
    if intent == Intent::AbsoluteColorimetric {
        intent
    } else {
        Intent::RelativeColorimetric
    }
}

pub(crate) fn intent_name(intent: Intent) -> &'static str {
    match intent {
        Intent::Perceptual => "perceptual",
        Intent::RelativeColorimetric => "relative",
        Intent::Saturation => "saturation",
        Intent::AbsoluteColorimetric => "absolute",
    }
}
