use exprim_core::{
    document::{DocumentSnapshot, ParseContext},
    object::{ObjectId, PdfObject},
};
use serde::Serialize;
use std::collections::BTreeSet;

use crate::{
    DrawInventory, InspectError as Error, InspectLimits, ObjectRef, PreflightProfile,
    ReproductionLocation, SimulationTarget, inspect_with_simulation,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Warning,
    Error,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub enum FindingCode {
    #[serde(rename = "PF-DOC-001")]
    DocumentCondition,
    #[serde(rename = "PF-DOC-002")]
    JavaScript,
    #[serde(rename = "PF-GEO-001")]
    PageGeometry,
    #[serde(rename = "PF-FNT-001")]
    UnembeddedFont,
    #[serde(rename = "PF-IMG-001")]
    ImageResolution,
    #[serde(rename = "PF-CLR-001")]
    DisallowedRgb,
    #[serde(rename = "PF-CLR-002")]
    DisallowedSpot,
    #[serde(rename = "PF-CLR-003")]
    GamutShift,
    #[serde(rename = "PF-INK-001")]
    Registration,
    #[serde(rename = "PF-INK-002")]
    RichBlack,
    #[serde(rename = "PF-OVP-001")]
    WhiteOverprint,
    #[serde(rename = "PF-OVP-002")]
    OverprintModeZero,
    #[serde(rename = "PF-INK-003")]
    TotalAreaCoverage,
}

/// Ink channels included in a composited Total Area Coverage finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TacScope {
    ProcessOnly,
    ProcessAndSpots,
}

/// One authored PDF draw linked to a composited pixel or peak TAC coordinate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AttributedDraw {
    /// Semantic operation index in the page (`PrintOperationRef::page_index()`),
    /// or `None` when originating inside a tiling cell or external bbox lookup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub page_operation_index: Option<usize>,
    /// Tiling-cell local operation index (`PrintOperationRef::pattern_index()`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pattern_operation_index: Option<usize>,
    /// Indirect content stream / form XObject owning the draw.
    pub obj_ref: ObjectRef,
    /// Indirect font / image / shading / pattern resource, when applicable.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_obj: Option<ObjectRef>,
    /// Effective clipped coverage (`0..=65535`) at the queried pixel, when
    /// measured by the native compositor (`None` for external bbox candidates).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage_u16: Option<u16>,
    /// Overprint/knockout mode of this draw (`"knockout" | "overprint0" | "overprint1"`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paint_mode: Option<&'static str>,
    /// Plates touched by this draw at the pixel (e.g., `["Cyan", "Magenta"]`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub plates: Vec<String>,
}

/// How a pixel readout or TAC peak was associated with authored PDF objects.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObjectAttribution {
    /// Pixel mapped onto external raster plates (e.g., Ghostscript `tiffsep`);
    /// lists static draws whose bounding boxes contain the page-space coordinate.
    /// Indicates spatial overlap only, never per-pixel object lineage.
    ExternalBoundingBoxCandidate {
        candidates: Vec<AttributedDraw>,
        truncated: bool,
    },
    /// Exact bottom-to-top painter-order draw stack computed by the native
    /// compositor at the exact pixel coordinate. Only draws with nonzero
    /// clipped coverage that touched at least one plate are included.
    NativeDrawStack {
        operations: Vec<AttributedDraw>,
        truncated: bool,
    },
}

/// Serializable draw attribution attached to a composited preflight [`Finding`].
pub type FindingAttribution = ObjectAttribution;

#[derive(Debug, Serialize)]
pub struct Finding {
    pub code: FindingCode,
    pub severity: Severity,
    pub message: String,
    /// One-based page number. Zero refers to the document catalog.
    pub page: u32,
    pub obj_ref: ObjectRef,
    pub resource_obj: Option<ObjectRef>,
    pub bbox_pt: [f64; 4],
    /// True when the draw had no known bounds and the page crop box is reported.
    pub bbox_is_page_fallback: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_e00: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub color_space: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tac_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peak_pt: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exceeding_pixels: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exceeding_area_mm2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tac_scope: Option<TacScope>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draw_attribution: Option<FindingAttribution>,
}

#[derive(Debug, Serialize)]
pub struct PreflightReport {
    pub schema_version: u32,
    pub profile: String,
    pub findings: Vec<Finding>,
    pub unevaluated_checks: Vec<FindingCode>,
    pub reproduction_unavailable: Option<String>,
    pub reproduction: Option<crate::ReproductionReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tac_unavailable: Option<String>,
}

impl PreflightReport {
    pub fn has_errors(&self) -> bool {
        self.findings.iter().any(|f| f.severity == Severity::Error)
    }
}

#[derive(Clone, Copy)]
struct Location<'a> {
    page: u32,
    owner: ObjectRef,
    resource: Option<ObjectRef>,
    bbox: [f64; 4],
    fallback: bool,
    delta_e00: Option<f64>,
    color_space: Option<&'a str>,
}

struct Evaluator<'a> {
    rules: &'a PreflightProfile,
    findings: Vec<Finding>,
    max_findings: usize,
}

/// Apply the configured static checks in page and painter order.
pub fn preflight_document(
    document: &DocumentSnapshot,
    profile: &PreflightProfile,
    limits: &InspectLimits,
) -> Result<PreflightReport, Error> {
    preflight_with_simulation(document, profile, &SimulationTarget::default(), limits)
}

/// Apply static checks with the chosen press prediction parameters.
pub fn preflight_with_simulation(
    document: &DocumentSnapshot,
    profile: &PreflightProfile,
    target: &SimulationTarget<'_>,
    limits: &InspectLimits,
) -> Result<PreflightReport, Error> {
    profile.validate()?;
    let inventory = inspect_with_simulation(document, target, limits)?;
    let mut evaluator = Evaluator {
        rules: profile,
        findings: Vec::new(),
        max_findings: limits.max_findings,
    };
    let catalog = Location {
        page: 0,
        owner: inventory.catalog,
        resource: None,
        bbox: [0.0; 4],
        fallback: false,
        delta_e00: None,
        color_space: None,
    };
    let rules = &profile.document;
    let mut ctx = limits.context();
    if rules.forbid_encryption && inventory.encrypted {
        evaluator.error(FindingCode::DocumentCondition, catalog, "PDF is encrypted")?;
    }
    if rules.forbid_javascript && inventory.has_javascript {
        evaluator.error(FindingCode::JavaScript, catalog, "PDF contains JavaScript")?;
    }
    let allowed = |intent: &crate::OutputIntentSummary| {
        rules.allowed_output_intent_subtypes.is_empty()
            || intent
                .subtype
                .as_ref()
                .is_some_and(|subtype| rules.allowed_output_intent_subtypes.contains(subtype))
    };
    if (rules.require_output_intent || !inventory.output_intents.is_empty())
        && !inventory.output_intents.iter().any(allowed)
    {
        evaluator.error(
            FindingCode::DocumentCondition,
            catalog,
            "Required output intent is missing or has a disallowed subtype",
        )?;
    }
    for page in &inventory.pages {
        if ctx.is_cancelled() {
            return Err(Error::Cancelled);
        }
        let location = Location {
            page: page.page_index + 1,
            owner: page.page_object.unwrap_or(inventory.catalog),
            resource: None,
            bbox: page.boxes.trim,
            fallback: false,
            delta_e00: None,
            color_space: None,
        };
        if profile.geometry.require_trim_box && !page.boxes.trim_explicit {
            evaluator.error(
                FindingCode::PageGeometry,
                location,
                "Page has no explicit TrimBox",
            )?;
        }
        if let Some(required) = profile.geometry.min_bleed_pt {
            let [x0, y0, x1, y1] = page.boxes.trim;
            let [b0, b1, b2, b3] = page.boxes.bleed;
            let bleed = (x0 - b0).min(y0 - b1).min(b2 - x1).min(b3 - y1);
            if !page.boxes.bleed_explicit || bleed < required {
                evaluator.error(FindingCode::PageGeometry, location, format!("An explicit BleedBox must extend at least {required:.2} pt beyond every trim edge"))?;
            }
        }
        for draw in &page.draws {
            evaluator.draw(
                draw,
                Location {
                    owner: draw.object.unwrap_or(location.owner),
                    resource: draw.resource,
                    bbox: draw.bbox_pt.unwrap_or(page.boxes.crop),
                    fallback: draw.bbox_pt.is_none(),
                    ..location
                },
                page.boxes.trim,
            )?;
        }
    }
    if let Some(reproduction) = &inventory.reproduction {
        for shift in &reproduction.vector_shifts {
            evaluator.shift(shift.delta_e00, &shift.source_space, &shift.first_seen)?;
        }
        for shift in &reproduction.image_shifts {
            evaluator.shift(shift.max_delta_e00, &shift.source_space, &shift.first_seen)?;
        }
    }
    verify_finding_provenance(document, &evaluator.findings, &mut ctx)?;
    let color = &profile.color;
    let mut unevaluated_checks: Vec<FindingCode> = ((color.warn_gamut_shift_delta_e00.is_some()
        || color.error_gamut_shift_delta_e00.is_some())
        && inventory
            .reproduction
            .as_ref()
            .is_none_or(|report| report.incomplete))
    .then_some(FindingCode::GamutShift)
    .into_iter()
    .collect();
    if profile.ink_and_overprint.has_tac_limits() {
        unevaluated_checks.push(FindingCode::TotalAreaCoverage);
    }
    Ok(PreflightReport {
        schema_version: 1,
        profile: profile.name.clone(),
        findings: evaluator.findings,
        unevaluated_checks,
        reproduction_unavailable: inventory.reproduction_unavailable,
        reproduction: inventory.reproduction,
        tac_unavailable: None,
    })
}

fn verify_finding_provenance(
    document: &DocumentSnapshot,
    findings: &[Finding],
    ctx: &mut ParseContext,
) -> Result<(), Error> {
    let mut resolved = BTreeSet::new();
    for finding in findings {
        for reference in [Some(finding.obj_ref), finding.resource_obj]
            .into_iter()
            .flatten()
        {
            if !resolved.insert(reference) {
                continue;
            }
            let id = ObjectId {
                number: reference.number,
                generation: reference.generation,
            };
            let object = document.objects().resolve(document, id, ctx)?;
            if matches!(object.as_ref(), PdfObject::Null) {
                return Err(Error::MissingProvenance);
            }
        }
    }
    Ok(())
}

impl Evaluator<'_> {
    fn shift(
        &mut self,
        delta: f64,
        family: &str,
        location: &ReproductionLocation,
    ) -> Result<(), Error> {
        let rules = &self.rules.color;
        let error = rules
            .error_gamut_shift_delta_e00
            .is_some_and(|limit| delta > limit);
        let warning = rules
            .warn_gamut_shift_delta_e00
            .is_some_and(|limit| delta > limit);
        if !error && !warning {
            return Ok(());
        }
        self.emit(
            FindingCode::GamutShift,
            if error {
                Severity::Error
            } else {
                Severity::Warning
            },
            Location {
                page: location.page,
                owner: location.obj_ref,
                resource: location.resource_obj,
                bbox: location.bbox_pt,
                fallback: location.bbox_is_page_fallback,
                delta_e00: Some(delta),
                color_space: Some(family),
            },
            format!("{family} predicted press shift is {delta:.2} Delta E00"),
        )
    }

    fn emit(
        &mut self,
        code: FindingCode,
        severity: Severity,
        place: Location<'_>,
        message: impl Into<String>,
    ) -> Result<(), Error> {
        if self.findings.len() >= self.max_findings {
            return Err(Error::Limit("findings"));
        }
        if !place.bbox.iter().all(|coordinate| coordinate.is_finite()) {
            return Err(Error::MissingProvenance);
        }
        self.findings.push(Finding {
            code,
            severity,
            message: message.into(),
            page: place.page,
            obj_ref: place.owner,
            resource_obj: place.resource,
            bbox_pt: place.bbox,
            bbox_is_page_fallback: place.fallback,
            delta_e00: place.delta_e00,
            color_space: place.color_space.map(str::to_owned),
            tac_percent: None,
            peak_pt: None,
            exceeding_pixels: None,
            exceeding_area_mm2: None,
            tac_scope: None,
            draw_attribution: None,
        });
        Ok(())
    }

    fn error(
        &mut self,
        code: FindingCode,
        place: Location<'_>,
        message: impl Into<String>,
    ) -> Result<(), Error> {
        self.emit(code, Severity::Error, place, message)
    }

    fn warn(
        &mut self,
        code: FindingCode,
        place: Location<'_>,
        message: impl Into<String>,
    ) -> Result<(), Error> {
        self.emit(code, Severity::Warning, place, message)
    }

    fn draw(
        &mut self,
        draw: &DrawInventory,
        place: Location<'_>,
        trim: [f64; 4],
    ) -> Result<(), Error> {
        if self.rules.fonts.require_embedded && draw.font_embedded == Some(false) {
            self.error(
                FindingCode::UnembeddedFont,
                place,
                "Text uses a font without an embedded program",
            )?;
        }
        if let Some([x, y]) = draw.effective_ppi {
            let rules = &self.rules.images;
            let ppi = x.min(y);
            let minimum = if draw.image_is_mask {
                rules.min_monochrome_mask_ppi
            } else {
                rules.min_color_gray_ppi
            };
            if let Some(minimum) = minimum.filter(|value| ppi < *value) {
                self.error(FindingCode::ImageResolution, place, format!("Effective image resolution {ppi:.1} ppi is below the minimum {minimum:.1} ppi"))?;
            } else if !draw.image_is_mask
                && let Some(minimum) = rules.warn_color_gray_ppi.filter(|value| ppi < *value)
            {
                self.warn(FindingCode::ImageResolution, place, format!("Effective image resolution {ppi:.1} ppi is below the preferred {minimum:.1} ppi"))?;
            }
        }
        if draw.resource_space.is_some() {
            self.space(
                draw.resource_rgb_class,
                &draw.resource_spot_colorants,
                Location {
                    color_space: draw.resource_space.as_deref(),
                    ..place
                },
            )?;
        }
        for (paint, stroke, overprint) in [
            (&draw.fill, false, draw.fill_overprint),
            (&draw.stroke, true, draw.stroke_overprint),
        ] {
            let Some(paint) = paint else {
                continue;
            };
            let family = paint.device_default.as_deref().unwrap_or(&paint.family);
            let place = Location {
                resource: paint.pattern_object.or(place.resource),
                color_space: paint.shading_pattern_space.as_deref().or(Some(family)),
                ..place
            };
            self.space(paint.rgb_class, &paint.spot_colorants, place)?;
            let cmyk = match (family, paint.components.as_slice()) {
                ("DeviceCMYK", [c, m, y, k]) => Some([*c, *m, *y, *k]),
                _ => None,
            };
            let registration =
                paint.spot_colorants.iter().any(|name| name == "All") || cmyk == Some([1.0; 4]);
            let [x0, y0, x1, y1] = place.bbox;
            if self
                .rules
                .ink_and_overprint
                .forbid_registration_color_on_content
                && registration
                && !place.fallback
                && x1 > trim[0]
                && y1 > trim[1]
                && x0 < trim[2]
                && y0 < trim[3]
            {
                self.error(
                    FindingCode::Registration,
                    place,
                    "Registration colour intersects the TrimBox",
                )?;
            }
            let Some([c, m, y, k]) = cmyk else {
                continue;
            };
            let rules = &self.rules.ink_and_overprint;
            let small_text = draw
                .font_size_pt
                .zip(rules.max_rich_black_small_text_pt)
                .is_some_and(|(size, max)| size < max);
            let thin_stroke = stroke
                && draw
                    .stroke_width_pt
                    .zip(rules.max_rich_black_thin_stroke_pt)
                    .is_some_and(|(width, max)| width < max);
            if k >= 0.80 && c + m + y > 0.05 && (small_text || thin_stroke) {
                self.warn(
                    FindingCode::RichBlack,
                    place,
                    "Multi-ink black is used for small text or a thin stroke",
                )?;
            }
            if overprint
                && draw.overprint_mode == 1
                && [c, m, y, k] == [0.0; 4]
                && rules.warn_white_knockout_overprint
            {
                self.warn(
                    FindingCode::WhiteOverprint,
                    place,
                    "White CMYK overprint leaves all plates unchanged in overprint mode 1",
                )?;
            }
            if overprint
                && draw.overprint_mode == 0
                && [c, m, y, k].contains(&0.0)
                && rules.warn_opm0_cmyk_overprint
            {
                self.warn(
                    FindingCode::OverprintModeZero,
                    place,
                    "Overprint mode 0 paints zero-valued CMYK channels",
                )?;
            }
        }
        Ok(())
    }

    fn space(
        &mut self,
        rgb_class: Option<&str>,
        spots: &[String],
        place: Location<'_>,
    ) -> Result<(), Error> {
        let rules = &self.rules.color;
        if let Some(family) = rgb_class.filter(|family| match *family {
            "DeviceRGB" => rules.forbid_device_rgb,
            "CalRGB" => rules.forbid_calibrated_rgb,
            "ICCBased" => rules.forbid_icc_rgb,
            _ => false,
        }) {
            self.error(
                FindingCode::DisallowedRgb,
                place,
                format!("The profile disallows {family} RGB content"),
            )?;
        }
        for spot in spots {
            if !matches!(
                spot.as_str(),
                "All" | "None" | "Cyan" | "Magenta" | "Yellow" | "Black"
            ) && !rules.allowed_spot_names.contains(spot)
                && (!rules.allow_spot_colorants || !rules.allowed_spot_names.is_empty())
            {
                self.error(
                    FindingCode::DisallowedSpot,
                    place,
                    format!("Spot colorant {spot} is not allowed"),
                )?;
            }
        }
        Ok(())
    }
}
