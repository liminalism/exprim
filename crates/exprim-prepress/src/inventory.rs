use std::collections::{BTreeMap, BTreeSet, HashSet};

use exprim_core::{
    document::{DocumentSnapshot, PageIndex, PageRef, ParseContext},
    geom::{Matrix, Rect},
    object::{ObjectId, PdfObject},
    print_ir::{
        ColorSpaceDeclaration, EmbeddedIccProfile, PaintId, PdfRenderingIntent, PrintDraw,
        PrintDrawKind, PrintPatternId, PrintPatternKind, RetainedPagePrint, inspect_document_print,
        inspect_page_print,
    },
};
use serde::Serialize;

use crate::reproduction::{
    Predictor, ReproductionLocation, ReproductionReport, SamplePage, SimulationTarget,
};
use crate::{InspectError as Error, InspectLimits, ObjectRef};

#[derive(Debug, Serialize)]
pub struct InspectionReport {
    pub schema_version: u32,
    pub catalog: ObjectRef,
    pub page_count: u32,
    pub encrypted: bool,
    pub has_javascript: bool,
    pub output_intents: Vec<OutputIntentSummary>,
    pub embedded_icc_profiles: Vec<IccSummary>,
    pub spot_colorants: Vec<SpotColorant>,
    pub pages: Vec<PageInventory>,
    pub reproduction: Option<ReproductionReport>,
    pub reproduction_unavailable: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OutputIntentSummary {
    pub object: Option<ObjectRef>,
    pub subtype: Option<String>,
    pub identifier: Option<String>,
    pub output_condition: Option<String>,
    pub registry_name: Option<String>,
    pub profile_sha256: Option<String>,
    pub profile_object: Option<ObjectRef>,
}

#[derive(Debug, Serialize)]
pub struct IccSummary {
    pub sha256: String,
    pub bytes: usize,
    pub objects: BTreeSet<ObjectRef>,
    pub device_space: Option<String>,
    pub pcs: Option<String>,
    pub description: Option<String>,
    pub parse_error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SpotColorant {
    pub name: String,
    pub special: bool,
    pub alternate_spaces: BTreeSet<String>,
    pub pages: BTreeSet<u32>,
    pub first_object: Option<ObjectRef>,
    pub process_conversion_delta_e00: Option<f64>,
}

#[derive(Debug, Serialize)]
pub struct PageBoxes {
    pub media: [f64; 4],
    pub crop: [f64; 4],
    pub trim: [f64; 4],
    pub bleed: [f64; 4],
    pub art: [f64; 4],
    pub trim_explicit: bool,
    pub bleed_explicit: bool,
}

#[derive(Debug, Serialize)]
pub struct PageInventory {
    pub page_index: u32,
    pub page_object: Option<ObjectRef>,
    pub user_unit: f64,
    pub boxes: PageBoxes,
    pub color_spaces_used: BTreeMap<String, u32>,
    pub overprint_ops: u32,
    pub group_space: Option<String>,
    pub min_image_ppi: Option<f64>,
    pub draws: Vec<DrawInventory>,
}

#[derive(Debug, Serialize)]
pub struct DrawInventory {
    pub kind: &'static str,
    pub origin: &'static str,
    pub object: Option<ObjectRef>,
    pub resource: Option<ObjectRef>,
    pub bbox_pt: Option<[f64; 4]>,
    pub fill: Option<PaintInventory>,
    pub stroke: Option<PaintInventory>,
    pub resource_space: Option<String>,
    pub resource_icc_space: Option<String>,
    pub resource_rgb_class: Option<&'static str>,
    pub resource_spot_colorants: Vec<String>,
    pub effective_ppi: Option<[f64; 2]>,
    pub image_is_mask: bool,
    pub font_size_pt: Option<f64>,
    pub font_embedded: Option<bool>,
    pub stroke_width_pt: Option<f64>,
    pub fill_overprint: bool,
    pub stroke_overprint: bool,
    pub overprint_mode: u8,
    pub rendering_intent: String,
}

#[derive(Debug, Serialize)]
pub struct PaintInventory {
    pub family: String,
    pub device_default: Option<String>,
    pub icc_space: Option<String>,
    pub rgb_class: Option<&'static str>,
    pub components: Vec<f32>,
    pub spot_colorants: Vec<String>,
    pub alternate_space: Option<String>,
    pub pattern: Option<String>,
    pub pattern_object: Option<ObjectRef>,
    pub shading_pattern_space: Option<String>,
}

pub(crate) fn inspect(
    document: &DocumentSnapshot,
    limits: &InspectLimits,
) -> Result<InspectionReport, Error> {
    inspect_with_simulation(document, &SimulationTarget::default(), limits)
}

pub(crate) fn inspect_with_simulation(
    document: &DocumentSnapshot,
    target: &SimulationTarget<'_>,
    limits: &InspectLimits,
) -> Result<InspectionReport, Error> {
    let page_count = document.page_count();
    if page_count > limits.max_pages {
        return Err(Error::Limit("pages"));
    }
    let mut ctx = limits.context();
    if ctx.is_cancelled() {
        return Err(Error::Cancelled);
    }
    let metadata = inspect_document_print(document, &mut ctx, &limits.retention)?;
    let doctor = exprim_core::doctor::examine_snapshot(document, Some(&[]));
    let mut javascript = JavaScriptScan {
        document,
        seen: HashSet::new(),
        remaining: limits.max_action_nodes,
    };
    let mut has_javascript =
        doctor.features.has_javascript || javascript.scan(metadata.catalog, &mut ctx)?;
    let mut profiles = BTreeMap::new();
    let mut output_intents = Vec::new();
    let mut embedded_pdfx = None;
    for intent in metadata.output_intents() {
        let profile = intent.profile.and_then(|id| metadata.profile(id));
        if embedded_pdfx.is_none() && intent.subtype.as_deref() == Some(b"GTS_PDFX") {
            embedded_pdfx = profile;
        }
        if let Some(profile) = profile {
            add_profile(&mut profiles, intent.profile_object, profile);
        }
        output_intents.push(OutputIntentSummary {
            object: intent.object.map(Into::into),
            subtype: intent.subtype.as_deref().map(name),
            identifier: intent.output_condition_identifier.clone(),
            output_condition: intent.output_condition.clone(),
            registry_name: intent.registry_name.clone(),
            profile_sha256: profile.map(|profile| hex(&profile.sha256)),
            profile_object: intent.profile_object.map(Into::into),
        });
    }
    let embedded_pdfx = embedded_pdfx.map(|embedded| {
        exprim_color::icc::Profile::parse(&embedded.bytes, &exprim_color::icc::Limits::default())
    });
    let mut reproduction_unavailable = if target.destination_profile.is_none() {
        match &embedded_pdfx {
            None => Some("No embedded PDF/X output-intent profile".into()),
            Some(Err(error)) => Some(format!(
                "Invalid embedded PDF/X output-intent profile: {error}"
            )),
            Some(Ok(_)) => None,
        }
    } else {
        None
    };
    let document_profile = embedded_pdfx
        .as_ref()
        .and_then(|profile| profile.as_ref().ok());
    let lab = exprim_color::cmm::builtin("lab")?;
    let srgb = exprim_color::cmm::builtin("srgb")?;
    let mut predictor = match Predictor::new(target, document_profile, &lab, &srgb, limits) {
        Ok(predictor) => predictor,
        Err(error)
            if target.destination_profile.is_none()
                && target.primary_intent == exprim_color::cmm::Intent::RelativeColorimetric =>
        {
            reproduction_unavailable = Some(format!(
                "Embedded output intent cannot be transformed: {error}"
            ));
            None
        }
        Err(error) => return Err(error),
    };

    let mut spots = BTreeMap::new();
    let mut pages = Vec::new();
    let mut remaining_draws = limits.max_draws;
    for index in 0..page_count {
        let index = PageIndex(index);
        let page = document.page(index)?;
        let mut ctx = limits.context();
        if ctx.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if !has_javascript && let Some(object) = page.object {
            has_javascript = javascript.scan(object, &mut ctx)?;
        }
        let retained = inspect_page_print(document, index, &mut ctx, &limits.retention)?;
        for (id, profile) in retained.icc_profiles() {
            add_profile(&mut profiles, Some(id), profile);
        }
        let user_unit = retained.metadata.user_unit;
        let mut page_report = PageInventory {
            page_index: index.0,
            page_object: page.object.map(Into::into),
            user_unit,
            boxes: boxes(document, &mut ctx, page, user_unit)?,
            color_spaces_used: BTreeMap::new(),
            overprint_ops: 0,
            group_space: retained
                .metadata
                .group
                .as_ref()
                .and_then(|group| group.color_space.as_ref())
                .map(|space| name(&space.family)),
            min_image_ppi: None,
            draws: Vec::new(),
        };
        PageWalker {
            document,
            retained: &retained,
            ctx: &mut ctx,
            page: &mut page_report,
            spots: &mut spots,
            profiles: &profiles,
            remaining_draws: &mut remaining_draws,
            seen_patterns: HashSet::new(),
            vector_evaluated: HashSet::new(),
            images_evaluated: HashSet::new(),
            shadings_evaluated: HashSet::new(),
            catalog: metadata.catalog.into(),
            predictor: predictor.as_mut(),
        }
        .walk(retained.draws(), Matrix::IDENTITY)?;
        pages.push(page_report);
    }
    let reproduction = predictor.map(Predictor::finish);
    if let Some(reproduction) = &reproduction {
        let mut shifts = BTreeMap::new();
        for shift in &reproduction.vector_shifts {
            for name in &shift.spot_colorants {
                shifts.entry(name.as_str()).or_insert(shift.delta_e00);
            }
        }
        for spot in spots.values_mut() {
            spot.process_conversion_delta_e00 = shifts.get(spot.name.as_str()).copied();
        }
    }
    Ok(InspectionReport {
        schema_version: 1,
        catalog: metadata.catalog.into(),
        page_count,
        encrypted: document.structure().trailer.encrypt.is_some(),
        has_javascript,
        output_intents,
        embedded_icc_profiles: profiles.into_values().collect(),
        spot_colorants: spots.into_values().collect(),
        pages,
        reproduction,
        reproduction_unavailable,
    })
}

struct JavaScriptScan<'a> {
    document: &'a DocumentSnapshot,
    seen: HashSet<(ObjectId, bool)>,
    remaining: usize,
}

impl JavaScriptScan<'_> {
    fn scan(&mut self, root: ObjectId, ctx: &mut ParseContext) -> Result<bool, Error> {
        let mut pending = vec![(PdfObject::Reference(root), false)];
        while let Some((item, action_map)) = pending.pop() {
            if ctx.is_cancelled() {
                return Err(Error::Cancelled);
            }
            self.remaining = self
                .remaining
                .checked_sub(1)
                .ok_or(Error::Limit("action tree nodes"))?;
            if let Some(id) = item.as_reference() {
                if self.seen.insert((id, action_map)) {
                    let item = self.document.objects().resolve(self.document, id, ctx)?;
                    pending.push((item.as_ref().clone(), action_map));
                }
                continue;
            }
            if let PdfObject::Array(items) = item {
                if items.len() > self.remaining.saturating_sub(pending.len()) {
                    return Err(Error::Limit("action tree nodes"));
                }
                pending.extend(items.iter().cloned().map(|item| (item, false)));
                continue;
            }
            let Some(dict) = item.as_dict() else {
                continue;
            };
            if self
                .document
                .names()
                .lookup(b"S")
                .and_then(|s| dict.get(s))
                .and_then(PdfObject::as_name)
                .is_some_and(|name| self.document.names().resolve(name).as_ref() == b"JavaScript")
            {
                return Ok(true);
            }
            for (key, item) in dict.iter() {
                let key = self.document.names().resolve(key);
                let relevant = action_map
                    || matches!(
                        key.as_ref(),
                        b"OpenAction"
                            | b"AA"
                            | b"A"
                            | b"Next"
                            | b"Annots"
                            | b"AcroForm"
                            | b"Fields"
                            | b"Kids"
                            | b"Outlines"
                            | b"First"
                    );
                if !relevant {
                    continue;
                }
                if pending.len() >= self.remaining {
                    return Err(Error::Limit("action tree nodes"));
                }
                pending.push((item.clone(), key.as_ref() == b"AA"));
            }
        }
        Ok(false)
    }
}

struct PageWalker<'a, 'report, 'target> {
    document: &'a DocumentSnapshot,
    retained: &'a RetainedPagePrint,
    ctx: &'report mut ParseContext,
    page: &'report mut PageInventory,
    spots: &'report mut BTreeMap<Vec<u8>, SpotColorant>,
    profiles: &'report BTreeMap<[u8; 32], IccSummary>,
    remaining_draws: &'report mut usize,
    seen_patterns: HashSet<PrintPatternId>,
    vector_evaluated: HashSet<PaintId>,
    images_evaluated: HashSet<(ObjectId, Option<exprim_core::print_ir::ColorSpaceId>)>,
    shadings_evaluated: HashSet<*const PdfObject>,
    catalog: ObjectRef,
    predictor: Option<&'report mut Predictor<'target>>,
}

impl PageWalker<'_, '_, '_> {
    fn walk(&mut self, draws: &[PrintDraw], transform: Matrix) -> Result<(), Error> {
        for draw in draws {
            if self.ctx.is_cancelled() {
                return Err(Error::Cancelled);
            }
            *self.remaining_draws = self
                .remaining_draws
                .checked_sub(1)
                .ok_or(Error::Limit("draws"))?;
            let Some(state) = self.retained.state(draw.state) else {
                continue;
            };
            let object = draw.stream_object.map(Into::into);
            let (fill, fill_pattern) = self.paint(draw.fill, object)?;
            let (stroke, stroke_pattern) = self.paint(draw.stroke, object)?;
            let image = draw.image.and_then(|id| self.retained.image(id));
            let shading = draw.shading.and_then(|id| self.retained.shading(id));
            let source_space = image
                .and_then(|image| image.color_space)
                .or(shading.and_then(|shading| shading.color_space));
            let (resource_space, resource_icc_space, resource_rgb_class, resource_spot_colorants) =
                if let Some(space) = source_space.and_then(|id| self.retained.color_space(id)) {
                    let effective = space.device_default.as_ref().unwrap_or(&space.declared);
                    let (family, spots, _) = self.space(&space.declared, object)?;
                    if space.device_default.is_some() {
                        self.space(effective, object)?;
                    }
                    (
                        Some(family),
                        self.icc_space(effective),
                        self.rgb_class(effective)?,
                        spots,
                    )
                } else {
                    (None, None, None, Vec::new())
                };
            let effective_ppi = image.and_then(|image| {
                let placement = image.transform.then(transform);
                let [width, height] = image.pixels.map(f64::from);
                let unit = self.page.user_unit;
                let ppi = [
                    width * 72.0 / (placement.a.hypot(placement.b) * unit),
                    height * 72.0 / (placement.c.hypot(placement.d) * unit),
                ];
                ppi.iter()
                    .all(|&value| value > 0.0 && value.is_finite())
                    .then_some(ppi)
            });
            if let Some([x, y]) = effective_ppi {
                let min = x.min(y);
                self.page.min_image_ppi =
                    Some(self.page.min_image_ppi.map_or(min, |old| old.min(min)));
            }
            if (state.stroke_overprint && stroke.is_some())
                || (state.fill_overprint && (fill.is_some() || source_space.is_some()))
            {
                self.page.overprint_ops += 1;
            }
            let user_unit = self.page.user_unit;
            let inventory = DrawInventory {
                kind: match draw.kind {
                    PrintDrawKind::Path => "path",
                    PrintDrawKind::Text => "text",
                    PrintDrawKind::Image => "image",
                    PrintDrawKind::Shading => "shading",
                },
                origin: draw.origin.name(),
                object,
                resource: draw.resource_object.map(Into::into),
                bbox_pt: draw
                    .bounds
                    .map(|bounds| rect_points(transform.transform_rect(bounds), user_unit))
                    .filter(|bounds| bounds.iter().all(|n| n.is_finite())),
                fill,
                stroke,
                resource_space,
                resource_icc_space,
                resource_rgb_class,
                resource_spot_colorants,
                effective_ppi,
                image_is_mask: image.is_some_and(|image| image.is_mask),
                font_size_pt: draw
                    .font_size
                    .map(|size| f64::from(size) * transform.c.hypot(transform.d) * user_unit)
                    .filter(|n| n.is_finite()),
                font_embedded: draw.font_embedded,
                stroke_width_pt: draw
                    .stroke_width
                    .map(|width| {
                        f64::from(width)
                            * transform
                                .a
                                .hypot(transform.b)
                                .max(transform.c.hypot(transform.d))
                            * user_unit
                    })
                    .filter(|n| n.is_finite()),
                fill_overprint: state.fill_overprint,
                stroke_overprint: state.stroke_overprint,
                overprint_mode: state.overprint_mode,
                rendering_intent: intent(
                    image
                        .and_then(|image| image.intent.as_ref())
                        .unwrap_or(&state.rendering_intent),
                ),
            };
            self.predict(draw, &inventory);
            if self.ctx.is_cancelled() {
                return Err(Error::Cancelled);
            }
            self.page.draws.push(inventory);

            for id in [fill_pattern, stroke_pattern].into_iter().flatten() {
                if self.seen_patterns.insert(id)
                    && let Some(pattern) = self.retained.pattern(id)
                    && let PrintPatternKind::Tiling { draws, .. } = &pattern.kind
                {
                    self.walk(draws, pattern.transform.then(transform))?
                }
            }
        }
        Ok(())
    }

    fn predict(&mut self, draw: &PrintDraw, inventory: &DrawInventory) {
        let Some(predictor) = self.predictor.as_deref_mut() else {
            return;
        };
        let bounds = inventory.bbox_pt;
        let location = ReproductionLocation {
            page: self.page.page_index + 1,
            obj_ref: inventory
                .object
                .or(self.page.page_object)
                .unwrap_or(self.catalog),
            resource_obj: inventory.resource,
            bbox_pt: bounds.unwrap_or(self.page.boxes.crop),
            bbox_is_page_fallback: bounds.is_none(),
        };
        let page = SamplePage {
            document: self.document,
            retained: self.retained,
        };
        for (id, report) in [
            (draw.fill, &inventory.fill),
            (draw.stroke, &inventory.stroke),
        ] {
            let Some(id) = id.filter(|id| self.vector_evaluated.insert(*id)) else {
                continue;
            };
            let Some(paint) = self.retained.paint(id) else {
                continue;
            };
            let Some(space) = self.retained.color_space(paint.space) else {
                continue;
            };
            if paint.pattern_id.is_some() && paint.components.is_empty() {
                if let Some(pattern) = paint.pattern_id.and_then(|id| self.retained.pattern(id))
                    && let PrintPatternKind::Shading {
                        color_space,
                        definition,
                        object,
                        ..
                    } = &pattern.kind
                    && self
                        .shadings_evaluated
                        .insert(std::sync::Arc::as_ptr(definition))
                {
                    let mut origin = location.clone();
                    origin.resource_obj = object.or(pattern.object).map(Into::into);
                    predictor.shading(&page, *color_space, definition, origin, self.ctx);
                }
                continue;
            }
            if report
                .as_ref()
                .is_some_and(|paint| paint.spot_colorants == ["None"])
            {
                continue;
            }
            predictor.vector(
                &page,
                space.device_default.as_ref().unwrap_or(&space.declared),
                &paint.components,
                report
                    .as_ref()
                    .map_or_else(Vec::new, |paint| paint.spot_colorants.clone()),
                location.clone(),
                self.ctx,
            );
        }
        if let Some(shading) = draw.shading.and_then(|id| self.retained.shading(id))
            && self
                .shadings_evaluated
                .insert(std::sync::Arc::as_ptr(&shading.definition))
        {
            predictor.shading(
                &page,
                shading.color_space,
                &shading.definition,
                location.clone(),
                self.ctx,
            );
        }
        if let Some(image) = draw
            .image
            .and_then(|id| self.retained.image(id))
            .filter(|image| !image.is_mask)
            && image
                .object
                .is_none_or(|object| self.images_evaluated.insert((object, image.color_space)))
        {
            if let Some(space) = image
                .color_space
                .and_then(|id| self.retained.color_space(id))
            {
                predictor.image(
                    &page,
                    space.device_default.as_ref().unwrap_or(&space.declared),
                    image,
                    location,
                    self.ctx,
                );
            } else {
                predictor.unsampled("Image with implicit or unknown colour space");
            }
        }
    }

    fn paint(
        &mut self,
        id: Option<PaintId>,
        object: Option<ObjectRef>,
    ) -> Result<(Option<PaintInventory>, Option<PrintPatternId>), Error> {
        let Some(paint) = id.and_then(|id| self.retained.paint(id)) else {
            return Ok((None, None));
        };
        let Some(space) = self.retained.color_space(paint.space) else {
            return Ok((None, None));
        };
        let (family, mut spot_colorants, alternate_space) = self.space(&space.declared, object)?;
        let pattern = paint.pattern_id.and_then(|id| self.retained.pattern(id));
        let shading = pattern.and_then(|pattern| match &pattern.kind {
            PrintPatternKind::Shading { color_space, .. } => {
                color_space.and_then(|id| self.retained.color_space(id))
            }
            _ => None,
        });
        let effective = shading.unwrap_or(space);
        let effective = effective
            .device_default
            .as_ref()
            .unwrap_or(&effective.declared);
        let icc_space = self.icc_space(effective);
        let rgb_class = self.rgb_class(effective)?;
        let shading_pattern_space = if shading.is_some() {
            let (family, spots, _) = self.space(
                effective,
                pattern
                    .and_then(|pattern| pattern.object)
                    .map(Into::into)
                    .or(object),
            )?;
            spot_colorants = spots;
            Some(family)
        } else {
            None
        };
        let device_default = space
            .device_default
            .as_ref()
            .map(|declared| self.space(declared, object))
            .transpose()?
            .map(|(family, _, _)| family);
        Ok((
            Some(PaintInventory {
                family,
                device_default,
                icc_space,
                rgb_class,
                components: paint.components.to_vec(),
                spot_colorants,
                alternate_space,
                pattern: paint.pattern.as_deref().map(name),
                pattern_object: paint
                    .pattern_id
                    .and_then(|id| self.retained.pattern(id))
                    .and_then(|pattern| pattern.object)
                    .map(Into::into),
                shading_pattern_space,
            }),
            paint.pattern_id,
        ))
    }

    fn icc_space(&self, declared: &ColorSpaceDeclaration) -> Option<String> {
        let embedded = self.retained.icc_profile(declared.icc_object()?)?;
        self.profiles.get(&embedded.sha256)?.device_space.clone()
    }

    fn rgb_class(
        &mut self,
        declared: &ColorSpaceDeclaration,
    ) -> Result<Option<&'static str>, Error> {
        let mut space = declared.clone();
        for _ in 0..8 {
            match space.family.as_ref() {
                b"DeviceRGB" => return Ok(Some("DeviceRGB")),
                b"CalRGB" => return Ok(Some("CalRGB")),
                b"ICCBased" => {
                    return Ok(
                        (self.icc_space(&space).as_deref() == Some("RGB ")).then_some("ICCBased")
                    );
                }
                b"Indexed" | b"Pattern" => {
                    let Some(alternate) = space.alternate(self.document, self.ctx)? else {
                        return Ok(None);
                    };
                    space = alternate;
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    fn space(
        &mut self,
        declared: &ColorSpaceDeclaration,
        object: Option<ObjectRef>,
    ) -> Result<(String, Vec<String>, Option<String>), Error> {
        let family = name(&declared.family);
        let alternate = declared
            .alternate(self.document, self.ctx)?
            .map(|child| name(&child.family));
        let colorants = declared
            .spot_colorants(self.document, self.ctx)?
            .unwrap_or_default();
        let mut labels = Vec::new();
        for bytes in colorants {
            let label = name(&bytes);
            let spot = self
                .spots
                .entry(bytes.to_vec())
                .or_insert_with(|| SpotColorant {
                    name: label.clone(),
                    special: matches!(bytes.as_ref(), b"All" | b"None"),
                    alternate_spaces: BTreeSet::new(),
                    pages: BTreeSet::new(),
                    first_object: object,
                    process_conversion_delta_e00: None,
                });
            if let Some(alternate) = &alternate {
                spot.alternate_spaces.insert(alternate.clone());
            }
            spot.pages.insert(self.page.page_index);
            labels.push(label);
        }
        *self
            .page
            .color_spaces_used
            .entry(family.clone())
            .or_default() += 1;
        Ok((family, labels, alternate))
    }
}

fn boxes(
    document: &DocumentSnapshot,
    ctx: &mut ParseContext,
    page: &PageRef,
    unit: f64,
) -> Result<PageBoxes, Error> {
    let object = page
        .object
        .map(|id| document.objects().resolve(document, id, ctx))
        .transpose()?;
    let mut explicitly_declared = |key| -> Result<bool, Error> {
        let Some(value) = object
            .as_deref()
            .and_then(PdfObject::as_dict)
            .and_then(|dict| document.names().lookup(key).and_then(|key| dict.get(key)))
        else {
            return Ok(false);
        };
        let area = if let Some(id) = value.as_reference() {
            document
                .objects()
                .resolve(document, id, ctx)?
                .as_ref()
                .clone()
        } else {
            value.clone()
        };
        let PdfObject::Array(values) = area else {
            return Ok(false);
        };
        let [x0, y0, x1, y1] = values.as_ref() else {
            return Ok(false);
        };
        let mut corners = [0.0; 4];
        for (corner, field) in corners.iter_mut().zip([x0, y0, x1, y1]) {
            let number = if let Some(id) = field.as_reference() {
                document.objects().resolve(document, id, ctx)?.as_number()
            } else {
                field.as_number()
            };
            let Some(value) = number.filter(|value| value.is_finite()) else {
                return Ok(false);
            };
            *corner = value;
        }
        Ok(corners[0] != corners[2] && corners[1] != corners[3])
    };
    let points = |r: [f64; 4]| r.map(|value| value * unit);
    let boxes = PageBoxes {
        media: points(page.media_box),
        crop: points(page.crop_box),
        trim: points(page.trim_box),
        bleed: points(page.bleed_box),
        art: points(page.art_box),
        trim_explicit: explicitly_declared(b"TrimBox")?,
        bleed_explicit: explicitly_declared(b"BleedBox")?,
    };
    if [boxes.media, boxes.crop, boxes.trim, boxes.bleed, boxes.art]
        .iter()
        .flatten()
        .any(|n| !n.is_finite())
    {
        return Err(Error::Limit("page box scale"));
    }
    Ok(boxes)
}

fn rect_points(rect: Rect, unit: f64) -> [f64; 4] {
    [rect.x0, rect.y0, rect.x1, rect.y1].map(|n| n * unit)
}

fn add_profile(
    profiles: &mut BTreeMap<[u8; 32], IccSummary>,
    object: Option<ObjectId>,
    embedded: &EmbeddedIccProfile,
) {
    let summary = profiles.entry(embedded.sha256).or_insert_with(|| {
        let mut summary = IccSummary {
            sha256: hex(&embedded.sha256),
            bytes: embedded.bytes.len(),
            objects: BTreeSet::new(),
            device_space: None,
            pcs: None,
            description: None,
            parse_error: None,
        };
        match exprim_color::icc::Profile::parse(
            &embedded.bytes,
            &exprim_color::icc::Limits::default(),
        ) {
            Ok(profile) => {
                summary.device_space = Some(name(&profile.space));
                summary.pcs = Some(name(&profile.pcs));
                summary.description = profile.description().ok().flatten();
            }
            Err(error) => summary.parse_error = Some(error.to_string()),
        }
        summary
    });
    if let Some(object) = object {
        summary.objects.insert(object.into());
    }
}

fn name(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn intent(intent: &PdfRenderingIntent) -> String {
    match intent {
        PdfRenderingIntent::RelativeColorimetric => "RelativeColorimetric".into(),
        PdfRenderingIntent::AbsoluteColorimetric => "AbsoluteColorimetric".into(),
        PdfRenderingIntent::Perceptual => "Perceptual".into(),
        PdfRenderingIntent::Saturation => "Saturation".into(),
        PdfRenderingIntent::Other(name_bytes) => name(name_bytes),
    }
}
