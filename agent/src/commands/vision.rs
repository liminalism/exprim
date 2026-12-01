//! The GPU vision tools of the services: `pdf_layout`, and `pdf_render`
//! with `dewarp`. The models and the GPU are in [`crate::vision`].

use std::ops::ControlFlow;
use std::time::Instant;

use anyhow::{Result, bail};
use exprim::document::{DocumentSnapshot, PageIndex};
use exprim::render_cpu::{CpuBackend, CpuBackendOptions};
use exprim::text::{TextPage, TextPageOptions};
use image::RgbImage;
use serde_json::{Value, json};

use crate::bounds::Bounds;
use crate::commands::render::{self, EncodedImage, RenderSpec};
use crate::commands::text::PageState;
use crate::commands::{PageOutcome, default_annotations, for_pages, page_compiler, parse_context};
use crate::pages::{PageZero, parse_page_range, parse_scan_range};
use crate::views::round2;
use crate::vision::{self, dewarp, layout, regions};

use super::serve::Reply;

/// Pages one layout request looks at unless the caller sets a lower limit.
pub(crate) const LAYOUT_MAX_PAGES: u32 = 20;
/// Pages rendered side by side for the layout model. The model runs one
/// page at a time on the GPU; a second worker renders the next page while
/// it does. More workers only compete for the cores the model's own
/// pre-processing needs (a 20-page call on a 16-thread laptop took longer
/// with one worker per core than one page per call did).
const LAYOUT_THREADS: u32 = 2;
/// Longest edge, in pixels, of the page raster the layout model looks at.
const LAYOUT_EDGE: u32 = 1600;
/// Characters of a region's own text quoted in a layout result.
const SNIPPET_CHARS: usize = 80;
/// Resolution a page is rendered at to be flattened: Lege flattens PDF pages
/// from renders of 2400 px or more.
const DEWARP_DPI: f64 = 300.0;
const DEWARP_EDGE: u32 = 4000;

/// What a `pdf_layout` request asks for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayoutRequest {
    pub min_confidence: f32,
    /// Also return each page with its regions drawn on it.
    pub draw: bool,
    /// Size and encoding of the drawn pages.
    pub spec: RenderSpec,
    pub inline_max_pages: usize,
    pub bounds: Bounds,
}

/// One page's layout, before it is reported.
struct PageLayout {
    width: u32,
    height: u32,
    render_ms: f64,
    detect_ms: f64,
    regions: Vec<Value>,
    lines: Vec<String>,
    drawn: Option<EncodedImage>,
}

pub(crate) fn layout_reply(
    snapshot: &DocumentSnapshot,
    pages: Option<&str>,
    request: &LayoutRequest,
) -> Result<Reply> {
    let limit = match request.bounds.scan_pages {
        0 => LAYOUT_MAX_PAGES,
        asked => asked.min(LAYOUT_MAX_PAGES),
    };
    let scan = parse_scan_range(pages, snapshot.page_count(), limit)?;
    if request.draw && scan.pages.len() > request.inline_max_pages {
        bail!(
            "{} pages selected; draw=true returns at most {} page images per request: select fewer pages",
            scan.pages.len(),
            request.inline_max_pages
        );
    }
    let loaded = vision::layout_engine()?;
    let engine = loaded.engine.as_ref();
    let mut warnings = scan.warnings;
    let mut entries = Vec::with_capacity(scan.pages.len());
    let mut lines = Vec::new();
    let mut images = Vec::new();
    let mut stopped = None;
    let mut region_count = 0usize;
    for_pages(
        &scan.pages,
        LAYOUT_THREADS,
        || PageState::new(false),
        |state, page, page_warnings| {
            page_layout(snapshot, state, page, engine, request, page_warnings)
        },
        |index, page, outcome, page_warnings| {
            let mut entry = json!({ "page": page.one_based(), "page_index": page.0 });
            let mut header = format!("--- page {}", page.one_based());
            match outcome {
                PageOutcome::TimedOut => {
                    stopped = Some(crate::deadline::message(index, scan.pages.len()));
                    return ControlFlow::Break(());
                }
                PageOutcome::Failed(error) => {
                    header.push_str(&format!(": error: {error:#}"));
                    entry["error"] = json!(format!("{error:#}"));
                }
                PageOutcome::Done(found) => {
                    region_count += found.regions.len();
                    header.push_str(&format!(
                        ": {} region{}",
                        found.regions.len(),
                        if found.regions.len() == 1 { "" } else { "s" }
                    ));
                    entry["raster"] = json!({ "width": found.width, "height": found.height });
                    entry["render_ms"] = json!(found.render_ms);
                    entry["detect_ms"] = json!(found.detect_ms);
                    entry["regions"] = Value::Array(found.regions);
                    lines.push(format!("{header} ---"));
                    lines.extend(found.lines);
                    images.extend(found.drawn);
                    header.clear();
                }
            }
            if !header.is_empty() {
                lines.push(format!("{header} ---"));
            }
            for warning in &page_warnings {
                lines.push(format!("warning: p.{}: {warning}", page.one_based()));
            }
            if !page_warnings.is_empty() {
                entry["warnings"] = json!(page_warnings);
            }
            entries.push(entry);
            ControlFlow::Continue(())
        },
    );
    if let Some(reason) = &stopped {
        warnings.push(reason.clone());
    }
    let covered = entries.len();
    let mut summary = format!(
        "layout of {covered} of {} pages: {region_count} regions ({} on the GPU",
        snapshot.page_count(),
        layout::MODEL_NAME
    );
    if let Some(init) = loaded.init {
        summary.push_str(&format!(
            "; loaded on this call in {:.2} s",
            init.as_secs_f64()
        ));
    }
    summary.push(')');
    lines.insert(0, summary);
    let next_page = match stopped {
        Some(_) => scan.pages.get(covered).map(|page| page.one_based()),
        None => scan.next_page,
    };
    let value = json!({
        "page_count": snapshot.page_count(),
        "pages_selected": scan.selected,
        "truncated": next_page.is_some(),
        "next_page": next_page,
        "model": {
            "name": layout::MODEL_NAME,
            "file": loaded.engine.model_path().file_name().map(|name| name.to_string_lossy()),
            "labels": layout::LABELS,
        },
        "init_ms": loaded.init.map(vision::millis),
        "unit": "pdf_points",
        "pages": entries,
        "warnings": warnings,
    });
    let text = super::serve::text_of(&warnings, lines);
    Ok(Reply {
        value,
        text,
        images,
    })
}

fn page_layout(
    snapshot: &DocumentSnapshot,
    state: &mut PageState,
    page: PageZero,
    engine: &layout::LayoutEngine,
    request: &LayoutRequest,
    warnings: &mut Vec<String>,
) -> Result<PageLayout> {
    let backend = state
        .ocr_backend
        .get_or_insert_with(|| CpuBackend::new(CpuBackendOptions::default()));
    let started = Instant::now();
    let (image, device) =
        vision::render_rgb(snapshot, &state.compiler, page, 300.0, LAYOUT_EDGE, backend)?;
    let render_ms = vision::millis(started.elapsed());
    let inverse = device
        .invert()
        .ok_or_else(|| anyhow::anyhow!("page transform is not invertible"))?;
    let (found, took) = engine.detect(&image, request.min_confidence)?;
    let detect_ms = vision::millis(took);
    let text_page = native_text(snapshot, state, page, warnings);

    let mut regions_out = Vec::with_capacity(found.len());
    let mut lines = Vec::with_capacity(found.len());
    for (number, region) in found.iter().enumerate() {
        let bbox = regions::to_pixels(region.bbox.map(f64::from), inverse);
        let confidence = f64::from((region.confidence * 1000.0).round()) / 1000.0;
        let snippet = text_page
            .as_ref()
            .map(|text| snippet_in(text, bbox))
            .unwrap_or_default();
        let [x0, y0, x1, y1] = bbox.map(round2);
        let mut line = format!(
            "{}. {} {confidence:.2} [{x0},{y0},{x1},{y1}]",
            number + 1,
            region.label
        );
        if !snippet.is_empty() {
            line.push_str(&format!(" \"{snippet}\""));
        }
        lines.push(line);
        let mut entry = json!({
            "label": region.label,
            "confidence": confidence,
            "bbox": [x0, y0, x1, y1],
            "furniture": layout::is_furniture(region.label),
        });
        if !snippet.is_empty() {
            entry["text_start"] = json!(snippet);
        }
        regions_out.push(entry);
    }
    let drawn = match request.draw {
        true => Some(draw_regions(image.clone(), &found, &request.spec)?),
        false => None,
    };
    Ok(PageLayout {
        width: image.width(),
        height: image.height(),
        render_ms,
        detect_ms,
        regions: regions_out,
        lines,
        drawn,
    })
}

/// The page's own text layer, when it has one worth quoting.
fn native_text(
    snapshot: &DocumentSnapshot,
    state: &mut PageState,
    page: PageZero,
    warnings: &mut Vec<String>,
) -> Option<TextPage> {
    let mut ctx = parse_context();
    let compiled = match state
        .compiler
        .compile_semantic(snapshot, PageIndex(page.0), &mut ctx)
    {
        Ok(compiled) => compiled,
        Err(error) => {
            warnings.push(format!("no text quoted: the text layer failed: {error:#}"));
            return None;
        }
    };
    let text_page =
        TextPage::build_with_cache(&compiled, &TextPageOptions::default(), &mut state.glyphs);
    (text_page.char_count() > 0).then_some(text_page)
}

/// The first words whose centres fall inside `bbox`, on one line.
fn snippet_in(text_page: &TextPage, bbox: [f64; 4]) -> String {
    let mut snippet = String::new();
    for word in text_page.words() {
        let (x, y) = (
            (word.bbox.x0 + word.bbox.x1) / 2.0,
            (word.bbox.y0 + word.bbox.y1) / 2.0,
        );
        if x < bbox[0] || x > bbox[2] || y < bbox[1] || y > bbox[3] {
            continue;
        }
        let text: String = word.text.chars().filter(|c| !c.is_control()).collect();
        if snippet.chars().count() + text.chars().count() > SNIPPET_CHARS {
            snippet.push('…');
            break;
        }
        if !snippet.is_empty() {
            snippet.push(' ');
        }
        snippet.push_str(text.trim());
    }
    snippet
}

/// Outline colour of a label on a drawn page.
fn label_colour(label: &str) -> [u8; 3] {
    match label {
        "text" => [0, 90, 220],
        "heading" => [160, 0, 200],
        "caption" => [0, 150, 150],
        "footnote" => [170, 100, 0],
        "table" => [0, 160, 0],
        "figure" => [230, 0, 0],
        "marginalia" => [120, 120, 0],
        "ornament" => [230, 0, 140],
        "running-header" | "running-footer" | "page-number" => [120, 120, 120],
        _ => [255, 120, 0],
    }
}

/// The page with each region outlined in its label's colour and numbered
/// in reading order, scaled and encoded as `spec` asks.
fn draw_regions(
    mut image: RgbImage,
    found: &[layout::Detection],
    spec: &RenderSpec,
) -> Result<EncodedImage> {
    let thickness = (image.width().max(image.height()) / 500).max(2);
    for (number, region) in found.iter().enumerate() {
        let colour = image::Rgb(label_colour(region.label));
        let [x0, y0, x1, y1] = region.bbox.map(|edge| edge.max(0.0) as u32);
        outline(&mut image, [x0, y0, x1, y1], thickness, colour);
        // The number sits on the box's top edge, outside it where there is
        // room, so it hides as little of the region as it can.
        let badge = 7 * number_cell(&image);
        draw_number(&mut image, x0, y0.saturating_sub(badge), number + 1, colour);
    }
    encode_fitted(image, spec)
}

fn outline(image: &mut RgbImage, bbox: [u32; 4], thickness: u32, colour: image::Rgb<u8>) {
    let (width, height) = image.dimensions();
    let [x0, y0, x1, y1] = [
        bbox[0].min(width - 1),
        bbox[1].min(height - 1),
        bbox[2].min(width - 1),
        bbox[3].min(height - 1),
    ];
    for t in 0..thickness {
        for x in x0..=x1 {
            image.put_pixel(x, (y0 + t).min(height - 1), colour);
            image.put_pixel(x, y1.saturating_sub(t), colour);
        }
        for y in y0..=y1 {
            image.put_pixel((x0 + t).min(width - 1), y, colour);
            image.put_pixel(x1.saturating_sub(t), y, colour);
        }
    }
}

/// 3 x 5 digit glyphs, one row per entry, high bit on the left.
const DIGITS: [[u8; 5]; 10] = [
    [0b111, 0b101, 0b101, 0b101, 0b111],
    [0b010, 0b110, 0b010, 0b010, 0b111],
    [0b111, 0b001, 0b111, 0b100, 0b111],
    [0b111, 0b001, 0b111, 0b001, 0b111],
    [0b101, 0b101, 0b111, 0b001, 0b001],
    [0b111, 0b100, 0b111, 0b001, 0b111],
    [0b111, 0b100, 0b111, 0b101, 0b111],
    [0b111, 0b001, 0b001, 0b001, 0b001],
    [0b111, 0b101, 0b111, 0b101, 0b111],
    [0b111, 0b101, 0b111, 0b001, 0b111],
];

/// The size of one dot of a drawn digit.
fn number_cell(image: &RgbImage) -> u32 {
    (image.width().max(image.height()) / 400).max(2)
}

/// A region number, white on the label colour, at (`left`, `top`).
fn draw_number(image: &mut RgbImage, left: u32, top: u32, number: usize, colour: image::Rgb<u8>) {
    let cell = number_cell(image);
    let digits: Vec<usize> = number
        .to_string()
        .bytes()
        .map(|digit| usize::from(digit - b'0'))
        .collect();
    let width = (digits.len() as u32 * 4 + 1) * cell;
    let height = 7 * cell;
    fill(image, [left, top, left + width, top + height], colour);
    for (index, digit) in digits.iter().enumerate() {
        let glyph_left = left + (index as u32 * 4 + 1) * cell;
        draw_digit(image, glyph_left, top + cell, cell, *digit);
    }
}

/// One white digit, its dots `cell` pixels square, from (`left`, `top`).
fn draw_digit(image: &mut RgbImage, left: u32, top: u32, cell: u32, digit: usize) {
    let white = image::Rgb([255, 255, 255]);
    for (row, bits) in DIGITS[digit].iter().enumerate() {
        let y = top + row as u32 * cell;
        for column in (0..3u32).filter(|column| bits & (0b100 >> column) != 0) {
            let x = left + column * cell;
            fill(image, [x, y, x + cell, y + cell], white);
        }
    }
}

fn fill(image: &mut RgbImage, bbox: [u32; 4], colour: image::Rgb<u8>) {
    let (width, height) = image.dimensions();
    for y in bbox[1]..bbox[3].min(height) {
        for x in bbox[0]..bbox[2].min(width) {
            image.put_pixel(x, y, colour);
        }
    }
}

/// Scale `image` down to the spec's longest edge, if it has one, and encode.
fn encode_fitted(image: RgbImage, spec: &RenderSpec) -> Result<EncodedImage> {
    let longest = image.width().max(image.height());
    let image = match spec.max_edge {
        Some(edge) if edge < longest => {
            let ratio = f64::from(edge) / f64::from(longest);
            let width = ((f64::from(image.width()) * ratio).round() as u32).max(1);
            let height = ((f64::from(image.height()) * ratio).round() as u32).max(1);
            image::imageops::resize(&image, width, height, image::imageops::FilterType::Triangle)
        }
        _ => image,
    };
    render::encode_rgb(spec, &image)
}

/// `pdf_render dewarp=true`: each page rendered, flattened when the
/// flattener judges it curved (a spread becomes two images), and returned
/// or written like any render.
pub(crate) fn dewarp_render(
    snapshot: &DocumentSnapshot,
    pages: Option<&str>,
    spec: &RenderSpec,
    output: Option<&str>,
    stem: &str,
    inline_max_pages: usize,
) -> Result<Reply> {
    if spec.crop.is_some() {
        bail!("dewarp=true renders whole pages; crop does not apply to a flattened page");
    }
    let (selection, mut warnings) =
        parse_page_range(Some(pages.unwrap_or("1")), snapshot.page_count(), 0)?;
    if output.is_none() && selection.len() > inline_max_pages {
        bail!(
            "{} pages selected; at most {inline_max_pages} come back inline per request: select fewer pages or give an output path",
            selection.len()
        );
    }
    let loaded = vision::flattener()?;
    if let Some(init) = loaded.init {
        warnings.push(format!(
            "the dewarp model was loaded on this call in {:.2} s",
            init.as_secs_f64()
        ));
    }
    let compiler = page_compiler(false, default_annotations());
    let backend = CpuBackend::new(CpuBackendOptions::default());
    let selected = selection.len();
    let mut entries = Vec::with_capacity(selected);
    let mut lines = Vec::with_capacity(selection.len());
    let mut images = Vec::new();
    for page in selection {
        if crate::deadline::expired() {
            warnings.push(crate::deadline::message(entries.len(), selected));
            break;
        }
        let started = Instant::now();
        let (photo, _) =
            vision::render_rgb(snapshot, &compiler, page, DEWARP_DPI, DEWARP_EDGE, &backend)?;
        let render_ms = vision::millis(started.elapsed());
        let started = Instant::now();
        let flattened = flatten_page(&loaded.engine, &photo, &mut warnings, page);
        let dewarp_ms = vision::millis(started.elapsed());
        let several = flattened.parts > 1;
        let mut parts = Vec::with_capacity(flattened.images.len());
        for (part, flat) in flattened.images.into_iter().enumerate() {
            let encoded = encode_fitted(flat, spec)?;
            let path = output
                .map(|template| output_path(template, page, stem, several.then_some(part + 1)))
                .unwrap_or_default();
            parts.push(json!({ "bytes": encoded.bytes.len(), "format": encoded.format.name(), "path": path }));
            match output {
                Some(_) => render::write_image(&path, &encoded.bytes)?,
                None => images.push(encoded),
            }
        }
        lines.push(format!(
            "page {}: {} (bend score {:.2}, spread score {:.2}); rendered in {render_ms:.0} ms, flattened in {dewarp_ms:.0} ms",
            page.one_based(),
            flattened.outcome,
            flattened.bend,
            flattened.spread
        ));
        entries.push(json!({
            "page": page.one_based(),
            "page_index": page.0,
            "dewarped": flattened.parts > 0,
            "outcome": flattened.outcome,
            "bend": round2(f64::from(flattened.bend)),
            "spread": round2(f64::from(flattened.spread)),
            "images": parts,
            "render_ms": render_ms,
            "dewarp_ms": dewarp_ms,
        }));
    }
    warnings.push(
        "a flattened page is a new image: PDF boxes do not apply to it (crop, bbox and search boxes refer to the page as rendered)"
            .to_owned(),
    );
    let text = super::serve::text_of(&warnings, lines);
    Ok(Reply {
        value: json!({ "pages": entries, "warnings": warnings }),
        text,
        images,
    })
}

/// A page after the flattener: its images (one, or two for a spread; the
/// page as rendered when it was left alone) and what was decided.
struct Flattened {
    images: Vec<RgbImage>,
    /// Flattened pages; 0 when the page was left as rendered.
    parts: usize,
    outcome: String,
    bend: f32,
    spread: f32,
}

fn flatten_page(
    flattener: &dewarp::Flattener,
    photo: &RgbImage,
    warnings: &mut Vec<String>,
    page: PageZero,
) -> Flattened {
    let unchanged = |outcome: String, bend: f32, spread: f32| Flattened {
        images: vec![photo.clone()],
        parts: 0,
        outcome,
        bend,
        spread,
    };
    let survey = match flattener.survey(photo, &dewarp::Settings::default()) {
        Ok(survey) => survey,
        Err(error) => {
            warnings.push(format!(
                "p.{}: left as rendered: {error:#}",
                page.one_based()
            ));
            return unchanged(
                "left as rendered: the flattener failed".to_owned(),
                0.0,
                0.0,
            );
        }
    };
    let dewarp::PhotoPlan::Pages(grids) = &survey.plan else {
        return unchanged(
            "looks flat; returned as rendered".to_owned(),
            survey.bend,
            survey.spread,
        );
    };
    let flat: Option<Vec<RgbImage>> = grids
        .iter()
        .map(|grid| dewarp::render_page(photo, grid))
        .collect();
    let Some(images) = flat else {
        return unchanged(
            "left as rendered: the flattened page has no extent".to_owned(),
            survey.bend,
            survey.spread,
        );
    };
    let parts = images.len();
    Flattened {
        images,
        parts,
        outcome: if parts > 1 {
            format!("flattened into {parts} pages (a spread)")
        } else {
            "flattened".to_owned()
        },
        bend: survey.bend,
        spread: survey.spread,
    }
}

/// Where one flattened image of `page` is written: the output template
/// expanded, and for a spread the part number added.
fn output_path(template: &str, page: PageZero, stem: &str, part: Option<usize>) -> String {
    let path = render::expand_template(template, page.one_based(), page.0, stem);
    match part {
        Some(part) => part_path(&path, part),
        None => path,
    }
}

/// `out.png` -> `out-2.png`: the second page of a flattened spread.
fn part_path(path: &str, part: usize) -> String {
    match path.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() && !extension.contains(['/', '\\']) => {
            format!("{stem}-{part}.{extension}")
        }
        _ => format!("{path}-{part}"),
    }
}
