//! GPU vision for the agent tools: page layout detection (Lege's RF-DETR-S
//! book layout model) and page flattening (Lege-Dewarp), both on lege-gpu's
//! wgpu runtime.
//!
//! * **Lazy and shared.** Nothing touches the GPU until a tool asks for a
//!   model. The first request initialises the wgpu device and compiles the
//!   model; every later request in the same server process reuses both, as
//!   the document cache reuses opened files. lege-gpu keeps one device per
//!   process, so the layout model, the flattener and (on Linux and macOS) the
//!   PP-OCR engine share it.
//! * **Which GPU.** lege-gpu tries the adapters in the order discrete,
//!   integrated, other, virtual, CPU, and takes the first whose driver gives
//!   it a device: an integrated GPU is used when there is no discrete one.
//!   Only a software (CPU-type) adapter is refused for the models, which are
//!   impractically slow there; the tool then says the GPU is unavailable.
//! * **Failures.** No hardware adapter is remembered for the life of the
//!   process (it does not appear between two calls); a missing model file is
//!   not, so copying it into place works without a restart. Either way the
//!   tool that needed it fails with a clear error and the server goes on.

pub mod dewarp;
pub mod layout;
pub mod models;
pub mod regions;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};
use exprim::document::{DocumentSnapshot, PageIndex};
use exprim::page_ir::{DeviceSize, Matrix};
use exprim::render_api::{
    AnnotationMode, Background, OutputFormat, OutputResidency, PageTransform, RenderQuality,
    RenderRequest,
};
use exprim::render_cpu::CpuBackend;
use image::{GrayImage, RgbImage};

use crate::commands::{parse_context, render::display_matrix, render_limits};
use crate::pages::PageZero;

/// A shared engine and, when this call created it, how long that took.
#[derive(Debug)]
pub struct Loaded<T> {
    pub engine: Arc<T>,
    pub init: Option<Duration>,
}

enum Slot<T> {
    Empty,
    Ready(Arc<T>),
    /// Remembered for the life of the process: no GPU adapter.
    Unavailable(String),
}

/// Why an engine could not be built.
enum InitError {
    /// No usable hardware GPU: remembered.
    NoGpu(String),
    /// Anything else (a missing or unreadable model): tried again next call.
    Other(anyhow::Error),
}

fn shared<T>(
    slot: &Mutex<Slot<T>>,
    what: &str,
    init: impl FnOnce() -> std::result::Result<T, InitError>,
) -> Result<Loaded<T>> {
    // The lock is held across initialisation on purpose: the stdio servers
    // answer one request at a time, and a second caller should wait for the
    // first device rather than build its own.
    let mut slot = slot.lock().unwrap_or_else(|error| error.into_inner());
    match &*slot {
        Slot::Ready(engine) => {
            return Ok(Loaded {
                engine: Arc::clone(engine),
                init: None,
            });
        }
        Slot::Unavailable(reason) => return Err(anyhow!("{what} unavailable: {reason}")),
        Slot::Empty => {}
    }
    let started = Instant::now();
    match init() {
        Ok(engine) => {
            let engine = Arc::new(engine);
            *slot = Slot::Ready(Arc::clone(&engine));
            Ok(Loaded {
                engine,
                init: Some(started.elapsed()),
            })
        }
        Err(InitError::NoGpu(reason)) => {
            *slot = Slot::Unavailable(reason.clone());
            Err(anyhow!("{what} unavailable: {reason}"))
        }
        Err(InitError::Other(error)) => Err(error.context(format!("{what} unavailable"))),
    }
}

const NO_GPU: &str = "no GPU adapter (wgpu found no hardware adapter it could open; a software adapter is not used for the vision models)";

/// Refuse early, and remember it, when there is no hardware adapter. This
/// also initialises lege-gpu's shared device, which the models then use.
fn require_gpu() -> std::result::Result<(), InitError> {
    if lege_gpu::vision::hardware_gpu_available() {
        Ok(())
    } else {
        Err(InitError::NoGpu(NO_GPU.to_owned()))
    }
}

/// The layout model, built on first use.
pub fn layout_engine() -> Result<Loaded<layout::LayoutEngine>> {
    static SLOT: Mutex<Slot<layout::LayoutEngine>> = Mutex::new(Slot::Empty);
    shared(&SLOT, "layout", || {
        let model = models::find(models::LAYOUT_MODEL).map_err(InitError::Other)?;
        require_gpu()?;
        layout::LayoutEngine::load(&model).map_err(|error| {
            let as_error: &(dyn std::error::Error + 'static) = error.as_ref();
            if lege_gpu::vision::is_layout_software_adapter_error(as_error)
                || lege_gpu::vision::is_layout_gpu_device_error(as_error)
            {
                InitError::NoGpu(format!("{NO_GPU}: {error:#}"))
            } else {
                InitError::Other(error)
            }
        })
    })
}

/// The page flattener, built on first use.
pub fn flattener() -> Result<Loaded<dewarp::Flattener>> {
    static SLOT: Mutex<Slot<dewarp::Flattener>> = Mutex::new(Slot::Empty);
    shared(&SLOT, "dewarp", || {
        let portrait = models::find(models::DEWARP_PORTRAIT).map_err(InitError::Other)?;
        let landscape = models::find(models::DEWARP_LANDSCAPE).map_err(InitError::Other)?;
        require_gpu()?;
        dewarp::Flattener::from_paths(&portrait, &landscape).map_err(InitError::Other)
    })
}

/// Milliseconds, for reports.
pub fn millis(duration: Duration) -> f64 {
    (duration.as_secs_f64() * 10_000.0).round() / 10.0
}

/// Render a page as RGB on white, its longest edge at most `max_edge` pixels
/// and its resolution at most `dpi`, and return it with the PDF-to-pixel
/// matrix it was drawn with.
pub fn render_rgb(
    snapshot: &DocumentSnapshot,
    compiler: &exprim::content::PageCompiler,
    pz: PageZero,
    dpi: f64,
    max_edge: u32,
    backend: &CpuBackend,
) -> Result<(RgbImage, Matrix)> {
    let mut ctx = parse_context();
    let page = Arc::new(compiler.compile(snapshot, PageIndex(pz.0), &mut ctx)?);
    let crop = page.bounds.crop;
    let (page_w, page_h) = match page.bounds.rotate {
        90 | 270 => (crop.height(), crop.width()),
        _ => (crop.width(), crop.height()),
    };
    let longest = page_w.max(page_h).max(1.0);
    let scale = (dpi / 72.0).min(f64::from(max_edge.max(1)) / longest);
    let width = (page_w * scale).ceil().max(1.0) as u32;
    let height = (page_h * scale).ceil().max(1.0) as u32;
    let device = display_matrix(page.bounds.rotate, crop, scale);
    let request = RenderRequest {
        page,
        transform: PageTransform { matrix: device },
        crop: None,
        output_size: DeviceSize { width, height },
        output_format: OutputFormat::Rgba8PremultipliedSrgb,
        background: Background::White,
        annotations: AnnotationMode::StaticAppearances,
        color_policy: exprim::render_api::RenderColorPolicy::Original,
        quality: RenderQuality::Normal,
        limits: render_limits(),
        residency: OutputResidency::HostRequired,
    };
    let (host, _stats) = backend.render_to_host(&request)?;
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 3);
    for row in host.pixels.chunks(host.stride.max(1)).take(height as usize) {
        for px in row[..width as usize * 4].as_chunks::<4>().0 {
            pixels.extend_from_slice(&px[..3]);
        }
    }
    let image =
        RgbImage::from_raw(width, height, pixels).context("constructing the RGB page raster")?;
    Ok((image, device))
}

/// Whether a page raster is flattened before OCR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DewarpMode {
    /// Never: OCR reads the page as rendered.
    #[default]
    Never,
    /// Pages that are scanned images, when the flattener judges them curved
    /// (its own gate, which leaves flat scans untouched). Skipped, with a
    /// warning, when there is no GPU or no model.
    Auto,
    /// Every OCR'd page the flattener judges curved; an error without a GPU
    /// or the model.
    Always,
}

/// Lay flattened pages one under another, `GAP` white pixels apart, and
/// remember where each came from on the photo.
const GAP: u32 = 48;

/// Flatten each page grid of `photo` and stack the pages top to bottom.
pub fn flatten_stacked(
    photo: &RgbImage,
    grids: &[dewarp::geom::Grid],
) -> Option<(RgbImage, dewarp::Unwarp)> {
    let pages: Vec<RgbImage> = grids
        .iter()
        .map(|grid| dewarp::render_page(photo, grid))
        .collect::<Option<_>>()?;
    let width = pages.iter().map(RgbImage::width).max()?;
    let height = pages.iter().map(RgbImage::height).sum::<u32>()
        + GAP * (pages.len() as u32).saturating_sub(1);
    let mut stacked = RgbImage::from_pixel(width, height, image::Rgb([255, 255, 255]));
    let mut unwarp = dewarp::Unwarp::new((photo.height() as usize, photo.width() as usize));
    let mut top = 0u32;
    for (page, grid) in pages.iter().zip(grids) {
        image::imageops::replace(&mut stacked, page, 0, i64::from(top));
        unwarp.push(grid.clone(), top, page.width(), page.height());
        top += page.height() + GAP;
    }
    Some((stacked, unwarp))
}

/// Flatten an OCR raster when `mode` asks for it and the flattener judges
/// the page curved. `None` means OCR reads the raster as it is; any reason
/// worth knowing goes into `warnings`. Only `Always` without a GPU or model
/// is an error.
pub fn dewarp_for_ocr(
    image: &GrayImage,
    mode: DewarpMode,
    scanned: bool,
    warnings: &mut Vec<String>,
) -> Result<Option<(GrayImage, dewarp::Unwarp)>> {
    if mode == DewarpMode::Never || (mode == DewarpMode::Auto && !scanned) {
        return Ok(None);
    }
    let loaded = match flattener() {
        Ok(loaded) => loaded,
        Err(error) if mode == DewarpMode::Auto => {
            warnings.push(format!("dewarp=auto skipped: {error:#}"));
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    let photo = image::DynamicImage::ImageLuma8(image.clone()).into_rgb8();
    let survey = match loaded.engine.survey(&photo, &dewarp::Settings::default()) {
        Ok(survey) => survey,
        Err(error) => {
            warnings.push(format!("dewarp: page left as rendered: {error:#}"));
            return Ok(None);
        }
    };
    let dewarp::PhotoPlan::Pages(grids) = &survey.plan else {
        if mode == DewarpMode::Always {
            warnings.push(format!(
                "dewarp: the page looks flat (bend score {:.2}); OCR read it as rendered",
                survey.bend
            ));
        }
        return Ok(None);
    };
    let Some((flat, unwarp)) = flatten_stacked(&photo, grids) else {
        warnings
            .push("dewarp: the flattened page has no extent; OCR read it as rendered".to_owned());
        return Ok(None);
    };
    warnings.push(format!(
        "page dewarped before OCR (bend score {:.2}{}): word boxes were mapped back through the flattening and are approximate",
        survey.bend,
        if grids.len() > 1 {
            format!(", a spread of {} pages read one after the other", grids.len())
        } else {
            String::new()
        }
    ));
    Ok(Some((
        image::DynamicImage::ImageRgb8(flat).into_luma8(),
        unwarp,
    )))
}

/// The layout regions of a page image, mapped to PDF points by `to_pdf`
/// (pixel box in, PDF box out), in reading order.
pub fn detect_pdf_regions(
    engine: &layout::LayoutEngine,
    image: &RgbImage,
    min_confidence: f32,
    to_pdf: impl Fn([f64; 4]) -> [f64; 4],
) -> Result<Vec<regions::PdfRegion>> {
    let (found, _) = engine.detect(image, min_confidence)?;
    Ok(found
        .into_iter()
        .map(|found| regions::PdfRegion {
            label: found.label,
            confidence: found.confidence,
            bbox: to_pdf(found.bbox.map(f64::from)),
        })
        .collect())
}
