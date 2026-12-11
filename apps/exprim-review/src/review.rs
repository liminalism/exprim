use crate::{
    Result,
    worker::{JobKind, Outcome, Profiles, RetainedDisplayBuffer, Worker},
};
use exprim::{
    cmm, icc,
    plates::{
        DEFAULT_GAMUT_THRESHOLD_DE00, DEFAULT_TAC_LIMIT_PERCENT, PixelReadout, PlateMask,
        PlateProofProvenance, PlateProofSession, PlateSet, PlateViewMode, sample_plates_only,
    },
    prepress::{
        AttributedDraw, InspectLimits, MAX_RULES_BYTES, ObjectAttribution, PreflightEnvelope,
        PrintDocument,
    },
    proof::{ProofFormat, ProofMode},
    separation::BackendChoice,
};
use std::{
    fmt::Write as _,
    fs::File,
    io::{Read, Write},
    num::NonZeroU32,
    path::{Path, PathBuf},
    sync::Arc,
};

const OFFSET: &[u8] = include_bytes!("../profiles/offset-cmyk-x4.toml");

/// Default preview and plate rendering resolution, in DPI.
pub const DEFAULT_DPI: NonZeroU32 = NonZeroU32::MIN.saturating_add(71);

/// Presentation surface bit depth per channel currently exposed by LiminalKit.
pub const PRESENTATION_SURFACE_BITS: u8 = 8;

/// Largest ICC profile accepted for the press or display.
const MAX_PROFILE_BYTES: usize = 64 << 20;

/// Active preview surface mode for the current page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReviewView {
    FastProof,
    PlateSim,
    SinglePlate { index: usize },
    TacMap,
    GamutWarn,
}

impl ReviewView {
    fn plate_view_mode(self, tac_limit_percent: u16) -> Option<PlateViewMode> {
        match self {
            Self::FastProof => None,
            Self::PlateSim => Some(PlateViewMode::PressSimulation),
            Self::SinglePlate { index } => Some(PlateViewMode::SinglePlate { index }),
            Self::TacMap => Some(PlateViewMode::ProcessTac {
                limit_percent: tac_limit_percent,
            }),
            Self::GamutWarn => Some(PlateViewMode::DisplayGamutWarning {
                threshold_de00: DEFAULT_GAMUT_THRESHOLD_DE00,
            }),
        }
    }
}

pub struct Options {
    pub rules: Option<PathBuf>,
    pub press: Option<PathBuf>,
    pub display: Option<PathBuf>,
    pub gs: Option<PathBuf>,
    pub dpi: NonZeroU32,
    pub output: PathBuf,
}

impl Options {
    pub fn new(path: &Path) -> Self {
        Self {
            rules: None,
            press: None,
            display: None,
            gs: None,
            dpi: DEFAULT_DPI,
            output: path.with_extension("review.json"),
        }
    }

    pub fn backend_choice(&self) -> BackendChoice {
        match &self.gs {
            Some(executable) => BackendChoice::NativeThenGhostscript {
                executable: executable.clone(),
            },
            None => BackendChoice::NativeOnly,
        }
    }
}

fn read(path: &Path, max: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > max {
        return Err(format!("{} exceeds the {} byte limit", path.display(), max).into());
    }
    Ok(bytes)
}

fn needs_press(mode: PlateViewMode) -> bool {
    matches!(
        mode,
        PlateViewMode::PressSimulation | PlateViewMode::DisplayGamutWarning { .. }
    )
}

fn short_hash(hash: Option<&str>) -> &str {
    match hash {
        Some(value) => value.get(..12).unwrap_or(value),
        None => "none",
    }
}

pub type Preview = liminalkit::raster::Bitmap;

/// The review view: document state, the current preflight report, cached ink
/// plates for the active page, and the background renderer.
///
/// Proof and plate rendering never runs on the UI thread. Requests are queued
/// on a bounded worker ([`Worker`]); page and profile changes invalidate the
/// generation so obsolete results are dropped, and [`Review::poll`] applies
/// only finished work that still describes the current view.
///
/// # Display precision
///
/// Proofs and plate simulations are rendered and retained at 16-bit
/// (`ProofFormat::Rgb16`) precision with their attached display ICC profile
/// bytes, then converted once into LiminalKit's 8-bit XRGB8 presentation
/// bitmap. The monitor is assumed to be sRGB unless an RGB display ICC is
/// supplied; both `proof_buffer_format: "rgb16"` and
/// `presentation_surface_bits: 8` are reported explicitly in the status bar
/// and exported `.review.json` report. Raw plate ink values and process TAC
/// come directly from the separated 16-bit ink planes and never depend on the
/// display profile or active plate toggles.
pub struct Review {
    pub title: String,
    pub status: String,
    pub preview: Option<Preview>,
    display_buffer: Option<RetainedDisplayBuffer>,
    document: Arc<PrintDocument>,
    caption: String,

    options: Options,
    press: Option<Arc<[u8]>>,
    display: Arc<[u8]>,
    display_from_caller: bool,
    report: PreflightEnvelope,
    rules: Vec<Option<Arc<[u8]>>>,
    profile: usize,
    page: NonZeroU32,
    selected: usize,
    finding_focused: bool,
    next_plate: usize,
    worker: Worker,

    plates: Option<Arc<PlateSet>>,
    plate_mask: PlateMask,
    last_provenance: Option<PlateProofProvenance>,
    view: ReviewView,
    tac_limit_percent: u16,
    inspected_pixel: Option<(u32, u32)>,
    inspected_attribution: Option<ObjectAttribution>,
    inspected_readout: Option<PixelReadout>,
    finding_box_px: Option<[u32; 4]>,
}

impl Review {
    pub fn open(path: &Path, options: Options) -> Result<Self> {
        let document = Arc::new(PrintDocument::from_reader(
            File::open(path)?,
            InspectLimits::default(),
        )?);
        let mut rules: Vec<Option<Arc<[u8]>>> = vec![None, Some(Arc::from(OFFSET))];
        if let Some(path) = &options.rules {
            rules.push(Some(read(path, MAX_RULES_BYTES)?.into()));
        }
        let press = options
            .press
            .as_ref()
            .map(|p| read(p, MAX_PROFILE_BYTES).map(Arc::from))
            .transpose()?;
        let (display, display_from_caller): (Arc<[u8]>, bool) = match &options.display {
            Some(p) => (read(p, MAX_PROFILE_BYTES)?.into(), true),
            None => (cmm::builtin("srgb")?.into(), false),
        };
        let profile = if options.rules.is_some() {
            rules.len() - 1
        } else {
            0
        };
        let report = document.preflight(rules[profile].as_deref())?;
        let worker = Worker::spawn(Arc::clone(&document))?;
        let mut review = Self {
            title: path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            status: String::new(),
            preview: None,
            display_buffer: None,
            caption: String::new(),
            document,
            options,
            report,
            press,
            display,
            display_from_caller,
            rules,
            profile,
            page: NonZeroU32::MIN,
            selected: 0,
            finding_focused: false,
            next_plate: 0,
            worker,
            plates: None,
            plate_mask: PlateMask::all(0),
            last_provenance: None,
            view: ReviewView::FastProof,
            tac_limit_percent: DEFAULT_TAC_LIMIT_PERCENT,
            inspected_pixel: None,
            inspected_attribution: None,
            inspected_readout: None,
            finding_box_px: None,
        };
        review.describe_page();
        Ok(review)
    }

    pub fn caption(&self) -> &str {
        if self.preview.is_some() {
            &self.caption
        } else {
            ""
        }
    }

    pub fn view(&self) -> ReviewView {
        self.view
    }

    pub fn plate_names(&self) -> Vec<(String, bool)> {
        let Some(plates) = self.plates.as_deref() else {
            return Vec::new();
        };
        plates
            .plates
            .iter()
            .enumerate()
            .map(|(index, plane)| (plane.name.clone(), self.plate_mask.is_enabled(index)))
            .collect()
    }

    pub fn inspected_pixel(&self) -> Option<(u32, u32)> {
        self.inspected_pixel
    }

    pub fn inspected_readout(&self) -> Option<&PixelReadout> {
        self.inspected_readout.as_ref()
    }

    pub fn finding_box_px(&self) -> Option<[u32; 4]> {
        self.finding_box_px
    }

    pub fn plates(&self) -> Option<&PlateSet> {
        self.plates.as_deref()
    }

    /// Full-precision 16-bit display buffer + ICC bytes retained for the active
    /// preview, if rendered.
    #[cfg(test)]
    pub fn display_buffer(&self) -> Option<&RetainedDisplayBuffer> {
        self.display_buffer.as_ref()
    }

    pub fn readout_text(&self) -> String {
        let Some(readout) = self.inspected_readout.as_ref() else {
            if self.plates.is_none() {
                return "Choose SIM, PLATE, TAC, or GAMUT to load plates, then click the preview."
                    .into();
            }
            return "Click the preview or step to a finding to inspect pixel ink values.".into();
        };
        let mut out = String::new();
        let _ = writeln!(
            out,
            "Pixel ({}, {}) px · ({:.1}, {:.1}) pt",
            readout.x, readout.y, readout.page_pt[0], readout.page_pt[1]
        );
        match readout.attribution.as_ref() {
            Some(ObjectAttribution::ExternalBoundingBoxCandidate { .. }) => {
                let _ = writeln!(out, "Attribution: candidate bbox (spatial overlap)");
            }
            Some(ObjectAttribution::NativeDrawStack { operations, .. }) => {
                let _ = writeln!(
                    out,
                    "Attribution: native draw stack ({} operation(s))",
                    operations.len()
                );
            }
            None => {}
        }
        let [c, m, y, k] = readout.process_cmyk_percent;
        let _ = writeln!(out, "C {c:.1}% · M {m:.1}% · Y {y:.1}% · K {k:.1}%");
        let tac_badge = if readout.tac_exceeds_limit {
            format!("EXCEEDS {}%", self.tac_limit_percent)
        } else {
            format!("limit {}%", self.tac_limit_percent)
        };
        let _ = writeln!(
            out,
            "Process TAC: {:.1}% ({tac_badge})",
            readout.process_tac_percent
        );
        for spot in &readout.spots {
            if spot.ink_u16 > 0 {
                let _ = writeln!(
                    out,
                    "Spot {}: {:.1}% (uncharacterized spot)",
                    spot.name, spot.percent
                );
            } else {
                let _ = writeln!(out, "Spot {}: 0.0%", spot.name);
            }
        }
        if let Some([l, a, b]) = readout.predicted_process_lab {
            let _ = writeln!(out, "Lab: {l:.1}, {a:.1}, {b:.1}");
        }
        if let Some([r, g, b]) = readout.display_rgb8 {
            let _ = writeln!(out, "RGB8: {r}, {g}, {b}");
        }
        if let Some(de00) = readout.display_gamut_delta_e00 {
            let badge = if readout.display_gamut_warning {
                "OUT OF DISPLAY GAMUT"
            } else {
                "in gamut"
            };
            let _ = writeln!(out, "Display gamut: ΔE00 {de00:.2} ({badge})");
        }
        out.trim_end().to_owned()
    }

    fn describe_page(&mut self) {
        self.status = format!(
            "Page {} of {} · {} · {} findings",
            self.page,
            self.document.page_count(),
            self.report.profile.name,
            self.report.report.findings.len()
        );
    }

    pub fn finding(&self) -> String {
        let findings = &self.report.report.findings;
        let Some(f) = findings.get(self.selected) else {
            return "No findings for these rules".into();
        };
        format!(
            "{} / {} · {:?} · page {}, object {} · {}",
            self.selected + 1,
            findings.len(),
            f.code,
            f.page,
            f.obj_ref.number,
            f.message
        )
    }

    /// Drop the preview and any in-flight render that described the old view.
    fn invalidate_view(&mut self) {
        self.preview = None;
        self.display_buffer = None;
        self.caption.clear();
        self.worker.invalidate();
    }

    fn clear_page_plates(&mut self) {
        self.plates = None;
        self.plate_mask = PlateMask::all(0);
        self.last_provenance = None;
        self.inspected_pixel = None;
        self.inspected_attribution = None;
        self.inspected_readout = None;
        self.finding_box_px = None;
    }

    fn select_page(&mut self, page: NonZeroU32) {
        self.page = page;
        self.next_plate = 0;
        self.clear_page_plates();
        self.invalidate_view();
        self.describe_page();
    }

    fn apply_active_finding_focus(&mut self) {
        let Some(plates) = self.plates.as_deref() else {
            self.finding_box_px = None;
            return;
        };
        let Some(finding) = self.report.report.findings.get(self.selected) else {
            self.finding_box_px = None;
            return;
        };
        if finding.page != self.page.get() {
            self.finding_box_px = None;
            return;
        }
        self.finding_box_px = plates.geometry.page_bbox_to_pixel_rect(finding.bbox_pt);
        if let Some((x, y)) = plates.geometry.page_bbox_center_pixel(finding.bbox_pt) {
            self.inspected_pixel = Some((x, y));
            self.inspected_attribution = finding.draw_attribution.clone().or_else(|| {
                Some(ObjectAttribution::ExternalBoundingBoxCandidate {
                    candidates: vec![AttributedDraw {
                        page_operation_index: None,
                        pattern_operation_index: None,
                        obj_ref: finding.obj_ref,
                        resource_obj: finding.resource_obj,
                        coverage_u16: None,
                        paint_mode: None,
                        plates: Vec::new(),
                    }],
                    truncated: false,
                })
            });
            self.refresh_inspected_readout();
        }
    }

    fn refresh_inspected_readout(&mut self) {
        let (Some(plates), Some((x, y))) = (self.plates.as_deref(), self.inspected_pixel) else {
            self.inspected_readout = None;
            return;
        };
        let mut readout = if let Some(press) = self.press.as_deref() {
            match PlateProofSession::new(press, Some(&self.display), ProofMode::Relative) {
                Ok(session) => session.sample(
                    plates,
                    &self.plate_mask,
                    x,
                    y,
                    self.tac_limit_percent,
                    DEFAULT_GAMUT_THRESHOLD_DE00,
                ),
                Err(_) => sample_plates_only(plates, x, y, self.tac_limit_percent),
            }
        } else {
            sample_plates_only(plates, x, y, self.tac_limit_percent)
        };
        if let Some(ref mut sampled) = readout {
            sampled.attribution = self.inspected_attribution.clone();
        }
        self.inspected_readout = readout;
    }

    fn on_icc_changed(&mut self, label: &str) {
        self.invalidate_view();
        self.refresh_inspected_readout();
        if let Some(plates) = self.plates.clone()
            && let Some(mode) = self.view.plate_view_mode(self.tac_limit_percent)
            && (!needs_press(mode) || self.press.is_some())
        {
            let job = JobKind::RenderPlates {
                plates,
                mask: self.plate_mask.clone(),
                view: mode,
                tac_limit_percent: self.tac_limit_percent,
            };
            self.submit(job, "rendering plates");
            return;
        }
        self.status = format!("Selected {label}");
    }

    pub fn step_finding(&mut self, delta: isize) {
        let findings = &self.report.report.findings;
        if findings.is_empty() {
            return;
        }
        self.selected = self
            .selected
            .saturating_add_signed(delta)
            .min(findings.len() - 1);
        self.finding_focused = true;
        let target_page = NonZeroU32::new(findings[self.selected].page).unwrap_or(self.page);
        if target_page != self.page {
            self.select_page(target_page);
        } else {
            self.describe_page();
        }
        self.apply_active_finding_focus();
    }

    pub fn step_page(&mut self, delta: isize) {
        let index = (self.page.get() as usize)
            .saturating_add_signed(delta)
            .clamp(1, self.document.page_count().max(1) as usize);
        self.finding_focused = false;
        self.select_page(NonZeroU32::new(index as u32).unwrap_or(NonZeroU32::MIN));
    }

    pub fn set_display_bytes(&mut self, bytes: Arc<[u8]>) -> Result<()> {
        let limits = icc::Limits::default();
        if bytes.len() > limits.bytes {
            return Err("Display ICC profile exceeds the size limit".into());
        }
        let profile = icc::Profile::parse(&bytes, &limits)?;
        if profile.class != *b"mntr" || profile.space != *b"RGB " {
            return Err("Choose an RGB monitor ICC profile".into());
        }
        self.display = bytes;
        self.display_from_caller = true;
        self.on_icc_changed("display ICC");
        Ok(())
    }

    pub fn load_profile(&mut self, path: &Path) -> Result<()> {
        let name = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        {
            let rules = read(path, MAX_RULES_BYTES)?;
            let report = self.document.preflight(Some(&rules))?;
            self.rules.truncate(2);
            self.rules.push(Some(rules.into()));
            self.profile = self.rules.len() - 1;
            self.report = report;
            self.selected = 0;
            self.finding_focused = false;
            self.finding_box_px = None;
            self.invalidate_view();
            self.describe_page();
            return Ok(());
        }
        let limits = icc::Limits::default();
        let bytes = read(path, limits.bytes)?;
        let profile = icc::Profile::parse(&bytes, &limits)?;
        match (&profile.class, &profile.space) {
            (b"prtr", _) => {
                self.press = Some(bytes.into());
                self.on_icc_changed(&name);
            }
            (b"mntr", b"RGB ") => {
                self.set_display_bytes(bytes.into())?;
                if self.plates.is_none() {
                    self.status = format!("Selected {name}");
                }
            }
            _ => return Err("Choose a press output or RGB monitor ICC profile".into()),
        }
        Ok(())
    }

    pub fn step_profile(&mut self) {
        let next = (self.profile + 1) % self.rules.len();
        match self.document.preflight(self.rules[next].as_deref()) {
            Ok(report) => {
                self.report = report;
                self.profile = next;
                self.selected = 0;
                self.finding_focused = false;
                self.finding_box_px = None;
                self.invalidate_view();
                self.describe_page();
            }
            Err(error) => self.status = error.to_string(),
        }
    }

    fn export_value(&self) -> Result<serde_json::Value> {
        let mut root = serde_json::to_value(&self.report)?;
        let buffer_format = self
            .display_buffer
            .as_ref()
            .map_or(ProofFormat::Rgb16, |buf| buf.format)
            .as_str();
        let active_display_icc: &[u8] = self
            .display_buffer
            .as_ref()
            .map_or(&self.display, |buf| &buf.display_icc);
        let display_sha256 = icc::Profile::parse(active_display_icc, &icc::Limits::default())
            .ok()
            .map(|profile| profile.hash());
        let buffer_dimensions = self
            .display_buffer
            .as_ref()
            .map(|buf| [buf.width, buf.height]);
        let buffer_bytes = self
            .display_buffer
            .as_ref()
            .map(|buf| buf.pixels.byte_len());
        let display_precision = serde_json::json!({
            "proof_buffer_format": buffer_format,
            "proof_buffer_dimensions": buffer_dimensions,
            "proof_buffer_bytes": buffer_bytes,
            "presentation_surface_bits": PRESENTATION_SURFACE_BITS,
            "display_icc_sha256": display_sha256,
            "display_profile_source": if self.display_from_caller { "caller" } else { "builtin_srgb" },
            "monitor_calibration_verified": false,
        });
        if let Some(map) = root.as_object_mut() {
            map.insert("display_precision".to_owned(), display_precision);
        }
        let has_plate_review = self.last_provenance.is_some()
            || self.inspected_readout.is_some()
            || self.plates.is_some();
        if has_plate_review {
            let plate_mask = self.plates.as_deref().map(|plates| {
                plates
                    .plates
                    .iter()
                    .enumerate()
                    .map(|(index, plane)| {
                        serde_json::json!({
                            "name": plane.name,
                            "enabled": self.plate_mask.is_enabled(index),
                        })
                    })
                    .collect::<Vec<_>>()
            });
            let active_finding_index =
                (!self.report.report.findings.is_empty()).then_some(self.selected);
            let plate_review = serde_json::json!({
                "proof_buffer_format": buffer_format,
                "presentation_surface_bits": PRESENTATION_SURFACE_BITS,
                "provenance": self.last_provenance,
                "plate_mask": plate_mask,
                "active_finding_index": active_finding_index,
                "inspected_pixel": self.inspected_readout,
            });
            if let Some(map) = root.as_object_mut() {
                map.insert("plate_review".to_owned(), plate_review);
            }
        }
        Ok(root)
    }

    pub fn save(&self) -> Result<()> {
        let destination = &self.options.output;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let value = self.export_value()?;
        let mut staged = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(&mut staged, &value)?;
        staged.flush()?;
        staged.persist_noclobber(destination)?;
        Ok(())
    }

    pub fn export(&mut self) {
        self.status = match self.save() {
            Ok(()) => format!("Saved {}", self.options.output.display()),
            Err(error) => error.to_string(),
        };
    }

    /// The profiles and display chain a render should use right now.
    fn profiles(&self) -> Profiles {
        Profiles {
            press: self.press.clone(),
            display: Arc::clone(&self.display),
        }
    }

    fn submit_plate_view(&mut self, next_view: ReviewView, what: &str) {
        let Some(mode) = next_view.plate_view_mode(self.tac_limit_percent) else {
            return;
        };
        if needs_press(mode) && self.press.is_none() {
            self.preview = None;
            self.status =
                "Choose a press ICC with --press or drop a press ICC for plate simulation".into();
            return;
        }
        let job = match self.plates.clone() {
            Some(plates) => JobKind::RenderPlates {
                plates,
                mask: self.plate_mask.clone(),
                view: mode,
                tac_limit_percent: self.tac_limit_percent,
            },
            None => JobKind::LoadPlates {
                dpi: self.options.dpi,
                backend: self.options.backend_choice(),
                view: mode,
                tac_limit_percent: self.tac_limit_percent,
            },
        };
        if self.submit(job, what) {
            self.view = next_view;
        }
    }

    /// Queue a plate-backed press-to-display simulation for this page.
    pub fn plate_sim(&mut self) {
        self.submit_plate_view(ReviewView::PlateSim, "simulating plates");
    }

    /// Queue the next ink plate for this page.
    pub fn step_plate(&mut self) {
        let index = match (self.view, self.plates.as_deref()) {
            (ReviewView::SinglePlate { index }, Some(plates)) if !plates.plates.is_empty() => {
                (index + 1) % plates.plates.len()
            }
            (_, Some(plates)) if !plates.plates.is_empty() => self.next_plate % plates.plates.len(),
            _ => self.next_plate,
        };
        self.submit_plate_view(ReviewView::SinglePlate { index }, "rendering plate");
    }

    /// Queue the process total area coverage map for this page.
    pub fn tac_map(&mut self) {
        self.submit_plate_view(ReviewView::TacMap, "rendering process TAC");
    }

    /// Queue the display gamut warning view for this page.
    pub fn gamut_warn(&mut self) {
        self.submit_plate_view(ReviewView::GamutWarn, "rendering display gamut warning");
    }

    /// Toggle one plate plane on or off and re-render from cached plates.
    pub fn toggle_plate(&mut self, index: usize) {
        let Some(plates) = self.plates.clone() else {
            return;
        };
        if index >= plates.plates.len() {
            return;
        }
        self.plate_mask.toggle(index);
        self.refresh_inspected_readout();
        let mode = match self.view.plate_view_mode(self.tac_limit_percent) {
            Some(mode) => mode,
            None if self.press.is_some() => {
                self.view = ReviewView::PlateSim;
                PlateViewMode::PressSimulation
            }
            None => return,
        };
        if needs_press(mode) && self.press.is_none() {
            return;
        }
        let job = JobKind::RenderPlates {
            plates,
            mask: self.plate_mask.clone(),
            view: mode,
            tac_limit_percent: self.tac_limit_percent,
        };
        self.submit(job, "rendering plates");
    }

    /// Inspect pixel `(x, y)` on the active page's separated plates.
    pub fn inspect_pixel(&mut self, x: u32, y: u32) {
        self.inspected_pixel = Some((x, y));
        self.inspected_attribution = None;
        self.refresh_inspected_readout();
    }

    /// Queue an approximate fast RGB proof of this page.
    pub fn proof(&mut self) {
        self.view = ReviewView::FastProof;
        if self.press.is_none() {
            self.preview = None;
            self.status = "Choose a press ICC with --press to preview a proof".into();
            return;
        }
        self.submit(
            JobKind::FastProof {
                dpi: self.options.dpi,
            },
            "rendering proof",
        );
    }

    fn submit(&mut self, kind: JobKind, what: &str) -> bool {
        let page = self.page;
        match self.worker.submit(kind, page, self.profiles()) {
            Ok(()) => {
                self.status = format!("Page {page} · {what}…");
                true
            }
            Err(busy) => {
                self.status = busy.message();
                false
            }
        }
    }

    /// Apply at most one finished render, once per frame on the UI thread.
    pub fn poll(&mut self) {
        let Some(outcome) = self.worker.poll() else {
            return;
        };
        self.apply(outcome);
    }

    fn apply(&mut self, outcome: Outcome) {
        match outcome {
            Outcome::FastProof {
                preview,
                buffer,
                caption,
            } => {
                self.preview = Some(preview);
                self.display_buffer = Some(buffer);
                self.caption = caption;
                self.status = format!(
                    "Page {} · approximate rgb16 proof ({}-bit presentation) · monitor calibration unverified",
                    self.page, PRESENTATION_SURFACE_BITS
                );
            }
            Outcome::PlatesLoaded {
                plates,
                preview,
                buffer,
                provenance,
                view,
            } => {
                self.plate_mask = plates.full_mask();
                self.plates = Some(plates);
                self.apply_plate_result(preview, buffer, provenance, view);
                if self.finding_focused {
                    self.apply_active_finding_focus();
                } else {
                    self.refresh_inspected_readout();
                }
            }
            Outcome::PlatesRendered {
                preview,
                buffer,
                provenance,
                view,
            } => {
                self.apply_plate_result(preview, buffer, provenance, view);
                self.refresh_inspected_readout();
            }
            // A newer view already owns the status line; say nothing.
            Outcome::Cancelled => {}
            Outcome::Failed(message) => {
                self.preview = None;
                self.display_buffer = None;
                self.status = message;
            }
        }
    }

    fn apply_plate_result(
        &mut self,
        preview: Preview,
        buffer: RetainedDisplayBuffer,
        provenance: PlateProofProvenance,
        view: PlateViewMode,
    ) {
        let fmt = buffer.format.as_str();
        match view {
            PlateViewMode::PressSimulation => {
                let spot_note = if provenance.spot_mixture_uncharacterized {
                    " · spot tint uncharacterized"
                } else {
                    ""
                };
                self.caption = format!(
                    "{} · press {} · display {} · max TAC {:.1}%{spot_note}",
                    provenance.backend,
                    short_hash(provenance.press_sha256.as_deref()),
                    short_hash(provenance.display_sha256.as_deref()),
                    provenance.max_process_tac_percent
                );
                self.status = format!(
                    "Page {} · plate simulation ({}) · {} active plates · {fmt} → {}-bit surface",
                    self.page,
                    provenance.backend,
                    provenance.active_plates.len(),
                    PRESENTATION_SURFACE_BITS
                );
                self.view = ReviewView::PlateSim;
            }
            PlateViewMode::SinglePlate { index } => {
                if let Some(plates) = self.plates.as_deref()
                    && !plates.plates.is_empty()
                {
                    self.next_plate = (index + 1) % plates.plates.len();
                }
                let name = provenance
                    .active_plates
                    .first()
                    .map(String::as_str)
                    .unwrap_or("Plate");
                self.caption = format!(
                    "{name} · white is paper, black is full ink · {}",
                    provenance.backend
                );
                self.status = format!(
                    "Page {} · {name} plate ({}) · {fmt} → {}-bit surface",
                    self.page, provenance.backend, PRESENTATION_SURFACE_BITS
                );
                self.view = ReviewView::SinglePlate { index };
            }
            PlateViewMode::ProcessTac { limit_percent } => {
                self.caption = format!(
                    "Process TAC · limit {limit_percent}% · max {:.1}% · {}",
                    provenance.max_process_tac_percent, provenance.backend
                );
                self.status = format!(
                    "Page {} · process TAC map (limit {limit_percent}%, max {:.1}%) · {fmt} → {}-bit surface",
                    self.page, provenance.max_process_tac_percent, PRESENTATION_SURFACE_BITS
                );
                self.view = ReviewView::TacMap;
            }
            PlateViewMode::DisplayGamutWarning { threshold_de00 } => {
                self.caption = format!(
                    "Display gamut warning (ΔE00 > {threshold_de00:.1}) · press {} · display {}",
                    short_hash(provenance.press_sha256.as_deref()),
                    short_hash(provenance.display_sha256.as_deref())
                );
                self.status = format!(
                    "Page {} · display gamut warning ({}) · ΔE00 > {threshold_de00:.1} · {fmt} → {}-bit surface",
                    self.page, provenance.backend, PRESENTATION_SURFACE_BITS
                );
                self.view = ReviewView::GamutWarn;
            }
        }
        self.preview = Some(preview);
        self.display_buffer = Some(buffer);
        self.last_provenance = Some(provenance);
    }

    /// Wait for queued renders and apply the ones that are still current.
    #[cfg(test)]
    pub fn settle(&mut self) {
        for outcome in self.worker.wait() {
            self.apply(outcome);
        }
    }

    /// Requests queued or running right now.
    #[cfg(test)]
    pub fn pending(&self) -> usize {
        self.worker.pending()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_data_dir() -> Option<PathBuf> {
        if let Ok(env_dir) = std::env::var("EXPRIM_REFERENCE_DATA") {
            let path = PathBuf::from(env_dir);
            if path.is_dir() {
                return Some(path);
            }
        }
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        [
            manifest.join("../../../color-print-project/reference-data"),
            manifest.join("../../reference-data"),
        ]
        .into_iter()
        .find(|candidate| candidate.is_dir())
    }

    fn press_path() -> Option<PathBuf> {
        let path = reference_data_dir()?.join("PSOcoated_v3.icc");
        path.is_file().then_some(path)
    }

    fn fixture(options: &mut Options) -> PathBuf {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/exprim-prepress/tests/fixtures/analytical-plates.pdf");
        options.output = path.with_extension("review.json");
        path
    }

    fn locate_ghostscript() -> Option<PathBuf> {
        for key in ["EXPRIM_GS", "COLOR_PRINT_GS"] {
            if let Some(env_path) = std::env::var_os(key) {
                let path = PathBuf::from(env_path);
                if path.is_file() {
                    return Some(path);
                }
            }
        }
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        [
            manifest.join("../../target/subq-workers/gs10080/bin/gswin64c.exe"),
            manifest
                .join("../../../color-print-project/target/subq-workers/gs10080/bin/gswin64c.exe"),
        ]
        .into_iter()
        .find(|candidate| candidate.is_file())
    }

    #[test]
    fn review_actions_use_one_source_and_preserve_existing_exports() -> Result<()> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/exprim-prepress/tests/fixtures/analytical-plates.pdf");
        let dir = tempfile::tempdir()?;
        let mut options = Options::new(&path);
        options.output = dir.path().join("review.json");
        let mut review = Review::open(&path, options)?;
        let source = review.report.source.clone();
        review.step_finding(1);
        review.step_plate();
        review.settle();
        let plate = review.preview.as_ref().ok_or("no plate")?;
        assert_eq!((plate.width, plate.height), (40, 30));
        assert_eq!(plate.pixels[14 * 40 + 5], 0xff000000);
        review.step_profile();
        assert_eq!(source, review.report.source);
        assert_eq!(review.profile, 1);
        review.step_page(-1);
        assert!(review.preview.is_none());
        review.save()?;
        let exported = std::fs::read(&review.options.output)?;
        assert!(review.save().is_err());
        assert_eq!(exported, std::fs::read(&review.options.output)?);
        Ok(())
    }

    #[test]
    fn a_page_change_drops_the_result_of_the_old_page() -> Result<()> {
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        let mut review = Review::open(&path, options)?;
        review.step_plate();
        review.step_page(1);
        assert!(review.worker.wait().is_empty());
        assert!(review.preview.is_none());
        assert!(review.poll_is_empty());
        Ok(())
    }

    #[test]
    fn a_cancelled_render_does_not_block_the_next_one() -> Result<()> {
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        let mut review = Review::open(&path, options)?;
        review.step_plate();
        review.step_page(1);
        review.settle();
        assert!(review.preview.is_none());
        review.step_plate();
        review.settle();
        assert!(review.preview.is_some());
        Ok(())
    }

    #[test]
    fn pending_work_is_bounded() -> Result<()> {
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        let mut review = Review::open(&path, options)?;
        for _ in 0..crate::worker::MAX_PENDING {
            review.step_plate();
        }
        assert_eq!(review.pending(), crate::worker::MAX_PENDING);
        review.step_plate();
        assert_eq!(review.pending(), crate::worker::MAX_PENDING);
        assert!(review.status.contains("at most"));
        review.settle();
        assert_eq!(review.pending(), 0);
        Ok(())
    }

    #[test]
    fn a_profile_change_invalidates_the_queued_proof() -> Result<()> {
        let Some(press) = press_path() else {
            return Ok(());
        };
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        options.press = Some(press);
        let mut review = Review::open(&path, options)?;
        review.proof();
        review.step_profile();
        assert!(review.worker.wait().is_empty());
        assert!(review.preview.is_none());
        review.proof();
        review.settle();
        assert!(review.preview.is_some());
        Ok(())
    }

    #[test]
    fn a_proof_without_a_press_profile_is_explained() -> Result<()> {
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        let mut review = Review::open(&path, options)?;
        review.proof();
        assert!(review.status.contains("press ICC"));
        assert!(review.preview.is_none());
        Ok(())
    }

    #[test]
    fn plate_simulation_toggles_and_tac_views_work_on_analytical_fixture() -> Result<()> {
        let Some(press) = press_path() else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        options.press = Some(press);
        options.output = dir.path().join("analytical-review.json");
        let mut review = Review::open(&path, options)?;

        review.plate_sim();
        review.settle();

        let sim_before = review.preview.as_ref().ok_or("no plate sim")?;
        assert_eq!((sim_before.width, sim_before.height), (40, 30));
        let pure_cyan_pixel = sim_before.pixels[14 * 40 + 5];
        let overlap_before = sim_before.pixels[14 * 40 + 10];
        assert_ne!(pure_cyan_pixel, overlap_before);

        review.inspect_pixel(10, 14);
        let readout_before = review
            .inspected_readout()
            .ok_or("no inspected readout")?
            .clone();
        assert_eq!(readout_before.process_cmyk_u16, [65_535, 65_535, 0, 0]);
        assert_eq!(readout_before.process_tac_units, 20_000);
        assert!(readout_before.display_rgb8.is_some());

        // Toggle Magenta (index 1) off: preview at (10, 14) must match pure Cyan at (5, 14),
        // while raw plate ink at (10, 14) remains unchanged.
        review.toggle_plate(1);
        review.settle();
        let sim_after = review.preview.as_ref().ok_or("no toggled sim")?;
        assert_eq!(sim_after.pixels[14 * 40 + 10], pure_cyan_pixel);
        let readout_after = review
            .inspected_readout()
            .ok_or("no readout after toggle")?;
        assert_eq!(readout_after.process_cmyk_u16, [65_535, 65_535, 0, 0]);
        assert_eq!(readout_after.process_tac_units, 20_000);

        review.tac_map();
        review.settle();
        assert!(review.preview.is_some());

        review.gamut_warn();
        review.settle();
        assert!(review.preview.is_some());

        review.save()?;
        let exported: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&review.options.output)?)?;
        assert!(exported.get("schema_version").is_some());
        let display_precision = exported
            .get("display_precision")
            .ok_or("missing display_precision")?;
        assert_eq!(
            display_precision
                .get("proof_buffer_format")
                .and_then(serde_json::Value::as_str),
            Some("rgb16")
        );
        assert_eq!(
            display_precision
                .get("presentation_surface_bits")
                .and_then(serde_json::Value::as_u64),
            Some(8)
        );
        let retained = review
            .display_buffer()
            .ok_or("expected retained 16-bit display buffer")?;
        assert_eq!(retained.format, ProofFormat::Rgb16);
        assert!(!retained.display_icc.is_empty());
        let plate_review = exported.get("plate_review").ok_or("missing plate_review")?;
        assert_eq!(
            plate_review
                .get("proof_buffer_format")
                .and_then(serde_json::Value::as_str),
            Some("rgb16")
        );
        assert_eq!(
            plate_review
                .get("presentation_surface_bits")
                .and_then(serde_json::Value::as_u64),
            Some(8)
        );
        assert!(plate_review.get("provenance").is_some());
        assert!(plate_review.get("inspected_pixel").is_some());
        Ok(())
    }

    #[test]
    fn swapping_display_profile_changes_preview_while_plates_stay_fixed() -> Result<()> {
        let Some(press) = press_path() else {
            return Ok(());
        };
        let mut options = Options::new(Path::new("unused.pdf"));
        let path = fixture(&mut options);
        options.press = Some(press);
        let mut review = Review::open(&path, options)?;

        review.plate_sim();
        review.settle();
        review.inspect_pixel(10, 14);

        let plates_ptr_before = review.plates().ok_or("plates not cached")? as *const PlateSet;
        let pixels_srgb = review
            .preview
            .as_ref()
            .ok_or("no srgb preview")?
            .pixels
            .clone();
        let readout_srgb = review.inspected_readout().ok_or("no srgb readout")?.clone();

        let p3_bytes: Arc<[u8]> = cmm::builtin("p3")?.into();
        review.set_display_bytes(p3_bytes)?;
        review.settle();

        let plates_ptr_after = review.plates().ok_or("plates dropped")? as *const PlateSet;
        assert_eq!(plates_ptr_before, plates_ptr_after);

        let pixels_p3 = &review.preview.as_ref().ok_or("no p3 preview")?.pixels;
        assert_ne!(&pixels_srgb, pixels_p3);

        let readout_p3 = review.inspected_readout().ok_or("no p3 readout")?;
        assert_eq!(readout_srgb.process_cmyk_u16, readout_p3.process_cmyk_u16);
        assert_eq!(readout_srgb.process_tac_units, readout_p3.process_tac_units);
        Ok(())
    }

    #[test]
    fn ghent_devicen_review_navigates_finding_to_spot_pixel_and_exports_report() -> Result<()> {
        let (Some(gs), Some(press), Some(ref_dir)) =
            (locate_ghostscript(), press_path(), reference_data_dir())
        else {
            return Ok(());
        };
        let pdf = ref_dir.join("ghent-v50/GWG081_DeviceN-Support_5c_X1a.pdf");
        if !pdf.is_file() {
            return Ok(());
        }
        let dir = tempfile::tempdir()?;
        let mut options = Options::new(&pdf);
        options.press = Some(press);
        options.gs = Some(gs);
        options.output = dir.path().join("ghent-review.json");

        let mut review = Review::open(&pdf, options)?;
        // Switch from bundled digital profile (0) to offset CMYK profile (1).
        review.step_profile();
        let spot_index = review
            .report
            .report
            .findings
            .iter()
            .position(|finding| format!("{:?}", finding.code) == "DisallowedSpot")
            .ok_or("expected DisallowedSpot finding under offset rules")?;
        review.step_finding(spot_index as isize);

        review.plate_sim();
        review.settle();

        let names = review.plate_names();
        assert!(
            names.iter().any(|(name, _)| name == "GWG Green"),
            "expected GWG Green spot plate in {names:?}"
        );
        let readout = review
            .inspected_readout()
            .ok_or("expected inspected readout from active finding")?;
        assert!(matches!(
            readout.attribution,
            Some(ObjectAttribution::ExternalBoundingBoxCandidate { .. })
        ));
        assert!(review.readout_text().contains("candidate bbox"));

        review.save()?;
        let exported: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&review.options.output)?)?;
        let plate_review = exported.get("plate_review").ok_or("missing plate_review")?;
        assert_eq!(
            plate_review
                .get("inspected_pixel")
                .and_then(|p| p.get("attribution"))
                .and_then(|a| a.get("kind"))
                .and_then(serde_json::Value::as_str),
            Some("external_bounding_box_candidate")
        );
        Ok(())
    }

    #[test]
    fn document_is_send_and_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<PrintDocument>();
        assert_send::<Review>();
        assert_sync::<PrintDocument>();
    }

    impl Review {
        /// True when no finished render is waiting to be applied.
        fn poll_is_empty(&mut self) -> bool {
            self.worker.poll().is_none()
        }
    }
}
