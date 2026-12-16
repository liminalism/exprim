//! Plate-backed press-to-display soft proofing, coordinate mapping, and ink readout.
//!
//! Separated plates carry ink coverage in `[0, 65535]` (`0 = paper`,
//! `65535 = 100% ink`), ordered `[Cyan, Magenta, Yellow, Black, ...spots]`.
//! Raw plate coverage and process TAC depend solely on the separated plates and
//! never change with the display ICC profile or active plate mask.

use std::{
    collections::BTreeMap,
    num::{NonZeroU32, NonZeroUsize},
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use exprim_color::cie::{IccD50, Lab, WhitePoint, metrics::delta_e_2000};
use exprim_color::cmm::{Intent, Options, Transform, builtin};
use exprim_color::icc::{Limits, Profile};
use serde::Serialize;

#[path = "spot_preview.rs"]
pub mod spot_preview;

pub use spot_preview::{
    AuthoredSpotSamples, AuthoredSpotSpec, NamedColorLibrary, SpotOverprintModel,
    SpotPreviewPolicy, SpotPreviewProvenance, SpotPreviewTier,
};

use crate::{
    ArgumentError, Cancellation, Error, PreparedPlates, PrintDocument, SourceIdentity,
    f16::{build_u16_to_f16_lut, u16_norm_to_f16_bits},
    proof::{
        ProofFormat, ProofMode, ProofPixels, check_cancellation, engine, profile_error,
        transform_error,
    },
    separation::{
        self, Backend, BackendChoice, DEFAULT_GS_TIMEOUT, FallbackReason, MAX_SEPARATION_DPI,
        MAX_SEPARATION_PIXELS, MAX_STRIP_BYTES, PROCESS_PLATES, PlateKind, SeparationError,
        SeparationOutcome, SeparationRequest, tiff_io,
    },
};

use spot_preview::{
    FALLBACK_NOTE, ResolvedSpotPreview, TIER1_OVERPRINT_NOTE, TIER2_INTERMEDIATE_TINT_NOTE,
    TIER2_OVERPRINT_NOTE, blend_spot_tint, extract_authored_spots, lab_from_u16,
    mix_multiplicative_xyz_to_lab16, resolve_spot_preview, safe_paper_white,
};

/// Largest plate-proof raster allocated by default, in pixels.
pub const MAX_PLATE_PROOF_PIXELS: usize = 16_000_000;

/// Default process total area coverage warning limit, in percent.
pub const DEFAULT_TAC_LIMIT_PERCENT: u16 = 300;

/// Default display gamut warning threshold in CIEDE2000 units.
pub const DEFAULT_GAMUT_THRESHOLD_DE00: f64 = 2.0;

/// Maximum number of draw operations recorded in one [`ObjectAttribution`].
pub const MAX_ATTRIBUTION_DEPTH: usize = 32;

/// Pixels processed per chunk and cooperative cancellation check.
const CHUNK_PIXELS: usize = 8192;

/// Small floating-point snap tolerance for exact pixel-grid edges.
const EDGE_EPSILON: f64 = 1e-6;

/// Mapping between physical PDF page coordinates (in points) and a rotated
/// plate raster.
///
/// `crop_box_pt` is normalized `[x0, y0, x1, y1]` with `x0 <= x1` and
/// `y0 <= y1`, scaled by `user_unit` into physical points so it shares the same
/// coordinate space as preflight `Finding::bbox_pt`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PageGeometry {
    pub crop_box_pt: [f64; 4],
    pub user_unit: f64,
    pub rotation_deg: u16,
    pub width_px: u32,
    pub height_px: u32,
}

impl PageGeometry {
    /// Map the center of pixel `(x, y)` in the rotated raster back to physical
    /// PDF page coordinates `[x_pt, y_pt]` inside `crop_box_pt`.
    pub fn pixel_to_page_pt(&self, x: u32, y: u32) -> Option<[f64; 2]> {
        if x >= self.width_px || y >= self.height_px {
            return None;
        }
        let (crop, [disp_w, disp_h], rotation) = self.validated()?;
        let ox = f64::from(x) + 0.5;
        let oy = f64::from(y) + 0.5;
        let (dx, dy) = match rotation {
            0 => (ox, oy),
            90 => (oy, f64::from(disp_h) - ox),
            180 => (f64::from(disp_w) - ox, f64::from(disp_h) - oy),
            270 => (f64::from(disp_w) - oy, ox),
            _ => return None,
        };
        let pt_x = crop[0] + (dx / f64::from(disp_w)) * (crop[2] - crop[0]);
        let pt_y = crop[3] - (dy / f64::from(disp_h)) * (crop[3] - crop[1]);
        Some([pt_x, pt_y])
    }

    /// Map a physical PDF bounding box `[x0, y0, x1, y1]` to a clamped
    /// half-open pixel rectangle `[px0, py0, px1, py1]` (`px0 < px1`,
    /// `py0 < py1`) in the rotated raster. Returns `None` if the box lies
    /// outside the page.
    pub fn page_bbox_to_pixel_rect(&self, bbox_pt: [f64; 4]) -> Option<[u32; 4]> {
        if bbox_pt.iter().any(|value| !value.is_finite()) {
            return None;
        }
        let (crop, [disp_w, disp_h], rotation) = self.validated()?;
        let (bx0, bx1) = ordered(bbox_pt[0], bbox_pt[2]);
        let (by0, by1) = ordered(bbox_pt[1], bbox_pt[3]);
        if !axis_overlaps(bx0, bx1, crop[0], crop[2]) || !axis_overlaps(by0, by1, crop[1], crop[3])
        {
            return None;
        }

        let ix0 = bx0.max(crop[0]);
        let ix1 = bx1.min(crop[2]);
        let iy0 = by0.max(crop[1]);
        let iy1 = by1.min(crop[3]);

        let crop_w = crop[2] - crop[0];
        let crop_h = crop[3] - crop[1];
        let dx0 = (ix0 - crop[0]) / crop_w * f64::from(disp_w);
        let dx1 = (ix1 - crop[0]) / crop_w * f64::from(disp_w);
        let dy0 = (crop[3] - iy1) / crop_h * f64::from(disp_h);
        let dy1 = (crop[3] - iy0) / crop_h * f64::from(disp_h);

        let (x0, x1) = snap_span(dx0, dx1, disp_w)?;
        let (y0, y1) = snap_span(dy0, dy1, disp_h)?;

        Some(rotate_rect([x0, y0, x1, y1], [disp_w, disp_h], rotation))
    }

    /// Center pixel `(x, y)` of the mapped pixel rectangle for `bbox_pt`.
    pub fn page_bbox_center_pixel(&self, bbox_pt: [f64; 4]) -> Option<(u32, u32)> {
        let [x0, y0, x1, y1] = self.page_bbox_to_pixel_rect(bbox_pt)?;
        Some((x0 + (x1 - x0) / 2, y0 + (y1 - y0) / 2))
    }

    /// Map a half-open pixel rectangle `[px0, py0, px1, py1]` (`px0 < px1 <= width_px`,
    /// `py0 < py1 <= height_px`) in the rotated raster back to a normalized physical
    /// PDF bounding box `[x0, y0, x1, y1]` inside `crop_box_pt`.
    pub fn pixel_rect_to_page_bbox(&self, rect_px: [u32; 4]) -> Option<[f64; 4]> {
        let [px0, py0, px1, py1] = rect_px;
        if px0 >= px1 || py0 >= py1 || px1 > self.width_px || py1 > self.height_px {
            return None;
        }
        let (crop, [disp_w, disp_h], rotation) = self.validated()?;
        let corner_to_pt = |ox: f64, oy: f64| -> Option<[f64; 2]> {
            let (dx, dy) = match rotation {
                0 => (ox, oy),
                90 => (oy, f64::from(disp_h) - ox),
                180 => (f64::from(disp_w) - ox, f64::from(disp_h) - oy),
                270 => (f64::from(disp_w) - oy, ox),
                _ => return None,
            };
            let pt_x = crop[0] + (dx / f64::from(disp_w)) * (crop[2] - crop[0]);
            let pt_y = crop[3] - (dy / f64::from(disp_h)) * (crop[3] - crop[1]);
            Some([pt_x, pt_y])
        };
        let a = corner_to_pt(f64::from(px0), f64::from(py0))?;
        let b = corner_to_pt(f64::from(px1), f64::from(py1))?;
        let (x0, x1) = ordered(a[0], b[0]);
        let (y0, y1) = ordered(a[1], b[1]);
        Some([x0, y0, x1, y1])
    }

    fn validated(&self) -> Option<([f64; 4], [u32; 2], u16)> {
        if self.width_px == 0
            || self.height_px == 0
            || !self.user_unit.is_finite()
            || self.user_unit <= 0.0
            || self.crop_box_pt.iter().any(|value| !value.is_finite())
        {
            return None;
        }
        let (x0, x1) = ordered(self.crop_box_pt[0], self.crop_box_pt[2]);
        let (y0, y1) = ordered(self.crop_box_pt[1], self.crop_box_pt[3]);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        let rotation = self.rotation_deg % 360;
        let display = match rotation {
            0 | 180 => [self.width_px, self.height_px],
            90 | 270 => [self.height_px, self.width_px],
            _ => return None,
        };
        Some(([x0, y0, x1, y1], display, rotation))
    }
}

pub use crate::{AttributedDraw, ObjectAttribution};

/// Summary of a composited Total Area Coverage scan for one ink scope on a page.
#[derive(Debug, Clone, PartialEq)]
pub struct TacScopeScan {
    pub scope: crate::TacScope,
    pub max_tac_units: u32,
    pub max_tac_percent: f64,
    pub peak_px: [u32; 2],
    pub exceeding_pixels: u64,
    pub exceeding_area_mm2: f64,
    pub exceeding_bbox_px: Option<[u32; 4]>,
    pub severity: Option<crate::Severity>,
    pub active_limit_percent: Option<f64>,
}

/// Process-only and optional combined-spot TAC scan results for one page.
#[derive(Debug, Clone, PartialEq)]
pub struct TacPageScan {
    pub process: Option<TacScopeScan>,
    pub combined: Option<TacScopeScan>,
}

/// One separated ink plane (`0 = paper`, `65535 = 100% ink`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatePlane {
    pub name: String,
    pub kind: PlateKind,
    pub ink: Vec<u16>,
}

/// Normalized in-memory ink plates for one PDF page.
#[derive(Debug, Clone)]
pub struct PlateSet {
    pub source: SourceIdentity,
    pub page: u32,
    pub dpi: u32,
    pub geometry: PageGeometry,
    pub backend: Backend,
    pub backend_version: String,
    pub fallback_reason: Option<FallbackReason>,
    pub plates: Vec<PlatePlane>,
    pub max_process_tac_units: u16,
    pub alternate_composite_note: Option<String>,
    /// Tier 1 authored `/Separation` and `/DeviceN` spot preview definitions
    /// extracted from the source PDF page (empty when constructed synthetically
    /// without PDF metadata).
    pub authored_spots: BTreeMap<String, AuthoredSpotSpec>,
    pub warnings: Vec<String>,
}

impl PlateSet {
    /// Materialize normalized plates in memory from [`PreparedPlates`] without
    /// touching disk.
    pub fn from_prepared_plates(
        document: &PrintDocument,
        plates: &PreparedPlates<'_>,
        max_pixels: usize,
        cancellation: &Cancellation,
    ) -> Result<Self, Error> {
        document.check_both(cancellation)?;
        if plates.source().sha256 != document.source().sha256 {
            return Err(Error::Document(format!(
                "prepared plates source sha256 {} does not match document {}",
                plates.source().sha256,
                document.source().sha256
            )));
        }
        let [width, height] = plates.dimensions();
        let pixel_count = bounded_plate_pixels(width, height, max_pixels)?;
        let (crop_box_pt, user_unit, rotation_deg) = document.page_geometry_info(plates.page())?;
        let names = plates.plate_names();
        validate_process_names(names)?;

        let plane_count = names.len();
        let rows = strip_rows(width, plane_count, height)?;
        let mut buffers: Vec<Vec<u16>> = (0..plane_count)
            .map(|_| Vec::with_capacity(pixel_count))
            .collect();

        let mut start = 0u32;
        while start < height {
            document.check_both(cancellation)?;
            let band = rows.min(height - start);
            let strip = plates.render_strip(start, band, NonZeroUsize::new(MAX_STRIP_BYTES))?;
            for (index, buffer) in buffers.iter_mut().enumerate() {
                let plane = strip.plane(index).ok_or_else(|| {
                    Error::Document("rendered strip omitted a plate plane".into())
                })?;
                buffer.extend_from_slice(plane);
            }
            start += band;
        }

        let planes: Vec<PlatePlane> = names
            .iter()
            .zip(buffers)
            .enumerate()
            .map(|(index, (name, ink))| PlatePlane {
                name: name.clone(),
                kind: if index < PROCESS_PLATES.len() {
                    PlateKind::Process
                } else {
                    PlateKind::Spot
                },
                ink,
            })
            .collect();
        let max_process_tac_units = compute_max_process_tac(&planes, pixel_count)?;
        let (authored_spots, warnings) = if planes.len() > PROCESS_PLATES.len() {
            extract_authored_spots(document, plates.page(), cancellation)?
        } else {
            (BTreeMap::new(), Vec::new())
        };

        Ok(Self {
            source: document.source().clone(),
            page: plates.page().get(),
            dpi: plates.dpi().get(),
            geometry: PageGeometry {
                crop_box_pt,
                user_unit,
                rotation_deg,
                width_px: width,
                height_px: height,
            },
            backend: Backend::Native,
            backend_version: env!("CARGO_PKG_VERSION").to_owned(),
            fallback_reason: None,
            plates: planes,
            max_process_tac_units,
            alternate_composite_note: None,
            authored_spots,
            warnings,
        })
    }

    /// Load separated plates published in `dir` for `outcome`, verifying source
    /// identity and pixel budgets before decoding.
    pub fn from_separation_dir(
        document: &PrintDocument,
        outcome: &SeparationOutcome,
        dir: &Path,
        max_pixels: usize,
        cancellation: &Cancellation,
    ) -> Result<Self, Error> {
        document.check_both(cancellation)?;
        let report = outcome.report();
        if report.source_sha256 != document.source().sha256 {
            return Err(Error::Document(format!(
                "separation source sha256 {} does not match document {}",
                report.source_sha256,
                document.source().sha256
            )));
        }
        let page = NonZeroU32::new(report.page)
            .ok_or_else(|| Error::Document("separation report declared page 0".into()))?;
        let pixel_count = bounded_plate_pixels(report.width, report.height, max_pixels)?;
        let (crop_box_pt, user_unit, rotation_deg) = document.page_geometry_info(page)?;

        if report.plates.len() < PROCESS_PLATES.len() {
            return Err(Error::Document(
                "separation report omitted one or more CMYK process plates".into(),
            ));
        }
        for (entry, expected_name) in report.plates.iter().zip(PROCESS_PLATES) {
            if entry.name != expected_name || entry.kind != PlateKind::Process {
                return Err(Error::Document(format!(
                    "expected process plate {expected_name:?}, found {:?} ({:?})",
                    entry.name, entry.kind
                )));
            }
        }

        let mut planes = Vec::with_capacity(report.plates.len());
        for entry in &report.plates {
            document.check_both(cancellation)?;
            if !is_safe_local_leaf(&entry.file) {
                return Err(Error::Document(format!(
                    "separation plate file {:?} is not a local leaf",
                    entry.file
                )));
            }
            let ink = tiff_io::read_plate_u16(
                &dir.join(&entry.file),
                report.width,
                report.height,
                max_pixels,
            )
            .map_err(separation_error_to_sdk)?;
            planes.push(PlatePlane {
                name: entry.name.clone(),
                kind: entry.kind,
                ink,
            });
        }
        let max_process_tac_units = compute_max_process_tac(&planes, pixel_count)?;
        let mut warnings = report.warnings.clone();
        let authored_spots = if planes.len() > PROCESS_PLATES.len() {
            let (spots, spot_warnings) = extract_authored_spots(document, page, cancellation)?;
            warnings.extend(spot_warnings);
            spots
        } else {
            BTreeMap::new()
        };

        Ok(Self {
            source: document.source().clone(),
            page: report.page,
            dpi: report.dpi,
            geometry: PageGeometry {
                crop_box_pt,
                user_unit,
                rotation_deg,
                width_px: report.width,
                height_px: report.height,
            },
            backend: outcome.backend(),
            backend_version: report.renderer_version.clone(),
            fallback_reason: outcome.reason().cloned(),
            plates: planes,
            max_process_tac_units,
            alternate_composite_note: report.composite.as_ref().map(|info| info.note.clone()),
            authored_spots,
            warnings,
        })
    }

    /// Load one page's separated plates under `backend`.
    ///
    /// Native pages stay completely in memory; Ghostscript is only invoked
    /// when requested or when the native engine returns a typed
    /// [`Error::Unsupported`] refusal under
    /// [`BackendChoice::NativeThenGhostscript`], using [`DEFAULT_GS_TIMEOUT`].
    pub fn load_page(
        document: &PrintDocument,
        page: NonZeroU32,
        dpi: NonZeroU32,
        backend: &BackendChoice,
        max_pixels: usize,
        cancellation: &Cancellation,
    ) -> Result<Self, Error> {
        Self::load_page_with_timeout(
            document,
            page,
            dpi,
            backend,
            max_pixels,
            Some(DEFAULT_GS_TIMEOUT),
            cancellation,
        )
    }

    /// Load one page's separated plates under `backend` with an optional
    /// wall-clock timeout for external Ghostscript execution (`None` disables
    /// the timeout).
    pub fn load_page_with_timeout(
        document: &PrintDocument,
        page: NonZeroU32,
        dpi: NonZeroU32,
        backend: &BackendChoice,
        max_pixels: usize,
        timeout: Option<Duration>,
        cancellation: &Cancellation,
    ) -> Result<Self, Error> {
        document.check_both(cancellation)?;
        if dpi.get() > MAX_SEPARATION_DPI {
            return Err(Error::InvalidArgument(ArgumentError::DpiOutOfRange {
                dpi: dpi.get(),
                max: MAX_SEPARATION_DPI,
            }));
        }
        if max_pixels == 0 {
            return Err(Error::Limit(
                ArgumentError::ProofTooLarge { max: 0 }.to_string(),
            ));
        }
        let _ = document.page_geometry_info(page)?;

        match backend {
            BackendChoice::NativeOnly => {
                let prepared = document.prepare_plates(page, dpi)?;
                Self::from_prepared_plates(document, &prepared, max_pixels, cancellation)
            }
            BackendChoice::NativeThenGhostscript { executable } => {
                match document.prepare_plates(page, dpi) {
                    Ok(prepared) => {
                        Self::from_prepared_plates(document, &prepared, max_pixels, cancellation)
                    }
                    Err(Error::Unsupported(feature)) => {
                        document.check_both(cancellation)?;
                        load_via_ghostscript(
                            document,
                            page,
                            dpi,
                            executable,
                            max_pixels,
                            Some(FallbackReason::NativeUnsupported(feature)),
                            timeout,
                            cancellation,
                        )
                    }
                    Err(other) => Err(other),
                }
            }
            BackendChoice::GhostscriptOnly { executable } => load_via_ghostscript(
                document,
                page,
                dpi,
                executable,
                max_pixels,
                None,
                timeout,
                cancellation,
            ),
        }
    }

    /// Raster dimensions `[width, height]`.
    pub fn dimensions(&self) -> [u32; 2] {
        [self.geometry.width_px, self.geometry.height_px]
    }

    /// Plate names in `[Cyan, Magenta, Yellow, Black, ...spots]` order.
    pub fn plate_names(&self) -> Vec<&str> {
        self.plates
            .iter()
            .map(|plate| plate.name.as_str())
            .collect()
    }

    /// Raw process CMYK ink coverage (`0 = paper`, `65535 = 100% ink`) at `(x, y)`.
    pub fn process_cmyk_at(&self, x: u32, y: u32) -> Option<[u16; 4]> {
        let index = self.pixel_index(x, y)?;
        let c = *self.plates.first()?.ink.get(index)?;
        let m = *self.plates.get(1)?.ink.get(index)?;
        let y_ink = *self.plates.get(2)?.ink.get(index)?;
        let k = *self.plates.get(3)?.ink.get(index)?;
        Some([c, m, y_ink, k])
    }

    /// Raw spot ink coverages at `(x, y)`.
    pub fn spots_at(&self, x: u32, y: u32) -> Option<Vec<(&str, u16)>> {
        let index = self.pixel_index(x, y)?;
        let spot_planes = self.plates.get(PROCESS_PLATES.len()..)?;
        let mut out = Vec::with_capacity(spot_planes.len());
        for plane in spot_planes {
            out.push((plane.name.as_str(), *plane.ink.get(index)?));
        }
        Some(out)
    }

    /// Process total area coverage in hundredths of a percent (`0..=40000`) at `(x, y)`.
    pub fn process_tac_units_at(&self, x: u32, y: u32) -> Option<u16> {
        Some(tac_units_from_cmyk(self.process_cmyk_at(x, y)?))
    }

    /// A mask with every plate in this set enabled.
    pub fn full_mask(&self) -> PlateMask {
        PlateMask::all(self.plates.len())
    }

    /// Scan all pixels in this [`PlateSet`] against `rules`, returning peak TAC,
    /// exceeding pixel counts, exceeding pixel bounding boxes, and triggered
    /// severities for process-only and (when enabled) combined process + spot
    /// ink coverage.
    pub fn scan_tac(
        &self,
        rules: &crate::InkRules,
        cancellation: &Cancellation,
    ) -> Result<TacPageScan, Error> {
        check_cancellation(cancellation)?;
        let _ = validate_plate_set_layout(self)?;
        let [c_plane, m_plane, y_plane, k_plane] = process_slices(self)?;
        let width = self.geometry.width_px;
        let height = self.geometry.height_px;
        let included_spots: Vec<&[u16]> =
            if rules.include_spots_in_tac && rules.error_max_combined_tac_percent.is_some() {
                self.plates
                    .iter()
                    .skip(PROCESS_PLATES.len())
                    .filter(|plane| !rules.tac_excluded_spots.contains(&plane.name))
                    .map(|plane| plane.ink.as_slice())
                    .collect()
            } else {
                Vec::new()
            };
        let mut acc = TacAccumulator::new(rules, self.dpi);
        let width_usize =
            usize::try_from(width).map_err(|_| Error::Limit("plate width overflow".into()))?;
        for y in 0..height {
            if y % 64 == 0 {
                check_cancellation(cancellation)?;
            }
            let row_offset = usize::try_from(y)
                .ok()
                .and_then(|row| row.checked_mul(width_usize))
                .ok_or_else(|| Error::Limit("plate pixel index overflow".into()))?;
            for x in 0..width {
                let idx = row_offset + x as usize;
                let cmyk = [c_plane[idx], m_plane[idx], y_plane[idx], k_plane[idx]];
                let spot_sum: u64 = included_spots
                    .iter()
                    .map(|plane| u64::from(plane[idx]))
                    .sum();
                acc.observe(x, y, cmyk, spot_sum);
            }
        }
        Ok(acc.finish())
    }

    fn pixel_index(&self, x: u32, y: u32) -> Option<usize> {
        if x >= self.geometry.width_px || y >= self.geometry.height_px {
            return None;
        }
        let width = usize::try_from(self.geometry.width_px).ok()?;
        let row = usize::try_from(y).ok()?.checked_mul(width)?;
        row.checked_add(usize::try_from(x).ok()?)
    }
}

/// Which plates are currently toggled on for soft-proof visualization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlateMask {
    pub enabled: Vec<bool>,
}

impl PlateMask {
    pub fn all(count: usize) -> Self {
        Self {
            enabled: vec![true; count],
        }
    }

    pub fn is_enabled(&self, index: usize) -> bool {
        self.enabled.get(index).copied().unwrap_or(false)
    }

    pub fn toggle(&mut self, index: usize) {
        if let Some(slot) = self.enabled.get_mut(index) {
            *slot = !*slot;
        }
    }
}

/// Visual rendering mode for plate inspection and press soft proofing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlateViewMode {
    PressSimulation,
    SinglePlate { index: usize },
    ProcessTac { limit_percent: u16 },
    DisplayGamutWarning { threshold_de00: f64 },
}

/// One spot plate's coverage at a sampled pixel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpotReadout {
    pub name: String,
    pub ink_u16: u16,
    pub percent: f64,
    pub preview_tier: SpotPreviewTier,
    pub predicted_standalone_lab: Option<[f64; 3]>,
}

/// Plate coverage, process TAC, and optional press/display readout at one pixel.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PixelReadout {
    pub x: u32,
    pub y: u32,
    pub page_pt: [f64; 2],
    pub process_cmyk_u16: [u16; 4],
    pub process_cmyk_percent: [f64; 4],
    pub spots: Vec<SpotReadout>,
    pub process_tac_units: u16,
    pub process_tac_percent: f64,
    pub tac_exceeds_limit: bool,
    pub predicted_process_lab: Option<[f64; 3]>,
    pub display_rgb8: Option<[u8; 3]>,
    pub display_gamut_delta_e00: Option<f64>,
    pub display_gamut_warning: bool,
    pub spot_overprint_model: Option<SpotOverprintModel>,
    pub spot_mixture_uncharacterized: bool,
    pub attribution: Option<ObjectAttribution>,
}

/// Provenance recorded alongside every rendered plate proof image.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlateProofProvenance {
    pub source: SourceIdentity,
    pub page: u32,
    pub dpi: u32,
    pub backend: Backend,
    pub backend_version: String,
    pub fallback_reason: Option<FallbackReason>,
    pub press_sha256: Option<String>,
    pub display_sha256: Option<String>,
    pub cmm_backend: Option<String>,
    pub mode: ProofMode,
    pub format: ProofFormat,
    pub active_plates: Vec<String>,
    pub max_process_tac_percent: f64,
    pub spot_previews: Vec<SpotPreviewProvenance>,
    pub spot_mixture_uncharacterized: bool,
    pub note: String,
}

/// One rendered RGB8 visualization surface plus its provenance.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlateProofImage {
    pub width: u32,
    pub height: u32,
    pub rgb8: Vec<u8>,
    pub provenance: PlateProofProvenance,
}

/// One rendered plate-proof visualization surface in [`ProofFormat::Rgb8`],
/// [`ProofFormat::Rgb16`], or [`ProofFormat::RgbF16`], carrying its attached
/// display ICC profile bytes and full provenance.
#[derive(Debug, Clone, PartialEq)]
pub struct PlateProofBuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: ProofPixels,
    /// Exact display ICC profile bytes used to encode `pixels` (caller-supplied
    /// or built-in sRGB).
    pub display_icc: Arc<[u8]>,
    pub provenance: PlateProofProvenance,
}

impl PlateProofBuffer {
    pub fn dimensions(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    pub fn format(&self) -> ProofFormat {
        self.pixels.format()
    }

    pub fn row_stride_bytes(&self) -> usize {
        (self.width as usize).saturating_mul(self.format().bytes_per_pixel())
    }

    pub fn byte_len(&self) -> usize {
        self.pixels.byte_len()
    }
}

/// Compiled press-to-display and Lab readout pipeline for plate-backed proofing.
pub struct PlateProofSession {
    press_to_display: Transform,
    press_to_lab: Transform,
    display_to_lab: Transform,
    lab_to_display: Transform,
    display_icc: Arc<[u8]>,
    paper_xyz: [f64; 3],
    named_color_libraries: Vec<NamedColorLibrary>,
    spot_preview_policy: SpotPreviewPolicy,
    press_sha256: String,
    display_sha256: String,
    cmm_backend: String,
    mode: ProofMode,
}

impl std::fmt::Debug for PlateProofSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PlateProofSession")
            .field("mode", &self.mode)
            .field("cmm_backend", &self.cmm_backend)
            .field("press_sha256", &self.press_sha256)
            .field("display_sha256", &self.display_sha256)
            .finish_non_exhaustive()
    }
}

impl PlateProofSession {
    /// Compile press-to-display, press-to-Lab, and display-to-Lab transforms.
    ///
    /// `press_icc` must be an output-class (`prtr`) CMYK ICC profile;
    /// `display_icc` must be an RGB ICC profile (`None` defaults to sRGB).
    pub fn new(
        press_icc: &[u8],
        display_icc: Option<&[u8]>,
        mode: ProofMode,
    ) -> Result<Self, Error> {
        let limits = Limits::default();
        let srgb_bytes = builtin("srgb").map_err(|error| Error::Document(error.to_string()))?;
        let lab_bytes = builtin("lab").map_err(|error| Error::Document(error.to_string()))?;

        let press =
            Profile::parse(press_icc, &limits).map_err(|error| profile_error("press", &error))?;
        let display_bytes = display_icc.unwrap_or(&srgb_bytes);
        let display = Profile::parse(display_bytes, &limits)
            .map_err(|error| profile_error("display", &error))?;
        let lab = Profile::parse(&lab_bytes, &limits)
            .map_err(|error| profile_error("Lab PCS", &error))?;

        if press.class != *b"prtr" || press.space != *b"CMYK" || display.space != *b"RGB " {
            return Err(Error::InvalidArgument(ArgumentError::ProofProfile));
        }

        let cmm = engine(mode, false)?;
        let press_to_display = cmm
            .compile(
                &press,
                &display,
                Options {
                    intent: mode.appearance_intent(),
                    ..Options::default()
                },
            )
            .map_err(|error| transform_error("press to display", &error))?;
        let relative = Options {
            intent: Intent::RelativeColorimetric,
            ..Options::default()
        };
        let press_to_lab = cmm
            .compile(&press, &lab, relative)
            .map_err(|error| transform_error("press to Lab", &error))?;
        let display_to_lab = cmm
            .compile(&display, &lab, relative)
            .map_err(|error| transform_error("display to Lab", &error))?;
        let lab_to_display = cmm
            .compile(
                &lab,
                &display,
                Options {
                    intent: mode.appearance_intent(),
                    ..Options::default()
                },
            )
            .map_err(|error| transform_error("Lab to display", &error))?;

        let mut paper_lab16 = [0u16; 3];
        press_to_lab
            .apply(&[0u16, 0, 0, 0], &mut paper_lab16)
            .map_err(|error| transform_error("press substrate to Lab", &error))?;
        let paper_xyz = lab_from_u16(paper_lab16)
            .and_then(Lab::to_xyz)
            .map(|xyz| safe_paper_white(xyz.components()))
            .unwrap_or(IccD50::XYZ);

        let cmm_backend = press_to_display.provenance.backend.clone();
        Ok(Self {
            press_to_display,
            press_to_lab,
            display_to_lab,
            lab_to_display,
            display_icc: Arc::from(display_bytes),
            paper_xyz,
            named_color_libraries: Vec::new(),
            spot_preview_policy: SpotPreviewPolicy::default(),
            press_sha256: press.hash(),
            display_sha256: display.hash(),
            cmm_backend,
            mode,
        })
    }

    /// Attach one or more operator-supplied ICC `ncl2` named-color libraries.
    /// Earlier libraries take precedence on name collisions.
    pub fn with_named_color_libraries(mut self, libraries: Vec<NamedColorLibrary>) -> Self {
        self.named_color_libraries = libraries;
        self
    }

    /// Append one operator-supplied ICC `ncl2` named-color library to this
    /// session. Earlier libraries take precedence on name collisions.
    pub fn add_named_color_library(&mut self, library: NamedColorLibrary) {
        self.named_color_libraries.push(library);
    }

    /// Configure precedence between Tier 2 `ncl2` libraries and Tier 1
    /// PDF-authored alternates (default: [`SpotPreviewPolicy::PreferNamedColorIcc`]).
    pub fn with_spot_preview_policy(mut self, policy: SpotPreviewPolicy) -> Self {
        self.spot_preview_policy = policy;
        self
    }

    pub fn named_color_libraries(&self) -> &[NamedColorLibrary] {
        &self.named_color_libraries
    }

    pub fn spot_preview_policy(&self) -> SpotPreviewPolicy {
        self.spot_preview_policy
    }

    pub fn mode(&self) -> ProofMode {
        self.mode
    }

    pub fn press_sha256(&self) -> &str {
        &self.press_sha256
    }

    pub fn display_sha256(&self) -> &str {
        &self.display_sha256
    }

    /// Exact display ICC profile bytes used by this session (caller-supplied or
    /// built-in sRGB).
    pub fn display_icc(&self) -> &[u8] {
        &self.display_icc
    }

    pub fn cmm_backend(&self) -> &str {
        &self.cmm_backend
    }

    /// Render `plates` into an RGB8 image under `mask` and `view`.
    pub fn render(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        view: PlateViewMode,
        tac_limit_percent: u16,
        cancellation: &Cancellation,
    ) -> Result<PlateProofImage, Error> {
        let buffer = self.render_buffer(
            plates,
            mask,
            view,
            tac_limit_percent,
            ProofFormat::Rgb8,
            cancellation,
        )?;
        plate_buffer_into_rgb8(buffer)
    }

    /// Render `plates` into a typed [`PlateProofBuffer`] (`Rgb8`, `Rgb16`, or
    /// `RgbF16`), attaching the exact display ICC profile bytes and provenance.
    pub fn render_buffer(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        view: PlateViewMode,
        _tac_limit_percent: u16,
        format: ProofFormat,
        cancellation: &Cancellation,
    ) -> Result<PlateProofBuffer, Error> {
        check_cancellation(cancellation)?;
        let pixel_count = validate_plate_set_layout(plates)?;
        match view {
            PlateViewMode::SinglePlate { index } => {
                let mut buffer = render_single_plate_buffer(
                    plates,
                    index,
                    pixel_count,
                    format,
                    Arc::clone(&self.display_icc),
                    cancellation,
                )?;
                self.attach_session_provenance(&mut buffer.provenance);
                Ok(buffer)
            }
            PlateViewMode::ProcessTac { limit_percent } => {
                let mut buffer = render_process_tac_buffer(
                    plates,
                    limit_percent,
                    pixel_count,
                    format,
                    Arc::clone(&self.display_icc),
                    cancellation,
                )?;
                self.attach_session_provenance(&mut buffer.provenance);
                Ok(buffer)
            }
            PlateViewMode::PressSimulation => {
                self.render_press_simulation_buffer(plates, mask, pixel_count, format, cancellation)
            }
            PlateViewMode::DisplayGamutWarning { threshold_de00 } => self
                .render_display_gamut_warning_buffer(
                    plates,
                    mask,
                    threshold_de00,
                    pixel_count,
                    format,
                    cancellation,
                ),
        }
    }

    /// Sample raw ink coverage and press/display colorimetric readouts at `(x, y)`.
    ///
    /// Raw plate values (`process_cmyk_u16`, `spots`, `process_tac_units`) are
    /// always read unmasked from `plates` and never vary with the display ICC
    /// profile or plate mask.
    #[allow(
        clippy::excessive_nesting,
        reason = "per-pixel spot and process colorimetric readout combining Tier 1/2/fallback provenance"
    )]
    pub fn sample(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        x: u32,
        y: u32,
        tac_limit_percent: u16,
        gamut_threshold_de00: f64,
    ) -> Option<PixelReadout> {
        let mut readout = sample_plates_only(plates, x, y, tac_limit_percent)?;
        let masked = apply_process_mask(readout.process_cmyk_u16, mask);

        let mut display_rgb16 = [0u16; 3];
        let mut press_lab16 = [0u16; 3];
        let mut display_lab16 = [0u16; 3];
        self.press_to_display
            .apply(&masked, &mut display_rgb16)
            .ok()?;
        self.press_to_lab.apply(&masked, &mut press_lab16).ok()?;
        self.display_to_lab
            .apply(&display_rgb16, &mut display_lab16)
            .ok()?;

        let press_lab = lab_from_u16(press_lab16).ok()?;
        let display_lab = lab_from_u16(display_lab16).ok()?;
        let de00 = delta_e_2000(press_lab, display_lab, [1.0; 3]).ok()?;

        let mut active_characterized_xyz = Vec::new();
        let mut active_characterized_rgb16 = None;
        let mut active_fallbacks = Vec::new();

        for (spot_idx, spot) in readout.spots.iter_mut().enumerate() {
            let preview = self.resolve_spot_for_plate(plates, &spot.name).ok()?;
            spot.preview_tier = preview.tier();
            let enabled = mask.is_enabled(PROCESS_PLATES.len() + spot_idx);
            match preview {
                ResolvedSpotPreview::Characterized(lut) => {
                    spot.predicted_standalone_lab = Some(lut.eval_lab(spot.ink_u16));
                    if enabled && spot.ink_u16 > 0 {
                        active_characterized_xyz.push(lut.eval_xyz(spot.ink_u16));
                        if active_characterized_xyz.len() == 1 {
                            active_characterized_rgb16 = Some(lut.eval_display_rgb16(spot.ink_u16));
                        }
                    }
                }
                ResolvedSpotPreview::Fallback { tint } => {
                    spot.predicted_standalone_lab = None;
                    if enabled && spot.ink_u16 > 0 {
                        active_fallbacks.push((tint, spot.ink_u16));
                    }
                }
            }
        }

        let has_process = masked != [0, 0, 0, 0];
        let (final_rgb8, overprint_model, uncharacterized) =
            if active_characterized_xyz.is_empty() && active_fallbacks.is_empty() {
                (rgb16_to_rgb8(display_rgb16), None, false)
            } else if active_fallbacks.is_empty()
                && !has_process
                && active_characterized_xyz.len() == 1
                && let Some(spot_rgb16) = active_characterized_rgb16
            {
                (
                    rgb16_to_rgb8(spot_rgb16),
                    Some(SpotOverprintModel::StandaloneOverPaper),
                    false,
                )
            } else {
                let mut rgb = if !active_characterized_xyz.is_empty() {
                    if !has_process
                        && active_characterized_xyz.len() == 1
                        && let Some(spot_rgb16) = active_characterized_rgb16
                    {
                        rgb16_to_rgb8(spot_rgb16)
                    } else {
                        let base_xyz = if has_process {
                            Some(press_lab.to_xyz().ok()?.components())
                        } else {
                            None
                        };
                        let mixed_lab16 = mix_multiplicative_xyz_to_lab16(
                            self.paper_xyz,
                            base_xyz,
                            &active_characterized_xyz,
                        )
                        .ok()?;
                        let mut mixed_rgb16 = [0u16; 3];
                        self.lab_to_display
                            .apply(&mixed_lab16, &mut mixed_rgb16)
                            .ok()?;
                        rgb16_to_rgb8(mixed_rgb16)
                    }
                } else {
                    rgb16_to_rgb8(display_rgb16)
                };
                for (tint, ink) in &active_fallbacks {
                    rgb = blend_spot_tint(rgb, *tint, *ink);
                }
                let model = if !active_fallbacks.is_empty() {
                    SpotOverprintModel::UncharacterizedRgbAlpha
                } else {
                    SpotOverprintModel::ApproximateOverprint
                };
                (rgb, Some(model), true)
            };

        readout.predicted_process_lab = Some(press_lab.components());
        readout.display_rgb8 = Some(final_rgb8);
        readout.display_gamut_delta_e00 = Some(de00);
        readout.display_gamut_warning =
            gamut_threshold_de00.is_finite() && de00 > gamut_threshold_de00;
        readout.spot_overprint_model = overprint_model;
        readout.spot_mixture_uncharacterized = uncharacterized;
        Some(readout)
    }

    /// Sample raw ink coverage, press/display colorimetric readouts, and object
    /// attribution at `(x, y)`.
    ///
    /// When `prepared` is supplied (native backend), populates
    /// [`ObjectAttribution::NativeDrawStack`] via [`PreparedPlates::trace_pixel`].
    /// Otherwise, when `static_draws` is supplied (external Ghostscript rasters),
    /// populates [`ObjectAttribution::ExternalBoundingBoxCandidate`] with static
    /// draws whose bounding boxes contain the sampled page coordinate.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_with_attribution(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        x: u32,
        y: u32,
        tac_limit_percent: u16,
        gamut_threshold_de00: f64,
        prepared: Option<&PreparedPlates<'_>>,
        static_draws: Option<&[crate::DrawInventory]>,
        page_fallback_obj: crate::ObjectRef,
    ) -> Result<Option<PixelReadout>, Error> {
        let Some(mut readout) =
            self.sample(plates, mask, x, y, tac_limit_percent, gamut_threshold_de00)
        else {
            return Ok(None);
        };
        if let Some(prepared) = prepared {
            readout.attribution = Some(attribute_native_pixel(
                prepared,
                x,
                y,
                page_fallback_obj,
                MAX_ATTRIBUTION_DEPTH,
            )?);
        } else if let Some(draws) = static_draws {
            readout.attribution = Some(attribute_external_pixel(
                draws,
                readout.page_pt,
                page_fallback_obj,
                MAX_ATTRIBUTION_DEPTH,
            ));
        }
        Ok(Some(readout))
    }

    fn resolve_spot_for_plate(
        &self,
        plates: &PlateSet,
        plate_name: &str,
    ) -> Result<ResolvedSpotPreview, Error> {
        resolve_spot_preview(
            plate_name,
            plates.authored_spots.get(plate_name),
            &self.named_color_libraries,
            self.spot_preview_policy,
            self.paper_xyz,
            &self.press_to_lab,
            &self.press_to_display,
            &self.lab_to_display,
        )
    }

    #[allow(
        clippy::excessive_nesting,
        clippy::cognitive_complexity,
        reason = "chunked press-to-display soft-proof pixel kernel across RGB8/RGB16/RGBF16 and spot tiers"
    )]
    fn render_press_simulation_buffer(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        pixel_count: usize,
        format: ProofFormat,
        cancellation: &Cancellation,
    ) -> Result<PlateProofBuffer, Error> {
        struct ActiveSpot<'a> {
            name: &'a str,
            ink: &'a [u16],
            preview: ResolvedSpotPreview,
            saw_approximate_overprint: bool,
            saw_intermediate_tint: bool,
        }

        let mut active_spots = Vec::new();
        for (index, plane) in plates.plates.iter().enumerate().skip(PROCESS_PLATES.len()) {
            if !mask.is_enabled(index) {
                continue;
            }
            let preview = self.resolve_spot_for_plate(plates, &plane.name)?;
            active_spots.push(ActiveSpot {
                name: plane.name.as_str(),
                ink: plane.ink.as_slice(),
                preview,
                saw_approximate_overprint: false,
                saw_intermediate_tint: false,
            });
        }

        let mut writer = ProofPixelWriter::with_capacity(format, pixel_count);
        let mut cmyk_chunk = vec![0u16; CHUNK_PIXELS * 4];
        let mut rgb16_chunk = vec![0u16; CHUNK_PIXELS * 3];
        let mut chunk_out_rgb16 = vec![0u16; CHUNK_PIXELS * 3];
        let mut mixed_cmyk_buf = Vec::<u16>::new();
        let mut mixed_press_lab_buf = Vec::<u16>::new();
        let mut mixed_out_lab_buf = Vec::<u16>::new();
        let mut mixed_out_rgb16_buf = Vec::<u16>::new();
        let mut mixed_patch_targets = Vec::<(usize, Vec<([u8; 3], u16)>)>::new();
        let mut spot_xyzs_scratch = Vec::<[f64; 3]>::new();
        let mut spot_mixture_uncharacterized = false;

        let mut offset = 0usize;
        while offset < pixel_count {
            check_cancellation(cancellation)?;
            let count = CHUNK_PIXELS.min(pixel_count - offset);
            let cmyk_slice = &mut cmyk_chunk[..count * 4];
            let rgb16_slice = &mut rgb16_chunk[..count * 3];
            fill_masked_cmyk(plates, mask, offset, count, cmyk_slice);
            self.press_to_display
                .apply(cmyk_slice, rgb16_slice)
                .map_err(|error| transform_error("press to display", &error))?;

            if active_spots.is_empty() {
                writer.push_rgb16_slice(rgb16_slice);
                offset += count;
                continue;
            }

            // Batch press_to_lab only for pixels where non-zero process CMYK
            // overlaps at least one characterized (Tier 1/2) spot ink.
            mixed_cmyk_buf.clear();
            let mut need_press_lab_indices = Vec::<usize>::new();
            for local in 0..count {
                let c_base = local * 4;
                let has_process = cmyk_slice[c_base] != 0
                    || cmyk_slice[c_base + 1] != 0
                    || cmyk_slice[c_base + 2] != 0
                    || cmyk_slice[c_base + 3] != 0;
                if !has_process {
                    continue;
                }
                let pixel = offset + local;
                let has_char_spot = active_spots.iter().any(|spot| {
                    matches!(spot.preview, ResolvedSpotPreview::Characterized(_))
                        && spot.ink[pixel] > 0
                });
                if has_char_spot {
                    need_press_lab_indices.push(local);
                    mixed_cmyk_buf.extend_from_slice(&cmyk_slice[c_base..c_base + 4]);
                }
            }
            mixed_press_lab_buf.resize(need_press_lab_indices.len() * 3, 0);
            if !mixed_cmyk_buf.is_empty() {
                self.press_to_lab
                    .apply(&mixed_cmyk_buf, &mut mixed_press_lab_buf)
                    .map_err(|error| transform_error("press to Lab", &error))?;
            }

            let out_rgb16 = &mut chunk_out_rgb16[..count * 3];
            mixed_out_lab_buf.clear();
            mixed_patch_targets.clear();
            let mut press_lab_cursor = 0usize;

            for local in 0..count {
                let base = local * 3;
                let c_base = local * 4;
                let pixel = offset + local;
                let has_process = cmyk_slice[c_base] != 0
                    || cmyk_slice[c_base + 1] != 0
                    || cmyk_slice[c_base + 2] != 0
                    || cmyk_slice[c_base + 3] != 0;

                spot_xyzs_scratch.clear();
                let mut single_char_rgb16 = None;
                let mut char_spot_count = 0usize;
                let mut fallback_inks = Vec::<([u8; 3], u16)>::new();

                for spot in &mut active_spots {
                    let ink = spot.ink[pixel];
                    if ink == 0 {
                        continue;
                    }
                    if ink < u16::MAX {
                        spot.saw_intermediate_tint = true;
                    }
                    match &spot.preview {
                        ResolvedSpotPreview::Characterized(lut) => {
                            char_spot_count += 1;
                            if char_spot_count == 1 {
                                single_char_rgb16 = Some(lut.eval_display_rgb16(ink));
                            }
                            spot_xyzs_scratch.push(lut.eval_xyz(ink));
                        }
                        ResolvedSpotPreview::Fallback { tint } => {
                            fallback_inks.push((*tint, ink));
                        }
                    }
                }

                let base_xyz = if has_process && char_spot_count > 0 {
                    let p_base = press_lab_cursor * 3;
                    press_lab_cursor += 1;
                    let press_lab = lab_from_u16([
                        mixed_press_lab_buf[p_base],
                        mixed_press_lab_buf[p_base + 1],
                        mixed_press_lab_buf[p_base + 2],
                    ])
                    .map_err(|error| Error::Document(error.to_string()))?;
                    Some(
                        press_lab
                            .to_xyz()
                            .map_err(|error| Error::Document(error.to_string()))?
                            .components(),
                    )
                } else {
                    None
                };

                if char_spot_count == 0 && fallback_inks.is_empty() {
                    out_rgb16[base..base + 3].copy_from_slice(&rgb16_slice[base..base + 3]);
                } else if char_spot_count == 1
                    && !has_process
                    && let Some(spot_rgb16) = single_char_rgb16
                {
                    let mut rgb16 = spot_rgb16;
                    if !fallback_inks.is_empty() {
                        spot_mixture_uncharacterized = true;
                        for (tint, ink) in fallback_inks {
                            rgb16 = blend_spot_tint_u16(rgb16, tint, ink);
                        }
                    }
                    out_rgb16[base..base + 3].copy_from_slice(&rgb16);
                } else if char_spot_count > 0 {
                    spot_mixture_uncharacterized = true;
                    for spot in &mut active_spots {
                        if matches!(spot.preview, ResolvedSpotPreview::Characterized(_))
                            && spot.ink[pixel] > 0
                        {
                            spot.saw_approximate_overprint = true;
                        }
                    }
                    let mixed_lab16 = mix_multiplicative_xyz_to_lab16(
                        self.paper_xyz,
                        base_xyz,
                        &spot_xyzs_scratch,
                    )
                    .map_err(|error| Error::Document(error.to_string()))?;
                    mixed_out_lab_buf.extend_from_slice(&mixed_lab16);
                    mixed_patch_targets.push((base, fallback_inks));
                    out_rgb16[base..base + 3].copy_from_slice(&[0, 0, 0]);
                } else {
                    spot_mixture_uncharacterized = true;
                    let mut rgb16 = [
                        rgb16_slice[base],
                        rgb16_slice[base + 1],
                        rgb16_slice[base + 2],
                    ];
                    for (tint, ink) in fallback_inks {
                        rgb16 = blend_spot_tint_u16(rgb16, tint, ink);
                    }
                    out_rgb16[base..base + 3].copy_from_slice(&rgb16);
                }
            }

            if !mixed_out_lab_buf.is_empty() {
                mixed_out_rgb16_buf.resize(mixed_out_lab_buf.len(), 0);
                self.lab_to_display
                    .apply(&mixed_out_lab_buf, &mut mixed_out_rgb16_buf)
                    .map_err(|error| transform_error("spot overprint Lab to display", &error))?;
                for ((dst_offset, fallback_inks), &rgb16) in mixed_patch_targets
                    .iter()
                    .zip(mixed_out_rgb16_buf.as_chunks::<3>().0)
                {
                    let mut final_rgb16 = rgb16;
                    for &(tint, ink) in fallback_inks {
                        final_rgb16 = blend_spot_tint_u16(final_rgb16, tint, ink);
                    }
                    if let Some(slot) = out_rgb16.get_mut(*dst_offset..*dst_offset + 3) {
                        slot.copy_from_slice(&final_rgb16);
                    }
                }
            }

            writer.push_rgb16_slice(out_rgb16);
            offset += count;
        }

        let mut any_fallback = false;
        let mut spot_previews = Vec::with_capacity(active_spots.len());
        for spot in active_spots {
            match spot.preview {
                ResolvedSpotPreview::Characterized(lut) => {
                    let overprint_model = if spot.saw_approximate_overprint {
                        SpotOverprintModel::ApproximateOverprint
                    } else {
                        SpotOverprintModel::StandaloneOverPaper
                    };
                    let mut notes = Vec::new();
                    if let Some(conflict) = lut.conflict_note {
                        notes.push(conflict);
                    }
                    if spot.saw_approximate_overprint {
                        notes.push(match lut.tier {
                            SpotPreviewTier::NamedColorIcc => TIER2_OVERPRINT_NOTE.to_owned(),
                            _ => TIER1_OVERPRINT_NOTE.to_owned(),
                        });
                    }
                    if lut.tier == SpotPreviewTier::NamedColorIcc && spot.saw_intermediate_tint {
                        notes.push(TIER2_INTERMEDIATE_TINT_NOTE.to_owned());
                    }
                    let note = (!notes.is_empty()).then(|| notes.join(" "));
                    spot_previews.push(SpotPreviewProvenance {
                        plate_name: spot.name.to_owned(),
                        tier: lut.tier,
                        overprint_model,
                        library_sha256: lut.library_sha256,
                        matched_name: lut.matched_name,
                        note,
                    });
                }
                ResolvedSpotPreview::Fallback { .. } => {
                    any_fallback = true;
                    spot_previews.push(SpotPreviewProvenance {
                        plate_name: spot.name.to_owned(),
                        tier: SpotPreviewTier::UncharacterizedFallback,
                        overprint_model: SpotOverprintModel::UncharacterizedRgbAlpha,
                        library_sha256: None,
                        matched_name: None,
                        note: Some(FALLBACK_NOTE.to_owned()),
                    });
                }
            }
        }

        let note = if spot_previews.is_empty() {
            "Process CMYK press-to-display simulation."
        } else if !spot_mixture_uncharacterized {
            "Process CMYK press-to-display simulation with provenance-labeled spot ink previews over paper."
        } else if any_fallback {
            "Process CMYK press-to-display simulation; active spot ink pixels include uncharacterized fallback visualization tints."
        } else {
            "Process CMYK press-to-display simulation; spot-over-CMYK or multi-spot overlaps use approximate multiplicative XYZ preview (not physical spectral overprint)."
        };
        let active_plates = active_plate_names(plates, mask);
        Ok(PlateProofBuffer {
            width: plates.geometry.width_px,
            height: plates.geometry.height_px,
            pixels: writer.finish(),
            display_icc: Arc::clone(&self.display_icc),
            provenance: PlateProofProvenance {
                source: plates.source.clone(),
                page: plates.page,
                dpi: plates.dpi,
                backend: plates.backend,
                backend_version: plates.backend_version.clone(),
                fallback_reason: plates.fallback_reason.clone(),
                press_sha256: Some(self.press_sha256.clone()),
                display_sha256: Some(self.display_sha256.clone()),
                cmm_backend: Some(self.cmm_backend.clone()),
                mode: self.mode,
                format,
                active_plates,
                max_process_tac_percent: f64::from(plates.max_process_tac_units) / 100.0,
                spot_previews,
                spot_mixture_uncharacterized,
                note: note.to_owned(),
            },
        })
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "chunked display-gamut CIEDE2000 pixel kernel across RGB8/RGB16/RGBF16"
    )]
    fn render_display_gamut_warning_buffer(
        &self,
        plates: &PlateSet,
        mask: &PlateMask,
        threshold_de00: f64,
        pixel_count: usize,
        format: ProofFormat,
        cancellation: &Cancellation,
    ) -> Result<PlateProofBuffer, Error> {
        if !threshold_de00.is_finite() || threshold_de00 < 0.0 {
            return Err(Error::Document(
                "display gamut threshold must be finite and non-negative".into(),
            ));
        }

        let spot_mixture_uncharacterized = has_active_spot_ink(plates, mask);
        let mut writer = ProofPixelWriter::with_capacity(format, pixel_count);
        let mut cmyk_chunk = vec![0u16; CHUNK_PIXELS * 4];
        let mut rgb16_chunk = vec![0u16; CHUNK_PIXELS * 3];
        let mut press_lab_chunk = vec![0u16; CHUNK_PIXELS * 3];
        let mut display_lab_chunk = vec![0u16; CHUNK_PIXELS * 3];

        let mut offset = 0usize;
        while offset < pixel_count {
            check_cancellation(cancellation)?;
            let count = CHUNK_PIXELS.min(pixel_count - offset);
            let cmyk_slice = &mut cmyk_chunk[..count * 4];
            let rgb16_slice = &mut rgb16_chunk[..count * 3];
            let press_lab_slice = &mut press_lab_chunk[..count * 3];
            let display_lab_slice = &mut display_lab_chunk[..count * 3];

            fill_masked_cmyk(plates, mask, offset, count, cmyk_slice);
            self.press_to_display
                .apply(cmyk_slice, rgb16_slice)
                .map_err(|error| transform_error("press to display", &error))?;
            self.press_to_lab
                .apply(cmyk_slice, press_lab_slice)
                .map_err(|error| transform_error("press to Lab", &error))?;
            self.display_to_lab
                .apply(rgb16_slice, display_lab_slice)
                .map_err(|error| transform_error("display to Lab", &error))?;

            for local in 0..count {
                let base = local * 3;
                let press_lab = lab_from_u16([
                    press_lab_slice[base],
                    press_lab_slice[base + 1],
                    press_lab_slice[base + 2],
                ])
                .map_err(|error| Error::Document(error.to_string()))?;
                let display_lab = lab_from_u16([
                    display_lab_slice[base],
                    display_lab_slice[base + 1],
                    display_lab_slice[base + 2],
                ])
                .map_err(|error| Error::Document(error.to_string()))?;
                let de00 = delta_e_2000(press_lab, display_lab, [1.0; 3])
                    .map_err(|error| Error::Document(error.to_string()))?;

                if de00 > threshold_de00 {
                    writer.push_rgb16([255 * 257, 176 * 257, 0]);
                } else {
                    match format {
                        ProofFormat::Rgb8 => {
                            let sim = rgb16_to_rgb8([
                                rgb16_slice[base],
                                rgb16_slice[base + 1],
                                rgb16_slice[base + 2],
                            ]);
                            writer.push_rgb8([
                                dim_channel(sim[0]),
                                dim_channel(sim[1]),
                                dim_channel(sim[2]),
                            ]);
                        }
                        ProofFormat::Rgb16 | ProofFormat::RgbF16 => {
                            writer.push_rgb16([
                                dim_channel_u16(rgb16_slice[base]),
                                dim_channel_u16(rgb16_slice[base + 1]),
                                dim_channel_u16(rgb16_slice[base + 2]),
                            ]);
                        }
                    }
                }
            }
            offset += count;
        }

        let note = if spot_mixture_uncharacterized {
            format!(
                "Display gamut warning for process CMYK (CIEDE2000 > {threshold_de00:.2}); spot ink mixtures are uncharacterized."
            )
        } else {
            format!("Display gamut warning for process CMYK (CIEDE2000 > {threshold_de00:.2}).")
        };

        Ok(PlateProofBuffer {
            width: plates.geometry.width_px,
            height: plates.geometry.height_px,
            pixels: writer.finish(),
            display_icc: Arc::clone(&self.display_icc),
            provenance: PlateProofProvenance {
                source: plates.source.clone(),
                page: plates.page,
                dpi: plates.dpi,
                backend: plates.backend,
                backend_version: plates.backend_version.clone(),
                fallback_reason: plates.fallback_reason.clone(),
                press_sha256: Some(self.press_sha256.clone()),
                display_sha256: Some(self.display_sha256.clone()),
                cmm_backend: Some(self.cmm_backend.clone()),
                mode: self.mode,
                format,
                active_plates: active_plate_names(plates, mask),
                max_process_tac_percent: f64::from(plates.max_process_tac_units) / 100.0,
                spot_previews: Vec::new(),
                spot_mixture_uncharacterized,
                note,
            },
        })
    }

    fn attach_session_provenance(&self, provenance: &mut PlateProofProvenance) {
        provenance.press_sha256 = Some(self.press_sha256.clone());
        provenance.display_sha256 = Some(self.display_sha256.clone());
        provenance.cmm_backend = Some(self.cmm_backend.clone());
        provenance.mode = self.mode;
    }
}

/// Render `SinglePlate` or `ProcessTac` without loading a press ICC profile.
pub fn render_plate_without_press(
    plates: &PlateSet,
    view: PlateViewMode,
    cancellation: &Cancellation,
) -> Result<PlateProofImage, Error> {
    let buffer = render_plate_without_press_buffer(plates, view, ProofFormat::Rgb8, cancellation)?;
    plate_buffer_into_rgb8(buffer)
}

/// Render `SinglePlate` or `ProcessTac` into a typed [`PlateProofBuffer`]
/// (`Rgb8`, `Rgb16`, or `RgbF16`) without loading a press ICC profile,
/// attaching built-in sRGB as `display_icc`.
pub fn render_plate_without_press_buffer(
    plates: &PlateSet,
    view: PlateViewMode,
    format: ProofFormat,
    cancellation: &Cancellation,
) -> Result<PlateProofBuffer, Error> {
    check_cancellation(cancellation)?;
    let pixel_count = validate_plate_set_layout(plates)?;
    let srgb_bytes = builtin("srgb").map_err(|error| Error::Document(error.to_string()))?;
    let display_icc: Arc<[u8]> = Arc::from(srgb_bytes);
    match view {
        PlateViewMode::SinglePlate { index } => render_single_plate_buffer(
            plates,
            index,
            pixel_count,
            format,
            display_icc,
            cancellation,
        ),
        PlateViewMode::ProcessTac { limit_percent } => render_process_tac_buffer(
            plates,
            limit_percent,
            pixel_count,
            format,
            display_icc,
            cancellation,
        ),
        PlateViewMode::PressSimulation | PlateViewMode::DisplayGamutWarning { .. } => {
            Err(Error::InvalidArgument(ArgumentError::ProofProfile))
        }
    }
}

fn plate_buffer_into_rgb8(buffer: PlateProofBuffer) -> Result<PlateProofImage, Error> {
    let ProofPixels::Rgb8(rgb8) = buffer.pixels else {
        return Err(Error::Document(
            "expected RGB8 plate proof buffer".to_owned(),
        ));
    };
    Ok(PlateProofImage {
        width: buffer.width,
        height: buffer.height,
        rgb8,
        provenance: buffer.provenance,
    })
}

/// Sample pure plate coverage and process TAC at `(x, y)` without a press ICC profile.
pub fn sample_plates_only(
    plates: &PlateSet,
    x: u32,
    y: u32,
    tac_limit_percent: u16,
) -> Option<PixelReadout> {
    let page_pt = plates.geometry.pixel_to_page_pt(x, y)?;
    let process_cmyk_u16 = plates.process_cmyk_at(x, y)?;
    let process_cmyk_percent = process_cmyk_u16.map(ink_percent);
    let spots: Vec<SpotReadout> = plates
        .spots_at(x, y)?
        .into_iter()
        .map(|(name, ink_u16)| SpotReadout {
            name: name.to_owned(),
            ink_u16,
            percent: ink_percent(ink_u16),
            preview_tier: SpotPreviewTier::UncharacterizedFallback,
            predicted_standalone_lab: None,
        })
        .collect();
    let process_tac_units = tac_units_from_cmyk(process_cmyk_u16);
    let process_tac_percent = f64::from(process_tac_units) / 100.0;
    let tac_exceeds_limit = u32::from(process_tac_units) > u32::from(tac_limit_percent) * 100;
    let spot_mixture_uncharacterized = spots.iter().any(|spot| spot.ink_u16 > 0);
    let spot_overprint_model =
        spot_mixture_uncharacterized.then_some(SpotOverprintModel::UncharacterizedRgbAlpha);

    Some(PixelReadout {
        x,
        y,
        page_pt,
        process_cmyk_u16,
        process_cmyk_percent,
        spots,
        process_tac_units,
        process_tac_percent,
        tac_exceeds_limit,
        predicted_process_lab: None,
        display_rgb8: None,
        display_gamut_delta_e00: None,
        display_gamut_warning: false,
        spot_overprint_model,
        spot_mixture_uncharacterized,
        attribution: None,
    })
}

fn render_single_plate_buffer(
    plates: &PlateSet,
    index: usize,
    pixel_count: usize,
    format: ProofFormat,
    display_icc: Arc<[u8]>,
    cancellation: &Cancellation,
) -> Result<PlateProofBuffer, Error> {
    let plane = plates.plates.get(index).ok_or_else(|| {
        Error::Document(format!(
            "plate index {index} is out of range ({} plates available)",
            plates.plates.len()
        ))
    })?;
    let mut writer = ProofPixelWriter::with_capacity(format, pixel_count);
    for chunk in plane.ink.chunks(CHUNK_PIXELS) {
        check_cancellation(cancellation)?;
        for &ink in chunk {
            let gray16 = u16::MAX - ink;
            writer.push_rgb16([gray16, gray16, gray16]);
        }
    }
    let spot_mixture_uncharacterized =
        plane.kind == PlateKind::Spot && plane.ink.iter().any(|&ink| ink > 0);
    Ok(PlateProofBuffer {
        width: plates.geometry.width_px,
        height: plates.geometry.height_px,
        pixels: writer.finish(),
        display_icc,
        provenance: PlateProofProvenance {
            source: plates.source.clone(),
            page: plates.page,
            dpi: plates.dpi,
            backend: plates.backend,
            backend_version: plates.backend_version.clone(),
            fallback_reason: plates.fallback_reason.clone(),
            press_sha256: None,
            display_sha256: None,
            cmm_backend: None,
            mode: ProofMode::Relative,
            format,
            active_plates: vec![plane.name.clone()],
            max_process_tac_percent: f64::from(plates.max_process_tac_units) / 100.0,
            spot_previews: Vec::new(),
            spot_mixture_uncharacterized,
            note: format!(
                "Single plate ink view for {} (0 = full ink, 255 = paper).",
                plane.name
            ),
        },
    })
}

fn render_process_tac_buffer(
    plates: &PlateSet,
    limit_percent: u16,
    pixel_count: usize,
    format: ProofFormat,
    display_icc: Arc<[u8]>,
    cancellation: &Cancellation,
) -> Result<PlateProofBuffer, Error> {
    let limit_units = u32::from(limit_percent) * 100;
    let [c_plane, m_plane, y_plane, k_plane] = process_slices(plates)?;
    let mut writer = ProofPixelWriter::with_capacity(format, pixel_count);

    let mut offset = 0usize;
    while offset < pixel_count {
        check_cancellation(cancellation)?;
        let end = (offset + CHUNK_PIXELS).min(pixel_count);
        for pixel in offset..end {
            let tac_units = u32::from(tac_units_from_cmyk([
                c_plane[pixel],
                m_plane[pixel],
                y_plane[pixel],
                k_plane[pixel],
            ]));
            push_tac_pixel(&mut writer, format, tac_units, limit_units);
        }
        offset = end;
    }

    Ok(PlateProofBuffer {
        width: plates.geometry.width_px,
        height: plates.geometry.height_px,
        pixels: writer.finish(),
        display_icc,
        provenance: PlateProofProvenance {
            source: plates.source.clone(),
            page: plates.page,
            dpi: plates.dpi,
            backend: plates.backend,
            backend_version: plates.backend_version.clone(),
            fallback_reason: plates.fallback_reason.clone(),
            press_sha256: None,
            display_sha256: None,
            cmm_backend: None,
            mode: ProofMode::Relative,
            format,
            active_plates: PROCESS_PLATES.iter().map(|&name| name.to_owned()).collect(),
            max_process_tac_percent: f64::from(plates.max_process_tac_units) / 100.0,
            spot_previews: Vec::new(),
            spot_mixture_uncharacterized: false,
            note: format!(
                "Process CMYK total area coverage map; pixels above {limit_percent}% highlighted."
            ),
        },
    })
}

fn push_tac_pixel(
    writer: &mut ProofPixelWriter,
    format: ProofFormat,
    tac_units: u32,
    limit_units: u32,
) {
    if tac_units > limit_units {
        writer.push_rgb16([240 * 257, 24 * 257, 96 * 257]);
        return;
    }
    match format {
        ProofFormat::Rgb8 => {
            let drop = (tac_units * 207 + limit_units / 2)
                .checked_div(limit_units)
                .map_or(0, |value| value.min(207) as u8);
            let gray = 255 - drop;
            writer.push_rgb8([gray, gray, gray]);
        }
        ProofFormat::Rgb16 | ProofFormat::RgbF16 => {
            let drop = (u64::from(tac_units) * 53_199 + u64::from(limit_units) / 2)
                .checked_div(u64::from(limit_units))
                .map_or(0, |value| value.min(53_199) as u16);
            let gray = u16::MAX - drop;
            writer.push_rgb16([gray, gray, gray]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_via_ghostscript(
    document: &PrintDocument,
    page: NonZeroU32,
    dpi: NonZeroU32,
    executable: &Path,
    max_pixels: usize,
    fallback_reason: Option<FallbackReason>,
    timeout: Option<Duration>,
    cancellation: &Cancellation,
) -> Result<PlateSet, Error> {
    let (input_path, _snapshot_guard) = resolve_ghostscript_input(document)?;
    let work_dir = tempfile::Builder::new()
        .prefix("plate-proof-")
        .tempdir()
        .map_err(|error| Error::Document(error.to_string()))?;
    let output_dir = work_dir.path().join("plates");

    let effective_cancel = if cancellation.flag().is_some() {
        cancellation.clone()
    } else if let Some(flag) = document.limits().cancellation.clone() {
        Cancellation::new(flag)
    } else {
        Cancellation::default()
    };

    let request = SeparationRequest::new(
        &input_path,
        &output_dir,
        page.get(),
        dpi.get(),
        BackendChoice::GhostscriptOnly {
            executable: executable.to_path_buf(),
        },
    )
    .with_cancellation(effective_cancel)
    .with_timeout(timeout);

    let outcome = separation::separate_ghostscript_preverified(
        &request,
        executable,
        &document.source().sha256,
    )
    .map_err(separation_error_to_sdk)?;
    let mut set =
        PlateSet::from_separation_dir(document, &outcome, &output_dir, max_pixels, cancellation)?;
    if fallback_reason.is_some() {
        set.fallback_reason = fallback_reason;
    }
    Ok(set)
}

fn resolve_ghostscript_input(
    document: &PrintDocument,
) -> Result<(PathBuf, Option<Arc<crate::TempPdfSnapshot>>), Error> {
    if let Some(source_path) = document.source_path()
        && source_path.is_file()
        && separation::file_digest(source_path).ok().as_deref()
            == Some(document.source().sha256.as_str())
    {
        return Ok((source_path.to_path_buf(), None));
    }
    let snapshot = document.gs_snapshot()?;
    let path = snapshot.path().to_path_buf();
    Ok((path, Some(snapshot)))
}

fn bounded_plate_pixels(width: u32, height: u32, max_pixels: usize) -> Result<usize, Error> {
    let limit = max_pixels.min(usize::try_from(MAX_SEPARATION_PIXELS).unwrap_or(usize::MAX));
    usize::try_from(width)
        .ok()
        .and_then(|across| across.checked_mul(usize::try_from(height).ok()?))
        .filter(|&pixels| pixels > 0 && pixels <= limit)
        .ok_or_else(|| Error::Limit(ArgumentError::ProofTooLarge { max: limit }.to_string()))
}

fn strip_rows(width: u32, planes: usize, height: u32) -> Result<u32, Error> {
    let planes =
        u64::try_from(planes).map_err(|_| Error::Limit("plate plane count overflow".into()))?;
    let row_bytes = u64::from(width)
        .checked_mul(planes)
        .and_then(|bytes| bytes.checked_mul(2))
        .ok_or_else(|| Error::Limit("plate strip row size overflow".into()))?;
    let max_strip = MAX_STRIP_BYTES as u64;
    if row_bytes == 0 || row_bytes > max_strip {
        return Err(Error::Limit(format!(
            "one plate strip row of {row_bytes} bytes exceeds the {max_strip} byte budget"
        )));
    }
    Ok((max_strip / row_bytes).min(u64::from(height)).max(1) as u32)
}

fn validate_process_names(names: &[String]) -> Result<(), Error> {
    if names.len() < PROCESS_PLATES.len() {
        return Err(Error::Document(
            "prepared plates omitted one or more CMYK process planes".into(),
        ));
    }
    for (actual, expected) in names.iter().zip(PROCESS_PLATES) {
        if actual != expected {
            return Err(Error::Document(format!(
                "expected process plate {expected:?}, found {actual:?}"
            )));
        }
    }
    Ok(())
}

fn validate_plate_set_layout(plates: &PlateSet) -> Result<usize, Error> {
    let width = usize::try_from(plates.geometry.width_px)
        .map_err(|_| Error::Limit("plate width overflow".into()))?;
    let height = usize::try_from(plates.geometry.height_px)
        .map_err(|_| Error::Limit("plate height overflow".into()))?;
    let pixel_count = width
        .checked_mul(height)
        .filter(|&count| count > 0)
        .ok_or_else(|| Error::Document("plate set has empty or overflowing dimensions".into()))?;
    if plates.plates.len() < PROCESS_PLATES.len() {
        return Err(Error::Document(
            "plate set does not contain all four CMYK process planes".into(),
        ));
    }
    for plane in &plates.plates {
        if plane.ink.len() != pixel_count {
            return Err(Error::Document(format!(
                "plate {:?} has {} samples, expected {pixel_count}",
                plane.name,
                plane.ink.len()
            )));
        }
    }
    Ok(pixel_count)
}

fn process_slices(plates: &PlateSet) -> Result<[&[u16]; 4], Error> {
    let [c, m, y, k, ..] = plates.plates.as_slice() else {
        return Err(Error::Document(
            "plate set does not contain all four CMYK process planes".into(),
        ));
    };
    Ok([&c.ink, &m.ink, &y.ink, &k.ink])
}

fn compute_max_process_tac(planes: &[PlatePlane], pixel_count: usize) -> Result<u16, Error> {
    let [c, m, y, k, ..] = planes else {
        return Err(Error::Document(
            "plate set does not contain all four CMYK process planes".into(),
        ));
    };
    let mut max_units = 0u16;
    for pixel in 0..pixel_count {
        let units = tac_units_from_cmyk([c.ink[pixel], m.ink[pixel], y.ink[pixel], k.ink[pixel]]);
        max_units = max_units.max(units);
    }
    Ok(max_units)
}

fn tac_units_from_cmyk(cmyk: [u16; 4]) -> u16 {
    let sum: u64 = cmyk.into_iter().map(u64::from).sum();
    ((10_000 * sum + 65_535 / 2) / 65_535) as u16
}

fn tac_units_from_sum(sum: u64) -> u32 {
    let units = (10_000u128 * u128::from(sum) + 65_535 / 2) / 65_535;
    u32::try_from(units).unwrap_or(u32::MAX)
}

fn limit_percent_to_units(percent: f64) -> u32 {
    let scaled = (percent * 100.0).round();
    if !scaled.is_finite() || scaled <= 0.0 {
        0
    } else if scaled >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        scaled as u32
    }
}

fn expand_pixel_bbox(bbox: &mut Option<[u32; 4]>, x: u32, y: u32) {
    let x1 = x.saturating_add(1);
    let y1 = y.saturating_add(1);
    match bbox {
        Some([min_x, min_y, max_x, max_y]) => {
            *min_x = (*min_x).min(x);
            *min_y = (*min_y).min(y);
            *max_x = (*max_x).max(x1);
            *max_y = (*max_y).max(y1);
        }
        None => *bbox = Some([x, y, x1, y1]),
    }
}

struct TacAccumulator {
    process_enabled: bool,
    process_warn_limit_units: Option<u32>,
    process_error_limit_units: Option<u32>,
    process_warn_limit_percent: Option<f64>,
    process_error_limit_percent: Option<f64>,
    process_max_units: u32,
    process_peak: [u32; 2],
    process_err_pixels: u64,
    process_err_bbox: Option<[u32; 4]>,
    process_warn_pixels: u64,
    process_warn_bbox: Option<[u32; 4]>,

    combined_enabled: bool,
    combined_error_limit_units: Option<u32>,
    combined_error_limit_percent: Option<f64>,
    combined_max_units: u32,
    combined_peak: [u32; 2],
    combined_err_pixels: u64,
    combined_err_bbox: Option<[u32; 4]>,

    min_area_mm2: Option<f64>,
    pixel_area_mm2: f64,
}

impl TacAccumulator {
    fn new(rules: &crate::InkRules, dpi: u32) -> Self {
        let process_warn_limit_percent = rules.warn_max_process_tac_percent;
        let process_error_limit_percent = rules.error_max_process_tac_percent;
        let process_enabled =
            process_warn_limit_percent.is_some() || process_error_limit_percent.is_some();
        let combined_error_limit_percent = if rules.include_spots_in_tac {
            rules.error_max_combined_tac_percent
        } else {
            None
        };
        let combined_enabled = combined_error_limit_percent.is_some();
        let pixel_mm = 25.4 / f64::from(dpi.max(1));
        Self {
            process_enabled,
            process_warn_limit_units: process_warn_limit_percent.map(limit_percent_to_units),
            process_error_limit_units: process_error_limit_percent.map(limit_percent_to_units),
            process_warn_limit_percent,
            process_error_limit_percent,
            process_max_units: 0,
            process_peak: [0, 0],
            process_err_pixels: 0,
            process_err_bbox: None,
            process_warn_pixels: 0,
            process_warn_bbox: None,
            combined_enabled,
            combined_error_limit_units: combined_error_limit_percent.map(limit_percent_to_units),
            combined_error_limit_percent,
            combined_max_units: 0,
            combined_peak: [0, 0],
            combined_err_pixels: 0,
            combined_err_bbox: None,
            min_area_mm2: rules.min_tac_exceeding_area_mm2,
            pixel_area_mm2: pixel_mm * pixel_mm,
        }
    }

    #[inline]
    fn observe(&mut self, x: u32, y: u32, cmyk: [u16; 4], included_spot_sum: u64) {
        let process_sum: u64 =
            u64::from(cmyk[0]) + u64::from(cmyk[1]) + u64::from(cmyk[2]) + u64::from(cmyk[3]);
        if self.process_enabled {
            let units = tac_units_from_sum(process_sum);
            if units > self.process_max_units {
                self.process_max_units = units;
                self.process_peak = [x, y];
            }
            if let Some(limit) = self.process_error_limit_units
                && units > limit
            {
                self.process_err_pixels += 1;
                expand_pixel_bbox(&mut self.process_err_bbox, x, y);
            }
            if let Some(limit) = self.process_warn_limit_units
                && units > limit
            {
                self.process_warn_pixels += 1;
                expand_pixel_bbox(&mut self.process_warn_bbox, x, y);
            }
        }
        if self.combined_enabled {
            let combined_sum = process_sum.saturating_add(included_spot_sum);
            let units = tac_units_from_sum(combined_sum);
            if units > self.combined_max_units {
                self.combined_max_units = units;
                self.combined_peak = [x, y];
            }
            if let Some(limit) = self.combined_error_limit_units
                && units > limit
            {
                self.combined_err_pixels += 1;
                expand_pixel_bbox(&mut self.combined_err_bbox, x, y);
            }
        }
    }

    fn finish(self) -> TacPageScan {
        let process = self.process_enabled.then(|| {
            let err_area = (self.process_err_pixels as f64) * self.pixel_area_mm2;
            let warn_area = (self.process_warn_pixels as f64) * self.pixel_area_mm2;
            let err_triggered =
                self.process_err_pixels > 0 && self.min_area_mm2.is_none_or(|min| err_area >= min);
            let warn_triggered = self.process_warn_pixels > 0
                && self.min_area_mm2.is_none_or(|min| warn_area >= min);
            let (severity, exceeding_pixels, exceeding_area_mm2, exceeding_bbox_px, active_limit) =
                if err_triggered {
                    (
                        Some(crate::Severity::Error),
                        self.process_err_pixels,
                        err_area,
                        self.process_err_bbox,
                        self.process_error_limit_percent,
                    )
                } else if warn_triggered {
                    (
                        Some(crate::Severity::Warning),
                        self.process_warn_pixels,
                        warn_area,
                        self.process_warn_bbox,
                        self.process_warn_limit_percent,
                    )
                } else {
                    (None, 0, 0.0, None, None)
                };
            TacScopeScan {
                scope: crate::TacScope::ProcessOnly,
                max_tac_units: self.process_max_units,
                max_tac_percent: f64::from(self.process_max_units) / 100.0,
                peak_px: self.process_peak,
                exceeding_pixels,
                exceeding_area_mm2,
                exceeding_bbox_px,
                severity,
                active_limit_percent: active_limit,
            }
        });

        let combined = self.combined_enabled.then(|| {
            let err_area = (self.combined_err_pixels as f64) * self.pixel_area_mm2;
            let err_triggered =
                self.combined_err_pixels > 0 && self.min_area_mm2.is_none_or(|min| err_area >= min);
            let (severity, exceeding_pixels, exceeding_area_mm2, exceeding_bbox_px, active_limit) =
                if err_triggered {
                    (
                        Some(crate::Severity::Error),
                        self.combined_err_pixels,
                        err_area,
                        self.combined_err_bbox,
                        self.combined_error_limit_percent,
                    )
                } else {
                    (None, 0, 0.0, None, None)
                };
            TacScopeScan {
                scope: crate::TacScope::ProcessAndSpots,
                max_tac_units: self.combined_max_units,
                max_tac_percent: f64::from(self.combined_max_units) / 100.0,
                peak_px: self.combined_peak,
                exceeding_pixels,
                exceeding_area_mm2,
                exceeding_bbox_px,
                severity,
                active_limit_percent: active_limit,
            }
        });

        TacPageScan { process, combined }
    }
}

/// Build an exact bottom-to-top [`ObjectAttribution::NativeDrawStack`] at
/// `(x, y)` using [`PreparedPlates::trace_pixel`].
pub fn attribute_native_pixel(
    plates: &PreparedPlates<'_>,
    x: u32,
    y: u32,
    page_fallback_obj: crate::ObjectRef,
    max_depth: usize,
) -> Result<ObjectAttribution, Error> {
    let mut hits = plates.trace_pixel(x, y, max_depth.saturating_add(1))?;
    let truncated = hits.len() > max_depth;
    if truncated {
        let drop_count = hits.len() - max_depth;
        hits.drain(..drop_count);
    }
    let operations = hits
        .into_iter()
        .map(|hit| AttributedDraw {
            page_operation_index: hit.operation.page_index(),
            pattern_operation_index: hit.operation.pattern_index(),
            obj_ref: hit.stream_object.unwrap_or(page_fallback_obj),
            resource_obj: hit.resource_object,
            coverage_u16: Some(hit.effective_coverage),
            paint_mode: Some(paint_mode_label(hit.mode)),
            plates: contribution_plates(&hit),
        })
        .collect();
    Ok(ObjectAttribution::NativeDrawStack {
        operations,
        truncated,
    })
}

/// Build an [`ObjectAttribution::ExternalBoundingBoxCandidate`] at `page_pt`
/// from static draws whose physical bounding boxes contain `page_pt`.
pub fn attribute_external_pixel(
    draws: &[crate::DrawInventory],
    page_pt: [f64; 2],
    page_fallback_obj: crate::ObjectRef,
    max_depth: usize,
) -> ObjectAttribution {
    let mut candidates = Vec::new();
    for draw in draws {
        let Some([bx0, by0, bx1, by1]) = draw.bbox_pt else {
            continue;
        };
        let (x0, x1) = ordered(bx0, bx1);
        let (y0, y1) = ordered(by0, by1);
        if page_pt[0] >= x0 && page_pt[0] <= x1 && page_pt[1] >= y0 && page_pt[1] <= y1 {
            candidates.push(AttributedDraw {
                page_operation_index: None,
                pattern_operation_index: None,
                obj_ref: draw.object.unwrap_or(page_fallback_obj),
                resource_obj: draw.resource,
                coverage_u16: None,
                paint_mode: None,
                plates: draw_inventory_plates(draw),
            });
        }
    }
    let truncated = candidates.len() > max_depth;
    if truncated {
        let drop_count = candidates.len() - max_depth;
        candidates.drain(..drop_count);
    }
    ObjectAttribution::ExternalBoundingBoxCandidate {
        candidates,
        truncated,
    }
}

fn paint_mode_label(mode: crate::plates::PaintMode) -> &'static str {
    match mode {
        crate::plates::PaintMode::Knockout => "knockout",
        crate::plates::PaintMode::Overprint0 => "overprint0",
        crate::plates::PaintMode::Overprint1 => "overprint1",
    }
}

fn contribution_plates(hit: &crate::PixelDrawContribution) -> Vec<String> {
    let mut plates = Vec::new();
    if let Some([c, m, y, k]) = hit.process_cmyk {
        for (ink, name) in [c, m, y, k].into_iter().zip(PROCESS_PLATES) {
            if ink > 0 {
                plates.push(name.to_owned());
            }
        }
    } else if hit.spot_names.is_empty() {
        match hit.color_space_family.as_str() {
            "DeviceGray" | "CalGray" => plates.push("Black".to_owned()),
            _ => {
                for name in PROCESS_PLATES {
                    plates.push(name.to_owned());
                }
            }
        }
    }
    for spot in &hit.spot_names {
        if !plates.iter().any(|existing| existing == spot) {
            plates.push(spot.clone());
        }
    }
    plates
}

fn draw_inventory_plates(draw: &crate::DrawInventory) -> Vec<String> {
    let mut plates = Vec::new();
    let mut push_unique = |name: &str| {
        if !plates.iter().any(|existing: &String| existing == name) {
            plates.push(name.to_owned());
        }
    };
    for spot in &draw.resource_spot_colorants {
        push_unique(spot);
    }
    for paint in [&draw.fill, &draw.stroke].into_iter().flatten() {
        for spot in &paint.spot_colorants {
            push_unique(spot);
        }
        let family = paint.device_default.as_deref().unwrap_or(&paint.family);
        if family == "DeviceCMYK"
            && let [c, m, y, k] = paint.components.as_slice()
        {
            for name in [c, m, y, k]
                .into_iter()
                .zip(PROCESS_PLATES)
                .filter_map(|(&val, name)| (val > 0.0).then_some(name))
            {
                push_unique(name);
            }
        } else if family == "DeviceGray"
            && let [gray] = paint.components.as_slice()
            && *gray < 1.0
        {
            push_unique("Black");
        }
    }
    plates
}

pub(crate) fn evaluate_page_tac(
    document: &PrintDocument,
    page: NonZeroU32,
    rules: &crate::InkRules,
    options: &crate::CompositedTacOptions,
    cached_inventory: &mut Option<crate::InspectionReport>,
) -> Result<Vec<crate::Finding>, Error> {
    document.check_both(&options.cancellation)?;
    match &options.backend {
        BackendChoice::NativeOnly => {
            let prepared = document.prepare_plates(page, options.dpi)?;
            evaluate_native_page_tac(document, &prepared, rules, options)
        }
        BackendChoice::NativeThenGhostscript { executable } => {
            match document.prepare_plates(page, options.dpi) {
                Ok(prepared) => evaluate_native_page_tac(document, &prepared, rules, options),
                Err(Error::Unsupported(feature)) => {
                    document.check_both(&options.cancellation)?;
                    evaluate_ghostscript_page_tac(
                        document,
                        page,
                        executable,
                        Some(FallbackReason::NativeUnsupported(feature)),
                        rules,
                        options,
                        cached_inventory,
                    )
                }
                Err(other) => Err(other),
            }
        }
        BackendChoice::GhostscriptOnly { executable } => evaluate_ghostscript_page_tac(
            document,
            page,
            executable,
            None,
            rules,
            options,
            cached_inventory,
        ),
    }
}

fn evaluate_native_page_tac(
    document: &PrintDocument,
    prepared: &PreparedPlates<'_>,
    rules: &crate::InkRules,
    options: &crate::CompositedTacOptions,
) -> Result<Vec<crate::Finding>, Error> {
    document.check_both(&options.cancellation)?;
    let [width, height] = prepared.dimensions();
    let _ = bounded_plate_pixels(width, height, options.max_pixels)?;
    let names = prepared.plate_names();
    validate_process_names(names)?;
    let (crop_box_pt, user_unit, rotation_deg) = document.page_geometry_info(prepared.page())?;
    let geometry = PageGeometry {
        crop_box_pt,
        user_unit,
        rotation_deg,
        width_px: width,
        height_px: height,
    };

    let included_spot_indices: Vec<usize> =
        if rules.include_spots_in_tac && rules.error_max_combined_tac_percent.is_some() {
            names
                .iter()
                .enumerate()
                .skip(PROCESS_PLATES.len())
                .filter(|(_, name)| !rules.tac_excluded_spots.contains(name.as_str()))
                .map(|(index, _)| index)
                .collect()
        } else {
            Vec::new()
        };

    let rows = strip_rows(width, names.len(), height)?;
    let width_usize =
        usize::try_from(width).map_err(|_| Error::Limit("plate width overflow".into()))?;
    let mut acc = TacAccumulator::new(rules, prepared.dpi().get());

    // Pass 1: Bounded strip-by-strip streaming scan (zero full-page allocation).
    let mut start = 0u32;
    while start < height {
        document.check_both(&options.cancellation)?;
        let band = rows.min(height - start);
        let strip = prepared.render_strip(start, band, NonZeroUsize::new(MAX_STRIP_BYTES))?;
        let c_plane = strip
            .plane(0)
            .ok_or_else(|| Error::Document("rendered strip omitted Cyan plane".into()))?;
        let m_plane = strip
            .plane(1)
            .ok_or_else(|| Error::Document("rendered strip omitted Magenta plane".into()))?;
        let y_plane = strip
            .plane(2)
            .ok_or_else(|| Error::Document("rendered strip omitted Yellow plane".into()))?;
        let k_plane = strip
            .plane(3)
            .ok_or_else(|| Error::Document("rendered strip omitted Black plane".into()))?;
        let mut spot_planes = Vec::with_capacity(included_spot_indices.len());
        for &index in &included_spot_indices {
            let plane = strip
                .plane(index)
                .ok_or_else(|| Error::Document("rendered strip omitted spot plane".into()))?;
            spot_planes.push(plane);
        }

        for local_y in 0..band {
            let y = start + local_y;
            let row_offset = (local_y as usize) * width_usize;
            for x in 0..width {
                let idx = row_offset + x as usize;
                let cmyk = [c_plane[idx], m_plane[idx], y_plane[idx], k_plane[idx]];
                let spot_sum: u64 = spot_planes.iter().map(|plane| u64::from(plane[idx])).sum();
                acc.observe(x, y, cmyk, spot_sum);
            }
        }
        start += band;
    }

    let scan = acc.finish();
    let scopes: Vec<&TacScopeScan> = [scan.process.as_ref(), scan.combined.as_ref()]
        .into_iter()
        .flatten()
        .filter(|scope| scope.severity.is_some())
        .collect();
    if scopes.is_empty() {
        return Ok(Vec::new());
    }

    // Pass 2: Single-row native draw-stack attribution at peak coordinate(s).
    let page_fallback_obj = document.page_fallback_object(prepared.page())?;
    let mut trace_cache: BTreeMap<[u32; 2], ObjectAttribution> = BTreeMap::new();
    let mut findings = Vec::with_capacity(scopes.len());
    for scope_scan in scopes {
        document.check_both(&options.cancellation)?;
        let Some(severity) = scope_scan.severity else {
            continue;
        };
        let peak = scope_scan.peak_px;
        let attribution = if let Some(cached) = trace_cache.get(&peak) {
            cached.clone()
        } else {
            let computed = attribute_native_pixel(
                prepared,
                peak[0],
                peak[1],
                page_fallback_obj,
                MAX_ATTRIBUTION_DEPTH,
            )?;
            trace_cache.insert(peak, computed.clone());
            computed
        };
        let (obj_ref, resource_obj) = match &attribution {
            ObjectAttribution::NativeDrawStack { operations, .. } => {
                operations.last().map_or((page_fallback_obj, None), |op| {
                    (op.obj_ref, op.resource_obj)
                })
            }
            ObjectAttribution::ExternalBoundingBoxCandidate { .. } => (page_fallback_obj, None),
        };
        findings.push(build_tac_finding(
            prepared.page().get(),
            &geometry,
            scope_scan,
            severity,
            obj_ref,
            resource_obj,
            attribution,
        ));
    }
    Ok(findings)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_ghostscript_page_tac(
    document: &PrintDocument,
    page: NonZeroU32,
    executable: &Path,
    fallback_reason: Option<FallbackReason>,
    rules: &crate::InkRules,
    options: &crate::CompositedTacOptions,
    cached_inventory: &mut Option<crate::InspectionReport>,
) -> Result<Vec<crate::Finding>, Error> {
    let plate_set = load_via_ghostscript(
        document,
        page,
        options.dpi,
        executable,
        options.max_pixels,
        fallback_reason,
        options.timeout,
        &options.cancellation,
    )?;
    let scan = plate_set.scan_tac(rules, &options.cancellation)?;
    let scopes: Vec<&TacScopeScan> = [scan.process.as_ref(), scan.combined.as_ref()]
        .into_iter()
        .flatten()
        .filter(|scope| scope.severity.is_some())
        .collect();
    if scopes.is_empty() {
        return Ok(Vec::new());
    }

    // Pass 2: External Ghostscript raster attribution (spatial bbox overlap only).
    if cached_inventory.is_none() {
        let envelope = document.inspect()?;
        *cached_inventory = Some(envelope.report);
    }
    let page_fallback_obj = document.page_fallback_object(page)?;
    let page_draws: &[crate::DrawInventory] = cached_inventory
        .as_ref()
        .and_then(|inv| inv.pages.get((page.get() - 1) as usize))
        .map_or(&[], |page_inv| page_inv.draws.as_slice());

    let mut findings = Vec::with_capacity(scopes.len());
    for scope_scan in scopes {
        let Some(severity) = scope_scan.severity else {
            continue;
        };
        let peak_pt = plate_set
            .geometry
            .pixel_to_page_pt(scope_scan.peak_px[0], scope_scan.peak_px[1]);
        let attribution = match peak_pt {
            Some(pt) => {
                attribute_external_pixel(page_draws, pt, page_fallback_obj, MAX_ATTRIBUTION_DEPTH)
            }
            None => ObjectAttribution::ExternalBoundingBoxCandidate {
                candidates: Vec::new(),
                truncated: false,
            },
        };
        let (obj_ref, resource_obj) = match &attribution {
            ObjectAttribution::ExternalBoundingBoxCandidate { candidates, .. }
                if candidates.len() == 1 =>
            {
                (candidates[0].obj_ref, candidates[0].resource_obj)
            }
            _ => (page_fallback_obj, None),
        };
        findings.push(build_tac_finding(
            page.get(),
            &plate_set.geometry,
            scope_scan,
            severity,
            obj_ref,
            resource_obj,
            attribution,
        ));
    }
    Ok(findings)
}

fn build_tac_finding(
    page: u32,
    geometry: &PageGeometry,
    scope_scan: &TacScopeScan,
    severity: crate::Severity,
    obj_ref: crate::ObjectRef,
    resource_obj: Option<crate::ObjectRef>,
    attribution: ObjectAttribution,
) -> crate::Finding {
    let mapped_bbox = scope_scan
        .exceeding_bbox_px
        .and_then(|rect| geometry.pixel_rect_to_page_bbox(rect));
    let (bbox_pt, bbox_is_page_fallback) = match mapped_bbox {
        Some(rect) => (rect, false),
        None => (geometry.crop_box_pt, true),
    };
    let peak_pt = geometry.pixel_to_page_pt(scope_scan.peak_px[0], scope_scan.peak_px[1]);
    let scope_label = match scope_scan.scope {
        crate::TacScope::ProcessOnly => "process CMYK",
        crate::TacScope::ProcessAndSpots => "combined process + spot",
    };
    let message = match scope_scan.active_limit_percent {
        Some(limit) => format!(
            "Composited {scope_label} TAC reached {:.2}% (limit {:.1}%)",
            scope_scan.max_tac_percent, limit
        ),
        None => format!(
            "Composited {scope_label} TAC reached {:.2}%",
            scope_scan.max_tac_percent
        ),
    };
    crate::Finding {
        code: crate::FindingCode::TotalAreaCoverage,
        severity,
        message,
        page,
        obj_ref,
        resource_obj,
        bbox_pt,
        bbox_is_page_fallback,
        delta_e00: None,
        color_space: None,
        tac_percent: Some(scope_scan.max_tac_percent),
        peak_pt,
        exceeding_pixels: Some(scope_scan.exceeding_pixels),
        exceeding_area_mm2: Some(scope_scan.exceeding_area_mm2),
        tac_scope: Some(scope_scan.scope),
        draw_attribution: Some(attribution),
    }
}

fn ink_percent(ink: u16) -> f64 {
    f64::from(ink) * 100.0 / 65_535.0
}

fn apply_process_mask(cmyk: [u16; 4], mask: &PlateMask) -> [u16; 4] {
    [
        if mask.is_enabled(0) { cmyk[0] } else { 0 },
        if mask.is_enabled(1) { cmyk[1] } else { 0 },
        if mask.is_enabled(2) { cmyk[2] } else { 0 },
        if mask.is_enabled(3) { cmyk[3] } else { 0 },
    ]
}

fn fill_masked_cmyk(
    plates: &PlateSet,
    mask: &PlateMask,
    offset: usize,
    count: usize,
    out: &mut [u16],
) {
    let enabled = [
        mask.is_enabled(0),
        mask.is_enabled(1),
        mask.is_enabled(2),
        mask.is_enabled(3),
    ];
    let c_plane = &plates.plates[0].ink;
    let m_plane = &plates.plates[1].ink;
    let y_plane = &plates.plates[2].ink;
    let k_plane = &plates.plates[3].ink;

    for local in 0..count {
        let pixel = offset + local;
        let base = local * 4;
        out[base] = if enabled[0] { c_plane[pixel] } else { 0 };
        out[base + 1] = if enabled[1] { m_plane[pixel] } else { 0 };
        out[base + 2] = if enabled[2] { y_plane[pixel] } else { 0 };
        out[base + 3] = if enabled[3] { k_plane[pixel] } else { 0 };
    }
}

fn active_plate_names(plates: &PlateSet, mask: &PlateMask) -> Vec<String> {
    plates
        .plates
        .iter()
        .enumerate()
        .filter(|(index, _)| mask.is_enabled(*index))
        .map(|(_, plane)| plane.name.clone())
        .collect()
}

fn has_active_spot_ink(plates: &PlateSet, mask: &PlateMask) -> bool {
    plates
        .plates
        .iter()
        .enumerate()
        .skip(PROCESS_PLATES.len())
        .filter(|(index, _)| mask.is_enabled(*index))
        .any(|(_, plane)| plane.ink.iter().any(|&ink| ink > 0))
}

fn rgb16_to_rgb8(rgb: [u16; 3]) -> [u8; 3] {
    [
        ((u32::from(rgb[0]) + 128) / 257) as u8,
        ((u32::from(rgb[1]) + 128) / 257) as u8,
        ((u32::from(rgb[2]) + 128) / 257) as u8,
    ]
}

fn dim_channel(value: u8) -> u8 {
    ((u16::from(value) * 140) / 255) as u8
}

fn dim_channel_u16(value: u16) -> u16 {
    ((u32::from(value) * 140) / 255) as u16
}

fn blend_spot_tint_u16(base: [u16; 3], tint: [u8; 3], ink: u16) -> [u16; 3] {
    let alpha = (f64::from(ink) / 65_535.0) * 0.75;
    let inv = 1.0 - alpha;
    [
        (f64::from(base[0]) * inv + f64::from(u16::from(tint[0]) * 257) * alpha)
            .round()
            .clamp(0.0, 65_535.0) as u16,
        (f64::from(base[1]) * inv + f64::from(u16::from(tint[1]) * 257) * alpha)
            .round()
            .clamp(0.0, 65_535.0) as u16,
        (f64::from(base[2]) * inv + f64::from(u16::from(tint[2]) * 257) * alpha)
            .round()
            .clamp(0.0, 65_535.0) as u16,
    ]
}

enum ProofPixelWriter {
    Rgb8(Vec<u8>),
    Rgb16(Vec<u16>),
    RgbF16 { out: Vec<u16>, lut: Box<[u16]> },
}

impl ProofPixelWriter {
    fn with_capacity(format: ProofFormat, pixel_count: usize) -> Self {
        let samples = pixel_count.saturating_mul(3);
        match format {
            ProofFormat::Rgb8 => Self::Rgb8(Vec::with_capacity(samples)),
            ProofFormat::Rgb16 => Self::Rgb16(Vec::with_capacity(samples)),
            ProofFormat::RgbF16 => Self::RgbF16 {
                out: Vec::with_capacity(samples),
                lut: build_u16_to_f16_lut(),
            },
        }
    }

    #[inline]
    fn push_rgb8(&mut self, rgb: [u8; 3]) {
        match self {
            Self::Rgb8(out) => out.extend_from_slice(&rgb),
            Self::Rgb16(out) => out.extend_from_slice(&[
                u16::from(rgb[0]) * 257,
                u16::from(rgb[1]) * 257,
                u16::from(rgb[2]) * 257,
            ]),
            Self::RgbF16 { out, lut } => {
                for c in rgb {
                    let s = u16::from(c) * 257;
                    out.push(
                        lut.get(usize::from(s))
                            .copied()
                            .unwrap_or_else(|| u16_norm_to_f16_bits(s)),
                    );
                }
            }
        }
    }

    #[inline]
    fn push_rgb16(&mut self, rgb: [u16; 3]) {
        match self {
            Self::Rgb8(out) => out.extend_from_slice(&rgb16_to_rgb8(rgb)),
            Self::Rgb16(out) => out.extend_from_slice(&rgb),
            Self::RgbF16 { out, lut } => {
                for s in rgb {
                    out.push(
                        lut.get(usize::from(s))
                            .copied()
                            .unwrap_or_else(|| u16_norm_to_f16_bits(s)),
                    );
                }
            }
        }
    }

    fn push_rgb16_slice(&mut self, samples: &[u16]) {
        match self {
            Self::Rgb8(out) => {
                out.extend(samples.iter().map(|&n| ((u32::from(n) + 128) / 257) as u8));
            }
            Self::Rgb16(out) => out.extend_from_slice(samples),
            Self::RgbF16 { out, lut } => {
                out.extend(samples.iter().map(|&s| {
                    lut.get(usize::from(s))
                        .copied()
                        .unwrap_or_else(|| u16_norm_to_f16_bits(s))
                }));
            }
        }
    }

    fn finish(self) -> ProofPixels {
        match self {
            Self::Rgb8(out) => ProofPixels::Rgb8(out),
            Self::Rgb16(out) => ProofPixels::Rgb16(out),
            Self::RgbF16 { out, .. } => ProofPixels::RgbF16(out),
        }
    }
}

fn ordered(a: f64, b: f64) -> (f64, f64) {
    if a <= b { (a, b) } else { (b, a) }
}

fn axis_overlaps(min_a: f64, max_a: f64, min_b: f64, max_b: f64) -> bool {
    if min_a == max_a {
        min_a >= min_b && min_a <= max_b
    } else {
        max_a > min_b && min_a < max_b
    }
}

fn snap_span(start: f64, end: f64, extent: u32) -> Option<(u32, u32)> {
    if extent == 0 || !start.is_finite() || !end.is_finite() {
        return None;
    }
    let max = f64::from(extent);
    let mut lo = (start + EDGE_EPSILON).floor().clamp(0.0, max) as u32;
    let mut hi = (end - EDGE_EPSILON).ceil().clamp(0.0, max) as u32;
    if hi <= lo {
        if lo < extent {
            hi = lo + 1;
        } else {
            lo = extent - 1;
            hi = extent;
        }
    }
    Some((lo, hi))
}

fn rotate_rect([x0, y0, x1, y1]: [u32; 4], [width, height]: [u32; 2], rotation: u16) -> [u32; 4] {
    match rotation {
        0 => [x0, y0, x1, y1],
        90 => [height - y1, x0, height - y0, x1],
        180 => [width - x1, height - y1, width - x0, height - y0],
        270 => [y0, width - x1, y1, width - x0],
        _ => [x0, y0, x1, y1],
    }
}

fn is_safe_local_leaf(file: &str) -> bool {
    !file.is_empty() && file != "." && file != ".." && !file.contains(['/', '\\'])
}

fn separation_error_to_sdk(error: SeparationError) -> Error {
    match error {
        SeparationError::Unsupported(feature) => Error::Unsupported(feature),
        SeparationError::Cancelled => Error::Cancelled,
        SeparationError::TimedOut { timeout } => Error::Limit(format!(
            "external renderer timed out after {} ms",
            timeout.as_millis()
        )),
        SeparationError::Limit(reason) => Error::Limit(reason),
        other => Error::Document(other.to_string()),
    }
}
