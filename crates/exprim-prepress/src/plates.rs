//! Planar ink plates for bounded strips, span-level compositing, and
//! ISO 32000-1 §11.3–11.7 transparency group stacks.

use std::collections::HashSet;

use exprim_core::inspect::page_ir::BlendMode;

pub(crate) const PROCESS_PLANES: usize = 4;
const PROCESS_NAMES: [&str; PROCESS_PLANES] = ["Cyan", "Magenta", "Yellow", "Black"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintMode {
    Knockout,
    Overprint0,
    Overprint1,
}

/// PDF blend mode (ISO 32000-1 §11.3.5), covering all 12 separable and 4
/// non-separable modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PlateBlendMode {
    #[default]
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

impl From<BlendMode> for PlateBlendMode {
    fn from(mode: BlendMode) -> Self {
        match mode {
            BlendMode::Normal => Self::Normal,
            BlendMode::Multiply => Self::Multiply,
            BlendMode::Screen => Self::Screen,
            BlendMode::Overlay => Self::Overlay,
            BlendMode::Darken => Self::Darken,
            BlendMode::Lighten => Self::Lighten,
            BlendMode::ColorDodge => Self::ColorDodge,
            BlendMode::ColorBurn => Self::ColorBurn,
            BlendMode::HardLight => Self::HardLight,
            BlendMode::SoftLight => Self::SoftLight,
            BlendMode::Difference => Self::Difference,
            BlendMode::Exclusion => Self::Exclusion,
            BlendMode::Hue => Self::Hue,
            BlendMode::Saturation => Self::Saturation,
            BlendMode::Color => Self::Color,
            BlendMode::Luminosity => Self::Luminosity,
        }
    }
}

impl PlateBlendMode {
    /// Whether this blend mode is one of the four ISO 32000-1 §11.3.5
    /// non-separable HSL-family modes.
    pub const fn is_non_separable(self) -> bool {
        matches!(
            self,
            Self::Hue | Self::Saturation | Self::Color | Self::Luminosity
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub enum InkPaint<'a> {
    DeviceCmyk([u16; 4]),
    Named(&'a [Option<u16>]),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlateError {
    #[error("plate dimensions must be non-zero")]
    ZeroDimension,
    #[error("plate dimensions overflow")]
    DimensionOverflow,
    #[error("plate allocation budget exceeded")]
    BudgetExceeded,
    #[error("plate allocation failed")]
    AllocationFailed,
    #[error("invalid spot color name")]
    InvalidSpotName,
    #[error("duplicate spot color name")]
    DuplicateSpotName,
    #[error("spot color name is reserved")]
    ReservedSpotName,
    #[error("spot color name collides with a process color")]
    ProcessSpotCollision,
    #[error("invalid plate coordinate")]
    InvalidCoordinate,
    #[error("named ink component count does not match process plane count")]
    NamedLengthMismatch,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlateLayout {
    planes: Vec<String>,
}

impl PlateLayout {
    pub fn new(spots: Vec<String>) -> Result<Self, PlateError> {
        let mut seen = HashSet::new();
        let mut planes = Vec::with_capacity(PROCESS_PLANES + spots.len());
        for name in PROCESS_NAMES {
            seen.insert(name.to_owned());
            planes.push(name.to_owned());
        }
        for spot in spots {
            if spot.is_empty() {
                return Err(PlateError::InvalidSpotName);
            }
            if spot == "All" || spot == "None" {
                return Err(PlateError::ReservedSpotName);
            }
            if !seen.insert(spot.clone()) {
                if PROCESS_NAMES.contains(&spot.as_str()) {
                    return Err(PlateError::ProcessSpotCollision);
                }
                return Err(PlateError::DuplicateSpotName);
            }
            planes.push(spot);
        }
        Ok(Self { planes })
    }

    pub fn len(&self) -> usize {
        self.planes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    pub fn names(&self) -> &[String] {
        &self.planes
    }
}

/// Fixed-point 16-bit coverage multiplication (`round(a * b / 65535)`).
#[inline]
pub fn mul_u16(a: u16, b: u16) -> u16 {
    if a == 0 || b == 0 {
        return 0;
    }
    if a == 65_535 {
        return b;
    }
    if b == 65_535 {
        return a;
    }
    ((u64::from(a) * u64::from(b) + 32_767) / 65_535) as u16
}

/// Exact normal-mode plate blend matching `docs/plate-strip-contract.md`:
/// `round((source * coverage + old * (65535 - coverage)) / 65535)`.
#[inline]
pub fn blend_u16(source: u16, old: u16, coverage: u16) -> u16 {
    if coverage == 0 {
        return old;
    }
    if coverage == 65_535 {
        return source;
    }
    let coverage = u64::from(coverage);
    let inverse = 65_535 - coverage;
    let value = (u64::from(source) * coverage + u64::from(old) * inverse + 32_767) / 65_535;
    value as u16
}

#[inline]
fn u16_to_f32(v: u16) -> f32 {
    f32::from(v) / 65_535.0
}

#[inline]
fn f32_to_u16(v: f32) -> u16 {
    if !v.is_finite() {
        return 0;
    }
    (f64::from(v.clamp(0.0, 1.0)) * 65_535.0 + 0.5) as u16
}

/// Separable PDF §11.3.5 blend function evaluated in additive reflectance space
/// (`0 = dark`, `1 = light`).
#[inline]
fn blend_separable_additive(mode: PlateBlendMode, cb: f32, cs: f32) -> f32 {
    match mode {
        PlateBlendMode::Normal => cs,
        PlateBlendMode::Multiply => cb * cs,
        PlateBlendMode::Screen => cb + cs - cb * cs,
        PlateBlendMode::Overlay => blend_hard_light(cs, cb),
        PlateBlendMode::Darken => cb.min(cs),
        PlateBlendMode::Lighten => cb.max(cs),
        PlateBlendMode::ColorDodge => {
            if cb <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                1.0f32.min(cb / (1.0 - cs))
            }
        }
        PlateBlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - 1.0f32.min((1.0 - cb) / cs)
            }
        }
        PlateBlendMode::HardLight => blend_hard_light(cb, cs),
        PlateBlendMode::SoftLight => {
            if cs <= 0.5 {
                cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
            } else {
                let d = if cb <= 0.25 {
                    ((16.0 * cb - 12.0) * cb + 4.0) * cb
                } else {
                    cb.sqrt()
                };
                cb + (2.0 * cs - 1.0) * (d - cb)
            }
        }
        PlateBlendMode::Difference => (cb - cs).abs(),
        PlateBlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        // Non-separable modes are handled via `blend_non_separable_cmyk`;
        // fallback for spot channels is Normal.
        PlateBlendMode::Hue
        | PlateBlendMode::Saturation
        | PlateBlendMode::Color
        | PlateBlendMode::Luminosity => cs,
    }
}

#[inline]
fn blend_hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        let s = 2.0 * cs - 1.0;
        cb + s - cb * s
    }
}

/// Separable PDF §11.3.5 blend function on subtractive ink values (`0 = paper`,
/// `1 = full ink`), complementing into additive space and back per spec.
#[inline]
pub(crate) fn blend_subtractive(mode: PlateBlendMode, cb_ink: f32, cs_ink: f32) -> f32 {
    if mode == PlateBlendMode::Normal {
        return cs_ink;
    }
    let r_add = blend_separable_additive(mode, 1.0 - cb_ink, 1.0 - cs_ink);
    (1.0 - r_add).clamp(0.0, 1.0)
}

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.30 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn clip_color(mut c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    if n < 0.0 && (l - n).abs() > 1e-6 {
        let scale = l / (l - n);
        for v in &mut c {
            *v = l + (*v - l) * scale;
        }
    }
    if x > 1.0 && (x - l).abs() > 1e-6 {
        let scale = (1.0 - l) / (x - l);
        for v in &mut c {
            *v = l + (*v - l) * scale;
        }
    }
    [
        c[0].clamp(0.0, 1.0),
        c[1].clamp(0.0, 1.0),
        c[2].clamp(0.0, 1.0),
    ]
}

#[inline]
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

#[inline]
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    if c[idx[1]] > c[idx[2]] {
        idx.swap(1, 2);
    }
    if c[idx[0]] > c[idx[1]] {
        idx.swap(0, 1);
    }
    let min_i = idx[0];
    let mid_i = idx[1];
    let max_i = idx[2];
    let mut out = [0.0f32; 3];
    let span = c[max_i] - c[min_i];
    if span > 1e-6 {
        out[mid_i] = ((c[mid_i] - c[min_i]) * s) / span;
        out[max_i] = s;
    }
    out
}

/// ISO 32000-1 §11.3.5 non-separable blend modes (`Hue`, `Saturation`, `Color`,
/// `Luminosity`) evaluated on subtractive CMYK `[C, M, Y, K]` in `[0.0, 1.0]`.
pub(crate) fn blend_non_separable_cmyk(
    mode: PlateBlendMode,
    cb: [f32; 4],
    cs: [f32; 4],
) -> [f32; 4] {
    let cb_rgb = [1.0 - cb[0], 1.0 - cb[1], 1.0 - cb[2]];
    let cs_rgb = [1.0 - cs[0], 1.0 - cs[1], 1.0 - cs[2]];
    let (res_rgb, res_k) = match mode {
        PlateBlendMode::Hue => (set_lum(set_sat(cs_rgb, sat(cb_rgb)), lum(cb_rgb)), cb[3]),
        PlateBlendMode::Saturation => (set_lum(set_sat(cb_rgb, sat(cs_rgb)), lum(cb_rgb)), cb[3]),
        PlateBlendMode::Color => (set_lum(cs_rgb, lum(cb_rgb)), cb[3]),
        PlateBlendMode::Luminosity => (set_lum(cb_rgb, lum(cs_rgb)), cs[3]),
        _ => (cs_rgb, cs[3]),
    };
    [
        (1.0 - res_rgb[0]).clamp(0.0, 1.0),
        (1.0 - res_rgb[1]).clamp(0.0, 1.0),
        (1.0 - res_rgb[2]).clamp(0.0, 1.0),
        res_k.clamp(0.0, 1.0),
    ]
}

#[derive(Debug)]
pub struct PlateStrip {
    row_len: usize,
    width: u32,
    rows: u32,
    plane_count: usize,
    data: Vec<u16>,
}

impl PlateStrip {
    pub fn new(
        layout: PlateLayout,
        width: u32,
        rows: u32,
        budget_bytes: usize,
    ) -> Result<Self, PlateError> {
        if width == 0 || rows == 0 {
            return Err(PlateError::ZeroDimension);
        }
        let row_len = usize::try_from(width).map_err(|_| PlateError::DimensionOverflow)?;
        let row_count = usize::try_from(rows).map_err(|_| PlateError::DimensionOverflow)?;
        let plane_len = row_len
            .checked_mul(row_count)
            .ok_or(PlateError::DimensionOverflow)?;
        let total = plane_len
            .checked_mul(layout.len())
            .ok_or(PlateError::DimensionOverflow)?;
        let bytes = total
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or(PlateError::DimensionOverflow)?;
        if bytes > budget_bytes {
            return Err(PlateError::BudgetExceeded);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(total)
            .map_err(|_| PlateError::AllocationFailed)?;
        data.resize(total, 0);
        Ok(Self {
            row_len,
            width,
            rows,
            plane_count: layout.len(),
            data,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn plane_count(&self) -> usize {
        self.plane_count
    }

    pub fn allocated_bytes(&self) -> usize {
        self.data.len().saturating_mul(std::mem::size_of::<u16>())
    }

    pub fn plane(&self, index: usize) -> Option<&[u16]> {
        if index >= self.plane_count {
            return None;
        }
        let plane_len = self.plane_len()?;
        let start = index.checked_mul(plane_len)?;
        let end = start.checked_add(plane_len)?;
        self.data.get(start..end)
    }

    pub fn process_tac(&self, x: u32, y: u32) -> Option<u32> {
        if x >= self.width || y >= self.rows {
            return None;
        }
        let x = usize::try_from(x).ok()?;
        let y = usize::try_from(y).ok()?;
        let mut tac = 0u32;
        for plane in 0..PROCESS_PLANES {
            let index = self.sample_index(plane, x, y)?;
            tac = tac.checked_add(u32::from(*self.data.get(index)?))?;
        }
        Some(tac)
    }

    pub fn paint(
        &mut self,
        x: u32,
        y: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        coverage: u16,
    ) -> Result<(), PlateError> {
        if x >= self.width || y >= self.rows {
            return Err(PlateError::InvalidCoordinate);
        }
        self.validate_source(source)?;
        let x = usize::try_from(x).map_err(|_| PlateError::InvalidCoordinate)?;
        let y = usize::try_from(y).map_err(|_| PlateError::InvalidCoordinate)?;
        let device_cmyk = matches!(source, InkPaint::DeviceCmyk(_));
        for plane in 0..self.plane_count {
            if let Some(src) = resolve_plane_update(source, device_cmyk, mode, plane) {
                let index = self
                    .sample_index(plane, x, y)
                    .ok_or(PlateError::InvalidCoordinate)?;
                let old = self.data[index];
                self.data[index] = blend_u16(src, old, coverage);
            }
        }
        Ok(())
    }

    /// Paint a constant-coverage horizontal span `[x0, x1)` on strip-local row `y`.
    pub fn paint_solid_span(
        &mut self,
        y: u32,
        x0: u32,
        x1: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        coverage: u16,
    ) -> Result<(), PlateError> {
        self.paint_solid_span_blended(y, x0, x1, source, mode, PlateBlendMode::Normal, coverage)
    }

    /// Paint a constant-coverage horizontal span `[x0, x1)` with an explicit PDF
    /// blend mode.
    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "ISO 32000-1 separable blend and overprint span numeric kernel"
    )]
    pub fn paint_solid_span_blended(
        &mut self,
        y: u32,
        x0: u32,
        x1: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: u16,
    ) -> Result<(), PlateError> {
        if y >= self.rows || x0 > x1 || x1 > self.width {
            return Err(PlateError::InvalidCoordinate);
        }
        self.validate_source(source)?;
        if x0 == x1 || coverage == 0 {
            return Ok(());
        }
        let plane_len = self.plane_len().ok_or(PlateError::DimensionOverflow)?;
        let row_offset = usize::try_from(y)
            .map_err(|_| PlateError::InvalidCoordinate)?
            .checked_mul(self.row_len)
            .ok_or(PlateError::DimensionOverflow)?;
        let start_x = usize::try_from(x0).map_err(|_| PlateError::InvalidCoordinate)?;
        let end_x = usize::try_from(x1).map_err(|_| PlateError::InvalidCoordinate)?;
        let device_cmyk = matches!(source, InkPaint::DeviceCmyk(_));

        if blend.is_non_separable() {
            return self.paint_solid_span_non_separable(
                row_offset,
                plane_len,
                start_x,
                end_x,
                source,
                device_cmyk,
                mode,
                blend,
                coverage,
            );
        }

        for plane in 0..self.plane_count {
            let Some(src) = resolve_plane_update(source, device_cmyk, mode, plane) else {
                continue;
            };
            let base = plane * plane_len + row_offset;
            let dst = &mut self.data[base + start_x..base + end_x];
            if blend == PlateBlendMode::Normal {
                if coverage == 65_535 {
                    dst.fill(src);
                } else {
                    for slot in dst {
                        *slot = blend_u16(src, *slot, coverage);
                    }
                }
            } else {
                let cs = u16_to_f32(src);
                for slot in dst {
                    let cb = u16_to_f32(*slot);
                    let blended = f32_to_u16(blend_subtractive(blend, cb, cs));
                    *slot = blend_u16(blended, *slot, coverage);
                }
            }
        }
        Ok(())
    }

    /// Paint a per-pixel coverage span starting at `x0` on strip-local row `y`.
    pub fn paint_coverage_span(
        &mut self,
        y: u32,
        x0: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        self.paint_coverage_span_blended(y, x0, source, mode, PlateBlendMode::Normal, coverage)
    }

    /// Paint a per-pixel coverage span starting at `x0` with an explicit PDF
    /// blend mode.
    #[allow(
        clippy::excessive_nesting,
        reason = "ISO 32000-1 coverage-weighted blend and overprint span numeric kernel"
    )]
    pub fn paint_coverage_span_blended(
        &mut self,
        y: u32,
        x0: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        let span_len = u32::try_from(coverage.len()).map_err(|_| PlateError::InvalidCoordinate)?;
        let x1 = x0
            .checked_add(span_len)
            .ok_or(PlateError::InvalidCoordinate)?;
        if y >= self.rows || x1 > self.width {
            return Err(PlateError::InvalidCoordinate);
        }
        self.validate_source(source)?;
        if coverage.is_empty() {
            return Ok(());
        }
        let plane_len = self.plane_len().ok_or(PlateError::DimensionOverflow)?;
        let row_offset = usize::try_from(y)
            .map_err(|_| PlateError::InvalidCoordinate)?
            .checked_mul(self.row_len)
            .ok_or(PlateError::DimensionOverflow)?;
        let start_x = usize::try_from(x0).map_err(|_| PlateError::InvalidCoordinate)?;
        let end_x = start_x + coverage.len();
        let device_cmyk = matches!(source, InkPaint::DeviceCmyk(_));

        if blend.is_non_separable() {
            return self.paint_coverage_span_non_separable(
                row_offset,
                plane_len,
                start_x,
                source,
                device_cmyk,
                mode,
                blend,
                coverage,
            );
        }

        for plane in 0..self.plane_count {
            let Some(src) = resolve_plane_update(source, device_cmyk, mode, plane) else {
                continue;
            };
            let base = plane * plane_len + row_offset;
            let dst = &mut self.data[base + start_x..base + end_x];
            if blend == PlateBlendMode::Normal {
                for (slot, &cov) in dst.iter_mut().zip(coverage) {
                    if cov != 0 {
                        *slot = blend_u16(src, *slot, cov);
                    }
                }
            } else {
                let cs = u16_to_f32(src);
                for (slot, &cov) in dst.iter_mut().zip(coverage) {
                    if cov != 0 {
                        let cb = u16_to_f32(*slot);
                        let blended = f32_to_u16(blend_subtractive(blend, cb, cs));
                        *slot = blend_u16(blended, *slot, cov);
                    }
                }
            }
        }
        Ok(())
    }

    /// Paint a per-pixel multi-plane image span starting at `x0` on strip-local row `y`.
    ///
    /// `planes` has length `self.plane_count()`; `Some(samples)` supplies per-pixel
    /// ink values for that plane, while `None` marks the plane absent in the source.
    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "group-aware multi-plane image span compositing numeric kernel"
    )]
    pub fn paint_image_span(
        &mut self,
        y: u32,
        x0: u32,
        planes: &[Option<&[u16]>],
        device_cmyk: bool,
        mode: PaintMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        self.paint_image_span_blended(
            y,
            x0,
            planes,
            device_cmyk,
            mode,
            PlateBlendMode::Normal,
            coverage,
        )
    }

    /// Paint a per-pixel multi-plane image span with an explicit PDF blend mode.
    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "ISO 32000-1 multi-plane image blend and overprint span numeric kernel"
    )]
    pub fn paint_image_span_blended(
        &mut self,
        y: u32,
        x0: u32,
        planes: &[Option<&[u16]>],
        device_cmyk: bool,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        let span_len = u32::try_from(coverage.len()).map_err(|_| PlateError::InvalidCoordinate)?;
        let x1 = x0
            .checked_add(span_len)
            .ok_or(PlateError::InvalidCoordinate)?;
        if y >= self.rows || x1 > self.width {
            return Err(PlateError::InvalidCoordinate);
        }
        if planes.len() != self.plane_count {
            return Err(PlateError::NamedLengthMismatch);
        }
        for slice in planes.iter().flatten() {
            if slice.len() != coverage.len() {
                return Err(PlateError::InvalidCoordinate);
            }
        }
        if coverage.is_empty() {
            return Ok(());
        }
        let plane_len = self.plane_len().ok_or(PlateError::DimensionOverflow)?;
        let row_offset = usize::try_from(y)
            .map_err(|_| PlateError::InvalidCoordinate)?
            .checked_mul(self.row_len)
            .ok_or(PlateError::DimensionOverflow)?;
        let start_x = usize::try_from(x0).map_err(|_| PlateError::InvalidCoordinate)?;
        let end_x = start_x + coverage.len();

        if blend.is_non_separable() {
            return self.paint_image_span_non_separable(
                row_offset,
                plane_len,
                start_x,
                planes,
                device_cmyk,
                mode,
                blend,
                coverage,
            );
        }

        for (plane, src_plane) in planes.iter().enumerate() {
            let base = plane * plane_len + row_offset;
            let dst = &mut self.data[base + start_x..base + end_x];
            match src_plane {
                Some(src_samples) => {
                    let opm1_skip_zero =
                        mode == PaintMode::Overprint1 && device_cmyk && plane < PROCESS_PLANES;
                    for ((slot, &src), &cov) in dst.iter_mut().zip(*src_samples).zip(coverage) {
                        if cov == 0 || (opm1_skip_zero && src == 0) {
                            continue;
                        }
                        if blend == PlateBlendMode::Normal {
                            *slot = blend_u16(src, *slot, cov);
                        } else {
                            let blended = f32_to_u16(blend_subtractive(
                                blend,
                                u16_to_f32(*slot),
                                u16_to_f32(src),
                            ));
                            *slot = blend_u16(blended, *slot, cov);
                        }
                    }
                }
                None => {
                    if mode == PaintMode::Knockout {
                        for (slot, &cov) in dst.iter_mut().zip(coverage) {
                            if cov == 0 {
                                continue;
                            }
                            if blend == PlateBlendMode::Normal {
                                *slot = blend_u16(0, *slot, cov);
                            } else {
                                let blended =
                                    f32_to_u16(blend_subtractive(blend, u16_to_f32(*slot), 0.0));
                                *slot = blend_u16(blended, *slot, cov);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_solid_span_non_separable(
        &mut self,
        row_offset: usize,
        plane_len: usize,
        start_x: usize,
        end_x: usize,
        source: InkPaint<'_>,
        device_cmyk: bool,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: u16,
    ) -> Result<(), PlateError> {
        let mut updates = [None; PROCESS_PLANES];
        for (p, slot) in updates.iter_mut().enumerate() {
            *slot = resolve_plane_update(source, device_cmyk, mode, p);
        }
        for x in start_x..end_x {
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                let old = self.data[p * plane_len + row_offset + x];
                cb[p] = u16_to_f32(old);
                cs[p] = updates[p].map_or(cb[p], u16_to_f32);
            }
            let blended = blend_non_separable_cmyk(blend, cb, cs);
            for p in 0..PROCESS_PLANES {
                if updates[p].is_some() {
                    let idx = p * plane_len + row_offset + x;
                    self.data[idx] = blend_u16(f32_to_u16(blended[p]), self.data[idx], coverage);
                }
            }
        }
        for plane in PROCESS_PLANES..self.plane_count {
            if let Some(src) = resolve_plane_update(source, device_cmyk, mode, plane) {
                let base = plane * plane_len + row_offset;
                for slot in &mut self.data[base + start_x..base + end_x] {
                    *slot = blend_u16(src, *slot, coverage);
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "ISO 32000-1 non-separable HSL-family blend span numeric kernel"
    )]
    fn paint_coverage_span_non_separable(
        &mut self,
        row_offset: usize,
        plane_len: usize,
        start_x: usize,
        source: InkPaint<'_>,
        device_cmyk: bool,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        let mut updates = [None; PROCESS_PLANES];
        for (p, slot) in updates.iter_mut().enumerate() {
            *slot = resolve_plane_update(source, device_cmyk, mode, p);
        }
        for (offset, &cov) in coverage.iter().enumerate() {
            if cov == 0 {
                continue;
            }
            let x = start_x + offset;
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                let old = self.data[p * plane_len + row_offset + x];
                cb[p] = u16_to_f32(old);
                cs[p] = updates[p].map_or(cb[p], u16_to_f32);
            }
            let blended = blend_non_separable_cmyk(blend, cb, cs);
            for p in 0..PROCESS_PLANES {
                if updates[p].is_some() {
                    let idx = p * plane_len + row_offset + x;
                    self.data[idx] = blend_u16(f32_to_u16(blended[p]), self.data[idx], cov);
                }
            }
        }
        for plane in PROCESS_PLANES..self.plane_count {
            if let Some(src) = resolve_plane_update(source, device_cmyk, mode, plane) {
                let base = plane * plane_len + row_offset;
                for (slot, &cov) in self.data[base + start_x..base + start_x + coverage.len()]
                    .iter_mut()
                    .zip(coverage)
                {
                    if cov != 0 {
                        *slot = blend_u16(src, *slot, cov);
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "ISO 32000-1 non-separable HSL-family image span numeric kernel"
    )]
    fn paint_image_span_non_separable(
        &mut self,
        row_offset: usize,
        plane_len: usize,
        start_x: usize,
        planes: &[Option<&[u16]>],
        device_cmyk: bool,
        mode: PaintMode,
        blend: PlateBlendMode,
        coverage: &[u16],
    ) -> Result<(), PlateError> {
        for (offset, &cov) in coverage.iter().enumerate() {
            if cov == 0 {
                continue;
            }
            let x = start_x + offset;
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            let mut active = [false; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                let old = self.data[p * plane_len + row_offset + x];
                cb[p] = u16_to_f32(old);
                match planes[p] {
                    Some(slice) => {
                        let s = slice[offset];
                        if mode == PaintMode::Overprint1 && device_cmyk && s == 0 {
                            cs[p] = cb[p];
                        } else {
                            cs[p] = u16_to_f32(s);
                            active[p] = true;
                        }
                    }
                    None if mode == PaintMode::Knockout => {
                        cs[p] = 0.0;
                        active[p] = true;
                    }
                    None => {
                        cs[p] = cb[p];
                    }
                }
            }
            let blended = blend_non_separable_cmyk(blend, cb, cs);
            for p in 0..PROCESS_PLANES {
                if active[p] {
                    let idx = p * plane_len + row_offset + x;
                    self.data[idx] = blend_u16(f32_to_u16(blended[p]), self.data[idx], cov);
                }
            }
            for (plane, src_plane) in planes.iter().enumerate().skip(PROCESS_PLANES) {
                let idx = plane * plane_len + row_offset + x;
                match src_plane {
                    Some(slice) => {
                        self.data[idx] = blend_u16(slice[offset], self.data[idx], cov);
                    }
                    None if mode == PaintMode::Knockout => {
                        self.data[idx] = blend_u16(0, self.data[idx], cov);
                    }
                    None => {}
                }
            }
        }
        Ok(())
    }

    fn validate_source(&self, source: InkPaint<'_>) -> Result<(), PlateError> {
        if let InkPaint::Named(values) = source
            && values.len() != self.plane_count
        {
            return Err(PlateError::NamedLengthMismatch);
        }
        Ok(())
    }

    fn plane_len(&self) -> Option<usize> {
        let row_count = usize::try_from(self.rows).ok()?;
        self.row_len.checked_mul(row_count)
    }

    fn sample_index(&self, plane: usize, x: usize, y: usize) -> Option<usize> {
        let row_count = usize::try_from(self.rows).ok()?;
        if plane >= self.plane_count || x >= self.row_len || y >= row_count {
            return None;
        }
        let plane_len = self.row_len.checked_mul(row_count)?;
        let row = y.checked_mul(self.row_len)?;
        plane
            .checked_mul(plane_len)?
            .checked_add(row)?
            .checked_add(x)
    }
}

#[inline]
fn resolve_plane_update(
    source: InkPaint<'_>,
    device_cmyk: bool,
    mode: PaintMode,
    plane: usize,
) -> Option<u16> {
    let source_value = match source {
        InkPaint::DeviceCmyk(cmyk) => cmyk.get(plane).copied(),
        InkPaint::Named(values) => values.get(plane).copied().flatten(),
    };
    match mode {
        PaintMode::Knockout => Some(source_value.unwrap_or(0)),
        PaintMode::Overprint0 => source_value,
        PaintMode::Overprint1 => match source_value {
            Some(0) if device_cmyk && plane < PROCESS_PLANES => None,
            value => value,
        },
    }
}

/// Owned strip-local soft-mask snapshot attached to the graphics state or a
/// suspended group frame.
#[derive(Debug, Clone)]
pub struct StripSoftMask {
    pub bounds_px: [u32; 4],
    pub outside: u16,
    pub samples: Vec<u16>,
}

impl StripSoftMask {
    #[inline]
    pub fn sample(&self, x: u32, y: u32) -> u16 {
        let [x0, y0, x1, y1] = self.bounds_px;
        if x < x0 || x >= x1 || y < y0 || y >= y1 {
            return self.outside;
        }
        let w = (x1 - x0) as usize;
        let idx = (y - y0) as usize * w + (x - x0) as usize;
        self.samples.get(idx).copied().unwrap_or(self.outside)
    }

    pub fn byte_len(&self) -> usize {
        self.samples
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
    }
}

#[derive(Debug)]
struct PlateGroupLayer {
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    isolated: bool,
    knockout: bool,
    alpha: u16,
    blend: PlateBlendMode,
    plane_count: usize,
    /// Unpremultiplied parent backdrop color `C_0` (empty when `isolated`).
    init_color: Vec<f32>,
    /// Parent backdrop alpha `alpha_0` (empty when `isolated`).
    init_alpha: Vec<f32>,
    /// Premultiplied `alpha_g * C_g` when `isolated`, or total unpremultiplied
    /// color `C_t` when non-isolated.
    accum_color: Vec<f32>,
    /// Accumulated group alpha `alpha_g` in `[0, 1]`.
    group_alpha: Vec<f32>,
    /// Soft mask active at group entry (applied on group exit per §11.6.6).
    entry_soft_mask: Option<StripSoftMask>,
    byte_cost: usize,
}

impl PlateGroupLayer {
    fn pixel_len(&self) -> usize {
        self.width as usize * self.height as usize
    }

    #[inline]
    fn sample_unpremultiplied(&self, plane: usize, lx: usize, ly: usize) -> f32 {
        let px_len = self.pixel_len();
        let idx = ly * self.width as usize + lx;
        let val = self.accum_color[plane * px_len + idx];
        if self.isolated {
            let a = self.group_alpha[idx];
            if a > 1e-6 {
                (val / a).clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            val.clamp(0.0, 1.0)
        }
    }

    #[inline]
    fn sample_total_alpha(&self, lx: usize, ly: usize) -> f32 {
        let idx = ly * self.width as usize + lx;
        if self.isolated {
            self.group_alpha[idx]
        } else {
            let a0 = self.init_alpha[idx];
            let ag = self.group_alpha[idx];
            a0 + ag - a0 * ag
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_pixel(
        &mut self,
        x: u32,
        y: u32,
        shape: f32,
        opacity: f32,
        src_vals: &[Option<f32>],
        blend: PlateBlendMode,
    ) {
        if x < self.x0
            || y < self.y0
            || x >= self.x0 + self.width
            || y >= self.y0 + self.height
            || shape <= 0.0
        {
            return;
        }
        let lx = (x - self.x0) as usize;
        let ly = (y - self.y0) as usize;
        let px_len = self.pixel_len();
        let idx = ly * self.width as usize + lx;
        let alpha_s = (shape * opacity).clamp(0.0, 1.0);
        if alpha_s <= 0.0 && !self.knockout {
            return;
        }

        if self.isolated {
            self.composite_pixel_isolated(idx, px_len, shape, opacity, alpha_s, src_vals, blend);
        } else {
            self.composite_pixel_non_isolated(
                idx, px_len, shape, opacity, alpha_s, src_vals, blend,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_pixel_isolated(
        &mut self,
        idx: usize,
        px_len: usize,
        shape: f32,
        opacity: f32,
        alpha_s: f32,
        src_vals: &[Option<f32>],
        blend: PlateBlendMode,
    ) {
        let alpha_b = self.group_alpha[idx];
        if self.knockout {
            let alpha_r = ((1.0 - shape) * alpha_b + shape * opacity).clamp(0.0, 1.0);
            for (p, src_opt) in src_vals.iter().enumerate() {
                let slot = p * px_len + idx;
                let p_b = self.accum_color[slot];
                if let Some(c_s) = *src_opt {
                    self.accum_color[slot] =
                        ((1.0 - shape) * p_b + shape * opacity * c_s).clamp(0.0, 1.0);
                }
            }
            self.group_alpha[idx] = alpha_r;
            return;
        }

        let alpha_r = (alpha_b + alpha_s - alpha_b * alpha_s).clamp(0.0, 1.0);
        let non_sep = if blend.is_non_separable() {
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                let p_b = self.accum_color[p * px_len + idx];
                cb[p] = if alpha_b > 1e-6 {
                    (p_b / alpha_b).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cs[p] = src_vals[p].unwrap_or(cb[p]);
            }
            Some(blend_non_separable_cmyk(blend, cb, cs))
        } else {
            None
        };

        for (p, src_opt) in src_vals.iter().enumerate() {
            let Some(c_s) = *src_opt else {
                continue;
            };
            let slot = p * px_len + idx;
            let p_b = self.accum_color[slot];
            let c_b = if alpha_b > 1e-6 {
                (p_b / alpha_b).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let b_val = match non_sep {
                Some(ref cmyk) if p < PROCESS_PLANES => cmyk[p],
                _ => blend_subtractive(blend, c_b, c_s),
            };
            let p_r =
                (1.0 - alpha_s) * p_b + (1.0 - alpha_b) * alpha_s * c_s + alpha_b * alpha_s * b_val;
            self.accum_color[slot] = p_r.clamp(0.0, 1.0);
        }
        self.group_alpha[idx] = alpha_r;
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_pixel_non_isolated(
        &mut self,
        idx: usize,
        px_len: usize,
        shape: f32,
        opacity: f32,
        alpha_s: f32,
        src_vals: &[Option<f32>],
        blend: PlateBlendMode,
    ) {
        let a0 = self.init_alpha[idx];
        let ag_prev = self.group_alpha[idx];
        let at_prev = (a0 + ag_prev - a0 * ag_prev).clamp(0.0, 1.0);

        if self.knockout {
            let ag_new = ((1.0 - shape) * ag_prev + shape * opacity).clamp(0.0, 1.0);
            let at_new = (a0 + ag_new - a0 * ag_new).clamp(0.0, 1.0);
            let at_child = (a0 + opacity - a0 * opacity).clamp(0.0, 1.0);
            let non_sep = if blend.is_non_separable() {
                let mut cb = [0.0f32; PROCESS_PLANES];
                let mut cs = [0.0f32; PROCESS_PLANES];
                for p in 0..PROCESS_PLANES {
                    cb[p] = self.init_color[p * px_len + idx];
                    cs[p] = src_vals[p].unwrap_or(cb[p]);
                }
                Some(blend_non_separable_cmyk(blend, cb, cs))
            } else {
                None
            };
            for (p, src_opt) in src_vals.iter().enumerate() {
                let Some(c_s) = *src_opt else {
                    continue;
                };
                let slot = p * px_len + idx;
                let c0 = self.init_color[slot];
                let ct_prev = self.accum_color[slot];
                let b_val = match non_sep {
                    Some(ref cmyk) if p < PROCESS_PLANES => cmyk[p],
                    _ => blend_subtractive(blend, c0, c_s),
                };
                let ct_child = if at_child > 1e-6 {
                    (((1.0 - opacity) * a0 * c0
                        + (1.0 - a0) * opacity * c_s
                        + a0 * opacity * b_val)
                        / at_child)
                        .clamp(0.0, 1.0)
                } else {
                    c0
                };
                self.accum_color[slot] = if at_new > 1e-6 {
                    (((1.0 - shape) * at_prev * ct_prev + shape * at_child * ct_child) / at_new)
                        .clamp(0.0, 1.0)
                } else {
                    c0
                };
            }
            self.group_alpha[idx] = ag_new;
            return;
        }

        let ag_new = (ag_prev + alpha_s - ag_prev * alpha_s).clamp(0.0, 1.0);
        let at_new = (a0 + ag_new - a0 * ag_new).clamp(0.0, 1.0);
        let non_sep = if blend.is_non_separable() {
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                cb[p] = self.accum_color[p * px_len + idx];
                cs[p] = src_vals[p].unwrap_or(cb[p]);
            }
            Some(blend_non_separable_cmyk(blend, cb, cs))
        } else {
            None
        };
        for (p, src_opt) in src_vals.iter().enumerate() {
            let Some(c_s) = *src_opt else {
                continue;
            };
            let slot = p * px_len + idx;
            let c_b = self.accum_color[slot];
            let b_val = match non_sep {
                Some(ref cmyk) if p < PROCESS_PLANES => cmyk[p],
                _ => blend_subtractive(blend, c_b, c_s),
            };
            let num = (1.0 - alpha_s) * at_prev * c_b
                + (1.0 - at_prev) * alpha_s * c_s
                + at_prev * alpha_s * b_val;
            self.accum_color[slot] = if at_new > 1e-6 {
                (num / at_new).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        self.group_alpha[idx] = ag_new;
    }
}

/// Bounded planar transparency group stack wrapping a root [`PlateStrip`].
///
/// Allocates zero extra buffers when no transparency groups are pushed, so
/// pages without groups keep exact root-strip memory accounting.
#[derive(Debug)]
pub struct PlateGroupStack {
    root: PlateStrip,
    groups: Vec<PlateGroupLayer>,
    budget_bytes: usize,
    used_bytes: usize,
    src_scratch: Vec<Option<f32>>,
    cov_scratch: Vec<u16>,
}

impl PlateGroupStack {
    pub fn new(root: PlateStrip, budget_bytes: usize) -> Self {
        let used_bytes = root.allocated_bytes();
        let plane_count = root.plane_count();
        Self {
            root,
            groups: Vec::new(),
            budget_bytes,
            used_bytes,
            src_scratch: vec![None; plane_count],
            cov_scratch: Vec::new(),
        }
    }

    pub fn into_strip(self) -> PlateStrip {
        self.root
    }

    pub fn depth(&self) -> usize {
        self.groups.len()
    }

    /// Push a bounded transparency group clipped to this strip.
    #[allow(clippy::too_many_arguments)]
    pub fn push_group(
        &mut self,
        bounds_px: [u32; 4],
        strip_start_row: u32,
        isolated: bool,
        knockout: bool,
        alpha: u16,
        blend: PlateBlendMode,
        entry_soft_mask: Option<StripSoftMask>,
    ) -> Result<(), PlateError> {
        let strip_end_row = strip_start_row.saturating_add(self.root.rows);
        let x0 = bounds_px[0].min(self.root.width);
        let x1 = bounds_px[2].min(self.root.width);
        let y0_abs = bounds_px[1].max(strip_start_row).min(strip_end_row);
        let y1_abs = bounds_px[3].max(strip_start_row).min(strip_end_row);
        let y0 = y0_abs - strip_start_row;
        let width = x1.saturating_sub(x0);
        let height = y1_abs.saturating_sub(y0_abs);
        let plane_count = self.root.plane_count;

        let px_len = usize::try_from(width)
            .map_err(|_| PlateError::DimensionOverflow)?
            .checked_mul(usize::try_from(height).map_err(|_| PlateError::DimensionOverflow)?)
            .ok_or(PlateError::DimensionOverflow)?;
        let plane_floats = px_len
            .checked_mul(plane_count)
            .ok_or(PlateError::DimensionOverflow)?;
        let color_buffers = if isolated { 1usize } else { 2usize };
        let alpha_buffers = if isolated { 1usize } else { 2usize };
        let total_floats = plane_floats
            .checked_mul(color_buffers)
            .and_then(|v| v.checked_add(px_len.checked_mul(alpha_buffers)?))
            .ok_or(PlateError::DimensionOverflow)?;
        let layer_bytes = total_floats
            .checked_mul(std::mem::size_of::<f32>())
            .and_then(|b| {
                b.checked_add(entry_soft_mask.as_ref().map_or(0, StripSoftMask::byte_len))
            })
            .ok_or(PlateError::DimensionOverflow)?;
        if self.used_bytes.saturating_add(layer_bytes) > self.budget_bytes {
            return Err(PlateError::BudgetExceeded);
        }

        let mut accum_color = Vec::new();
        accum_color
            .try_reserve_exact(plane_floats)
            .map_err(|_| PlateError::AllocationFailed)?;
        accum_color.resize(plane_floats, 0.0);

        let mut group_alpha = Vec::new();
        group_alpha
            .try_reserve_exact(px_len)
            .map_err(|_| PlateError::AllocationFailed)?;
        group_alpha.resize(px_len, 0.0);

        let (init_color, init_alpha) = if isolated || px_len == 0 {
            (Vec::new(), Vec::new())
        } else {
            let mut ic = Vec::new();
            ic.try_reserve_exact(plane_floats)
                .map_err(|_| PlateError::AllocationFailed)?;
            ic.resize(plane_floats, 0.0);

            let mut ia = Vec::new();
            ia.try_reserve_exact(px_len)
                .map_err(|_| PlateError::AllocationFailed)?;
            ia.resize(px_len, 1.0);

            self.snapshot_backdrop(x0, y0, width, height, &mut ic, &mut ia)?;
            accum_color.copy_from_slice(&ic);
            (ic, ia)
        };

        self.used_bytes = self.used_bytes.saturating_add(layer_bytes);
        self.groups.push(PlateGroupLayer {
            x0,
            y0,
            width,
            height,
            isolated,
            knockout,
            alpha,
            blend,
            plane_count,
            init_color,
            init_alpha,
            accum_color,
            group_alpha,
            entry_soft_mask,
            byte_cost: layer_bytes,
        });
        Ok(())
    }

    /// Pop the innermost transparency group, composite it into its parent, and
    /// return the soft mask that was active before entering the group.
    #[allow(
        clippy::excessive_nesting,
        reason = "ISO 32000-1 §11.4 transparency group compositing and backdrop removal kernel"
    )]
    pub fn pop_group(&mut self, strip_start_row: u32) -> Result<Option<StripSoftMask>, PlateError> {
        let Some(layer) = self.groups.pop() else {
            return Ok(None);
        };
        self.used_bytes = self.used_bytes.saturating_sub(layer.byte_cost);
        let px_len = layer.pixel_len();
        if px_len == 0 || layer.alpha == 0 {
            return Ok(layer.entry_soft_mask);
        }

        let group_alpha_f = u16_to_f32(layer.alpha);
        let plane_count = layer.plane_count;
        let mut group_color = vec![0.0f32; plane_count];

        for ly in 0..layer.height as usize {
            let y_local = layer.y0 + ly as u32;
            let y_abs = strip_start_row + y_local;
            for lx in 0..layer.width as usize {
                let idx = ly * layer.width as usize + lx;
                let ag = layer.group_alpha[idx];
                if ag <= 1e-6 {
                    continue;
                }
                let x = layer.x0 + lx as u32;
                let mask_f = layer
                    .entry_soft_mask
                    .as_ref()
                    .map_or(1.0, |m| u16_to_f32(m.sample(x, y_abs)));
                let eff_alpha = (ag * group_alpha_f * mask_f).clamp(0.0, 1.0);
                if eff_alpha <= 0.0 {
                    continue;
                }

                if layer.isolated {
                    for (p, dst) in group_color.iter_mut().enumerate() {
                        *dst = (layer.accum_color[p * px_len + idx] / ag).clamp(0.0, 1.0);
                    }
                } else {
                    let a0 = layer.init_alpha[idx];
                    let k = a0 * (1.0 - ag) / ag;
                    for (p, dst) in group_color.iter_mut().enumerate() {
                        let ct = layer.accum_color[p * px_len + idx];
                        let c0 = layer.init_color[p * px_len + idx];
                        *dst = (ct + (ct - c0) * k).clamp(0.0, 1.0);
                    }
                }

                if let Some(parent) = self.groups.last_mut() {
                    self.src_scratch.clear();
                    self.src_scratch
                        .extend(group_color.iter().copied().map(Some));
                    parent.composite_pixel(
                        x,
                        y_local,
                        1.0,
                        eff_alpha,
                        &self.src_scratch,
                        layer.blend,
                    );
                } else {
                    self.composite_group_pixel_onto_root(
                        x,
                        y_local,
                        &group_color,
                        layer.blend,
                        f32_to_u16(eff_alpha),
                    )?;
                }
            }
        }
        Ok(layer.entry_soft_mask)
    }

    /// Paint a solid horizontal span `[x0, x1)` into either the active group
    /// layer or directly into the root `PlateStrip`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_solid_span(
        &mut self,
        y_local: u32,
        x0: u32,
        x1: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        blend: PlateBlendMode,
        shape: u16,
        opacity: u16,
    ) -> Result<(), PlateError> {
        if self.groups.is_empty() {
            let eff = mul_u16(shape, opacity);
            return self
                .root
                .paint_solid_span_blended(y_local, x0, x1, source, mode, blend, eff);
        }
        self.root.validate_source(source)?;
        if x0 == x1 || shape == 0 {
            return Ok(());
        }
        let device_cmyk = matches!(source, InkPaint::DeviceCmyk(_));
        self.src_scratch.clear();
        for plane in 0..self.root.plane_count {
            self.src_scratch
                .push(resolve_plane_update(source, device_cmyk, mode, plane).map(u16_to_f32));
        }
        let shape_f = u16_to_f32(shape);
        let opacity_f = u16_to_f32(opacity);
        if let Some(group) = self.groups.last_mut() {
            for x in x0..x1 {
                group.composite_pixel(x, y_local, shape_f, opacity_f, &self.src_scratch, blend);
            }
        }
        Ok(())
    }

    /// Paint a per-pixel coverage span starting at `x0` into either the active
    /// group layer or directly into the root `PlateStrip`.
    #[allow(clippy::too_many_arguments)]
    pub fn paint_coverage_span(
        &mut self,
        y_local: u32,
        x0: u32,
        source: InkPaint<'_>,
        mode: PaintMode,
        blend: PlateBlendMode,
        shape: &[u16],
        opacity: &[u16],
    ) -> Result<(), PlateError> {
        if shape.len() != opacity.len() {
            return Err(PlateError::InvalidCoordinate);
        }
        if self.groups.is_empty() {
            self.cov_scratch.clear();
            self.cov_scratch
                .extend(shape.iter().zip(opacity).map(|(&s, &o)| mul_u16(s, o)));
            return self.root.paint_coverage_span_blended(
                y_local,
                x0,
                source,
                mode,
                blend,
                &self.cov_scratch,
            );
        }
        self.root.validate_source(source)?;
        if shape.is_empty() {
            return Ok(());
        }
        let device_cmyk = matches!(source, InkPaint::DeviceCmyk(_));
        self.src_scratch.clear();
        for plane in 0..self.root.plane_count {
            self.src_scratch
                .push(resolve_plane_update(source, device_cmyk, mode, plane).map(u16_to_f32));
        }
        if let Some(group) = self.groups.last_mut() {
            for (offset, (&s, &o)) in shape.iter().zip(opacity).enumerate() {
                if s != 0 {
                    group.composite_pixel(
                        x0 + offset as u32,
                        y_local,
                        u16_to_f32(s),
                        u16_to_f32(o),
                        &self.src_scratch,
                        blend,
                    );
                }
            }
        }
        Ok(())
    }

    /// Paint a per-pixel multi-plane image span into either the active group
    /// layer or directly into the root `PlateStrip`.
    #[allow(
        clippy::too_many_arguments,
        clippy::excessive_nesting,
        reason = "group-aware multi-plane image span compositing numeric kernel"
    )]
    pub fn paint_image_span(
        &mut self,
        y_local: u32,
        x0: u32,
        planes: &[Option<&[u16]>],
        device_cmyk: bool,
        mode: PaintMode,
        blend: PlateBlendMode,
        shape: &[u16],
        opacity: &[u16],
    ) -> Result<(), PlateError> {
        if shape.len() != opacity.len() {
            return Err(PlateError::InvalidCoordinate);
        }
        if self.groups.is_empty() {
            self.cov_scratch.clear();
            self.cov_scratch
                .extend(shape.iter().zip(opacity).map(|(&s, &o)| mul_u16(s, o)));
            return self.root.paint_image_span_blended(
                y_local,
                x0,
                planes,
                device_cmyk,
                mode,
                blend,
                &self.cov_scratch,
            );
        }
        if planes.len() != self.root.plane_count {
            return Err(PlateError::NamedLengthMismatch);
        }
        for slice in planes.iter().flatten() {
            if slice.len() != shape.len() {
                return Err(PlateError::InvalidCoordinate);
            }
        }
        if let Some(group) = self.groups.last_mut() {
            for (offset, (&s, &o)) in shape.iter().zip(opacity).enumerate() {
                if s == 0 {
                    continue;
                }
                self.src_scratch.clear();
                for (plane, src_plane) in planes.iter().enumerate() {
                    let val = match src_plane {
                        Some(slice) => {
                            let sample = slice[offset];
                            if mode == PaintMode::Overprint1
                                && device_cmyk
                                && plane < PROCESS_PLANES
                                && sample == 0
                            {
                                None
                            } else {
                                Some(u16_to_f32(sample))
                            }
                        }
                        None if mode == PaintMode::Knockout => Some(0.0),
                        None => None,
                    };
                    self.src_scratch.push(val);
                }
                group.composite_pixel(
                    x0 + offset as u32,
                    y_local,
                    u16_to_f32(s),
                    u16_to_f32(o),
                    &self.src_scratch,
                    blend,
                );
            }
        }
        Ok(())
    }

    #[allow(
        clippy::excessive_nesting,
        reason = "transparency group backdrop copy loop across ink planes"
    )]
    fn snapshot_backdrop(
        &self,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
        init_color: &mut [f32],
        init_alpha: &mut [f32],
    ) -> Result<(), PlateError> {
        let px_len = width as usize * height as usize;
        let plane_count = self.root.plane_count;
        if let Some(parent) = self.groups.last() {
            for ly in 0..height as usize {
                let y = y0 + ly as u32;
                for lx in 0..width as usize {
                    let x = x0 + lx as u32;
                    let dst_idx = ly * width as usize + lx;
                    if x >= parent.x0
                        && y >= parent.y0
                        && x < parent.x0 + parent.width
                        && y < parent.y0 + parent.height
                    {
                        let plx = (x - parent.x0) as usize;
                        let ply = (y - parent.y0) as usize;
                        init_alpha[dst_idx] = parent.sample_total_alpha(plx, ply);
                        for p in 0..plane_count {
                            init_color[p * px_len + dst_idx] =
                                parent.sample_unpremultiplied(p, plx, ply);
                        }
                    } else {
                        init_alpha[dst_idx] = 0.0;
                    }
                }
            }
            return Ok(());
        }

        let plane_len = self.root.plane_len().ok_or(PlateError::DimensionOverflow)?;
        let row_len = self.root.row_len;
        for ly in 0..height as usize {
            let y = y0 as usize + ly;
            let root_row = y * row_len + x0 as usize;
            for p in 0..plane_count {
                let src = &self.root.data[p * plane_len + root_row..][..width as usize];
                let dst = &mut init_color[p * px_len + ly * width as usize..][..width as usize];
                for (out, &sample) in dst.iter_mut().zip(src) {
                    *out = u16_to_f32(sample);
                }
            }
        }
        Ok(())
    }

    fn composite_group_pixel_onto_root(
        &mut self,
        x: u32,
        y_local: u32,
        group_color: &[f32],
        blend: PlateBlendMode,
        coverage: u16,
    ) -> Result<(), PlateError> {
        let plane_len = self.root.plane_len().ok_or(PlateError::DimensionOverflow)?;
        let row_offset = y_local as usize * self.root.row_len + x as usize;
        if blend.is_non_separable() {
            let mut cb = [0.0f32; PROCESS_PLANES];
            let mut cs = [0.0f32; PROCESS_PLANES];
            for p in 0..PROCESS_PLANES {
                cb[p] = u16_to_f32(self.root.data[p * plane_len + row_offset]);
                cs[p] = group_color[p];
            }
            let blended = blend_non_separable_cmyk(blend, cb, cs);
            for (p, &b_val) in blended.iter().enumerate() {
                let idx = p * plane_len + row_offset;
                self.root.data[idx] = blend_u16(f32_to_u16(b_val), self.root.data[idx], coverage);
            }
            for (p, &src_f) in group_color.iter().enumerate().skip(PROCESS_PLANES) {
                let idx = p * plane_len + row_offset;
                self.root.data[idx] = blend_u16(f32_to_u16(src_f), self.root.data[idx], coverage);
            }
            return Ok(());
        }
        for (p, &src_f) in group_color.iter().enumerate() {
            let idx = p * plane_len + row_offset;
            let old = self.root.data[idx];
            let blended = if blend == PlateBlendMode::Normal {
                f32_to_u16(src_f)
            } else {
                f32_to_u16(blend_subtractive(blend, u16_to_f32(old), src_f))
            };
            self.root.data[idx] = blend_u16(blended, old, coverage);
        }
        Ok(())
    }
}
