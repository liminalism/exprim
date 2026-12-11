use super::{
    ColorManagementModule, Error, Intent, Options, Transform, backend, bpc, chad, channels, check,
    provenance,
};
use crate::cie::{IccD50, WhitePoint};
use crate::icc::{
    AffineMatrix, ClutView, Curve, DeviceTransform, LabEncoding, LutIntent, LutStage, LutTag,
    ParametricCurve, Precision, Profile, Signature,
    lut::{decode_pcs_xyz, encode_pcs_xyz},
};
use std::sync::Arc;

const CHUNK: usize = 64;
const EPS: f64 = 1e-12;
const DELTA: f64 = 6.0 / 29.0;
const EPSILON: f64 = 216.0 / 24389.0;
const KAPPA: f64 = 24389.0 / 27.0;
const INV_65535_F32: f32 = 1.0 / 65535.0;
const PCS_XYZ_DECODE_F32: f32 = 65535.0 / 32768.0;
const PCS_XYZ_ENCODE_F32: f32 = 32768.0 / 65535.0;
const V2_L_DECODE_F32: f32 = 100.0 * (65535.0 / 65280.0);
const V2_AB_DECODE_F32: f32 = 65535.0 / 256.0;
const V2_L_ENCODE_F32: f32 = (65280.0 / 65535.0) / 100.0;
const V2_AB_ENCODE_F32: f32 = 256.0 / 65535.0;

/// Pure-Rust, zero-unsafe, stage-compiled Color Management Module.
#[derive(Clone, Copy, Debug, Default)]
pub struct Native;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PcsRep {
    LabNorm(LabEncoding),
    Lab,
    XyzNorm,
    Xyz,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClutInterp {
    Linear1D,
    Tetrahedral3D,
    Trilinear3D,
    Cmyk1dC3dTetMYK,
    #[allow(dead_code)]
    Quadlinear4D,
}

#[derive(Clone, Debug, PartialEq)]
enum OwnedCurveKind {
    Identity,
    Gamma(f64),
    Sampled16 { raw: Vec<u16>, f32_vals: Vec<f32> },
    Sampled8 { raw: Vec<u8>, f32_vals: Vec<f32> },
    Parametric(ParametricCurve),
}

#[derive(Clone, Debug)]
struct OwnedCurve {
    kind: OwnedCurveKind,
    /// Pre-tabulated 65,536-entry inverse curve for branchless fast `f32` evaluation.
    inv_table_f32: Option<Arc<[f32; 65_536]>>,
}

impl OwnedCurve {
    fn from_icc(curve: &Curve<'_>) -> Self {
        let kind = match *curve {
            Curve::Identity => OwnedCurveKind::Identity,
            Curve::Gamma(g) => OwnedCurveKind::Gamma(g),
            Curve::Sampled16 { count, bytes } => {
                let mut raw = Vec::with_capacity(count);
                let mut f32_vals = Vec::with_capacity(count);
                for &pair in bytes.as_chunks::<2>().0.iter().take(count) {
                    let v = u16::from_be_bytes(pair);
                    raw.push(v);
                    f32_vals.push(f32::from(v) * INV_65535_F32);
                }
                OwnedCurveKind::Sampled16 { raw, f32_vals }
            }
            Curve::Sampled8 { bytes } => {
                let raw = bytes.to_vec();
                let f32_vals = raw.iter().map(|&b| f32::from(b) / 255.0).collect();
                OwnedCurveKind::Sampled8 { raw, f32_vals }
            }
            Curve::Parametric(p) => OwnedCurveKind::Parametric(p),
        };
        Self {
            kind,
            inv_table_f32: None,
        }
    }

    fn from_icc_inv(curve: &Curve<'_>, cached_table: Option<&Arc<[f32; 65_536]>>) -> Self {
        let mut owned = Self::from_icc(curve);
        if !owned.is_identity() {
            if let Some(shared) = cached_table {
                owned.inv_table_f32 = Some(Arc::clone(shared));
            } else {
                let vec = curve.tabulate_inv_u16();
                if let Ok(arr) = Box::<[f32; 65_536]>::try_from(vec.into_boxed_slice()) {
                    owned.inv_table_f32 = Some(Arc::from(arr));
                }
            }
        }
        owned
    }

    fn is_identity(&self) -> bool {
        match &self.kind {
            OwnedCurveKind::Identity => true,
            OwnedCurveKind::Gamma(g) => (g - 1.0).abs() <= EPS,
            OwnedCurveKind::Parametric(ParametricCurve::Type0 { g }) => (g - 1.0).abs() <= EPS,
            OwnedCurveKind::Sampled16 { raw, .. } => is_u16_identity_ramp(raw),
            OwnedCurveKind::Sampled8 { raw, .. } => {
                raw.len() == 256 && raw.iter().enumerate().all(|(i, &b)| usize::from(b) == i)
            }
            _ => false,
        }
    }

    fn eval_f64(&self, x: f64) -> f64 {
        let x = clamp_unit_f64(x);
        match &self.kind {
            OwnedCurveKind::Identity => x,
            OwnedCurveKind::Gamma(g) => {
                if !g.is_finite() || x <= 0.0 {
                    0.0
                } else if (*g - 1.0).abs() <= EPS {
                    x
                } else {
                    clamp_unit_f64(x.powf(*g))
                }
            }
            OwnedCurveKind::Sampled16 { raw, .. } => {
                eval_sampled_f64(raw.len(), x, |i| f64::from(raw[i]) / 65535.0)
            }
            OwnedCurveKind::Sampled8 { raw, .. } => {
                eval_sampled_f64(raw.len(), x, |i| f64::from(raw[i]) / 255.0)
            }
            OwnedCurveKind::Parametric(p) => p.eval(x),
        }
    }

    fn eval_inv_f64(&self, y: f64) -> f64 {
        let y = clamp_unit_f64(y);
        match &self.kind {
            OwnedCurveKind::Identity => y,
            OwnedCurveKind::Gamma(g) => {
                if !g.is_finite() || *g <= EPS {
                    0.0
                } else {
                    clamp_unit_f64(y.powf(1.0 / *g))
                }
            }
            OwnedCurveKind::Sampled16 { raw, .. } => {
                invert_sampled_f64(raw.len(), y, |i| f64::from(raw[i]) / 65535.0)
            }
            OwnedCurveKind::Sampled8 { raw, .. } => {
                invert_sampled_f64(raw.len(), y, |i| f64::from(raw[i]) / 255.0)
            }
            OwnedCurveKind::Parametric(p) => p.eval_inv(y),
        }
    }

    fn eval_chunk_f32(&self, active: &mut [[f32; 4]], ch: usize) {
        match &self.kind {
            OwnedCurveKind::Identity => {}
            OwnedCurveKind::Gamma(g) => eval_gamma_chunk_f32(active, ch, *g),
            OwnedCurveKind::Sampled16 { f32_vals, .. }
            | OwnedCurveKind::Sampled8 { f32_vals, .. } => {
                let count = f32_vals.len();
                if count == 0 {
                    for px in active.iter_mut() {
                        px[ch] = clamp_unit_f32(px[ch]);
                    }
                } else if count == 1 {
                    let v = clamp_unit_f32(f32_vals[0]);
                    for px in active.iter_mut() {
                        px[ch] = v;
                    }
                } else {
                    let max_idx = count - 1;
                    let scale = max_idx as f32;
                    for px in active.iter_mut() {
                        let scaled = clamp_unit_f32(px[ch]) * scale;
                        let lo = (scaled as usize).min(max_idx);
                        let hi = (lo + 1).min(max_idx);
                        let frac = scaled - lo as f32;
                        let s0 = f32_vals[lo];
                        let s1 = f32_vals[hi];
                        px[ch] = s0 + frac * (s1 - s0);
                    }
                }
            }
            OwnedCurveKind::Parametric(p) => {
                for px in active.iter_mut() {
                    px[ch] = p.eval(f64::from(clamp_unit_f32(px[ch]))) as f32;
                }
            }
        }
    }

    fn eval_inv_chunk_f32(&self, active: &mut [[f32; 4]], ch: usize) {
        if matches!(self.kind, OwnedCurveKind::Identity) {
            return;
        }
        let needs_toe_guard = matches!(
            self.kind,
            OwnedCurveKind::Gamma(_)
                | OwnedCurveKind::Parametric(
                    ParametricCurve::Type0 { .. }
                        | ParametricCurve::Type1 { .. }
                        | ParametricCurve::Type2 { .. }
                )
        );
        let Some(table) = &self.inv_table_f32 else {
            for px in active.iter_mut() {
                px[ch] = self.eval_inv_f64(f64::from(clamp_unit_f32(px[ch]))) as f32;
            }
            return;
        };
        if !needs_toe_guard {
            for px in active.iter_mut() {
                px[ch] = lookup_inv_table_f32(table, clamp_unit_f32(px[ch]));
            }
            return;
        }
        for px in active.iter_mut() {
            let y = clamp_unit_f32(px[ch]);
            px[ch] = if y < INV_65535_F32 {
                self.eval_inv_f64(f64::from(y)) as f32
            } else {
                lookup_inv_table_f32(table, y)
            };
        }
    }
}

#[inline]
fn eval_gamma_chunk_f32(active: &mut [[f32; 4]], ch: usize, g: f64) {
    if !g.is_finite() {
        for px in active.iter_mut() {
            px[ch] = 0.0;
        }
        return;
    }
    if (g - 1.0).abs() <= EPS {
        for px in active.iter_mut() {
            px[ch] = clamp_unit_f32(px[ch]);
        }
        return;
    }
    let g_f32 = g as f32;
    for px in active.iter_mut() {
        let x = clamp_unit_f32(px[ch]);
        px[ch] = if x <= 0.0 { 0.0 } else { x.powf(g_f32) };
    }
}

#[inline(always)]
fn lookup_inv_table_f32(table: &[f32; 65_536], y: f32) -> f32 {
    let scaled = y * 65535.0;
    let lo = (scaled as usize).min(65_535);
    let hi = (lo + 1).min(65_535);
    let frac = scaled - lo as f32;
    let s0 = table[lo];
    let s1 = table[hi];
    s0 + frac * (s1 - s0)
}

#[derive(Clone, Debug)]
enum ClutRaw {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl ClutRaw {
    #[inline]
    fn read_f64(&self, sample_idx: usize) -> f64 {
        match self {
            Self::U8(v) => f64::from(v.get(sample_idx).copied().unwrap_or(0)) / 255.0,
            Self::U16(v) => f64::from(v.get(sample_idx).copied().unwrap_or(0)) / 65535.0,
        }
    }
}

#[derive(Clone, Debug)]
struct ClutData {
    dims: [usize; 4],
    /// Vertex strides (for `[f32; 4]` SIMD table).
    vertex_strides: [usize; 4],
    /// Sample strides already multiplied by `out_channels` (for exact `f64` raw table).
    sample_strides: [usize; 4],
    in_channels: usize,
    out_channels: usize,
    interp: ClutInterp,
    /// Padded 4-lane `[f32; 4]` vertex array so 3- and 4-channel interpolation runs
    /// in a single 128-bit SIMD register with one index lookup per vertex.
    vertices_f32: Vec<[f32; 4]>,
    raw: ClutRaw,
}

impl ClutData {
    fn from_view(view: &ClutView<'_>, interp: ClutInterp) -> Result<Self, Error> {
        let in_channels = view.in_channels();
        let out_channels = view.out_channels();
        if !(1..=4).contains(&in_channels) || !(1..=4).contains(&out_channels) {
            return Err(Error::Unsupported(format!(
                "CLUT channel count {in_channels}->{out_channels}"
            )));
        }
        let mut dims = [1usize; 4];
        let mut vertex_strides = [0usize; 4];
        let mut sample_strides = [0usize; 4];
        for i in 0..in_channels {
            dims[i] = usize::from(view.dims()[i]);
            vertex_strides[i] = view.strides()[i];
            sample_strides[i] = view.strides()[i]
                .checked_mul(out_channels)
                .ok_or_else(|| Error::Backend("CLUT stride overflow".into()))?;
        }
        let vertex_count = view.vertex_count();
        let total_samples = vertex_count
            .checked_mul(out_channels)
            .ok_or_else(|| Error::Backend("CLUT sample count overflow".into()))?;
        let values_f32 = view.unpack_f32();
        if values_f32.len() != total_samples {
            return Err(Error::Backend("CLUT unpacked length mismatch".into()));
        }
        let mut vertices_f32 = Vec::with_capacity(vertex_count);
        for chunk in values_f32.chunks_exact(out_channels) {
            let mut v = [0.0f32; 4];
            v[..out_channels].copy_from_slice(chunk);
            vertices_f32.push(v);
        }
        let raw = match view.precision() {
            Precision::U8 => ClutRaw::U8(
                view.raw_bytes()
                    .iter()
                    .copied()
                    .take(total_samples)
                    .collect(),
            ),
            Precision::U16 => ClutRaw::U16(
                view.raw_bytes()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(total_samples)
                    .map(|&p| u16::from_be_bytes(p))
                    .collect(),
            ),
        };
        Ok(Self {
            dims,
            vertex_strides,
            sample_strides,
            in_channels,
            out_channels,
            interp,
            vertices_f32,
            raw,
        })
    }

    fn eval_f64(&self, input: &[f64], output: &mut [f64]) {
        match self.interp {
            ClutInterp::Linear1D => self.eval_1d_f64(input[0], output),
            ClutInterp::Trilinear3D => self.eval_trilinear_3d_f64(input, output),
            ClutInterp::Tetrahedral3D => self.eval_tetrahedral_3d_f64(input, output),
            ClutInterp::Cmyk1dC3dTetMYK => self.eval_cmyk_1dc_3dtet_f64(input, output),
            ClutInterp::Quadlinear4D => self.eval_quadlinear_4d_f64(input, output),
        }
    }

    fn eval_1d_f64(&self, x: f64, output: &mut [f64]) {
        let d0 = self.dims[0];
        let s0 = self.sample_strides[0];
        let scaled = clamp_unit_f64(x) * (d0 - 1) as f64;
        let ix = (scaled.floor() as usize).min(d0 - 1);
        let dx = if ix + 1 < d0 { s0 } else { 0 };
        let fx = scaled - ix as f64;
        let base = ix * s0;
        for (ch, slot) in output.iter_mut().take(self.out_channels).enumerate() {
            let v0 = self.raw.read_f64(base + ch);
            let v1 = self.raw.read_f64(base + dx + ch);
            *slot = v0 + fx * (v1 - v0);
        }
    }

    fn eval_trilinear_3d_f64(&self, input: &[f64], output: &mut [f64]) {
        let (d0, d1, d2) = (self.dims[0], self.dims[1], self.dims[2]);
        let (s0, s1, s2) = (
            self.sample_strides[0],
            self.sample_strides[1],
            self.sample_strides[2],
        );
        let sx = clamp_unit_f64(input[0]) * (d0 - 1) as f64;
        let sy = clamp_unit_f64(input[1]) * (d1 - 1) as f64;
        let sz = clamp_unit_f64(input[2]) * (d2 - 1) as f64;

        let ix = (sx.floor() as usize).min(d0 - 1);
        let iy = (sy.floor() as usize).min(d1 - 1);
        let iz = (sz.floor() as usize).min(d2 - 1);

        let fx = sx - ix as f64;
        let fy = sy - iy as f64;
        let fz = sz - iz as f64;

        let dx = if ix + 1 < d0 { s0 } else { 0 };
        let dy = if iy + 1 < d1 { s1 } else { 0 };
        let dz = if iz + 1 < d2 { s2 } else { 0 };

        let base = ix * s0 + iy * s1 + iz * s2;
        for (ch, slot) in output.iter_mut().take(self.out_channels).enumerate() {
            let b = base + ch;
            let c000 = self.raw.read_f64(b);
            let c001 = self.raw.read_f64(b + dz);
            let c010 = self.raw.read_f64(b + dy);
            let c011 = self.raw.read_f64(b + dy + dz);
            let c100 = self.raw.read_f64(b + dx);
            let c101 = self.raw.read_f64(b + dx + dz);
            let c110 = self.raw.read_f64(b + dx + dy);
            let c111 = self.raw.read_f64(b + dx + dy + dz);

            let c00 = c000 + fz * (c001 - c000);
            let c01 = c010 + fz * (c011 - c010);
            let c10 = c100 + fz * (c101 - c100);
            let c11 = c110 + fz * (c111 - c110);

            let c0 = c00 + fy * (c01 - c00);
            let c1 = c10 + fy * (c11 - c10);
            *slot = c0 + fx * (c1 - c0);
        }
    }

    fn eval_tetrahedral_3d_f64(&self, input: &[f64], output: &mut [f64]) {
        let (d0, d1, d2) = (self.dims[0], self.dims[1], self.dims[2]);
        let (s0, s1, s2) = (
            self.sample_strides[0],
            self.sample_strides[1],
            self.sample_strides[2],
        );
        let sx = clamp_unit_f64(input[0]) * (d0 - 1) as f64;
        let sy = clamp_unit_f64(input[1]) * (d1 - 1) as f64;
        let sz = clamp_unit_f64(input[2]) * (d2 - 1) as f64;

        let ix = (sx.floor() as usize).min(d0 - 1);
        let iy = (sy.floor() as usize).min(d1 - 1);
        let iz = (sz.floor() as usize).min(d2 - 1);

        let fx = sx - ix as f64;
        let fy = sy - iy as f64;
        let fz = sz - iz as f64;

        let dx = if ix + 1 < d0 { s0 } else { 0 };
        let dy = if iy + 1 < d1 { s1 } else { 0 };
        let dz = if iz + 1 < d2 { s2 } else { 0 };

        let base = ix * s0 + iy * s1 + iz * s2;
        let (off1, off2, w1, w2, w3) = tet_simplex_f64(fx, fy, fz, dx, dy, dz);
        let off3 = dx + dy + dz;
        for (ch, slot) in output.iter_mut().take(self.out_channels).enumerate() {
            let b = base + ch;
            let c0 = self.raw.read_f64(b);
            let c1 = self.raw.read_f64(b + off1);
            let c2 = self.raw.read_f64(b + off2);
            let c3 = self.raw.read_f64(b + off3);
            *slot = c0 + w1 * (c1 - c0) + w2 * (c2 - c1) + w3 * (c3 - c2);
        }
    }

    fn eval_cmyk_1dc_3dtet_f64(&self, input: &[f64], output: &mut [f64]) {
        let (d0, d1, d2, d3) = (self.dims[0], self.dims[1], self.dims[2], self.dims[3]);
        let (s0, s1, s2, s3) = (
            self.sample_strides[0],
            self.sample_strides[1],
            self.sample_strides[2],
            self.sample_strides[3],
        );
        let sc = clamp_unit_f64(input[0]) * (d0 - 1) as f64;
        let sm = clamp_unit_f64(input[1]) * (d1 - 1) as f64;
        let sy = clamp_unit_f64(input[2]) * (d2 - 1) as f64;
        let sk = clamp_unit_f64(input[3]) * (d3 - 1) as f64;

        let ic = (sc.floor() as usize).min(d0 - 1);
        let im = (sm.floor() as usize).min(d1 - 1);
        let iy = (sy.floor() as usize).min(d2 - 1);
        let ik = (sk.floor() as usize).min(d3 - 1);

        let fc = sc - ic as f64;
        let fm = sm - im as f64;
        let fy = sy - iy as f64;
        let fk = sk - ik as f64;

        let dc = if ic + 1 < d0 { s0 } else { 0 };
        let dm = if im + 1 < d1 { s1 } else { 0 };
        let dy = if iy + 1 < d2 { s2 } else { 0 };
        let dk = if ik + 1 < d3 { s3 } else { 0 };

        let base0 = ic * s0 + im * s1 + iy * s2 + ik * s3;
        let base1 = base0 + dc;
        let (off1, off2, w1, w2, w3) = tet_simplex_f64(fm, fy, fk, dm, dy, dk);
        let off3 = dm + dy + dk;

        for (ch, slot) in output.iter_mut().take(self.out_channels).enumerate() {
            let b0 = base0 + ch;
            let a0 = self.raw.read_f64(b0);
            let a1 = self.raw.read_f64(b0 + off1);
            let a2 = self.raw.read_f64(b0 + off2);
            let a3 = self.raw.read_f64(b0 + off3);
            let v0 = a0 + w1 * (a1 - a0) + w2 * (a2 - a1) + w3 * (a3 - a2);

            let b1 = base1 + ch;
            let q0 = self.raw.read_f64(b1);
            let q1 = self.raw.read_f64(b1 + off1);
            let q2 = self.raw.read_f64(b1 + off2);
            let q3 = self.raw.read_f64(b1 + off3);
            let v1 = q0 + w1 * (q1 - q0) + w2 * (q2 - q1) + w3 * (q3 - q2);

            *slot = v0 + fc * (v1 - v0);
        }
    }

    fn eval_quadlinear_4d_f64(&self, input: &[f64], output: &mut [f64]) {
        let (d0, d1, d2, d3) = (self.dims[0], self.dims[1], self.dims[2], self.dims[3]);
        let (s0, s1, s2, s3) = (
            self.sample_strides[0],
            self.sample_strides[1],
            self.sample_strides[2],
            self.sample_strides[3],
        );
        let sc = clamp_unit_f64(input[0]) * (d0 - 1) as f64;
        let sm = clamp_unit_f64(input[1]) * (d1 - 1) as f64;
        let sy = clamp_unit_f64(input[2]) * (d2 - 1) as f64;
        let sk = clamp_unit_f64(input[3]) * (d3 - 1) as f64;

        let ic = (sc.floor() as usize).min(d0 - 1);
        let im = (sm.floor() as usize).min(d1 - 1);
        let iy = (sy.floor() as usize).min(d2 - 1);
        let ik = (sk.floor() as usize).min(d3 - 1);

        let fc = sc - ic as f64;
        let fm = sm - im as f64;
        let fy = sy - iy as f64;
        let fk = sk - ik as f64;

        let dc = if ic + 1 < d0 { s0 } else { 0 };
        let dm = if im + 1 < d1 { s1 } else { 0 };
        let dy = if iy + 1 < d2 { s2 } else { 0 };
        let dk = if ik + 1 < d3 { s3 } else { 0 };

        let base = ic * s0 + im * s1 + iy * s2 + ik * s3;
        for (ch, slot) in output.iter_mut().take(self.out_channels).enumerate() {
            let mut slice_vals = [0.0; 2];
            for (ci, slice_slot) in slice_vals.iter_mut().enumerate() {
                let b = base + if ci == 1 { dc } else { 0 } + ch;
                let c000 = self.raw.read_f64(b);
                let c001 = self.raw.read_f64(b + dk);
                let c010 = self.raw.read_f64(b + dy);
                let c011 = self.raw.read_f64(b + dy + dk);
                let c100 = self.raw.read_f64(b + dm);
                let c101 = self.raw.read_f64(b + dm + dk);
                let c110 = self.raw.read_f64(b + dm + dy);
                let c111 = self.raw.read_f64(b + dm + dy + dk);

                let c00 = c000 + fk * (c001 - c000);
                let c01 = c010 + fk * (c011 - c010);
                let c10 = c100 + fk * (c101 - c100);
                let c11 = c110 + fk * (c111 - c110);

                let c0 = c00 + fy * (c01 - c00);
                let c1 = c10 + fy * (c11 - c10);
                *slice_slot = c0 + fm * (c1 - c0);
            }
            *slot = slice_vals[0] + fc * (slice_vals[1] - slice_vals[0]);
        }
    }

    fn eval_chunk_f32(&self, buf: &mut [[f32; 4]]) {
        match self.interp {
            ClutInterp::Linear1D => self.eval_1d_chunk_f32(buf),
            ClutInterp::Trilinear3D => self.eval_trilinear_3d_chunk_f32(buf),
            ClutInterp::Tetrahedral3D => self.eval_tetrahedral_3d_chunk_f32(buf),
            ClutInterp::Cmyk1dC3dTetMYK => self.eval_cmyk_1dc_3dtet_chunk_f32(buf),
            ClutInterp::Quadlinear4D => {
                let out_ch = self.out_channels;
                for px in buf.iter_mut() {
                    let inp = [
                        f64::from(px[0]),
                        f64::from(px[1]),
                        f64::from(px[2]),
                        f64::from(px[3]),
                    ];
                    let mut out = [0.0f64; 4];
                    self.eval_quadlinear_4d_f64(&inp, &mut out[..out_ch]);
                    for c in 0..out_ch {
                        px[c] = out[c] as f32;
                    }
                }
            }
        }
    }

    fn eval_1d_chunk_f32(&self, buf: &mut [[f32; 4]]) {
        let d0 = self.dims[0];
        let max0 = d0 - 1;
        let scale0 = max0 as f32;
        let s0 = self.vertex_strides[0];
        let table = &self.vertices_f32;
        for px in buf.iter_mut() {
            let sx = clamp_unit_f32(px[0]) * scale0;
            let ix = (sx as usize).min(max0);
            let dx = if ix < max0 { s0 } else { 0 };
            let fx = sx - ix as f32;
            let base = ix * s0;
            let p0 = table[base];
            let p1 = table[base + dx];
            *px = [
                p0[0] + fx * (p1[0] - p0[0]),
                p0[1] + fx * (p1[1] - p0[1]),
                p0[2] + fx * (p1[2] - p0[2]),
                p0[3] + fx * (p1[3] - p0[3]),
            ];
        }
    }

    fn eval_trilinear_3d_chunk_f32(&self, buf: &mut [[f32; 4]]) {
        let (d0, d1, d2) = (self.dims[0], self.dims[1], self.dims[2]);
        let (m0, m1, m2) = (d0 - 1, d1 - 1, d2 - 1);
        let (sc0, sc1, sc2) = (m0 as f32, m1 as f32, m2 as f32);
        let (s0, s1, s2) = (
            self.vertex_strides[0],
            self.vertex_strides[1],
            self.vertex_strides[2],
        );
        let table = &self.vertices_f32;
        let max_idx = m0 * s0 + m1 * s1 + m2 * s2;
        if max_idx >= table.len() {
            return;
        }
        for px in buf.iter_mut() {
            let sx = clamp_unit_f32(px[0]) * sc0;
            let sy = clamp_unit_f32(px[1]) * sc1;
            let sz = clamp_unit_f32(px[2]) * sc2;

            let ix = (sx as usize).min(m0);
            let iy = (sy as usize).min(m1);
            let iz = (sz as usize).min(m2);

            let fx = sx - ix as f32;
            let fy = sy - iy as f32;
            let fz = sz - iz as f32;

            let dx = if ix < m0 { s0 } else { 0 };
            let dy = if iy < m1 { s1 } else { 0 };
            let dz = if iz < m2 { s2 } else { 0 };

            let base = ix * s0 + iy * s1 + iz * s2;
            let p000 = table[base];
            let p001 = table[base + dz];
            let p010 = table[base + dy];
            let p011 = table[base + dy + dz];
            let p100 = table[base + dx];
            let p101 = table[base + dx + dz];
            let p110 = table[base + dx + dy];
            let p111 = table[base + dx + dy + dz];

            let c00 = lerp4(p000, p001, fz);
            let c01 = lerp4(p010, p011, fz);
            let c10 = lerp4(p100, p101, fz);
            let c11 = lerp4(p110, p111, fz);
            let c0 = lerp4(c00, c01, fy);
            let c1 = lerp4(c10, c11, fy);
            *px = lerp4(c0, c1, fx);
        }
    }

    fn eval_tetrahedral_3d_chunk_f32(&self, buf: &mut [[f32; 4]]) {
        let (d0, d1, d2) = (self.dims[0], self.dims[1], self.dims[2]);
        let (m0, m1, m2) = (d0 - 1, d1 - 1, d2 - 1);
        let (sc0, sc1, sc2) = (m0 as f32, m1 as f32, m2 as f32);
        let (s0, s1, s2) = (
            self.vertex_strides[0],
            self.vertex_strides[1],
            self.vertex_strides[2],
        );
        let table = &self.vertices_f32;
        let max_idx = m0 * s0 + m1 * s1 + m2 * s2;
        if max_idx >= table.len() {
            return;
        }
        for px in buf.iter_mut() {
            let sx = clamp_unit_f32(px[0]) * sc0;
            let sy = clamp_unit_f32(px[1]) * sc1;
            let sz = clamp_unit_f32(px[2]) * sc2;

            let ix = (sx as usize).min(m0);
            let iy = (sy as usize).min(m1);
            let iz = (sz as usize).min(m2);

            let fx = sx - ix as f32;
            let fy = sy - iy as f32;
            let fz = sz - iz as f32;

            let dx = if ix < m0 { s0 } else { 0 };
            let dy = if iy < m1 { s1 } else { 0 };
            let dz = if iz < m2 { s2 } else { 0 };

            let base = ix * s0 + iy * s1 + iz * s2;
            let (off1, off2, w1, w2, w3) = tet_simplex_f32(fx, fy, fz, dx, dy, dz);
            let off3 = dx + dy + dz;
            *px = tet_combine4(
                table[base],
                table[base + off1],
                table[base + off2],
                table[base + off3],
                w1,
                w2,
                w3,
            );
        }
    }

    fn eval_cmyk_1dc_3dtet_chunk_f32(&self, buf: &mut [[f32; 4]]) {
        let (d0, d1, d2, d3) = (self.dims[0], self.dims[1], self.dims[2], self.dims[3]);
        let (m0, m1, m2, m3) = (d0 - 1, d1 - 1, d2 - 1, d3 - 1);
        let (sc0, sc1, sc2, sc3) = (m0 as f32, m1 as f32, m2 as f32, m3 as f32);
        let (s0, s1, s2, s3) = (
            self.vertex_strides[0],
            self.vertex_strides[1],
            self.vertex_strides[2],
            self.vertex_strides[3],
        );
        let table = &self.vertices_f32;
        let max_idx = m0 * s0 + m1 * s1 + m2 * s2 + m3 * s3;
        if max_idx >= table.len() {
            return;
        }
        for px in buf.iter_mut() {
            let sc = clamp_unit_f32(px[0]) * sc0;
            let sm = clamp_unit_f32(px[1]) * sc1;
            let sy = clamp_unit_f32(px[2]) * sc2;
            let sk = clamp_unit_f32(px[3]) * sc3;

            let ic = (sc as usize).min(m0);
            let im = (sm as usize).min(m1);
            let iy = (sy as usize).min(m2);
            let ik = (sk as usize).min(m3);

            let fc = sc - ic as f32;
            let fm = sm - im as f32;
            let fy = sy - iy as f32;
            let fk = sk - ik as f32;

            let dc = if ic < m0 { s0 } else { 0 };
            let dm = if im < m1 { s1 } else { 0 };
            let dy = if iy < m2 { s2 } else { 0 };
            let dk = if ik < m3 { s3 } else { 0 };

            let base0 = ic * s0 + im * s1 + iy * s2 + ik * s3;
            let base1 = base0 + dc;
            let (off1, off2, w1, w2, w3) = tet_simplex_f32(fm, fy, fk, dm, dy, dk);
            let off3 = dm + dy + dk;

            let v0 = tet_combine4(
                table[base0],
                table[base0 + off1],
                table[base0 + off2],
                table[base0 + off3],
                w1,
                w2,
                w3,
            );
            let v1 = tet_combine4(
                table[base1],
                table[base1 + off1],
                table[base1 + off2],
                table[base1 + off3],
                w1,
                w2,
                w3,
            );
            *px = lerp4(v0, v1, fc);
        }
    }
}

#[inline(always)]
fn lerp4(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
    [
        a[0] + t * (b[0] - a[0]),
        a[1] + t * (b[1] - a[1]),
        a[2] + t * (b[2] - a[2]),
        a[3] + t * (b[3] - a[3]),
    ]
}

#[inline(always)]
fn tet_combine4(
    p0: [f32; 4],
    p1: [f32; 4],
    p2: [f32; 4],
    p3: [f32; 4],
    w1: f32,
    w2: f32,
    w3: f32,
) -> [f32; 4] {
    [
        p0[0] + w1 * (p1[0] - p0[0]) + w2 * (p2[0] - p1[0]) + w3 * (p3[0] - p2[0]),
        p0[1] + w1 * (p1[1] - p0[1]) + w2 * (p2[1] - p1[1]) + w3 * (p3[1] - p2[1]),
        p0[2] + w1 * (p1[2] - p0[2]) + w2 * (p2[2] - p1[2]) + w3 * (p3[2] - p2[2]),
        p0[3] + w1 * (p1[3] - p0[3]) + w2 * (p2[3] - p1[3]) + w3 * (p3[3] - p2[3]),
    ]
}

#[inline]
fn tet_simplex_f64(
    fx: f64,
    fy: f64,
    fz: f64,
    dx: usize,
    dy: usize,
    dz: usize,
) -> (usize, usize, f64, f64, f64) {
    if fx >= fy {
        if fy >= fz {
            (dx, dx + dy, fx, fy, fz)
        } else if fx >= fz {
            (dx, dx + dz, fx, fz, fy)
        } else {
            (dz, dx + dz, fz, fx, fy)
        }
    } else if fx >= fz {
        (dy, dx + dy, fy, fx, fz)
    } else if fy >= fz {
        (dy, dy + dz, fy, fz, fx)
    } else {
        (dz, dy + dz, fz, fy, fx)
    }
}

#[inline]
fn tet_simplex_f32(
    fx: f32,
    fy: f32,
    fz: f32,
    dx: usize,
    dy: usize,
    dz: usize,
) -> (usize, usize, f32, f32, f32) {
    if fx >= fy {
        if fy >= fz {
            (dx, dx + dy, fx, fy, fz)
        } else if fx >= fz {
            (dx, dx + dz, fx, fz, fy)
        } else {
            (dz, dx + dz, fz, fx, fy)
        }
    } else if fx >= fz {
        (dy, dx + dy, fy, fx, fz)
    } else if fy >= fz {
        (dy, dy + dz, fy, fz, fx)
    } else {
        (dz, dy + dz, fz, fy, fx)
    }
}

#[derive(Clone, Debug)]
enum Stage {
    /// Leading u16-indexed curve stage, pre-tabulated in f64 into 65,536-entry f32 tables.
    InputLutU16 {
        tables: Vec<Arc<[f32; 65_536]>>,
        f64_curves: Vec<OwnedCurve>,
    },
    /// General per-channel forward 1D curves.
    Curves(Vec<OwnedCurve>),
    /// General per-channel inverse 1D curves (MatrixTrc / GrayTrc destinations).
    InvCurves(Vec<OwnedCurve>),
    /// Fused 3x3 linear + 3x1 offset affine stage.
    Affine3x4 {
        linear: [[f64; 3]; 3],
        offset: [f64; 3],
        linear_f32: [[f32; 3]; 3],
        offset_f32: [f32; 3],
    },
    /// Contiguous N-dimensional CLUT with explicit interpolation mode.
    Clut(ClutData),
    /// PCS encoding and space conversions.
    LabNormToLab(LabEncoding),
    LabToLabNorm(LabEncoding),
    PcsXyzNormToXyz,
    XyzToPcsXyzNorm,
    LabToXyzD50,
    XyzD50ToLab,
    XyzD50ToLabNorm(LabEncoding),
    LabNormToXyzD50(LabEncoding),
    GrayYToXyzD50,
    XyzD50ToGrayY,
    GrayYToLabD50,
    LabD50ToGrayY,
    /// Clamp active channels to [0.0, 1.0].
    ClampUnit(usize),
}

impl Stage {
    fn affine(mat: AffineMatrix) -> Self {
        let linear_f32 = std::array::from_fn(|r| std::array::from_fn(|c| mat.linear[r][c] as f32));
        let offset_f32 = std::array::from_fn(|i| mat.offset[i] as f32);
        Self::Affine3x4 {
            linear: mat.linear,
            offset: mat.offset,
            linear_f32,
            offset_f32,
        }
    }
}

/// Immutable, `Send + Sync`, stage-compiled pure-Rust color transform pipeline.
#[derive(Clone, Debug)]
pub(crate) struct Pipeline {
    stages: Vec<Stage>,
    in_channels: usize,
    out_channels: usize,
}

impl Pipeline {
    pub(crate) fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub(crate) fn out_channels(&self) -> usize {
        self.out_channels
    }

    /// Exact scalar `f64` evaluation used for ISO 18619 BPC black-point probing and tests.
    pub(crate) fn eval_f64(&self, input: &[f64], output: &mut [f64]) {
        let mut cur = [0.0f64; 4];
        let mut next = [0.0f64; 4];
        for (dst, &src) in cur.iter_mut().zip(input.iter().take(self.in_channels)) {
            *dst = src;
        }
        for stage in &self.stages {
            match stage {
                Stage::InputLutU16 { f64_curves, .. } | Stage::Curves(f64_curves) => {
                    for (ch, curve) in f64_curves.iter().enumerate() {
                        cur[ch] = curve.eval_f64(cur[ch]);
                    }
                }
                Stage::InvCurves(curves) => {
                    for (ch, curve) in curves.iter().enumerate() {
                        cur[ch] = curve.eval_inv_f64(cur[ch]);
                    }
                }
                Stage::Affine3x4 { linear, offset, .. } => {
                    let [x, y, z] = [cur[0], cur[1], cur[2]];
                    cur[0] = clean_finite_f64(
                        linear[0][0] * x + linear[0][1] * y + linear[0][2] * z + offset[0],
                    );
                    cur[1] = clean_finite_f64(
                        linear[1][0] * x + linear[1][1] * y + linear[1][2] * z + offset[1],
                    );
                    cur[2] = clean_finite_f64(
                        linear[2][0] * x + linear[2][1] * y + linear[2][2] * z + offset[2],
                    );
                }
                Stage::Clut(clut) => {
                    clut.eval_f64(&cur[..clut.in_channels], &mut next[..clut.out_channels]);
                    cur[..clut.out_channels].copy_from_slice(&next[..clut.out_channels]);
                }
                Stage::LabNormToLab(enc) => {
                    let lab = enc.decode_norm([cur[0], cur[1], cur[2]]);
                    cur[0] = lab[0];
                    cur[1] = lab[1];
                    cur[2] = lab[2];
                }
                Stage::LabToLabNorm(enc) => {
                    let norm = enc.encode_norm([cur[0], cur[1], cur[2]]);
                    cur[0] = norm[0];
                    cur[1] = norm[1];
                    cur[2] = norm[2];
                }
                Stage::PcsXyzNormToXyz => {
                    let xyz = decode_pcs_xyz([cur[0], cur[1], cur[2]]);
                    cur[0] = xyz[0];
                    cur[1] = xyz[1];
                    cur[2] = xyz[2];
                }
                Stage::XyzToPcsXyzNorm => {
                    let norm = encode_pcs_xyz([cur[0], cur[1], cur[2]]);
                    cur[0] = norm[0];
                    cur[1] = norm[1];
                    cur[2] = norm[2];
                }
                Stage::LabToXyzD50 => {
                    let xyz = lab_to_xyz_d50_f64([cur[0], cur[1], cur[2]]);
                    cur[0] = xyz[0];
                    cur[1] = xyz[1];
                    cur[2] = xyz[2];
                }
                Stage::XyzD50ToLab => {
                    let lab = xyz_d50_to_lab_f64([cur[0], cur[1], cur[2]]);
                    cur[0] = lab[0];
                    cur[1] = lab[1];
                    cur[2] = lab[2];
                }
                Stage::XyzD50ToLabNorm(enc) => {
                    let lab = xyz_d50_to_lab_f64([cur[0], cur[1], cur[2]]);
                    let norm = enc.encode_norm(lab);
                    cur[0] = norm[0];
                    cur[1] = norm[1];
                    cur[2] = norm[2];
                }
                Stage::LabNormToXyzD50(enc) => {
                    let lab = enc.decode_norm([cur[0], cur[1], cur[2]]);
                    let xyz = lab_to_xyz_d50_f64(lab);
                    cur[0] = xyz[0];
                    cur[1] = xyz[1];
                    cur[2] = xyz[2];
                }
                Stage::GrayYToXyzD50 => {
                    let y = clamp_unit_f64(cur[0]);
                    let d50 = IccD50::XYZ;
                    cur[0] = y * d50[0];
                    cur[1] = y * d50[1];
                    cur[2] = y * d50[2];
                }
                Stage::XyzD50ToGrayY => {
                    cur[0] = clamp_unit_f64(cur[1]);
                }
                Stage::GrayYToLabD50 => {
                    let y = clamp_unit_f64(cur[0]);
                    cur[0] = 116.0 * lab_f_f64(y) - 16.0;
                    cur[1] = 0.0;
                    cur[2] = 0.0;
                }
                Stage::LabD50ToGrayY => {
                    let fy = (cur[0] + 16.0) / 116.0;
                    cur[0] = clamp_unit_f64(lab_f_inv_f64(fy));
                }
                Stage::ClampUnit(ch) => {
                    for slot in cur.iter_mut().take(*ch) {
                        *slot = clamp_unit_f64(*slot);
                    }
                }
            }
        }
        for (dst, &val) in output.iter_mut().zip(cur.iter().take(self.out_channels)) {
            *dst = val;
        }
    }

    /// Chunked `f32` strip executor (`CHUNK = 64`).
    pub(crate) fn apply_u16(&self, src: &[u16], dst: &mut [u16]) {
        let in_ch = self.in_channels;
        let out_ch = self.out_channels;
        let pixels = src.len() / in_ch;
        let mut buf = [[0.0f32; 4]; CHUNK];

        let leading_lut = match self.stages.first() {
            Some(Stage::InputLutU16 { tables, .. }) => Some(tables.as_slice()),
            _ => None,
        };
        let rest_stages = if leading_lut.is_some() {
            &self.stages[1..]
        } else {
            &self.stages[..]
        };
        // `store_chunk_u16` already clamps each channel to [0, 1].
        let exec_stages = match rest_stages.last() {
            Some(Stage::ClampUnit(_)) => &rest_stages[..rest_stages.len() - 1],
            _ => rest_stages,
        };

        let mut offset = 0usize;
        while offset < pixels {
            let count = (pixels - offset).min(CHUNK);
            let active = &mut buf[..count];
            let src_slice = &src[offset * in_ch..(offset + count) * in_ch];

            load_chunk_u16(src_slice, active, in_ch, leading_lut);
            run_stages_chunk_f32(exec_stages, active);

            let dst_slice = &mut dst[offset * out_ch..(offset + count) * out_ch];
            store_chunk_u16(active, dst_slice, out_ch);
            offset += count;
        }
    }

    /// In-place 4-channel chunked strip executor for `CmykDeviceLink`.
    pub(crate) fn apply_in_place_u16_4(&self, strip: &mut [[u16; 4]]) {
        let mut buf = [[0.0f32; 4]; CHUNK];
        let leading_lut = match self.stages.first() {
            Some(Stage::InputLutU16 { tables, .. }) => Some(tables.as_slice()),
            _ => None,
        };
        let rest_stages = if leading_lut.is_some() {
            &self.stages[1..]
        } else {
            &self.stages[..]
        };

        for chunk in strip.chunks_mut(CHUNK) {
            let count = chunk.len();
            let active = &mut buf[..count];
            if let Some(tables) = leading_lut {
                let (t0, t1, t2, t3) = (&tables[0], &tables[1], &tables[2], &tables[3]);
                for (dst_px, src_px) in active.iter_mut().zip(chunk.iter()) {
                    dst_px[0] = t0[usize::from(src_px[0])];
                    dst_px[1] = t1[usize::from(src_px[1])];
                    dst_px[2] = t2[usize::from(src_px[2])];
                    dst_px[3] = t3[usize::from(src_px[3])];
                }
            } else {
                for (dst_px, src_px) in active.iter_mut().zip(chunk.iter()) {
                    dst_px[0] = f32::from(src_px[0]) * INV_65535_F32;
                    dst_px[1] = f32::from(src_px[1]) * INV_65535_F32;
                    dst_px[2] = f32::from(src_px[2]) * INV_65535_F32;
                    dst_px[3] = f32::from(src_px[3]) * INV_65535_F32;
                }
            }
            run_stages_chunk_f32(rest_stages, active);
            for (src_px, dst_px) in active.iter().zip(chunk.iter_mut()) {
                dst_px[0] = quantize_u16(src_px[0]);
                dst_px[1] = quantize_u16(src_px[1]);
                dst_px[2] = quantize_u16(src_px[2]);
                dst_px[3] = quantize_u16(src_px[3]);
            }
        }
    }
}

fn load_chunk_u16(
    src: &[u16],
    active: &mut [[f32; 4]],
    in_ch: usize,
    leading_lut: Option<&[Arc<[f32; 65_536]>]>,
) {
    match (in_ch, leading_lut) {
        (3, Some(tables)) if tables.len() == 3 => {
            let (t0, t1, t2) = (&tables[0], &tables[1], &tables[2]);
            for (dst_px, s) in active.iter_mut().zip(src.as_chunks::<3>().0) {
                dst_px[0] = t0[usize::from(s[0])];
                dst_px[1] = t1[usize::from(s[1])];
                dst_px[2] = t2[usize::from(s[2])];
            }
        }
        (4, Some(tables)) if tables.len() == 4 => {
            let (t0, t1, t2, t3) = (&tables[0], &tables[1], &tables[2], &tables[3]);
            for (dst_px, s) in active.iter_mut().zip(src.as_chunks::<4>().0) {
                dst_px[0] = t0[usize::from(s[0])];
                dst_px[1] = t1[usize::from(s[1])];
                dst_px[2] = t2[usize::from(s[2])];
                dst_px[3] = t3[usize::from(s[3])];
            }
        }
        (1, Some(tables)) if tables.len() == 1 => {
            let t0 = &tables[0];
            for (dst_px, &s0) in active.iter_mut().zip(src.iter()) {
                dst_px[0] = t0[usize::from(s0)];
            }
        }
        (3, None) => {
            for (dst_px, s) in active.iter_mut().zip(src.as_chunks::<3>().0) {
                dst_px[0] = f32::from(s[0]) * INV_65535_F32;
                dst_px[1] = f32::from(s[1]) * INV_65535_F32;
                dst_px[2] = f32::from(s[2]) * INV_65535_F32;
            }
        }
        (4, None) => {
            for (dst_px, s) in active.iter_mut().zip(src.as_chunks::<4>().0) {
                dst_px[0] = f32::from(s[0]) * INV_65535_F32;
                dst_px[1] = f32::from(s[1]) * INV_65535_F32;
                dst_px[2] = f32::from(s[2]) * INV_65535_F32;
                dst_px[3] = f32::from(s[3]) * INV_65535_F32;
            }
        }
        (1, None) => {
            for (dst_px, &s0) in active.iter_mut().zip(src.iter()) {
                dst_px[0] = f32::from(s0) * INV_65535_F32;
            }
        }
        (_, Some(tables)) => {
            for (dst_px, s) in active.iter_mut().zip(src.chunks_exact(in_ch)) {
                for ch in 0..in_ch {
                    dst_px[ch] = tables[ch][usize::from(s[ch])];
                }
            }
        }
        (_, None) => {
            for (dst_px, s) in active.iter_mut().zip(src.chunks_exact(in_ch)) {
                for ch in 0..in_ch {
                    dst_px[ch] = f32::from(s[ch]) * INV_65535_F32;
                }
            }
        }
    }
}

fn store_chunk_u16(active: &[[f32; 4]], dst: &mut [u16], out_ch: usize) {
    match out_ch {
        4 => {
            for (px, d) in active.iter().zip(dst.as_chunks_mut::<4>().0) {
                d[0] = quantize_u16(px[0]);
                d[1] = quantize_u16(px[1]);
                d[2] = quantize_u16(px[2]);
                d[3] = quantize_u16(px[3]);
            }
        }
        3 => {
            for (px, d) in active.iter().zip(dst.as_chunks_mut::<3>().0) {
                d[0] = quantize_u16(px[0]);
                d[1] = quantize_u16(px[1]);
                d[2] = quantize_u16(px[2]);
            }
        }
        1 => {
            for (px, d0) in active.iter().zip(dst.iter_mut()) {
                *d0 = quantize_u16(px[0]);
            }
        }
        _ => {
            for (px, d) in active.iter().zip(dst.chunks_exact_mut(out_ch)) {
                for ch in 0..out_ch {
                    d[ch] = quantize_u16(px[ch]);
                }
            }
        }
    }
}

fn run_stages_chunk_f32(stages: &[Stage], active: &mut [[f32; 4]]) {
    for stage in stages {
        match stage {
            Stage::InputLutU16 { f64_curves, .. } | Stage::Curves(f64_curves) => {
                for (ch, curve) in f64_curves.iter().enumerate() {
                    if !curve.is_identity() {
                        curve.eval_chunk_f32(active, ch);
                    }
                }
            }
            Stage::InvCurves(curves) => {
                for (ch, curve) in curves.iter().enumerate() {
                    if !curve.is_identity() {
                        curve.eval_inv_chunk_f32(active, ch);
                    }
                }
            }
            Stage::Affine3x4 {
                linear_f32: m,
                offset_f32: t,
                ..
            } => {
                for px in active.iter_mut() {
                    let (x, y, z) = (px[0], px[1], px[2]);
                    px[0] = m[0][0] * x + m[0][1] * y + m[0][2] * z + t[0];
                    px[1] = m[1][0] * x + m[1][1] * y + m[1][2] * z + t[1];
                    px[2] = m[2][0] * x + m[2][1] * y + m[2][2] * z + t[2];
                }
            }
            Stage::Clut(clut) => clut.eval_chunk_f32(active),
            Stage::LabNormToLab(LabEncoding::V4FullRange) => {
                for px in active.iter_mut() {
                    px[0] = 100.0 * clamp_unit_f32(px[0]);
                    px[1] = 255.0 * clamp_unit_f32(px[1]) - 128.0;
                    px[2] = 255.0 * clamp_unit_f32(px[2]) - 128.0;
                }
            }
            Stage::LabNormToLab(LabEncoding::V2Lut16) => {
                for px in active.iter_mut() {
                    px[0] = V2_L_DECODE_F32 * clamp_unit_f32(px[0]);
                    px[1] = V2_AB_DECODE_F32 * clamp_unit_f32(px[1]) - 128.0;
                    px[2] = V2_AB_DECODE_F32 * clamp_unit_f32(px[2]) - 128.0;
                }
            }
            Stage::LabToLabNorm(LabEncoding::V4FullRange) => {
                const INV_100: f32 = 1.0 / 100.0;
                const INV_255: f32 = 1.0 / 255.0;
                for px in active.iter_mut() {
                    px[0] = clamp_unit_f32(px[0] * INV_100);
                    px[1] = clamp_unit_f32((px[1] + 128.0) * INV_255);
                    px[2] = clamp_unit_f32((px[2] + 128.0) * INV_255);
                }
            }
            Stage::LabToLabNorm(LabEncoding::V2Lut16) => {
                for px in active.iter_mut() {
                    px[0] = clamp_unit_f32(px[0] * V2_L_ENCODE_F32);
                    px[1] = clamp_unit_f32((px[1] + 128.0) * V2_AB_ENCODE_F32);
                    px[2] = clamp_unit_f32((px[2] + 128.0) * V2_AB_ENCODE_F32);
                }
            }
            Stage::PcsXyzNormToXyz => {
                for px in active.iter_mut() {
                    px[0] = clamp_unit_f32(px[0]) * PCS_XYZ_DECODE_F32;
                    px[1] = clamp_unit_f32(px[1]) * PCS_XYZ_DECODE_F32;
                    px[2] = clamp_unit_f32(px[2]) * PCS_XYZ_DECODE_F32;
                }
            }
            Stage::XyzToPcsXyzNorm => {
                for px in active.iter_mut() {
                    px[0] = clamp_unit_f32(px[0] * PCS_XYZ_ENCODE_F32);
                    px[1] = clamp_unit_f32(px[1] * PCS_XYZ_ENCODE_F32);
                    px[2] = clamp_unit_f32(px[2] * PCS_XYZ_ENCODE_F32);
                }
            }
            Stage::LabToXyzD50 => {
                const D50_X: f32 = IccD50::XYZ[0] as f32;
                const D50_Y: f32 = IccD50::XYZ[1] as f32;
                const D50_Z: f32 = IccD50::XYZ[2] as f32;
                const INV_116: f32 = 1.0 / 116.0;
                const INV_500: f32 = 1.0 / 500.0;
                const INV_200: f32 = 1.0 / 200.0;
                for px in active.iter_mut() {
                    let fy = (px[0] + 16.0) * INV_116;
                    let fx = fy + px[1] * INV_500;
                    let fz = fy - px[2] * INV_200;
                    px[0] = D50_X * lab_f_inv_f32(fx);
                    px[1] = D50_Y * lab_f_inv_f32(fy);
                    px[2] = D50_Z * lab_f_inv_f32(fz);
                }
            }
            Stage::XyzD50ToLab => {
                const INV_D50_X: f32 = (1.0 / IccD50::XYZ[0]) as f32;
                const INV_D50_Y: f32 = (1.0 / IccD50::XYZ[1]) as f32;
                const INV_D50_Z: f32 = (1.0 / IccD50::XYZ[2]) as f32;
                for px in active.iter_mut() {
                    let fx = lab_f_f32(px[0] * INV_D50_X);
                    let fy = lab_f_f32(px[1] * INV_D50_Y);
                    let fz = lab_f_f32(px[2] * INV_D50_Z);
                    px[0] = 116.0 * fy - 16.0;
                    px[1] = 500.0 * (fx - fy);
                    px[2] = 200.0 * (fy - fz);
                }
            }
            Stage::XyzD50ToLabNorm(LabEncoding::V4FullRange) => {
                const INV_D50_X: f32 = (1.0 / IccD50::XYZ[0]) as f32;
                const INV_D50_Y: f32 = (1.0 / IccD50::XYZ[1]) as f32;
                const INV_D50_Z: f32 = (1.0 / IccD50::XYZ[2]) as f32;
                const INV_100: f32 = 1.0 / 100.0;
                const INV_255: f32 = 1.0 / 255.0;
                for px in active.iter_mut() {
                    let fx = lab_f_f32(px[0] * INV_D50_X);
                    let fy = lab_f_f32(px[1] * INV_D50_Y);
                    let fz = lab_f_f32(px[2] * INV_D50_Z);
                    px[0] = clamp_unit_f32((116.0 * fy - 16.0) * INV_100);
                    px[1] = clamp_unit_f32((500.0 * (fx - fy) + 128.0) * INV_255);
                    px[2] = clamp_unit_f32((200.0 * (fy - fz) + 128.0) * INV_255);
                }
            }
            Stage::XyzD50ToLabNorm(LabEncoding::V2Lut16) => {
                const INV_D50_X: f32 = (1.0 / IccD50::XYZ[0]) as f32;
                const INV_D50_Y: f32 = (1.0 / IccD50::XYZ[1]) as f32;
                const INV_D50_Z: f32 = (1.0 / IccD50::XYZ[2]) as f32;
                for px in active.iter_mut() {
                    let fx = lab_f_f32(px[0] * INV_D50_X);
                    let fy = lab_f_f32(px[1] * INV_D50_Y);
                    let fz = lab_f_f32(px[2] * INV_D50_Z);
                    px[0] = clamp_unit_f32((116.0 * fy - 16.0) * V2_L_ENCODE_F32);
                    px[1] = clamp_unit_f32((500.0 * (fx - fy) + 128.0) * V2_AB_ENCODE_F32);
                    px[2] = clamp_unit_f32((200.0 * (fy - fz) + 128.0) * V2_AB_ENCODE_F32);
                }
            }
            Stage::LabNormToXyzD50(enc) => {
                const D50_X: f32 = IccD50::XYZ[0] as f32;
                const D50_Y: f32 = IccD50::XYZ[1] as f32;
                const D50_Z: f32 = IccD50::XYZ[2] as f32;
                const INV_116: f32 = 1.0 / 116.0;
                const INV_500: f32 = 1.0 / 500.0;
                const INV_200: f32 = 1.0 / 200.0;
                let (l_scale, ab_scale) = match enc {
                    LabEncoding::V4FullRange => (100.0f32, 255.0f32),
                    LabEncoding::V2Lut16 => (V2_L_DECODE_F32, V2_AB_DECODE_F32),
                };
                for px in active.iter_mut() {
                    let l = l_scale * clamp_unit_f32(px[0]);
                    let a = ab_scale * clamp_unit_f32(px[1]) - 128.0;
                    let b = ab_scale * clamp_unit_f32(px[2]) - 128.0;
                    let fy = (l + 16.0) * INV_116;
                    let fx = fy + a * INV_500;
                    let fz = fy - b * INV_200;
                    px[0] = D50_X * lab_f_inv_f32(fx);
                    px[1] = D50_Y * lab_f_inv_f32(fy);
                    px[2] = D50_Z * lab_f_inv_f32(fz);
                }
            }
            Stage::GrayYToXyzD50 => {
                const D50_X: f32 = IccD50::XYZ[0] as f32;
                const D50_Y: f32 = IccD50::XYZ[1] as f32;
                const D50_Z: f32 = IccD50::XYZ[2] as f32;
                for px in active.iter_mut() {
                    let y = clamp_unit_f32(px[0]);
                    px[0] = y * D50_X;
                    px[1] = y * D50_Y;
                    px[2] = y * D50_Z;
                }
            }
            Stage::XyzD50ToGrayY => {
                for px in active.iter_mut() {
                    px[0] = clamp_unit_f32(px[1]);
                }
            }
            Stage::GrayYToLabD50 => {
                for px in active.iter_mut() {
                    let y = clamp_unit_f32(px[0]);
                    px[0] = 116.0 * lab_f_f32(y) - 16.0;
                    px[1] = 0.0;
                    px[2] = 0.0;
                }
            }
            Stage::LabD50ToGrayY => {
                const INV_116: f32 = 1.0 / 116.0;
                for px in active.iter_mut() {
                    let fy = (px[0] + 16.0) * INV_116;
                    px[0] = clamp_unit_f32(lab_f_inv_f32(fy));
                }
            }
            Stage::ClampUnit(ch) => {
                for px in active.iter_mut() {
                    for slot in px.iter_mut().take(*ch) {
                        *slot = clamp_unit_f32(*slot);
                    }
                }
            }
        }
    }
}

fn pcs_channels(pcs: Signature) -> Result<usize, Error> {
    match &pcs {
        b"XYZ " | b"Lab " => Ok(3),
        _ => Err(Error::Unsupported(format!(
            "PCS space {}",
            String::from_utf8_lossy(&pcs)
        ))),
    }
}

fn to_lut_intent(intent: Intent) -> LutIntent {
    match intent {
        Intent::Perceptual => LutIntent::Perceptual,
        Intent::RelativeColorimetric => LutIntent::RelativeColorimetric,
        Intent::Saturation => LutIntent::Saturation,
        Intent::AbsoluteColorimetric => LutIntent::AbsoluteColorimetric,
    }
}

fn choose_clut_interp(in_channels: usize, input_space: Signature) -> Result<ClutInterp, Error> {
    match (in_channels, &input_space) {
        (1, _) => Ok(ClutInterp::Linear1D),
        (3, b"Lab ") => Ok(ClutInterp::Trilinear3D),
        (3, b"RGB " | b"XYZ ") => Ok(ClutInterp::Tetrahedral3D),
        (4, b"CMYK") => Ok(ClutInterp::Cmyk1dC3dTetMYK),
        _ => Err(Error::Unsupported(format!(
            "CLUT interpolation for {in_channels}D {}",
            String::from_utf8_lossy(&input_space)
        ))),
    }
}

fn emit_lut_stages(
    stages: &mut Vec<Stage>,
    lut: &LutTag<'_>,
    input_space: Signature,
    expected_in: usize,
    expected_out: usize,
) -> Result<(), Error> {
    if lut.in_channels != expected_in || lut.out_channels != expected_out {
        return Err(Error::Backend(format!(
            "LUT channel mismatch: got {}->{}, expected {}->{}",
            lut.in_channels, lut.out_channels, expected_in, expected_out
        )));
    }
    let interp = choose_clut_interp(lut.in_channels, input_space)?;
    for stage in lut.stages(input_space) {
        match stage {
            LutStage::Curves(curves) => {
                let owned: Vec<OwnedCurve> = curves.iter().map(OwnedCurve::from_icc).collect();
                if !owned.iter().all(OwnedCurve::is_identity) {
                    stages.push(Stage::Curves(owned));
                }
            }
            LutStage::Matrix(mat) => {
                if !mat.is_identity() {
                    stages.push(Stage::affine(mat));
                }
            }
            LutStage::Clut(clut_view) => {
                stages.push(Stage::Clut(ClutData::from_view(&clut_view, interp)?));
            }
        }
    }
    Ok(())
}

fn emit_source_stages(
    stages: &mut Vec<Stage>,
    profile: &Profile<'_>,
    lut_intent: LutIntent,
) -> Result<PcsRep, Error> {
    let in_ch = channels(profile.space)?;
    let pcs_ch = pcs_channels(profile.pcs)?;
    let transform = profile
        .select_a2b(lut_intent)
        .map_err(backend)?
        .ok_or_else(|| Error::Backend("source profile has no forward A2B/TRC transform".into()))?;

    match transform {
        DeviceTransform::Lut { lut, .. } => {
            if profile.space == *b"Lab " && lut.lab_encoding != LabEncoding::V4FullRange {
                stages.push(Stage::LabNormToLab(LabEncoding::V4FullRange));
                stages.push(Stage::LabToLabNorm(lut.lab_encoding));
            }
            emit_lut_stages(stages, &lut, profile.space, in_ch, pcs_ch)?;
            match &profile.pcs {
                b"Lab " => Ok(PcsRep::LabNorm(lut.lab_encoding)),
                b"XYZ " => Ok(PcsRep::XyzNorm),
                _ => Err(Error::Unsupported("PCS space".into())),
            }
        }
        DeviceTransform::MatrixTrc(m) => {
            let owned: Vec<OwnedCurve> = m.curves.iter().map(OwnedCurve::from_icc).collect();
            if !owned.iter().all(OwnedCurve::is_identity) {
                stages.push(Stage::Curves(owned));
            }
            stages.push(Stage::affine(AffineMatrix {
                linear: m.matrix,
                offset: [0.0; 3],
            }));
            Ok(PcsRep::Xyz)
        }
        DeviceTransform::GrayTrc(g) => {
            let curve = OwnedCurve::from_icc(&g.curve);
            if !curve.is_identity() {
                stages.push(Stage::Curves(vec![curve]));
            }
            match &profile.pcs {
                b"XYZ " => {
                    stages.push(Stage::GrayYToXyzD50);
                    Ok(PcsRep::Xyz)
                }
                b"Lab " => {
                    stages.push(Stage::GrayYToLabD50);
                    Ok(PcsRep::Lab)
                }
                _ => Err(Error::Unsupported("PCS space".into())),
            }
        }
    }
}

fn emit_pcs_transition(stages: &mut Vec<Stage>, from: PcsRep, to: PcsRep) {
    if from == to {
        return;
    }
    match (from, to) {
        (PcsRep::LabNorm(src_enc), PcsRep::LabNorm(dst_enc)) => {
            if src_enc != dst_enc {
                stages.push(Stage::LabNormToLab(src_enc));
                stages.push(Stage::LabToLabNorm(dst_enc));
            }
        }
        (PcsRep::LabNorm(enc), PcsRep::Lab) => stages.push(Stage::LabNormToLab(enc)),
        (PcsRep::Lab, PcsRep::LabNorm(enc)) => stages.push(Stage::LabToLabNorm(enc)),
        (PcsRep::XyzNorm, PcsRep::Xyz) => stages.push(Stage::PcsXyzNormToXyz),
        (PcsRep::Xyz, PcsRep::XyzNorm) => stages.push(Stage::XyzToPcsXyzNorm),
        (PcsRep::LabNorm(enc), PcsRep::Xyz) => {
            stages.push(Stage::LabNormToXyzD50(enc));
        }
        (PcsRep::LabNorm(enc), PcsRep::XyzNorm) => {
            stages.push(Stage::LabNormToXyzD50(enc));
            stages.push(Stage::XyzToPcsXyzNorm);
        }
        (PcsRep::Lab, PcsRep::Xyz) => stages.push(Stage::LabToXyzD50),
        (PcsRep::Lab, PcsRep::XyzNorm) => {
            stages.push(Stage::LabToXyzD50);
            stages.push(Stage::XyzToPcsXyzNorm);
        }
        (PcsRep::Xyz, PcsRep::Lab) => stages.push(Stage::XyzD50ToLab),
        (PcsRep::Xyz, PcsRep::LabNorm(enc)) => {
            stages.push(Stage::XyzD50ToLabNorm(enc));
        }
        (PcsRep::XyzNorm, PcsRep::Lab) => {
            stages.push(Stage::PcsXyzNormToXyz);
            stages.push(Stage::XyzD50ToLab);
        }
        (PcsRep::XyzNorm, PcsRep::LabNorm(enc)) => {
            stages.push(Stage::PcsXyzNormToXyz);
            stages.push(Stage::XyzD50ToLabNorm(enc));
        }
        // Covered by `if from == to { return; }`
        (PcsRep::Lab, PcsRep::Lab)
        | (PcsRep::Xyz, PcsRep::Xyz)
        | (PcsRep::XyzNorm, PcsRep::XyzNorm) => {}
    }
}

fn prepare_dest_stages(
    profile: &Profile<'_>,
    lut_intent: LutIntent,
) -> Result<(PcsRep, Vec<Stage>), Error> {
    let out_ch = channels(profile.space)?;
    let pcs_ch = pcs_channels(profile.pcs)?;
    let transform = profile
        .select_b2a(lut_intent)
        .map_err(backend)?
        .ok_or_else(|| {
            Error::Backend("destination profile has no reverse B2A/TRC transform".into())
        })?;

    let mut dst_stages = Vec::new();
    let dst_pcs_rep = match transform {
        DeviceTransform::Lut { lut, .. } => {
            emit_lut_stages(&mut dst_stages, &lut, profile.pcs, pcs_ch, out_ch)?;
            if profile.space == *b"Lab " && lut.lab_encoding != LabEncoding::V4FullRange {
                dst_stages.push(Stage::LabNormToLab(lut.lab_encoding));
                dst_stages.push(Stage::LabToLabNorm(LabEncoding::V4FullRange));
            }
            match &profile.pcs {
                b"Lab " => PcsRep::LabNorm(lut.lab_encoding),
                b"XYZ " => PcsRep::XyzNorm,
                _ => return Err(Error::Unsupported("PCS space".into())),
            }
        }
        DeviceTransform::MatrixTrc(m) => {
            let inv = m
                .inverse_matrix()
                .ok_or_else(|| Error::Backend("singular destination MatrixTrc matrix".into()))?;
            dst_stages.push(Stage::affine(AffineMatrix {
                linear: inv,
                offset: [0.0; 3],
            }));
            let curves = build_inv_curves_shared(&m.curves);
            if !curves.iter().all(OwnedCurve::is_identity) {
                dst_stages.push(Stage::InvCurves(curves));
            }
            PcsRep::Xyz
        }
        DeviceTransform::GrayTrc(g) => {
            let curve = OwnedCurve::from_icc_inv(&g.curve, None);
            let rep = match &profile.pcs {
                b"XYZ " => {
                    dst_stages.push(Stage::XyzD50ToGrayY);
                    PcsRep::Xyz
                }
                b"Lab " => {
                    dst_stages.push(Stage::LabD50ToGrayY);
                    PcsRep::Lab
                }
                _ => return Err(Error::Unsupported("PCS space".into())),
            };
            if !curve.is_identity() {
                dst_stages.push(Stage::InvCurves(vec![curve]));
            }
            rep
        }
    };
    Ok((dst_pcs_rep, dst_stages))
}

fn build_inv_curves_shared(curves: &[Curve<'_>; 3]) -> Vec<OwnedCurve> {
    let mut result: Vec<OwnedCurve> = Vec::with_capacity(3);
    for (idx, curve) in curves.iter().enumerate() {
        let mut shared: Option<&Arc<[f32; 65_536]>> = None;
        for prev in 0..idx {
            if curves[prev] == *curve {
                shared = result[prev].inv_table_f32.as_ref();
                break;
            }
        }
        result.push(OwnedCurve::from_icc_inv(curve, shared));
    }
    result
}

fn optimize_stages(raw_stages: Vec<Stage>, promote_input_u16: bool) -> Vec<Stage> {
    let mut fused: Vec<Stage> = Vec::with_capacity(raw_stages.len());
    for stage in raw_stages {
        match stage {
            Stage::Curves(ref c) if c.iter().all(OwnedCurve::is_identity) => continue,
            Stage::InvCurves(ref c) if c.iter().all(OwnedCurve::is_identity) => continue,
            Stage::Affine3x4 { linear, offset, .. } => {
                let next_aff = AffineMatrix { linear, offset };
                if next_aff.is_identity() {
                    continue;
                }
                if let Some(Stage::Affine3x4 {
                    linear: prev_lin,
                    offset: prev_off,
                    ..
                }) = fused.last()
                {
                    let combined = chad::compose_affine(
                        &AffineMatrix {
                            linear: *prev_lin,
                            offset: *prev_off,
                        },
                        &next_aff,
                    );
                    fused.pop();
                    if !combined.is_identity() {
                        fused.push(Stage::affine(combined));
                    }
                    continue;
                }
                fused.push(Stage::affine(next_aff));
            }
            other => fused.push(other),
        }
    }

    if promote_input_u16 && let Some(Stage::Curves(curves)) = fused.first() {
        let tables = tabulate_input_curves_shared(curves);
        let f64_curves = curves.clone();
        fused[0] = Stage::InputLutU16 { tables, f64_curves };
    }

    fused
}

fn tabulate_input_curves_shared(curves: &[OwnedCurve]) -> Vec<Arc<[f32; 65_536]>> {
    let mut tables: Vec<Arc<[f32; 65_536]>> = Vec::with_capacity(curves.len());
    for (idx, curve) in curves.iter().enumerate() {
        let mut reused = None;
        for prev in 0..idx {
            if curves[prev].kind == curve.kind {
                reused = Some(Arc::clone(&tables[prev]));
                break;
            }
        }
        if let Some(shared) = reused {
            tables.push(shared);
            continue;
        }
        let mut vec = Vec::with_capacity(65_536);
        for code in 0..=u16::MAX {
            vec.push(curve.eval_f64(f64::from(code) / 65535.0) as f32);
        }
        let boxed: Box<[f32; 65_536]> = match vec.into_boxed_slice().try_into() {
            Ok(arr) => arr,
            Err(_) => Box::new([0.0f32; 65_536]),
        };
        tables.push(Arc::from(boxed));
    }
    tables
}

/// Compile a forward `Device -> CIE Lab<IccD50>` `f64`-exact probe pipeline for BPC.
pub(crate) fn compile_profile_to_lab(
    profile: &Profile<'_>,
    lut_intent: LutIntent,
) -> Result<Pipeline, Error> {
    let in_ch = channels(profile.space)?;
    let mut stages = Vec::new();
    let src_pcs = emit_source_stages(&mut stages, profile, lut_intent)?;
    emit_pcs_transition(&mut stages, src_pcs, PcsRep::Lab);
    let stages = optimize_stages(stages, false);
    Ok(Pipeline {
        stages,
        in_channels: in_ch,
        out_channels: 3,
    })
}

/// Compile a reverse `CIE Lab<IccD50> -> Device [0, 1]` `f64`-exact probe pipeline for BPC.
pub(crate) fn compile_lab_to_profile(
    profile: &Profile<'_>,
    lut_intent: LutIntent,
) -> Result<Pipeline, Error> {
    let out_ch = channels(profile.space)?;
    let (dst_pcs, dst_stages) = prepare_dest_stages(profile, lut_intent)?;
    let mut stages = Vec::new();
    emit_pcs_transition(&mut stages, PcsRep::Lab, dst_pcs);
    stages.extend(dst_stages);
    stages.push(Stage::ClampUnit(out_ch));
    let stages = optimize_stages(stages, false);
    Ok(Pipeline {
        stages,
        in_channels: 3,
        out_channels: out_ch,
    })
}

/// Compile a standalone CMYK-to-CMYK ICC `link` profile (`A2B0`).
pub(crate) fn compile_cmyk_device_link(profile: &Profile<'_>) -> Result<Pipeline, Error> {
    if (profile.class, profile.space, profile.pcs) != (*b"link", *b"CMYK", *b"CMYK") {
        return Err(Error::Unsupported(
            "expected a CMYK-to-CMYK device link".into(),
        ));
    }
    if profile.rendering_intent > 3 {
        return Err(Error::Unsupported("invalid device-link intent".into()));
    }
    let Some(DeviceTransform::Lut { lut, .. }) =
        profile.select_a2b(LutIntent::Perceptual).map_err(backend)?
    else {
        return Err(Error::Backend("device link missing A2B0 LUT".into()));
    };
    let mut stages = Vec::new();
    emit_lut_stages(&mut stages, &lut, *b"CMYK", 4, 4)?;
    stages.push(Stage::ClampUnit(4));
    let stages = optimize_stages(stages, true);
    Ok(Pipeline {
        stages,
        in_channels: 4,
        out_channels: 4,
    })
}

pub(crate) fn compile_pipeline(
    a: &Profile<'_>,
    b: &Profile<'_>,
    o: Options<'_>,
) -> Result<(Pipeline, &'static str), Error> {
    check(a, b, o)?;
    let in_ch = channels(a.space)?;
    let out_ch = channels(b.space)?;
    let lut_intent = to_lut_intent(o.intent);

    let mut stages = Vec::new();
    let mut cur_pcs = emit_source_stages(&mut stages, a, lut_intent)?;
    let (dst_pcs, dst_stages) = prepare_dest_stages(b, lut_intent)?;

    // Middle PCS adaptation: AbsoluteColorimetric (chad + wtpt) or ISO 18619 BPC.
    if o.intent == Intent::AbsoluteColorimetric {
        let m_abs = chad::absolute_pcs_matrix(a, b)?;
        let aff = AffineMatrix {
            linear: m_abs,
            offset: [0.0; 3],
        };
        if !aff.is_identity() {
            emit_pcs_transition(&mut stages, cur_pcs, PcsRep::Xyz);
            stages.push(Stage::affine(aff));
            cur_pcs = PcsRep::Xyz;
        }
    } else if o.bpc
        && let Some(bpc_aff) = bpc::compute_bpc_affine(a, b, o.intent)?
    {
        emit_pcs_transition(&mut stages, cur_pcs, PcsRep::Xyz);
        stages.push(Stage::affine(bpc_aff));
        cur_pcs = PcsRep::Xyz;
    }

    emit_pcs_transition(&mut stages, cur_pcs, dst_pcs);
    stages.extend(dst_stages);
    stages.push(Stage::ClampUnit(out_ch));

    let stages = optimize_stages(stages, true);
    let interp_desc = describe_interpolation(&stages);

    Ok((
        Pipeline {
            stages,
            in_channels: in_ch,
            out_channels: out_ch,
        },
        interp_desc,
    ))
}

fn describe_interpolation(stages: &[Stage]) -> &'static str {
    let mut has_trilinear = false;
    let mut has_tetrahedral = false;
    let mut has_cmyk = false;
    let mut has_1d = false;
    for s in stages {
        if let Stage::Clut(c) = s {
            match c.interp {
                ClutInterp::Trilinear3D => has_trilinear = true,
                ClutInterp::Tetrahedral3D => has_tetrahedral = true,
                ClutInterp::Cmyk1dC3dTetMYK | ClutInterp::Quadlinear4D => has_cmyk = true,
                ClutInterp::Linear1D => has_1d = true,
            }
        }
    }
    match (has_cmyk, has_trilinear, has_tetrahedral, has_1d) {
        (true, true, _, _) => "4D 1D-C+3D-MYK tet + 3D Lab trilinear CLUT",
        (true, false, _, _) => "4D 1D-C+3D-MYK tetrahedral CLUT",
        (false, true, true, _) => "3D tetrahedral + 3D Lab trilinear CLUT",
        (false, true, false, _) => "3D Lab trilinear CLUT",
        (false, false, true, _) => "3D tetrahedral CLUT",
        (false, false, false, true) => "1D linear CLUT",
        (false, false, false, false) => "exact matrix/TRC",
    }
}

impl ColorManagementModule for Native {
    fn compile(
        &self,
        a: &Profile<'_>,
        b: &Profile<'_>,
        o: Options<'_>,
    ) -> Result<Transform, Error> {
        let (pipeline, interpolation) = compile_pipeline(a, b, o)?;
        let input = pipeline.in_channels;
        let output = pipeline.out_channels;
        Ok(Transform {
            run: Box::new(move |s, d| {
                pipeline.apply_u16(s, d);
                Ok(())
            }),
            input,
            output,
            provenance: provenance(a, b, o, "exprim-color native".into(), interpolation),
        })
    }
}

#[inline]
fn is_u16_identity_ramp(raw: &[u16]) -> bool {
    let n = raw.len();
    if n < 2 {
        return false;
    }
    let denom = (n - 1) as u64;
    raw.iter().enumerate().all(|(i, &v)| {
        let expected = ((i as u64) * 65535 + denom / 2) / denom;
        u64::from(v) == expected
    })
}

#[inline]
fn clean_finite_f64(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

#[inline]
fn clamp_unit_f64(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline(always)]
fn clamp_unit_f32(v: f32) -> f32 {
    let lo = if v > 0.0 { v } else { 0.0 };
    if lo < 1.0 { lo } else { 1.0 }
}

#[inline(always)]
fn quantize_u16(v: f32) -> u16 {
    (clamp_unit_f32(v) * 65535.0 + 0.5) as u16
}

#[inline]
fn lab_f_f64(t: f64) -> f64 {
    if t > EPSILON {
        t.cbrt()
    } else {
        (KAPPA * t + 16.0) / 116.0
    }
}

#[inline]
fn lab_f_inv_f64(t: f64) -> f64 {
    if t > DELTA {
        t.powi(3)
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

#[inline(always)]
fn fast_cbrt_pos_f32(x: f32) -> f32 {
    // Bit-level initial estimate + two Halley iterations: exact to <= 0.5 ULP over [EPSILON, 2.0]
    // and fully inline / SIMD-vectorizable with zero libm calls.
    let mut y = f32::from_bits(x.to_bits() / 3 + 0x2a51_7d3c);
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    let y3 = y * y * y;
    y *= (y3 + 2.0 * x) / (2.0 * y3 + x);
    y
}

#[inline(always)]
fn lab_f_f32(t: f32) -> f32 {
    const EPSILON_F32: f32 = EPSILON as f32;
    const SLOPE_F32: f32 = (KAPPA / 116.0) as f32;
    const OFFSET_F32: f32 = (16.0 / 116.0) as f32;
    if t > EPSILON_F32 {
        fast_cbrt_pos_f32(t)
    } else {
        SLOPE_F32 * t + OFFSET_F32
    }
}

#[inline]
fn lab_f_inv_f32(t: f32) -> f32 {
    const DELTA_F32: f32 = DELTA as f32;
    const LIN_SCALE: f32 = (3.0 * DELTA * DELTA) as f32;
    const FOUR_29: f32 = (4.0 / 29.0) as f32;
    if t > DELTA_F32 {
        t * t * t
    } else {
        LIN_SCALE * (t - FOUR_29)
    }
}

fn lab_to_xyz_d50_f64([l, a, b]: [f64; 3]) -> [f64; 3] {
    let fy = (l + 16.0) / 116.0;
    let d50 = IccD50::XYZ;
    [
        d50[0] * lab_f_inv_f64(fy + a / 500.0),
        d50[1] * lab_f_inv_f64(fy),
        d50[2] * lab_f_inv_f64(fy - b / 200.0),
    ]
}

fn xyz_d50_to_lab_f64([x, y, z]: [f64; 3]) -> [f64; 3] {
    let d50 = IccD50::XYZ;
    let fx = lab_f_f64(x / d50[0]);
    let fy = lab_f_f64(y / d50[1]);
    let fz = lab_f_f64(z / d50[2]);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

fn eval_sampled_f64(count: usize, x: f64, sample: impl Fn(usize) -> f64) -> f64 {
    if count == 0 {
        return x;
    }
    if count == 1 {
        return clamp_unit_f64(sample(0));
    }
    let max_idx = count - 1;
    let scaled = x * max_idx as f64;
    let lo = (scaled.floor() as usize).min(max_idx);
    let hi = (lo + 1).min(max_idx);
    let frac = scaled - lo as f64;
    let s0 = sample(lo);
    let s1 = sample(hi);
    clamp_unit_f64(s0 + frac * (s1 - s0))
}

fn invert_sampled_f64(count: usize, y: f64, sample: impl Fn(usize) -> f64) -> f64 {
    if count <= 1 {
        return 0.0;
    }
    let first = sample(0);
    let last = sample(count - 1);
    if first <= last {
        if y <= first {
            return 0.0;
        }
        if y >= last {
            return 1.0;
        }
        let (mut lo, mut hi) = (0usize, count - 1);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if sample(mid) < y {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s_lo = sample(lo);
        let s_hi = sample(hi);
        let span = s_hi - s_lo;
        let frac = if span.abs() <= EPS {
            0.0
        } else {
            (y - s_lo) / span
        };
        clamp_unit_f64((lo as f64 + frac) / (count - 1) as f64)
    } else {
        if y >= first {
            return 0.0;
        }
        if y <= last {
            return 1.0;
        }
        let (mut lo, mut hi) = (0usize, count - 1);
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if sample(mid) > y {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let s_lo = sample(lo);
        let s_hi = sample(hi);
        let span = s_lo - s_hi;
        let frac = if span.abs() <= EPS {
            0.0
        } else {
            (s_lo - y) / span
        };
        clamp_unit_f64((lo as f64 + frac) / (count - 1) as f64)
    }
}
