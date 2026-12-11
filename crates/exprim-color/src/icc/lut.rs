//! Zero-copy ICC v2/v4 LUT (`mft1`, `mft2`, `mAB `, `mBA `), 1D curve (`curv`,
//! `para`), and Matrix/Gray TRC decoders.

use super::{
    Error, Limits, Signature, curve_byte_len, field, grid, s15_fixed_16, segment, short,
    validate_mab_header, word,
};

const EPS: f64 = 1e-12;
const FALLBACK_TABLE_LEN: usize = 4096;

/// Rendering intent selector used for ICC.1 Table 25 tag precedence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LutIntent {
    Perceptual,
    RelativeColorimetric,
    Saturation,
    AbsoluteColorimetric,
}

impl LutIntent {
    /// Decode the 0..=3 header rendering-intent code.
    pub fn from_header(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Perceptual),
            1 => Some(Self::RelativeColorimetric),
            2 => Some(Self::Saturation),
            3 => Some(Self::AbsoluteColorimetric),
            _ => None,
        }
    }

    /// Primary forward (`Device -> PCS`) LUT tag for this intent.
    pub fn a2b_tag(self) -> Signature {
        match self {
            Self::Perceptual => *b"A2B0",
            Self::RelativeColorimetric | Self::AbsoluteColorimetric => *b"A2B1",
            Self::Saturation => *b"A2B2",
        }
    }

    /// Primary reverse (`PCS -> Device`) LUT tag for this intent.
    pub fn b2a_tag(self) -> Signature {
        match self {
            Self::Perceptual => *b"B2A0",
            Self::RelativeColorimetric | Self::AbsoluteColorimetric => *b"B2A1",
            Self::Saturation => *b"B2A2",
        }
    }
}

/// Sample precision inside an ICC CLUT payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    U8,
    U16,
}

impl Precision {
    pub fn bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
        }
    }
}

/// Distinguishes legacy `lut16Type` (`mft2`) Lab PCS packing from full-range
/// ICC v4 (`mAB `, `mBA `) and 8-bit (`mft1`) Lab PCS packing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabEncoding {
    /// Legacy 16-bit `mft2` packing: `L* = 100 * u16 / 65280`, `a*,b* = u16 / 256 - 128`.
    V2Lut16,
    /// Full-range v4 / 8-bit packing: `L* = 100 * norm`, `a*,b* = 255 * norm - 128`.
    V4FullRange,
}

impl LabEncoding {
    /// Convert normalized `[0.0, 1.0]` LUT coordinates to CIE `[L*, a*, b*]`.
    pub fn decode_norm(self, norm: [f64; 3]) -> [f64; 3] {
        let [nl, na, nb] = norm.map(clamp_unit);
        match self {
            Self::V4FullRange => [100.0 * nl, 255.0 * na - 128.0, 255.0 * nb - 128.0],
            Self::V2Lut16 => {
                let l_scale = 65535.0 / 65280.0;
                let ab_scale = 65535.0 / 256.0;
                [
                    100.0 * nl * l_scale,
                    na * ab_scale - 128.0,
                    nb * ab_scale - 128.0,
                ]
            }
        }
    }

    /// Convert CIE `[L*, a*, b*]` into normalized `[0.0, 1.0]` LUT coordinates.
    pub fn encode_norm(self, lab: [f64; 3]) -> [f64; 3] {
        let [l, a, b] = lab.map(clean_finite);
        match self {
            Self::V4FullRange => [
                clamp_unit(l / 100.0),
                clamp_unit((a + 128.0) / 255.0),
                clamp_unit((b + 128.0) / 255.0),
            ],
            Self::V2Lut16 => {
                let l_inv = 65280.0 / 65535.0;
                let ab_inv = 256.0 / 65535.0;
                [
                    clamp_unit((l / 100.0) * l_inv),
                    clamp_unit((a + 128.0) * ab_inv),
                    clamp_unit((b + 128.0) * ab_inv),
                ]
            }
        }
    }
}

/// Convert normalized `[0.0, 1.0]` `u1Fixed15` PCS XYZ LUT values to CIE XYZ.
pub fn decode_pcs_xyz(norm: [f64; 3]) -> [f64; 3] {
    let scale = 65535.0 / 32768.0;
    norm.map(|v| clamp_unit(v) * scale)
}

/// Convert CIE XYZ values into normalized `[0.0, 1.0]` `u1Fixed15` PCS XYZ coordinates.
pub fn encode_pcs_xyz(xyz: [f64; 3]) -> [f64; 3] {
    let inv_scale = 32768.0 / 65535.0;
    xyz.map(|v| clamp_unit(clean_finite(v) * inv_scale))
}

/// ICC.1 §10.16 `parametricCurveType` (`para`) functions `0..=4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParametricCurve {
    /// `y = x^g`
    Type0 { g: f64 },
    /// `y = (a*x + b)^g` for `x >= -b/a`, else `0`
    Type1 { g: f64, a: f64, b: f64 },
    /// `y = (a*x + b)^g + c` for `x >= -b/a`, else `c`
    Type2 { g: f64, a: f64, b: f64, c: f64 },
    /// `y = (a*x + b)^g` for `x >= d`, else `c*x`
    Type3 {
        g: f64,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
    },
    /// `y = (a*x + b)^g + e` for `x >= d`, else `c*x + f`
    Type4 {
        g: f64,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
    },
}

impl ParametricCurve {
    /// Evaluate forward `y = f(x)` for `x` clamped to `[0.0, 1.0]`, clamped to `[0.0, 1.0]`.
    pub fn eval(&self, x: f64) -> f64 {
        let x = clamp_unit(x);
        let raw = match *self {
            Self::Type0 { g } => pow_nonneg(x, g),
            Self::Type1 { g, a, b } => eval_threshold_power(x, g, a, b, 0.0),
            Self::Type2 { g, a, b, c } => eval_threshold_power(x, g, a, b, c),
            Self::Type3 { g, a, b, c, d } => SplitPower {
                g,
                a,
                b,
                c,
                d,
                e: 0.0,
                f: 0.0,
            }
            .eval(x),
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => SplitPower {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            }
            .eval(x),
        };
        clamp_unit(raw)
    }

    /// Evaluate inverse `x = f^-1(y)` for `y` clamped to `[0.0, 1.0]`.
    pub fn eval_inv(&self, y: f64) -> f64 {
        let y = clamp_unit(y);
        if let Some(analytic) = self.eval_inv_analytic(y) {
            return clamp_unit(analytic);
        }
        let samples = self.build_fallback_table();
        invert_sampled_fn(samples.len(), y, |idx| {
            samples.get(idx).copied().unwrap_or(0.0)
        })
    }

    fn has_analytic_inverse(&self) -> bool {
        self.eval_inv_analytic(0.0).is_some()
    }

    fn build_fallback_table(&self) -> Vec<f64> {
        let mut samples = Vec::with_capacity(FALLBACK_TABLE_LEN);
        let denom = (FALLBACK_TABLE_LEN - 1) as f64;
        for idx in 0..FALLBACK_TABLE_LEN {
            samples.push(self.eval(idx as f64 / denom));
        }
        samples
    }

    fn eval_inv_analytic(&self, y: f64) -> Option<f64> {
        match *self {
            Self::Type0 { g } if g.is_finite() && g > EPS => Some(y.powf(1.0 / g)),
            Self::Type1 { g, a, b }
                if g.is_finite() && a.is_finite() && b.is_finite() && g > EPS && a > EPS =>
            {
                Some(inv_threshold_power(y, g, a, b, 0.0))
            }
            Self::Type2 { g, a, b, c }
                if g.is_finite()
                    && a.is_finite()
                    && b.is_finite()
                    && c.is_finite()
                    && g > EPS
                    && a > EPS =>
            {
                Some(inv_threshold_power(y, g, a, b, c))
            }
            Self::Type3 { g, a, b, c, d } => SplitPower {
                g,
                a,
                b,
                c,
                d,
                e: 0.0,
                f: 0.0,
            }
            .eval_inv(y),
            Self::Type4 {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            } => SplitPower {
                g,
                a,
                b,
                c,
                d,
                e,
                f,
            }
            .eval_inv(y),
            _ => None,
        }
    }
}

/// Zero-copy 1D tone reproduction curve (`curv`, `para`, or `mft1`/`mft2` LUT table).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve<'a> {
    Identity,
    Gamma(f64),
    Sampled16 { count: usize, bytes: &'a [u8] },
    Sampled8 { bytes: &'a [u8] },
    Parametric(ParametricCurve),
}

impl<'a> Curve<'a> {
    /// Parse a `curv` or `para` element from the start of `bytes`, returning the
    /// decoded curve and its unpadded byte length.
    pub fn parse(bytes: &'a [u8]) -> Result<(Self, usize), Error> {
        let len = curve_byte_len(bytes)?;
        let sig = field::<4>(bytes, 0)?;
        let decoded = match &sig {
            b"curv" => parse_curv_body(bytes)?,
            b"para" => Self::Parametric(parse_para_body(bytes)?),
            _ => return Err(Error::Payload(sig)),
        };
        Ok((decoded, len))
    }

    /// Parse a standalone TRC tag (`rTRC`, `gTRC`, `bTRC`, `kTRC`), attributing
    /// payload type mismatches to `tag_sig`.
    pub fn parse_tag(bytes: &'a [u8], tag_sig: Signature) -> Result<Self, Error> {
        let type_sig = field::<4>(bytes, 0)?;
        if !matches!(&type_sig, b"curv" | b"para") {
            return Err(Error::Payload(tag_sig));
        }
        Self::parse(bytes).map(|(curve, _)| curve)
    }

    /// True when evaluation is guaranteed to be an exact `[0, 1]` pass-through.
    pub fn is_identity(&self) -> bool {
        match *self {
            Self::Identity => true,
            Self::Gamma(g) => (g - 1.0).abs() <= EPS,
            Self::Parametric(ParametricCurve::Type0 { g }) => (g - 1.0).abs() <= EPS,
            Self::Sampled16 { count: 2, bytes } => bytes == [0x00, 0x00, 0xFF, 0xFF],
            Self::Sampled8 { bytes } => {
                bytes.len() == 256 && bytes.iter().enumerate().all(|(i, &b)| usize::from(b) == i)
            }
            _ => false,
        }
    }

    /// Forward evaluation `y = f(x)` on `[0.0, 1.0]`.
    pub fn eval(&self, x: f64) -> f64 {
        let x = clamp_unit(x);
        match *self {
            Self::Identity => x,
            Self::Gamma(g) => pow_nonneg(x, g),
            Self::Sampled16 { count, bytes } => {
                eval_sampled(count, x, |i| sample_u16_norm(bytes, i))
            }
            Self::Sampled8 { bytes } => eval_sampled(bytes.len(), x, |i| sample_u8_norm(bytes, i)),
            Self::Parametric(p) => p.eval(x),
        }
    }

    /// Inverse evaluation `x = f^-1(y)` on `[0.0, 1.0]`.
    pub fn eval_inv(&self, y: f64) -> f64 {
        let y = clamp_unit(y);
        match *self {
            Self::Identity => y,
            Self::Gamma(g) => {
                if g <= EPS {
                    0.0
                } else {
                    clamp_unit(y.powf(1.0 / g))
                }
            }
            Self::Sampled16 { count, bytes } => {
                invert_sampled_fn(count, y, |i| sample_u16_norm(bytes, i))
            }
            Self::Sampled8 { bytes } => {
                invert_sampled_fn(bytes.len(), y, |i| sample_u8_norm(bytes, i))
            }
            Self::Parametric(p) => p.eval_inv(y),
        }
    }

    /// Pre-tabulate all 65,536 `u16` forward positions in `f64`, stored as `f32`.
    pub fn tabulate_u16(&self) -> Vec<f32> {
        let mut table = Vec::with_capacity(65_536);
        for code in 0..=u16::MAX {
            table.push(self.eval(f64::from(code) / 65535.0) as f32);
        }
        table
    }

    /// Pre-tabulate all 65,536 `u16` inverse positions in `f64`, stored as `f32`.
    pub fn tabulate_inv_u16(&self) -> Vec<f32> {
        if let Self::Parametric(p) = *self
            && !p.has_analytic_inverse()
        {
            let samples = p.build_fallback_table();
            let mut table = Vec::with_capacity(65_536);
            for code in 0..=u16::MAX {
                let y = f64::from(code) / 65535.0;
                let x = invert_sampled_fn(samples.len(), y, |idx| {
                    samples.get(idx).copied().unwrap_or(0.0)
                });
                table.push(x as f32);
            }
            return table;
        }
        let mut table = Vec::with_capacity(65_536);
        for code in 0..=u16::MAX {
            table.push(self.eval_inv(f64::from(code) / 65535.0) as f32);
        }
        table
    }
}

/// 3x3 linear + 3x1 offset affine matrix (`mft1`/`mft2` 3x3 or `mAB `/`mBA ` 3x4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffineMatrix {
    pub linear: [[f64; 3]; 3],
    pub offset: [f64; 3],
}

impl AffineMatrix {
    pub const IDENTITY: Self = Self {
        linear: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        offset: [0.0, 0.0, 0.0],
    };

    pub fn is_identity(&self) -> bool {
        let linear_ok = self
            .linear
            .iter()
            .zip(&Self::IDENTITY.linear)
            .flat_map(|(a, b)| a.iter().zip(b))
            .all(|(x, y)| (x - y).abs() <= 1e-7);
        let offset_ok = self
            .offset
            .iter()
            .zip(&Self::IDENTITY.offset)
            .all(|(x, y)| (x - y).abs() <= 1e-7);
        linear_ok && offset_ok
    }

    pub fn apply(&self, v: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|r| {
            let row = self.linear[r];
            clean_finite(row[0] * v[0] + row[1] * v[1] + row[2] * v[2] + self.offset[r])
        })
    }
}

/// Validated, zero-copy N-dimensional Color Lookup Table view.
///
/// The last input axis (`in_channels - 1`) varies fastest (`strides[in_channels - 1] == 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClutView<'a> {
    dims: [u8; 15],
    in_channels: usize,
    out_channels: usize,
    precision: Precision,
    strides: [usize; 15],
    vertex_count: usize,
    bytes: &'a [u8],
}

impl<'a> ClutView<'a> {
    fn new(
        raw_dims: &[u8],
        in_channels: usize,
        out_channels: usize,
        precision: Precision,
        bytes: &'a [u8],
        limits: &Limits,
    ) -> Result<Self, Error> {
        if !(1..=15).contains(&in_channels)
            || !(1..=15).contains(&out_channels)
            || raw_dims.len() < in_channels
        {
            return Err(Error::Directory);
        }
        let active_dims = raw_dims.get(..in_channels).ok_or(Error::Directory)?;
        let total_samples = grid(active_dims, out_channels, limits)?;
        let needed_bytes = total_samples
            .checked_mul(precision.bytes())
            .ok_or(Error::Limit)?;
        let data = segment(bytes, 0, needed_bytes)?;
        let (dims, strides, vertex_count) = compute_clut_strides(active_dims)?;
        Ok(Self {
            dims,
            in_channels,
            out_channels,
            precision,
            strides,
            vertex_count,
            bytes: data,
        })
    }

    pub fn dims(&self) -> &[u8] {
        self.dims.get(..self.in_channels).unwrap_or(&[])
    }

    pub fn strides(&self) -> &[usize] {
        self.strides.get(..self.in_channels).unwrap_or(&[])
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn precision(&self) -> Precision {
        self.precision
    }

    pub fn vertex_count(&self) -> usize {
        self.vertex_count
    }

    pub fn raw_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Read one CLUT vertex (`0..vertex_count`) as normalized `[0.0, 1.0]` `f64` channels.
    pub fn read_vertex(&self, vertex: usize, out: &mut [f64]) -> Result<(), Error> {
        if vertex >= self.vertex_count || out.len() < self.out_channels {
            return Err(Error::Truncated);
        }
        let base = vertex.checked_mul(self.out_channels).ok_or(Error::Limit)?;
        for (ch, slot) in out.iter_mut().take(self.out_channels).enumerate() {
            let sample_idx = base + ch;
            *slot = match self.precision {
                Precision::U8 => sample_u8_norm_checked(self.bytes, sample_idx)?,
                Precision::U16 => sample_u16_norm_checked(self.bytes, sample_idx)?,
            };
        }
        Ok(())
    }

    /// Unpack the entire CLUT into normalized `[0.0, 1.0]` `f32` values for fast strip evaluation.
    pub fn unpack_f32(&self) -> Vec<f32> {
        let total = self.vertex_count.saturating_mul(self.out_channels);
        match self.precision {
            Precision::U8 => self
                .bytes
                .iter()
                .take(total)
                .map(|&b| f32::from(b) / 255.0)
                .collect(),
            Precision::U16 => self
                .bytes
                .as_chunks::<2>()
                .0
                .iter()
                .take(total)
                .map(|&pair| {
                    let v = u16::from_be_bytes(pair);
                    f32::from(v) / 65535.0
                })
                .collect(),
        }
    }
}

/// Tag encoding family of a decoded multidimensional LUT.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LutKind {
    Mft1,
    Mft2,
    MAb,
    MBa,
}

/// Ordered execution stage yielded by [`LutTag::stages`].
#[derive(Clone, Debug, PartialEq)]
pub enum LutStage<'a> {
    Curves(Vec<Curve<'a>>),
    Matrix(AffineMatrix),
    Clut(ClutView<'a>),
}

/// Decoded multidimensional LUT (`mft1`, `mft2`, `mAB `, or `mBA `).
#[derive(Clone, Debug, PartialEq)]
pub struct LutTag<'a> {
    pub kind: LutKind,
    pub in_channels: usize,
    pub out_channels: usize,
    pub lab_encoding: LabEncoding,
    b_or_in_curves: Vec<Curve<'a>>,
    matrix: Option<AffineMatrix>,
    m_curves: Option<Vec<Curve<'a>>>,
    clut: Option<ClutView<'a>>,
    a_or_out_curves: Option<Vec<Curve<'a>>>,
}

impl<'a> LutTag<'a> {
    /// Parse an `mft1`, `mft2`, `mAB `, or `mBA ` payload.
    pub fn parse(tag: &'a [u8], limits: &Limits) -> Result<Self, Error> {
        let sig = field::<4>(tag, 0)?;
        match &sig {
            b"mft1" => parse_mft1(tag, limits),
            b"mft2" => parse_mft2(tag, limits),
            b"mAB " => parse_mab_or_mba(tag, LutKind::MAb, sig, limits),
            b"mBA " => parse_mab_or_mba(tag, LutKind::MBa, sig, limits),
            _ => Err(Error::Payload(sig)),
        }
    }

    pub(super) fn parse_tag(
        tag: &'a [u8],
        tag_sig: Signature,
        limits: &Limits,
    ) -> Result<Self, Error> {
        let type_sig = field::<4>(tag, 0)?;
        if !matches!(&type_sig, b"mft1" | b"mft2" | b"mAB " | b"mBA ") {
            return Err(Error::Payload(tag_sig));
        }
        Self::parse(tag, limits)
    }

    pub fn clut(&self) -> Option<&ClutView<'a>> {
        self.clut.as_ref()
    }

    pub fn raw_matrix(&self) -> Option<&AffineMatrix> {
        self.matrix.as_ref()
    }

    /// Emit the canonical execution stages for this LUT given `input_space`.
    ///
    /// Per ICC.1 §10.8–10.9, the 3x3 matrix in `mft1` and `mft2` is applied only
    /// when `input_space == *b"XYZ "` and `self.in_channels == 3`. In `mAB ` and
    /// `mBA `, a present matrix stage is always active.
    pub fn stages(&self, input_space: Signature) -> Vec<LutStage<'a>> {
        match self.kind {
            LutKind::Mft1 | LutKind::Mft2 => self.mft_stages(input_space),
            LutKind::MAb => self.mab_stages(),
            LutKind::MBa => self.mba_stages(),
        }
    }

    fn mft_stages(&self, input_space: Signature) -> Vec<LutStage<'a>> {
        let mut stages = Vec::with_capacity(4);
        if input_space == *b"XYZ "
            && self.in_channels == 3
            && let Some(matrix) = self.matrix
            && !matrix.is_identity()
        {
            stages.push(LutStage::Matrix(matrix));
        }
        stages.push(LutStage::Curves(self.b_or_in_curves.clone()));
        if let Some(clut) = self.clut {
            stages.push(LutStage::Clut(clut));
        }
        if let Some(ref out_curves) = self.a_or_out_curves {
            stages.push(LutStage::Curves(out_curves.clone()));
        }
        stages
    }

    fn mab_stages(&self) -> Vec<LutStage<'a>> {
        let mut stages = Vec::with_capacity(5);
        if let (Some(a_curves), Some(clut)) = (&self.a_or_out_curves, self.clut) {
            stages.push(LutStage::Curves(a_curves.clone()));
            stages.push(LutStage::Clut(clut));
        }
        if let (Some(m_curves), Some(matrix)) = (&self.m_curves, self.matrix) {
            stages.push(LutStage::Curves(m_curves.clone()));
            stages.push(LutStage::Matrix(matrix));
        }
        stages.push(LutStage::Curves(self.b_or_in_curves.clone()));
        stages
    }

    fn mba_stages(&self) -> Vec<LutStage<'a>> {
        let mut stages = Vec::with_capacity(5);
        stages.push(LutStage::Curves(self.b_or_in_curves.clone()));
        if let (Some(matrix), Some(m_curves)) = (self.matrix, &self.m_curves) {
            stages.push(LutStage::Matrix(matrix));
            stages.push(LutStage::Curves(m_curves.clone()));
        }
        if let (Some(clut), Some(a_curves)) = (self.clut, &self.a_or_out_curves) {
            stages.push(LutStage::Clut(clut));
            stages.push(LutStage::Curves(a_curves.clone()));
        }
        stages
    }
}

/// Three-component RGB matrix-shaper model (`rXYZ`/`gXYZ`/`bXYZ` + `rTRC`/`gTRC`/`bTRC`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatrixTrc<'a> {
    /// Row-major `RGB_linear -> PCS_XYZ` primary matrix.
    pub matrix: [[f64; 3]; 3],
    pub curves: [Curve<'a>; 3],
}

impl MatrixTrc<'_> {
    /// Invert the 3x3 primary matrix (`PCS_XYZ -> RGB_linear`), returning `None` if singular.
    pub fn inverse_matrix(&self) -> Option<[[f64; 3]; 3]> {
        invert_3x3(&self.matrix)
    }

    /// Evaluate `Device RGB [0, 1]^3 -> PCS XYZ`.
    pub fn eval_forward(&self, rgb: [f64; 3]) -> [f64; 3] {
        let lin = [
            self.curves[0].eval(rgb[0]),
            self.curves[1].eval(rgb[1]),
            self.curves[2].eval(rgb[2]),
        ];
        mul_3x3(&self.matrix, lin)
    }

    /// Evaluate `PCS XYZ -> Device RGB [0, 1]^3` using a pre-inverted 3x3 matrix.
    pub fn eval_reverse(&self, inv_matrix: &[[f64; 3]; 3], pcs_xyz: [f64; 3]) -> [f64; 3] {
        let lin = mul_3x3(inv_matrix, pcs_xyz);
        [
            self.curves[0].eval_inv(lin[0]),
            self.curves[1].eval_inv(lin[1]),
            self.curves[2].eval_inv(lin[2]),
        ]
    }
}

/// Monochrome Gray TRC model (`kTRC`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrayTrc<'a> {
    pub curve: Curve<'a>,
}

impl GrayTrc<'_> {
    /// Evaluate `Gray [0, 1] -> normalized PCS luminance Y in [0, 1]`.
    pub fn eval_forward_y(&self, gray: f64) -> f64 {
        self.curve.eval(gray)
    }

    /// Evaluate `normalized PCS luminance Y in [0, 1] -> Gray [0, 1]`.
    pub fn eval_reverse_y(&self, y_norm: f64) -> f64 {
        self.curve.eval_inv(y_norm)
    }
}

/// Resolved profile transform model returned by [`super::Profile::select_a2b`] and
/// [`super::Profile::select_b2a`].
#[derive(Clone, Debug, PartialEq)]
pub enum DeviceTransform<'a> {
    Lut {
        signature: Signature,
        lut: LutTag<'a>,
    },
    MatrixTrc(MatrixTrc<'a>),
    GrayTrc(GrayTrc<'a>),
}

pub(super) fn subblock_slice<'a>(
    tag: &'a [u8],
    offsets: &[usize; 5],
    start: usize,
) -> Option<&'a [u8]> {
    let end = offsets
        .iter()
        .copied()
        .filter(|&s| s > start)
        .min()
        .unwrap_or(tag.len());
    tag.get(start..end)
}

#[derive(Clone, Copy)]
struct SplitPower {
    g: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
}

impl SplitPower {
    fn eval(self, x: f64) -> f64 {
        if x >= self.d {
            pow_nonneg(self.a * x + self.b, self.g) + self.e
        } else {
            self.c * x + self.f
        }
    }

    fn eval_inv(self, y: f64) -> Option<f64> {
        if !self.g.is_finite()
            || !self.a.is_finite()
            || !self.b.is_finite()
            || !self.c.is_finite()
            || !self.d.is_finite()
            || !self.e.is_finite()
            || !self.f.is_finite()
            || self.g <= EPS
            || self.a <= EPS
            || self.c < -EPS
        {
            return None;
        }
        if self.d <= 0.0 {
            return Some(inv_threshold_power(y, self.g, self.a, self.b, self.e));
        }
        if self.c.abs() <= EPS {
            if self.d >= 1.0 {
                return None;
            }
            let y_pow = pow_nonneg(self.a * self.d + self.b, self.g) + self.e;
            if y_pow + 1e-3 < self.f {
                return None;
            }
            return if y <= self.f {
                Some(0.0)
            } else {
                let shifted = (y - self.e).max(0.0);
                Some(((shifted.powf(1.0 / self.g) - self.b) / self.a).clamp(self.d, 1.0))
            };
        }
        if self.d >= 1.0 {
            return Some(((y - self.f) / self.c).clamp(0.0, 1.0));
        }
        let y_lin = self.c * self.d + self.f;
        let y_pow = pow_nonneg(self.a * self.d + self.b, self.g) + self.e;
        if y_pow + 1e-3 < y_lin {
            return None;
        }
        let split = 0.5 * (y_lin + y_pow);
        if y < split {
            Some(((y - self.f) / self.c).clamp(0.0, self.d))
        } else {
            let shifted = (y - self.e).max(0.0);
            Some(((shifted.powf(1.0 / self.g) - self.b) / self.a).clamp(self.d, 1.0))
        }
    }
}

fn clean_finite(v: f64) -> f64 {
    if v.is_finite() { v } else { 0.0 }
}

fn clamp_unit(v: f64) -> f64 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn pow_nonneg(base: f64, exp: f64) -> f64 {
    if !base.is_finite() || !exp.is_finite() || base <= 0.0 {
        return 0.0;
    }
    if (exp - 1.0).abs() <= EPS {
        return base;
    }
    clean_finite(base.powf(exp))
}

fn eval_threshold_power(x: f64, g: f64, a: f64, b: f64, offset: f64) -> f64 {
    if a.abs() <= EPS {
        return if b > 0.0 {
            pow_nonneg(b, g) + offset
        } else {
            offset
        };
    }
    let threshold = -b / a;
    let active = if a > 0.0 {
        x >= threshold
    } else {
        x <= threshold
    };
    if active {
        pow_nonneg(a * x + b, g) + offset
    } else {
        offset
    }
}

fn inv_threshold_power(y: f64, g: f64, a: f64, b: f64, offset: f64) -> f64 {
    let shifted = y - offset;
    if shifted <= 0.0 {
        (-b / a).clamp(0.0, 1.0)
    } else {
        ((shifted.powf(1.0 / g) - b) / a).clamp(0.0, 1.0)
    }
}

fn parse_curv_body(bytes: &[u8]) -> Result<Curve<'_>, Error> {
    let count = word(bytes, 8)?;
    match count {
        0 => Ok(Curve::Identity),
        1 => {
            let gamma = f64::from(u16::from_be_bytes(field::<2>(bytes, 12)?)) / 256.0;
            Ok(Curve::Gamma(gamma))
        }
        _ => {
            let byte_len = count.checked_mul(2).ok_or(Error::Limit)?;
            let table = segment(bytes, 12, byte_len)?;
            Ok(Curve::Sampled16 {
                count,
                bytes: table,
            })
        }
    }
}

fn parse_para_body(bytes: &[u8]) -> Result<ParametricCurve, Error> {
    let kind = short(bytes, 8)?;
    let g = s15_fixed_16(bytes, 12)?;
    match kind {
        0 => Ok(ParametricCurve::Type0 { g }),
        1 => Ok(ParametricCurve::Type1 {
            g,
            a: s15_fixed_16(bytes, 16)?,
            b: s15_fixed_16(bytes, 20)?,
        }),
        2 => Ok(ParametricCurve::Type2 {
            g,
            a: s15_fixed_16(bytes, 16)?,
            b: s15_fixed_16(bytes, 20)?,
            c: s15_fixed_16(bytes, 24)?,
        }),
        3 => Ok(ParametricCurve::Type3 {
            g,
            a: s15_fixed_16(bytes, 16)?,
            b: s15_fixed_16(bytes, 20)?,
            c: s15_fixed_16(bytes, 24)?,
            d: s15_fixed_16(bytes, 28)?,
        }),
        4 => Ok(ParametricCurve::Type4 {
            g,
            a: s15_fixed_16(bytes, 16)?,
            b: s15_fixed_16(bytes, 20)?,
            c: s15_fixed_16(bytes, 24)?,
            d: s15_fixed_16(bytes, 28)?,
            e: s15_fixed_16(bytes, 32)?,
            f: s15_fixed_16(bytes, 36)?,
        }),
        _ => Err(Error::Payload(*b"para")),
    }
}

fn sample_u16_norm(bytes: &[u8], index: usize) -> f64 {
    sample_u16_norm_checked(bytes, index).unwrap_or(0.0)
}

fn sample_u16_norm_checked(bytes: &[u8], index: usize) -> Result<f64, Error> {
    let off = index.checked_mul(2).ok_or(Error::Truncated)?;
    let raw = u16::from_be_bytes(field::<2>(bytes, off)?);
    Ok(f64::from(raw) / 65535.0)
}

fn sample_u8_norm(bytes: &[u8], index: usize) -> f64 {
    sample_u8_norm_checked(bytes, index).unwrap_or(0.0)
}

fn sample_u8_norm_checked(bytes: &[u8], index: usize) -> Result<f64, Error> {
    let raw = *bytes.get(index).ok_or(Error::Truncated)?;
    Ok(f64::from(raw) / 255.0)
}

fn eval_sampled(count: usize, x: f64, sample: impl Fn(usize) -> f64) -> f64 {
    if count == 0 {
        return x;
    }
    if count == 1 {
        return clamp_unit(sample(0));
    }
    let scaled = x * (count - 1) as f64;
    let lo = (scaled.floor() as usize).min(count - 1);
    let hi = (lo + 1).min(count - 1);
    let frac = scaled - lo as f64;
    let s0 = sample(lo);
    let s1 = sample(hi);
    clamp_unit(s0 + frac * (s1 - s0))
}

fn invert_sampled_fn(count: usize, y: f64, sample: impl Fn(usize) -> f64) -> f64 {
    if count <= 1 {
        return 0.0;
    }
    let first = sample(0);
    let last = sample(count - 1);
    if first <= last {
        invert_ascending(count, y, first, last, sample)
    } else {
        invert_descending(count, y, first, last, sample)
    }
}

fn invert_ascending(
    count: usize,
    y: f64,
    first: f64,
    last: f64,
    sample: impl Fn(usize) -> f64,
) -> f64 {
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
    clamp_unit((lo as f64 + frac) / (count - 1) as f64)
}

fn invert_descending(
    count: usize,
    y: f64,
    first: f64,
    last: f64,
    sample: impl Fn(usize) -> f64,
) -> f64 {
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
    clamp_unit((lo as f64 + frac) / (count - 1) as f64)
}

fn compute_clut_strides(active_dims: &[u8]) -> Result<([u8; 15], [usize; 15], usize), Error> {
    let mut dims = [0u8; 15];
    let mut strides = [0usize; 15];
    let mut vertex_count = 1usize;
    let count = active_dims.len();
    for ((&points_u8, dim_slot), stride_slot) in active_dims
        .iter()
        .zip(&mut dims[..count])
        .zip(&mut strides[..count])
        .rev()
    {
        let points = usize::from(points_u8);
        if points < 2 {
            return Err(Error::Directory);
        }
        *dim_slot = points_u8;
        *stride_slot = vertex_count;
        vertex_count = vertex_count.checked_mul(points).ok_or(Error::Limit)?;
    }
    Ok((dims, strides, vertex_count))
}

fn parse_matrix_3x3(b: &[u8], offset: usize) -> Result<AffineMatrix, Error> {
    Ok(AffineMatrix {
        linear: [
            [
                s15_fixed_16(b, offset)?,
                s15_fixed_16(b, offset + 4)?,
                s15_fixed_16(b, offset + 8)?,
            ],
            [
                s15_fixed_16(b, offset + 12)?,
                s15_fixed_16(b, offset + 16)?,
                s15_fixed_16(b, offset + 20)?,
            ],
            [
                s15_fixed_16(b, offset + 24)?,
                s15_fixed_16(b, offset + 28)?,
                s15_fixed_16(b, offset + 32)?,
            ],
        ],
        offset: [0.0; 3],
    })
}

fn parse_matrix_3x4(b: &[u8], offset: usize) -> Result<AffineMatrix, Error> {
    let mut mat = parse_matrix_3x3(b, offset)?;
    mat.offset = [
        s15_fixed_16(b, offset + 36)?,
        s15_fixed_16(b, offset + 40)?,
        s15_fixed_16(b, offset + 44)?,
    ];
    Ok(mat)
}

fn parse_mft1<'a>(b: &'a [u8], limits: &Limits) -> Result<LutTag<'a>, Error> {
    let [inc, out] = field::<2>(b, 8)?.map(usize::from);
    if !(1..=15).contains(&inc) || !(1..=15).contains(&out) {
        return Err(Error::Payload(*b"mft1"));
    }
    let grid_pt = field::<1>(b, 10)?[0];
    let matrix = parse_matrix_3x3(b, 12)?;
    let in_bytes_len = inc.checked_mul(256).ok_or(Error::Limit)?;
    let in_raw = segment(b, 48, in_bytes_len)?;
    let in_curves: Vec<Curve<'a>> = in_raw
        .as_chunks::<256>()
        .0
        .iter()
        .map(|bytes| Curve::Sampled8 { bytes })
        .collect();

    let dims = [grid_pt; 15];
    let clut_start = 48 + in_bytes_len;
    let clut_tail = b.get(clut_start..).ok_or(Error::Truncated)?;
    let clut = ClutView::new(&dims[..inc], inc, out, Precision::U8, clut_tail, limits)?;

    let out_start = clut_start
        .checked_add(clut.raw_bytes().len())
        .ok_or(Error::Limit)?;
    let out_bytes_len = out.checked_mul(256).ok_or(Error::Limit)?;
    let out_raw = segment(b, out_start, out_bytes_len)?;
    let out_curves: Vec<Curve<'a>> = out_raw
        .as_chunks::<256>()
        .0
        .iter()
        .map(|bytes| Curve::Sampled8 { bytes })
        .collect();

    Ok(LutTag {
        kind: LutKind::Mft1,
        in_channels: inc,
        out_channels: out,
        lab_encoding: LabEncoding::V4FullRange,
        b_or_in_curves: in_curves,
        matrix: Some(matrix),
        m_curves: None,
        clut: Some(clut),
        a_or_out_curves: Some(out_curves),
    })
}

fn parse_mft2<'a>(b: &'a [u8], limits: &Limits) -> Result<LutTag<'a>, Error> {
    let [inc, out] = field::<2>(b, 8)?.map(usize::from);
    if !(1..=15).contains(&inc) || !(1..=15).contains(&out) {
        return Err(Error::Payload(*b"mft2"));
    }
    let grid_pt = field::<1>(b, 10)?[0];
    let matrix = parse_matrix_3x3(b, 12)?;
    let n = short(b, 48)?;
    let m = short(b, 50)?;
    if !(2..=4096).contains(&n) || !(2..=4096).contains(&m) {
        return Err(Error::Payload(*b"mft2"));
    }
    let in_row_bytes = n * 2;
    let in_bytes_len = inc.checked_mul(in_row_bytes).ok_or(Error::Limit)?;
    let in_raw = segment(b, 52, in_bytes_len)?;
    let in_curves: Vec<Curve<'a>> = in_raw
        .chunks_exact(in_row_bytes)
        .map(|bytes| Curve::Sampled16 { count: n, bytes })
        .collect();

    let dims = [grid_pt; 15];
    let clut_start = 52 + in_bytes_len;
    let clut_tail = b.get(clut_start..).ok_or(Error::Truncated)?;
    let clut = ClutView::new(&dims[..inc], inc, out, Precision::U16, clut_tail, limits)?;

    let out_start = clut_start
        .checked_add(clut.raw_bytes().len())
        .ok_or(Error::Limit)?;
    let out_row_bytes = m * 2;
    let out_bytes_len = out.checked_mul(out_row_bytes).ok_or(Error::Limit)?;
    let out_raw = segment(b, out_start, out_bytes_len)?;
    let out_curves: Vec<Curve<'a>> = out_raw
        .chunks_exact(out_row_bytes)
        .map(|bytes| Curve::Sampled16 { count: m, bytes })
        .collect();

    Ok(LutTag {
        kind: LutKind::Mft2,
        in_channels: inc,
        out_channels: out,
        lab_encoding: LabEncoding::V2Lut16,
        b_or_in_curves: in_curves,
        matrix: Some(matrix),
        m_curves: None,
        clut: Some(clut),
        a_or_out_curves: Some(out_curves),
    })
}

fn parse_mab_or_mba<'a>(
    b: &'a [u8],
    kind: LutKind,
    sig: Signature,
    limits: &Limits,
) -> Result<LutTag<'a>, Error> {
    let (inc, out, ac, bc, offsets) = validate_mab_header(b, sig)?;
    let [b_off, mat_off, m_off, clut_off, a_off] = offsets;
    let b_curves =
        parse_optional_curves(b, sig, &offsets, b_off, bc)?.ok_or(Error::Payload(sig))?;
    let matrix = parse_optional_matrix(b, sig, &offsets, mat_off)?;
    let m_curves = parse_optional_curves(b, sig, &offsets, m_off, bc)?;
    let clut = parse_optional_clut(b, sig, &offsets, clut_off, inc, out, limits)?;
    let a_curves = parse_optional_curves(b, sig, &offsets, a_off, ac)?;

    Ok(LutTag {
        kind,
        in_channels: inc,
        out_channels: out,
        lab_encoding: LabEncoding::V4FullRange,
        b_or_in_curves: b_curves,
        matrix,
        m_curves,
        clut,
        a_or_out_curves: a_curves,
    })
}

fn parse_optional_curves<'a>(
    tag: &'a [u8],
    sig: Signature,
    offsets: &[usize; 5],
    start: usize,
    count: usize,
) -> Result<Option<Vec<Curve<'a>>>, Error> {
    if start == 0 {
        return Ok(None);
    }
    let sub = subblock_slice(tag, offsets, start).ok_or(Error::Payload(sig))?;
    let mut curves = Vec::with_capacity(count);
    let mut pos = 0usize;
    for _ in 0..count {
        let tail = sub.get(pos..).ok_or(Error::Truncated)?;
        let (curve, len) = Curve::parse(tail)?;
        curves.push(curve);
        pos = pos
            .checked_add(len.next_multiple_of(4))
            .ok_or(Error::Limit)?;
    }
    Ok(Some(curves))
}

fn parse_optional_matrix(
    tag: &[u8],
    sig: Signature,
    offsets: &[usize; 5],
    start: usize,
) -> Result<Option<AffineMatrix>, Error> {
    if start == 0 {
        return Ok(None);
    }
    let sub = subblock_slice(tag, offsets, start).ok_or(Error::Payload(sig))?;
    Ok(Some(parse_matrix_3x4(sub, 0)?))
}

fn parse_optional_clut<'a>(
    tag: &'a [u8],
    sig: Signature,
    offsets: &[usize; 5],
    start: usize,
    inc: usize,
    out: usize,
    limits: &Limits,
) -> Result<Option<ClutView<'a>>, Error> {
    if start == 0 {
        return Ok(None);
    }
    let sub = subblock_slice(tag, offsets, start).ok_or(Error::Payload(sig))?;
    let points = field::<16>(sub, 0)?;
    let precision = match field::<1>(sub, 16)?[0] {
        1 => Precision::U8,
        2 => Precision::U16,
        _ => return Err(Error::Payload(sig)),
    };
    let payload = sub.get(20..).ok_or(Error::Truncated)?;
    let dims = points.get(..inc).ok_or(Error::Payload(sig))?;
    Ok(Some(ClutView::new(
        dims, inc, out, precision, payload, limits,
    )?))
}

fn mul_3x3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| clean_finite(m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]))
}

fn invert_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= EPS {
        return None;
    }
    let inv_det = 1.0 / det;
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    if inv.iter().flatten().all(|v| v.is_finite()) {
        Some(inv)
    } else {
        None
    }
}
