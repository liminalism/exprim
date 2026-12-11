//! Provenance-labeled spot color preview resolution (Track D Tiers 1–2).
//!
//! Replaces uncharacterized FNV-hashed spot visualization with a tiered,
//! strictly provenance-labeled pipeline:
//!
//! - **Tier 2 (`NamedColorIcc`):** Operator-supplied ICC `namedColor2Type`
//!   (`ncl2`) spot libraries resolved into PCS `Lab`/`XYZ` and linearly ramped
//!   in white-normalized XYZ between substrate white and 100% solid.
//! - **Tier 1 (`AuthoredAlternate`):** PDF `/Separation` and `/DeviceN`
//!   alternate color space + tint transform extracted from `RetainedPagePrint`,
//!   pre-tabulated at 257 uniform tint steps into `Lab<IccD50>` and display RGB.
//! - **Fallback (`UncharacterizedFallback`):** Deterministic FNV-1a
//!   `SPOT_PALETTE`, retained strictly as a last resort when neither Tier 2 nor
//!   Tier 1 data is available.
//!
//! Whenever a Tier 1 or Tier 2 spot overlaps non-zero process CMYK (or another
//! active spot ink), an approximate multiplicative tristimulus transmittance
//! blend is rendered and explicitly flagged as
//! [`SpotOverprintModel::ApproximateOverprint`] with
//! `spot_mixture_uncharacterized = true`.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    num::NonZeroU32,
    sync::Arc,
};

use exprim_color::cie::{IccD50, Lab, WhitePoint, Xyz, metrics::delta_e_2000};
use exprim_color::cmm::{Intent, Options, Transform, builtin, channels, production_backend};
use exprim_color::icc::{Limits, Profile};
use exprim_core::{
    document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext},
    object::{Dictionary, PdfObject},
    print_ir::{
        ColorSpaceDeclaration, ColorSpaceId, PrintPatternKind, RetainedPagePrint,
        inspect_page_print,
    },
    source::OwnedBytesSource,
};
use serde::{Deserialize, Serialize};

use crate::{
    ArgumentError, Cancellation, Error, PrintDocument,
    proof::{profile_error, transform_error},
};

/// Number of uniform tint samples (`0..=256`, representing `t = k / 256.0`).
pub const TINT_LUT_LEN: usize = 257;

/// Diagnostic note attached when Tier 1 spot ink overlaps process CMYK or another spot.
pub(crate) const TIER1_OVERPRINT_NOTE: &str = "Spot ink preview uses authored alternate colorimetry over paper; spot-over-CMYK overlap uses approximate multiplicative XYZ preview (not physical spectral overprint).";

/// Diagnostic note attached when Tier 2 `ncl2` spot ink overlaps process CMYK or another spot.
pub(crate) const TIER2_OVERPRINT_NOTE: &str = "Spot ink preview uses ICC ncl2 named-color colorimetry over paper; spot-over-CMYK overlap uses approximate multiplicative XYZ preview (not physical spectral overprint).";

/// Diagnostic note attached when Tier 2 `ncl2` renders an intermediate tint (`0 < ink < 65535`).
pub(crate) const TIER2_INTERMEDIATE_TINT_NOTE: &str = "Intermediate tint tone-value-increase (TVI) is linearly estimated in XYZ from the 100% solid ncl2 coordinate.";

/// Diagnostic note attached when a spot falls back to the FNV visualization palette.
pub(crate) const FALLBACK_NOTE: &str = "No authored alternate or ICC ncl2 entry available; rendered with deterministic uncharacterized visualization palette.";

/// Deterministic visualization palette for uncharacterized spot inks.
const SPOT_PALETTE: [[u8; 3]; 6] = [
    [0, 170, 160],
    [225, 130, 20],
    [150, 70, 220],
    [225, 70, 95],
    [45, 175, 80],
    [55, 120, 235],
];

/// Authoritative provenance tier for how a spot colorant's display appearance
/// was derived. Ordered from lowest to highest colorimetric fidelity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotPreviewTier {
    /// Deterministic FNV-hashed visualization marker (`SPOT_PALETTE`).
    /// Never calibrated colorimetry; used only when no authored alternate,
    /// `ncl2` entry, or spectral measurement is available (e.g., raw external
    /// TIFF plates loaded without PDF metadata).
    UncharacterizedFallback,
    /// Evaluated from the PDF's authored `/Separation` or `/DeviceN` alternate
    /// color space and tint transform (`exprim_core::print_ir::ColorSpaceDeclaration`)
    /// into `Lab<IccD50>` and then through the display ICC profile.
    AuthoredAlternate,
    /// Resolved from an operator- or job-supplied ICC `namedColor2Type` (`ncl2`)
    /// spot library into PCS `Lab`/`XYZ` and then through the display ICC profile.
    NamedColorIcc,
    /// Computed from ISO 17972-4 (CxF/X-4) measured reflectance spectra via
    /// Kubelka-Munk / Yule-Nielsen spectral overprint integration (`color-spectral`).
    SpectralOverprint,
}

/// How a spot ink was combined with underlying process CMYK or other spot inks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotOverprintModel {
    /// Spot stood alone over unprinted substrate (`process_cmyk == [0, 0, 0, 0]`
    /// and no other active spot ink at this pixel).
    StandaloneOverPaper,
    /// Approximate non-spectral blending over process CMYK or another spot ink
    /// (multiplicative linear-XYZ or tint-weighted preview). Not a physical
    /// overprint measurement.
    ApproximateOverprint,
    /// Physical spectral overprint prediction from measured reflectance spectra
    /// (Tier 3 `color-spectral` only).
    SpectralKubelkaMunkYuleNielsen,
    /// Uncharacterized RGB alpha blend (Tier 0 fallback only).
    UncharacterizedRgbAlpha,
}

/// Resolution precedence between operator-supplied ICC `ncl2` libraries (Tier 2)
/// and PDF-authored `/Separation` / `/DeviceN` alternates (Tier 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotPreviewPolicy {
    /// Default: operator-supplied Tier 2 `NamedColorIcc` libraries take
    /// precedence over PDF-authored Tier 1 alternates.
    #[default]
    PreferNamedColorIcc,
    /// Opt-in: PDF-authored Tier 1 alternates take precedence over Tier 2
    /// `NamedColorIcc` libraries.
    PreferAuthoredAlternate,
}

/// Per-spot provenance record attached to [`crate::plate_proof::PlateProofProvenance`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotPreviewProvenance {
    pub plate_name: String,
    pub tier: SpotPreviewTier,
    pub overprint_model: SpotOverprintModel,
    /// SHA-256 of the ICC `ncl2` profile or CxF/X-4 source when Tier 2 or 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_sha256: Option<String>,
    /// Matched entry name inside the `ncl2` table or CxF collection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_name: Option<String>,
    /// Short human-readable explanation of any degradation (e.g., conflicting
    /// `/Separation` definitions on the page, or spot overlapping CMYK without
    /// spectral data).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Pre-evaluated 257-entry tint ramp extracted from a PDF `/Separation` or
/// `/DeviceN` alternate color space.
#[derive(Debug, Clone, PartialEq)]
pub enum AuthoredSpotSamples {
    /// Device-independent `Lab<IccD50>` ramp (from `Lab`, `CalGray`, `CalRGB`,
    /// `ICCBased`, `DeviceRGB`/`DefaultRGB`, or `DeviceGray`/`DefaultGray`).
    Lab(Box<[[f64; 3]; TINT_LUT_LEN]>),
    /// Press-dependent `DeviceCMYK` 16-bit ink ramp, evaluated through the
    /// active session's press ICC profile.
    DeviceCmyk(Box<[[u16; 4]; TINT_LUT_LEN]>),
}

/// Authored spot ink preview definition extracted from a PDF page.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthoredSpotSpec {
    pub plate_name: String,
    pub alternate_family: String,
    pub samples: AuthoredSpotSamples,
    /// Diagnostic warning recorded if conflicting declarations for the same
    /// spot name appeared on the page.
    pub conflict_note: Option<String>,
}

/// Immutable ICC `namedColor2Type` (`ncl2`) spot-color lookup library attached
/// to [`crate::plate_proof::PlateProofSession`].
#[derive(Debug, Clone)]
pub struct NamedColorLibrary {
    sha256: String,
    exact: BTreeMap<String, Lab<IccD50>>,
    normalized: BTreeMap<String, (String, Lab<IccD50>)>,
}

impl NamedColorLibrary {
    /// Parse an ICC profile containing an `ncl2` tag (class `nmcl` or any valid
    /// ICC v2/v4 profile carrying `ncl2` with `Lab ` or `XYZ ` PCS).
    pub fn from_icc(bytes: &[u8]) -> Result<Self, Error> {
        let profile = Profile::parse(bytes, &Limits::default())
            .map_err(|error| profile_error("named color", &error))?;
        let table = profile
            .named_colors()
            .map_err(|error| profile_error("named color", &error))?
            .ok_or(Error::InvalidArgument(ArgumentError::ProofBytes {
                role: "named color",
                reason: "missing ncl2 tag",
            }))?;

        if !matches!(&table.pcs, b"Lab " | b"XYZ ") {
            return Err(Error::InvalidArgument(ArgumentError::ProofBytes {
                role: "named color",
                reason: "unsupported PCS",
            }));
        }

        let mut exact = BTreeMap::new();
        let mut normalized = BTreeMap::new();
        for entry in table.iter() {
            let name = table.full_name(&entry);
            if name.trim().is_empty() {
                continue;
            }
            let lab = if table.pcs == *b"Lab " {
                let Some([l, a, b]) = table.pcs_lab(&entry) else {
                    continue;
                };
                let Ok(lab) = Lab::<IccD50>::new(l, a, b) else {
                    continue;
                };
                lab
            } else {
                let Some([x, y, z]) = table.pcs_xyz(&entry) else {
                    continue;
                };
                let Ok(xyz) = Xyz::<IccD50>::new(x, y, z) else {
                    continue;
                };
                let Ok(lab) = xyz.to_lab() else {
                    continue;
                };
                lab
            };

            exact.entry(name.clone()).or_insert(lab);
            let norm = normalize_spot_name(&name);
            normalized.entry(norm).or_insert((name, lab));
        }

        Ok(Self {
            sha256: profile.hash(),
            exact,
            normalized,
        })
    }

    /// SHA-256 hex digest of the source ICC profile bytes.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Number of unique exact named colors loaded from this library.
    pub fn len(&self) -> usize {
        self.exact.len()
    }

    /// True when the library contains no named color entries.
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    /// Look up `spot_name` using exact UTF-8 match first, then ASCII
    /// case-insensitive trim + collapsed-whitespace normalization.
    ///
    /// Substrate suffixes (such as `" C"` vs `" U"`) are never stripped or
    /// fuzzy-matched.
    pub fn lookup(&self, spot_name: &str) -> Option<(&str, Lab<IccD50>)> {
        if let Some((canonical, &lab)) = self.exact.get_key_value(spot_name) {
            return Some((canonical.as_str(), lab));
        }
        let norm = normalize_spot_name(spot_name);
        self.normalized
            .get(&norm)
            .map(|(canonical, lab)| (canonical.as_str(), *lab))
    }
}

fn normalize_spot_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for word in name.split_ascii_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&word.to_ascii_lowercase());
    }
    out
}

/// Pre-tabulated 257-entry spot appearance LUT compiled for a specific
/// [`crate::plate_proof::PlateProofSession`].
pub(crate) struct ResolvedSpotLut {
    pub tier: SpotPreviewTier,
    pub library_sha256: Option<String>,
    pub matched_name: Option<String>,
    pub conflict_note: Option<String>,
    pub lab: [[f64; 3]; TINT_LUT_LEN],
    pub xyz: [[f64; 3]; TINT_LUT_LEN],
    pub display_rgb16: [[u16; 3]; TINT_LUT_LEN],
}

impl ResolvedSpotLut {
    pub(crate) fn eval_lab(&self, ink: u16) -> [f64; 3] {
        let (idx, frac) = lut_pos(ink);
        lerp_f64_3(self.lab[idx], self.lab[idx + 1], frac)
    }

    pub(crate) fn eval_xyz(&self, ink: u16) -> [f64; 3] {
        let (idx, frac) = lut_pos(ink);
        lerp_f64_3(self.xyz[idx], self.xyz[idx + 1], frac)
    }

    pub(crate) fn eval_display_rgb16(&self, ink: u16) -> [u16; 3] {
        let (idx, frac) = lut_pos(ink);
        lerp_u16_3(self.display_rgb16[idx], self.display_rgb16[idx + 1], frac)
    }
}

/// Resolved preview strategy for one spot plate in a session.
pub(crate) enum ResolvedSpotPreview {
    Characterized(Box<ResolvedSpotLut>),
    Fallback { tint: [u8; 3] },
}

impl ResolvedSpotPreview {
    pub(crate) fn tier(&self) -> SpotPreviewTier {
        match self {
            Self::Characterized(lut) => lut.tier,
            Self::Fallback { .. } => SpotPreviewTier::UncharacterizedFallback,
        }
    }
}

/// Compile a [`ResolvedSpotPreview`] for `plate_name` according to `policy`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_spot_preview(
    plate_name: &str,
    authored: Option<&AuthoredSpotSpec>,
    libraries: &[NamedColorLibrary],
    policy: SpotPreviewPolicy,
    paper_xyz: [f64; 3],
    press_to_lab: &Transform,
    press_to_display: &Transform,
    lab_to_display: &Transform,
) -> Result<ResolvedSpotPreview, Error> {
    let try_tier2 = || -> Result<Option<ResolvedSpotPreview>, Error> {
        for library in libraries {
            if let Some((canonical, solid_lab)) = library.lookup(plate_name) {
                let lut = build_tier2_lut(
                    solid_lab,
                    paper_xyz,
                    lab_to_display,
                    library.sha256().to_owned(),
                    canonical.to_owned(),
                )?;
                return Ok(Some(ResolvedSpotPreview::Characterized(Box::new(lut))));
            }
        }
        Ok(None)
    };

    let try_tier1 = || -> Result<Option<ResolvedSpotPreview>, Error> {
        let Some(spec) = authored else {
            return Ok(None);
        };
        let lut = build_tier1_lut(spec, press_to_lab, press_to_display, lab_to_display)?;
        Ok(Some(ResolvedSpotPreview::Characterized(Box::new(lut))))
    };

    match policy {
        SpotPreviewPolicy::PreferNamedColorIcc => {
            if let Some(resolved) = try_tier2()? {
                return Ok(resolved);
            }
            if let Some(resolved) = try_tier1()? {
                return Ok(resolved);
            }
        }
        SpotPreviewPolicy::PreferAuthoredAlternate => {
            if let Some(resolved) = try_tier1()? {
                return Ok(resolved);
            }
            if let Some(resolved) = try_tier2()? {
                return Ok(resolved);
            }
        }
    }

    Ok(ResolvedSpotPreview::Fallback {
        tint: spot_tint(plate_name),
    })
}

fn build_tier1_lut(
    spec: &AuthoredSpotSpec,
    press_to_lab: &Transform,
    press_to_display: &Transform,
    lab_to_display: &Transform,
) -> Result<ResolvedSpotLut, Error> {
    let mut lab = [[0.0f64; 3]; TINT_LUT_LEN];
    let mut xyz = [[0.0f64; 3]; TINT_LUT_LEN];
    let mut display_rgb16 = [[0u16; 3]; TINT_LUT_LEN];

    match &spec.samples {
        AuthoredSpotSamples::Lab(lab_samples) => {
            let mut lab16_flat = Vec::with_capacity(TINT_LUT_LEN * 3);
            for (idx, &components) in lab_samples.iter().enumerate() {
                let parsed = Lab::<IccD50>::new(components[0], components[1], components[2])
                    .map_err(|error| Error::Document(error.to_string()))?;
                let parsed_xyz = parsed
                    .to_xyz()
                    .map_err(|error| Error::Document(error.to_string()))?;
                lab[idx] = parsed.components();
                xyz[idx] = parsed_xyz.components();
                lab16_flat.extend_from_slice(&lab_to_u16(parsed));
            }
            let mut rgb16_flat = vec![0u16; TINT_LUT_LEN * 3];
            lab_to_display
                .apply(&lab16_flat, &mut rgb16_flat)
                .map_err(|error| transform_error("spot Lab to display", &error))?;
            for (dst, &chunk) in display_rgb16.iter_mut().zip(rgb16_flat.as_chunks::<3>().0) {
                *dst = chunk;
            }
        }
        AuthoredSpotSamples::DeviceCmyk(cmyk_samples) => {
            let mut cmyk_flat = Vec::with_capacity(TINT_LUT_LEN * 4);
            for sample in cmyk_samples.iter() {
                cmyk_flat.extend_from_slice(sample);
            }
            let mut lab16_flat = vec![0u16; TINT_LUT_LEN * 3];
            press_to_lab
                .apply(&cmyk_flat, &mut lab16_flat)
                .map_err(|error| transform_error("spot CMYK to Lab", &error))?;
            let mut rgb16_flat = vec![0u16; TINT_LUT_LEN * 3];
            press_to_display
                .apply(&cmyk_flat, &mut rgb16_flat)
                .map_err(|error| transform_error("spot CMYK to display", &error))?;

            for idx in 0..TINT_LUT_LEN {
                let base = idx * 3;
                let parsed =
                    lab_from_u16([lab16_flat[base], lab16_flat[base + 1], lab16_flat[base + 2]])
                        .map_err(|error| Error::Document(error.to_string()))?;
                let parsed_xyz = parsed
                    .to_xyz()
                    .map_err(|error| Error::Document(error.to_string()))?;
                lab[idx] = parsed.components();
                xyz[idx] = parsed_xyz.components();
                display_rgb16[idx] = [rgb16_flat[base], rgb16_flat[base + 1], rgb16_flat[base + 2]];
            }
        }
    }

    Ok(ResolvedSpotLut {
        tier: SpotPreviewTier::AuthoredAlternate,
        library_sha256: None,
        matched_name: None,
        conflict_note: spec.conflict_note.clone(),
        lab,
        xyz,
        display_rgb16,
    })
}

fn build_tier2_lut(
    solid_lab: Lab<IccD50>,
    paper_xyz: [f64; 3],
    lab_to_display: &Transform,
    library_sha256: String,
    matched_name: String,
) -> Result<ResolvedSpotLut, Error> {
    let solid_xyz = solid_lab
        .to_xyz()
        .map_err(|error| Error::Document(error.to_string()))?
        .components();

    let mut lab = [[0.0f64; 3]; TINT_LUT_LEN];
    let mut xyz = [[0.0f64; 3]; TINT_LUT_LEN];
    let mut lab16_flat = Vec::with_capacity(TINT_LUT_LEN * 3);

    for k in 0..TINT_LUT_LEN {
        let t = k as f64 / 256.0;
        let inv = 1.0 - t;
        let sample_xyz = [
            (inv * paper_xyz[0] + t * solid_xyz[0]).max(0.0),
            (inv * paper_xyz[1] + t * solid_xyz[1]).max(0.0),
            (inv * paper_xyz[2] + t * solid_xyz[2]).max(0.0),
        ];
        let sample_lab = if k == TINT_LUT_LEN - 1 {
            solid_lab
        } else {
            Xyz::<IccD50>::new(sample_xyz[0], sample_xyz[1], sample_xyz[2])
                .and_then(Xyz::to_lab)
                .map_err(|error| Error::Document(error.to_string()))?
        };
        xyz[k] = sample_xyz;
        lab[k] = sample_lab.components();
        lab16_flat.extend_from_slice(&lab_to_u16(sample_lab));
    }

    let mut rgb16_flat = vec![0u16; TINT_LUT_LEN * 3];
    lab_to_display
        .apply(&lab16_flat, &mut rgb16_flat)
        .map_err(|error| transform_error("ncl2 Lab to display", &error))?;

    let mut display_rgb16 = [[0u16; 3]; TINT_LUT_LEN];
    for (dst, &chunk) in display_rgb16.iter_mut().zip(rgb16_flat.as_chunks::<3>().0) {
        *dst = chunk;
    }

    Ok(ResolvedSpotLut {
        tier: SpotPreviewTier::NamedColorIcc,
        library_sha256: Some(library_sha256),
        matched_name: Some(matched_name),
        conflict_note: None,
        lab,
        xyz,
        display_rgb16,
    })
}

/// Multiplicative white-normalized tristimulus transmittance blend over
/// substrate white `paper_xyz`, returning ICC v4 `Lab16` coordinates for
/// `lab_to_display`.
pub(crate) fn mix_multiplicative_xyz_to_lab16(
    paper_xyz: [f64; 3],
    base_xyz: Option<[f64; 3]>,
    spot_xyzs: &[[f64; 3]],
) -> Result<[u16; 3], exprim_color::cie::Error> {
    let w = safe_paper_white(paper_xyz);
    let mut ratio = match base_xyz {
        Some(base) => [
            (base[0] / w[0]).clamp(0.0, 2.0),
            (base[1] / w[1]).clamp(0.0, 2.0),
            (base[2] / w[2]).clamp(0.0, 2.0),
        ],
        None => [1.0, 1.0, 1.0],
    };
    for spot in spot_xyzs {
        ratio[0] *= (spot[0] / w[0]).clamp(0.0, 2.0);
        ratio[1] *= (spot[1] / w[1]).clamp(0.0, 2.0);
        ratio[2] *= (spot[2] / w[2]).clamp(0.0, 2.0);
    }
    let mixed_xyz = Xyz::<IccD50>::new(
        (w[0] * ratio[0]).max(0.0),
        (w[1] * ratio[1]).max(0.0),
        (w[2] * ratio[2]).max(0.0),
    )?;
    let mixed_lab = mixed_xyz.to_lab()?;
    Ok(lab_to_u16(mixed_lab))
}

pub(crate) fn safe_paper_white(paper_xyz: [f64; 3]) -> [f64; 3] {
    if paper_xyz
        .iter()
        .all(|&v| v.is_finite() && v > 1e-4 && v <= 2.0)
    {
        paper_xyz
    } else {
        IccD50::XYZ
    }
}

pub(crate) fn lab_from_u16([l, a, b]: [u16; 3]) -> Result<Lab<IccD50>, exprim_color::cie::Error> {
    Lab::new(
        f64::from(l) * 100.0 / 65_535.0,
        f64::from(a) / 257.0 - 128.0,
        f64::from(b) / 257.0 - 128.0,
    )
}

pub(crate) fn lab_to_u16(lab: Lab<IccD50>) -> [u16; 3] {
    let [l, a, b] = lab.components();
    [
        ((l.clamp(0.0, 100.0) / 100.0) * 65_535.0).round() as u16,
        ((a.clamp(-128.0, 127.0) + 128.0) * 257.0).round() as u16,
        ((b.clamp(-128.0, 127.0) + 128.0) * 257.0).round() as u16,
    ]
}

pub(crate) fn spot_tint(name: &str) -> [u8; 3] {
    let mut hash: u32 = 2_166_136_261;
    for byte in name.as_bytes() {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(16_777_619);
    }
    SPOT_PALETTE[(hash as usize) % SPOT_PALETTE.len()]
}

pub(crate) fn blend_spot_tint(base: [u8; 3], tint: [u8; 3], ink: u16) -> [u8; 3] {
    let alpha = (f64::from(ink) / 65_535.0) * 0.75;
    let inv = 1.0 - alpha;
    [
        (f64::from(base[0]) * inv + f64::from(tint[0]) * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
        (f64::from(base[1]) * inv + f64::from(tint[1]) * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
        (f64::from(base[2]) * inv + f64::from(tint[2]) * alpha)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

fn lut_pos(ink: u16) -> (usize, f64) {
    if ink == u16::MAX {
        return (TINT_LUT_LEN - 2, 1.0);
    }
    let scaled = (f64::from(ink) / 65_535.0) * 256.0;
    let idx = (scaled.floor() as usize).min(TINT_LUT_LEN - 2);
    let frac = (scaled - idx as f64).clamp(0.0, 1.0);
    (idx, frac)
}

fn lerp_f64_3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let inv = 1.0 - t;
    [
        a[0] * inv + b[0] * t,
        a[1] * inv + b[1] * t,
        a[2] * inv + b[2] * t,
    ]
}

fn lerp_u16_3(a: [u16; 3], b: [u16; 3], t: f64) -> [u16; 3] {
    let inv = 1.0 - t;
    [
        (f64::from(a[0]) * inv + f64::from(b[0]) * t)
            .round()
            .clamp(0.0, 65_535.0) as u16,
        (f64::from(a[1]) * inv + f64::from(b[1]) * t)
            .round()
            .clamp(0.0, 65_535.0) as u16,
        (f64::from(a[2]) * inv + f64::from(b[2]) * t)
            .round()
            .clamp(0.0, 65_535.0) as u16,
    ]
}

// ---------------------------------------------------------------------------
// Tier 1: Extracting authored /Separation & /DeviceN definitions from PDF
// ---------------------------------------------------------------------------

/// Extract Tier 1 authored spot definitions for one-based `page` of `document`.
///
/// Non-cancellation inspection failures degrade gracefully to an empty map plus
/// a diagnostic warning so plate loading never fails solely due to spot preview
/// metadata extraction.
pub(crate) fn extract_authored_spots(
    document: &PrintDocument,
    page: NonZeroU32,
    cancellation: &Cancellation,
) -> Result<(BTreeMap<String, AuthoredSpotSpec>, Vec<String>), Error> {
    document.check_both(cancellation)?;

    let bytes: Arc<[u8]> = Arc::from(document.pdf_bytes());
    let doc_limits = DocumentLimits {
        max_pages: document.limits().max_pages,
        ..DocumentLimits::default()
    };
    let snapshot = match DocumentSnapshot::open(Arc::new(OwnedBytesSource::new(bytes)), doc_limits)
    {
        Ok(snapshot) => snapshot,
        Err(error) => {
            return Ok((
                BTreeMap::new(),
                vec![format!(
                    "Authored spot alternate extraction unavailable: {error}"
                )],
            ));
        }
    };

    let page_index = PageIndex(page.get() - 1);
    let mut ctx = ParseContext::new();
    let cancel_flag = cancellation
        .flag()
        .or_else(|| document.limits().cancellation.clone());
    ctx.set_cancellation_flag(cancel_flag);

    let retained = match inspect_page_print(
        &snapshot,
        page_index,
        &mut ctx,
        &document.limits().retention,
    ) {
        Ok(retained) => retained,
        Err(_) if ctx.is_cancelled() || cancellation.is_cancelled() => {
            return Err(Error::Cancelled);
        }
        Err(error) => {
            return Ok((
                BTreeMap::new(),
                vec![format!(
                    "Authored spot alternate extraction unavailable: {error}"
                )],
            ));
        }
    };

    let mut extractor = SpotExtractor::new(
        &snapshot,
        &retained,
        document.limits().retention.max_icc_bytes,
    );
    extractor.collect_page(&mut ctx);
    document.check_both(cancellation)?;
    Ok((extractor.spots, extractor.warnings))
}

struct SpotExtractor<'a> {
    document: &'a DocumentSnapshot,
    retained: &'a RetainedPagePrint,
    max_icc_bytes: usize,
    lab_bytes: Option<Vec<u8>>,
    srgb_to_lab: Option<Transform>,
    spots: BTreeMap<String, AuthoredSpotSpec>,
    conflicted_names: BTreeSet<String>,
    warnings: Vec<String>,
}

impl<'a> SpotExtractor<'a> {
    fn new(
        document: &'a DocumentSnapshot,
        retained: &'a RetainedPagePrint,
        max_icc_bytes: usize,
    ) -> Self {
        let lab_bytes = builtin("lab").ok();
        let srgb_to_lab = compile_srgb_to_lab(lab_bytes.as_deref());
        Self {
            document,
            retained,
            max_icc_bytes,
            lab_bytes,
            srgb_to_lab,
            spots: BTreeMap::new(),
            conflicted_names: BTreeSet::new(),
            warnings: Vec::new(),
        }
    }

    fn collect_page(&mut self, ctx: &mut ParseContext) {
        let mut seen_spaces = HashSet::new();
        let mut ordered_spaces = Vec::new();
        for draw in self.retained.draws() {
            self.collect_draw_spaces(draw, &mut seen_spaces, &mut ordered_spaces);
        }

        for space_id in ordered_spaces {
            if ctx.is_cancelled() {
                return;
            }
            let Some(retained_cs) = self.retained.color_space(space_id) else {
                continue;
            };
            self.inspect_color_space(&retained_cs.declared, ctx, 0);
        }
    }

    fn collect_draw_spaces(
        &self,
        draw: &exprim_core::print_ir::PrintDraw,
        seen: &mut HashSet<ColorSpaceId>,
        ordered: &mut Vec<ColorSpaceId>,
    ) {
        for paint_id in [draw.fill, draw.stroke].into_iter().flatten() {
            let Some(paint) = self.retained.paint(paint_id) else {
                continue;
            };
            if seen.insert(paint.space) {
                ordered.push(paint.space);
            }
            let Some(pattern) = paint.pattern_id.and_then(|id| self.retained.pattern(id)) else {
                continue;
            };
            match &pattern.kind {
                PrintPatternKind::Tiling { draws, .. } => {
                    for nested in draws {
                        self.collect_draw_spaces(nested, seen, ordered);
                    }
                }
                PrintPatternKind::Shading { color_space, .. } => {
                    if let Some(cs_id) = *color_space
                        && seen.insert(cs_id)
                    {
                        ordered.push(cs_id);
                    }
                }
            }
        }
        if let Some(image_id) = draw.image
            && let Some(image) = self.retained.image(image_id)
            && let Some(cs_id) = image.color_space
            && seen.insert(cs_id)
        {
            ordered.push(cs_id);
        }
        if let Some(shading_id) = draw.shading
            && let Some(shading) = self.retained.shading(shading_id)
            && let Some(cs_id) = shading.color_space
            && seen.insert(cs_id)
        {
            ordered.push(cs_id);
        }
    }

    fn inspect_color_space(
        &mut self,
        space: &ColorSpaceDeclaration,
        ctx: &mut ParseContext,
        depth: usize,
    ) {
        if depth >= 8 {
            return;
        }
        match space.family.as_ref() {
            b"Separation" => self.extract_separation(space, ctx),
            b"DeviceN" => self.extract_devicen(space, ctx),
            b"Indexed" | b"Pattern" => {
                if let Ok(Some(alt)) = space.alternate(self.document, ctx) {
                    self.inspect_color_space(&alt, ctx, depth + 1);
                }
            }
            _ => {}
        }
    }

    fn extract_separation(&mut self, space: &ColorSpaceDeclaration, ctx: &mut ParseContext) {
        let Ok(Some(colorants)) = space.spot_colorants(self.document, ctx) else {
            return;
        };
        let Some(raw_name) = colorants.first() else {
            return;
        };
        let name = String::from_utf8_lossy(raw_name).into_owned();
        if is_non_spot_colorant(&name) {
            return;
        }

        let Some(alt) = space.alternate(self.document, ctx).ok().flatten() else {
            self.push_warning(format!(
                "Spot {name:?}: missing or unreadable /Separation alternate color space"
            ));
            return;
        };
        let Some(tint_fn) = space.tint_function(self.document, ctx) else {
            self.push_warning(format!(
                "Spot {name:?}: missing or unreadable /Separation tint function"
            ));
            return;
        };

        let mut raw_ramp = Vec::with_capacity(TINT_LUT_LEN);
        for k in 0..TINT_LUT_LEN {
            let t = k as f32 / 256.0;
            raw_ramp.push(tint_fn.eval_n(&[t]));
        }

        if let Some((alt_family, samples)) =
            self.evaluate_alternate_ramp(&name, &alt, &raw_ramp, ctx, 0)
        {
            self.register_spot(AuthoredSpotSpec {
                plate_name: name,
                alternate_family: alt_family,
                samples,
                conflict_note: None,
            });
        }
    }

    fn extract_devicen(&mut self, space: &ColorSpaceDeclaration, ctx: &mut ParseContext) {
        let Ok(Some(colorants)) = space.spot_colorants(self.document, ctx) else {
            return;
        };
        let channel_count = colorants.len();
        let colorants_dict = devicen_colorants_dict(self.document, space, ctx);
        let devicen_alt = space.alternate(self.document, ctx).ok().flatten();
        let devicen_tint = space.tint_function(self.document, ctx);

        for (channel_idx, raw_name) in colorants.iter().enumerate() {
            let name = String::from_utf8_lossy(raw_name).into_owned();
            if is_non_spot_colorant(&name) {
                continue;
            }

            // ISO 32000-1 §8.6.6.5: prefer an explicit per-colorant /Separation
            // declaration in /Attributes -> /Colorants when present.
            if let Some(sep_decl) = lookup_colorant_separation(
                self.document,
                space,
                colorants_dict.as_deref(),
                raw_name,
                ctx,
            ) {
                let before = self.spots.contains_key(&name);
                let before_conflict = self.conflicted_names.contains(&name);
                self.extract_separation(&sep_decl, ctx);
                if self.spots.contains_key(&name)
                    && (!before || self.conflicted_names.contains(&name) != before_conflict)
                {
                    continue;
                }
                if before {
                    continue;
                }
            }

            // Otherwise project the DeviceN tint function onto this single colorant.
            let (Some(alt), Some(tint_fn)) = (&devicen_alt, &devicen_tint) else {
                self.push_warning(format!(
                    "Spot {name:?}: missing /DeviceN alternate space or tint function"
                ));
                continue;
            };

            let mut inputs = vec![0.0f32; channel_count];
            let mut raw_ramp = Vec::with_capacity(TINT_LUT_LEN);
            for k in 0..TINT_LUT_LEN {
                inputs[channel_idx] = k as f32 / 256.0;
                raw_ramp.push(tint_fn.eval_n(&inputs));
            }
            if let Some((alt_family, samples)) =
                self.evaluate_alternate_ramp(&name, alt, &raw_ramp, ctx, 0)
            {
                self.register_spot(AuthoredSpotSpec {
                    plate_name: name,
                    alternate_family: alt_family,
                    samples,
                    conflict_note: None,
                });
            }
        }
    }

    fn evaluate_alternate_ramp(
        &mut self,
        spot_name: &str,
        alt: &ColorSpaceDeclaration,
        raw_ramp: &[Vec<f32>],
        ctx: &mut ParseContext,
        depth: usize,
    ) -> Option<(String, AuthoredSpotSamples)> {
        if depth >= 4 || raw_ramp.len() != TINT_LUT_LEN {
            return None;
        }
        let family_str = String::from_utf8_lossy(&alt.family).into_owned();

        match alt.family.as_ref() {
            b"DeviceCMYK" => {
                if let Some(default_cmyk) = self.retained.metadata.default_cmyk.clone()
                    && default_cmyk.family.as_ref() != b"DeviceCMYK"
                {
                    return self.evaluate_alternate_ramp(
                        spot_name,
                        &default_cmyk,
                        raw_ramp,
                        ctx,
                        depth + 1,
                    );
                }
                let mut out = Box::new([[0u16; 4]; TINT_LUT_LEN]);
                for (dst, sample) in out.iter_mut().zip(raw_ramp) {
                    if sample.len() != 4 || sample.iter().any(|v| !v.is_finite()) {
                        self.push_warning(format!(
                            "Spot {spot_name:?}: invalid DeviceCMYK alternate tint output"
                        ));
                        return None;
                    }
                    *dst = [
                        unit_to_u16(sample[0]),
                        unit_to_u16(sample[1]),
                        unit_to_u16(sample[2]),
                        unit_to_u16(sample[3]),
                    ];
                }
                Some((family_str, AuthoredSpotSamples::DeviceCmyk(out)))
            }
            b"DeviceRGB" => {
                if let Some(default_rgb) = self.retained.metadata.default_rgb.clone()
                    && default_rgb.family.as_ref() != b"DeviceRGB"
                {
                    return self.evaluate_alternate_ramp(
                        spot_name,
                        &default_rgb,
                        raw_ramp,
                        ctx,
                        depth + 1,
                    );
                }
                let transform = self.srgb_to_lab.as_ref()?;
                let mut rgb16 = Vec::with_capacity(TINT_LUT_LEN * 3);
                for sample in raw_ramp {
                    if sample.len() != 3 || sample.iter().any(|v| !v.is_finite()) {
                        self.push_warning(format!(
                            "Spot {spot_name:?}: invalid DeviceRGB alternate tint output"
                        ));
                        return None;
                    }
                    rgb16.push(unit_to_u16(sample[0]));
                    rgb16.push(unit_to_u16(sample[1]));
                    rgb16.push(unit_to_u16(sample[2]));
                }
                let labs = apply_to_lab_ramp(transform, &rgb16)?;
                Some((family_str, AuthoredSpotSamples::Lab(labs)))
            }
            b"DeviceGray" => {
                if let Some(default_gray) = self.retained.metadata.default_gray.clone()
                    && default_gray.family.as_ref() != b"DeviceGray"
                {
                    return self.evaluate_alternate_ramp(
                        spot_name,
                        &default_gray,
                        raw_ramp,
                        ctx,
                        depth + 1,
                    );
                }
                let transform = self.srgb_to_lab.as_ref()?;
                let mut rgb16 = Vec::with_capacity(TINT_LUT_LEN * 3);
                for sample in raw_ramp {
                    if sample.len() != 1 || !sample[0].is_finite() {
                        self.push_warning(format!(
                            "Spot {spot_name:?}: invalid DeviceGray alternate tint output"
                        ));
                        return None;
                    }
                    let g = unit_to_u16(sample[0]);
                    rgb16.extend_from_slice(&[g, g, g]);
                }
                let labs = apply_to_lab_ramp(transform, &rgb16)?;
                Some((family_str, AuthoredSpotSamples::Lab(labs)))
            }
            b"Lab" | b"CalGray" | b"CalRGB" => {
                let mut out = Box::new([[0.0f64; 3]; TINT_LUT_LEN]);
                for (dst, sample) in out.iter_mut().zip(raw_ramp) {
                    let Some(lab) = calibrated_to_lab(self.document, alt, sample, ctx) else {
                        self.push_warning(format!(
                            "Spot {spot_name:?}: invalid {family_str} alternate definition or tint output"
                        ));
                        return None;
                    };
                    *dst = lab.components();
                }
                Some((family_str, AuthoredSpotSamples::Lab(out)))
            }
            b"ICCBased" => {
                if let Some(labs) = self.evaluate_icc_based_ramp(spot_name, alt, raw_ramp, ctx) {
                    return Some((family_str, AuthoredSpotSamples::Lab(labs)));
                }
                if let Ok(Some(icc_alt)) = alt.alternate(self.document, ctx) {
                    return self.evaluate_alternate_ramp(
                        spot_name,
                        &icc_alt,
                        raw_ramp,
                        ctx,
                        depth + 1,
                    );
                }
                self.push_warning(format!(
                    "Spot {spot_name:?}: unreadable or unsupported ICCBased alternate color space"
                ));
                None
            }
            _ => {
                self.push_warning(format!(
                    "Spot {spot_name:?}: unsupported alternate color space {family_str:?}"
                ));
                None
            }
        }
    }

    fn evaluate_icc_based_ramp(
        &self,
        _spot_name: &str,
        alt: &ColorSpaceDeclaration,
        raw_ramp: &[Vec<f32>],
        ctx: &mut ParseContext,
    ) -> Option<Box<[[f64; 3]; TINT_LUT_LEN]>> {
        let icc_bytes =
            resolve_icc_bytes(self.document, self.retained, alt, ctx, self.max_icc_bytes)?;
        let lab_bytes = self.lab_bytes.as_deref()?;
        let limits = Limits::default();
        let src_profile = Profile::parse(&icc_bytes, &limits).ok()?;
        let lab_profile = Profile::parse(lab_bytes, &limits).ok()?;
        let expected_channels = channels(src_profile.space).ok()?;

        let transform = production_backend()
            .compile(
                &src_profile,
                &lab_profile,
                Options {
                    intent: Intent::RelativeColorimetric,
                    ..Options::default()
                },
            )
            .ok()?;

        let mut flat_src = Vec::with_capacity(TINT_LUT_LEN * expected_channels);
        for sample in raw_ramp {
            if sample.len() != expected_channels || sample.iter().any(|v| !v.is_finite()) {
                return None;
            }
            for &component in sample {
                flat_src.push(unit_to_u16(component));
            }
        }
        apply_to_lab_ramp(&transform, &flat_src)
    }

    fn register_spot(&mut self, candidate: AuthoredSpotSpec) {
        if let Some(existing) = self.spots.get_mut(&candidate.plate_name) {
            if specs_conflict(&existing.samples, &candidate.samples)
                && self.conflicted_names.insert(candidate.plate_name.clone())
            {
                let note = format!(
                    "Conflicting alternate definitions for spot {:?} on page; kept first declaration in draw order.",
                    candidate.plate_name
                );
                existing.conflict_note = Some(note.clone());
                self.push_warning(note);
            }
            return;
        }
        self.spots.insert(candidate.plate_name.clone(), candidate);
    }

    fn push_warning(&mut self, warning: String) {
        if self.warnings.len() < 64 && !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }
}

fn is_non_spot_colorant(name: &str) -> bool {
    matches!(
        name,
        "Cyan" | "Magenta" | "Yellow" | "Black" | "All" | "None"
    )
}

fn specs_conflict(first: &AuthoredSpotSamples, second: &AuthoredSpotSamples) -> bool {
    match (first, second) {
        (AuthoredSpotSamples::Lab(a), AuthoredSpotSamples::Lab(b)) => {
            let s0 = a[TINT_LUT_LEN - 1];
            let s1 = b[TINT_LUT_LEN - 1];
            match (
                Lab::<IccD50>::new(s0[0], s0[1], s0[2]),
                Lab::<IccD50>::new(s1[0], s1[1], s1[2]),
            ) {
                (Ok(l0), Ok(l1)) => delta_e_2000(l0, l1, [1.0; 3]).is_ok_and(|de| de > 0.5),
                _ => true,
            }
        }
        (AuthoredSpotSamples::DeviceCmyk(a), AuthoredSpotSamples::DeviceCmyk(b)) => {
            let s0 = a[TINT_LUT_LEN - 1];
            let s1 = b[TINT_LUT_LEN - 1];
            s0.iter().zip(s1).any(|(&c0, c1)| c0.abs_diff(c1) > 328)
        }
        _ => true,
    }
}

fn compile_srgb_to_lab(lab_bytes: Option<&[u8]>) -> Option<Transform> {
    let lab_bytes = lab_bytes?;
    let srgb_bytes = builtin("srgb").ok()?;
    let limits = Limits::default();
    let srgb = Profile::parse(&srgb_bytes, &limits).ok()?;
    let lab = Profile::parse(lab_bytes, &limits).ok()?;
    production_backend()
        .compile(
            &srgb,
            &lab,
            Options {
                intent: Intent::RelativeColorimetric,
                ..Options::default()
            },
        )
        .ok()
}

fn apply_to_lab_ramp(
    transform: &Transform,
    flat_src: &[u16],
) -> Option<Box<[[f64; 3]; TINT_LUT_LEN]>> {
    let mut flat_lab16 = vec![0u16; TINT_LUT_LEN * 3];
    transform.apply(flat_src, &mut flat_lab16).ok()?;
    let mut out = Box::new([[0.0f64; 3]; TINT_LUT_LEN]);
    for (dst, &chunk) in out.iter_mut().zip(flat_lab16.as_chunks::<3>().0) {
        let lab = lab_from_u16(chunk).ok()?;
        *dst = lab.components();
    }
    Some(out)
}

fn unit_to_u16(component: f32) -> u16 {
    (f64::from(component).clamp(0.0, 1.0) * 65_535.0).round() as u16
}

fn resolve_pdf_value(
    document: &DocumentSnapshot,
    value: &PdfObject,
    ctx: &mut ParseContext,
) -> Option<Arc<PdfObject>> {
    if let Some(id) = value.as_reference() {
        document.objects().resolve(document, id, ctx).ok()
    } else {
        Some(Arc::new(value.clone()))
    }
}

fn devicen_colorants_dict(
    document: &DocumentSnapshot,
    devicen: &ColorSpaceDeclaration,
    ctx: &mut ParseContext,
) -> Option<Arc<Dictionary>> {
    let PdfObject::Array(items) = devicen.definition.as_ref() else {
        return None;
    };
    let attrs_obj = resolve_pdf_value(document, items.get(4)?, ctx)?;
    let attrs_dict = attrs_obj.as_dict()?;
    let colorants_key = document.names().lookup(b"Colorants")?;
    let colorants_val = attrs_dict.get(colorants_key)?;
    let colorants_obj = resolve_pdf_value(document, colorants_val, ctx)?;
    match colorants_obj.as_ref() {
        PdfObject::Dictionary(dict) => Some(dict.clone()),
        _ => None,
    }
}

fn lookup_colorant_separation(
    document: &DocumentSnapshot,
    devicen: &ColorSpaceDeclaration,
    colorants_dict: Option<&Dictionary>,
    raw_name: &[u8],
    ctx: &mut ParseContext,
) -> Option<ColorSpaceDeclaration> {
    let dict = colorants_dict?;
    let key = document.names().lookup(raw_name)?;
    let entry_val = dict.get(key)?;
    let resolved = resolve_pdf_value(document, entry_val, ctx)?;
    let PdfObject::Array(items) = resolved.as_ref() else {
        return None;
    };
    let family_name = items.first().and_then(PdfObject::as_name)?;
    if document.names().resolve(family_name).as_ref() != b"Separation" {
        return None;
    }
    let mut decl = devicen.clone();
    decl.family = Arc::from(b"Separation".as_slice());
    decl.object = entry_val.as_reference();
    decl.definition = resolved;
    Some(decl)
}

fn resolve_icc_bytes(
    document: &DocumentSnapshot,
    retained: &RetainedPagePrint,
    space: &ColorSpaceDeclaration,
    ctx: &mut ParseContext,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    if let Some(id) = space.icc_object()
        && let Some(embedded) = retained.icc_profile(id)
    {
        return Some(embedded.bytes.to_vec());
    }
    let PdfObject::Array(items) = space.definition.as_ref() else {
        return None;
    };
    let source = items.get(1)?;
    let resolved = resolve_pdf_value(document, source, ctx)?;
    let PdfObject::Stream(stream) = resolved.as_ref() else {
        return None;
    };
    let decoded = document.decode_stream_data(stream, ctx).ok()?;
    (decoded.len() <= max_bytes).then_some(decoded)
}

fn calibration_entry(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    key: &[u8],
    ctx: &mut ParseContext,
) -> Option<Arc<PdfObject>> {
    let PdfObject::Array(items) = space.definition.as_ref() else {
        return None;
    };
    let dictionary = resolve_pdf_value(document, items.get(1)?, ctx)?;
    let value = dictionary.as_dict()?.get(document.names().lookup(key)?)?;
    resolve_pdf_value(document, value, ctx)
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
        *out = resolve_pdf_value(document, item, ctx)?.as_number()?;
    }
    numbers.iter().all(|n| n.is_finite()).then_some(numbers)
}

fn calibrated_to_lab(
    document: &DocumentSnapshot,
    space: &ColorSpaceDeclaration,
    raw: &[f32],
    ctx: &mut ParseContext,
) -> Option<Lab<IccD50>> {
    let white = calibration_numbers::<3>(document, space, b"WhitePoint", ctx)?;
    if white.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return None;
    }
    let components: Vec<f64> = raw.iter().copied().map(f64::from).collect();
    if components.iter().any(|n| !n.is_finite()) {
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
            let gamma =
                calibration_numbers::<3>(document, space, b"Gamma", ctx).unwrap_or([1.0; 3]);
            let matrix = calibration_numbers::<9>(document, space, b"Matrix", ctx)
                .unwrap_or([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            if gamma.iter().any(|&n| !n.is_finite() || n <= 0.0) {
                return None;
            }
            let input: [f64; 3] =
                std::array::from_fn(|i| [*r, *g, *b][i].clamp(0.0, 1.0).powf(gamma[i]));
            std::array::from_fn(|i| {
                matrix[i] * input[0] + matrix[i + 3] * input[1] + matrix[i + 6] * input[2]
            })
        }
        (b"Lab", [l, a, b]) => {
            let [a0, a1, b0, b1] = calibration_numbers::<4>(document, space, b"Range", ctx)
                .unwrap_or([-100.0, 100.0, -100.0, 100.0]);
            if a1 < a0 || b1 < b0 {
                return None;
            }
            let clamped_lab =
                Lab::<IccD50>::new(l.clamp(0.0, 100.0), a.clamp(a0, a1), b.clamp(b0, b1)).ok()?;
            if white
                .iter()
                .zip(IccD50::XYZ)
                .all(|(w, d)| (w - d).abs() <= 1e-6)
            {
                return Some(clamped_lab);
            }
            let normalized = clamped_lab.to_xyz().ok()?.components();
            std::array::from_fn(|i| normalized[i] * white[i] / IccD50::XYZ[i])
        }
        _ => return None,
    };
    Xyz::<IccD50>::adapt_from(xyz, white).ok()?.to_lab().ok()
}
