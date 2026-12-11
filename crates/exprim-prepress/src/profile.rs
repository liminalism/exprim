use std::collections::BTreeSet;

use serde::Deserialize;

/// Maximum UTF-8 size of an authored preflight profile.
pub const MAX_PROFILE_BYTES: usize = 65_536;

/// Versioned, closed schema for static print and geometry requirements.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreflightProfile {
    pub schema_version: u32,
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub document: DocumentRules,
    #[serde(default)]
    pub geometry: GeometryRules,
    #[serde(default)]
    pub fonts: FontRules,
    #[serde(default)]
    pub images: ImageRules,
    #[serde(default)]
    pub color: ColorRules,
    #[serde(default)]
    pub ink_and_overprint: InkRules,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DocumentRules {
    pub forbid_encryption: bool,
    pub forbid_javascript: bool,
    pub require_output_intent: bool,
    pub allowed_output_intent_subtypes: BTreeSet<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GeometryRules {
    pub require_trim_box: bool,
    pub min_bleed_pt: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FontRules {
    pub require_embedded: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ImageRules {
    pub min_color_gray_ppi: Option<f64>,
    pub warn_color_gray_ppi: Option<f64>,
    pub min_monochrome_mask_ppi: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ColorRules {
    pub forbid_device_rgb: bool,
    pub forbid_calibrated_rgb: bool,
    pub forbid_icc_rgb: bool,
    pub allow_spot_colorants: bool,
    pub allowed_spot_names: BTreeSet<String>,
    pub warn_gamut_shift_delta_e00: Option<f64>,
    pub error_gamut_shift_delta_e00: Option<f64>,
}

impl Default for ColorRules {
    fn default() -> Self {
        Self {
            forbid_device_rgb: false,
            forbid_calibrated_rgb: false,
            forbid_icc_rgb: false,
            allow_spot_colorants: true,
            allowed_spot_names: BTreeSet::new(),
            warn_gamut_shift_delta_e00: None,
            error_gamut_shift_delta_e00: None,
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct InkRules {
    pub forbid_registration_color_on_content: bool,
    pub max_rich_black_small_text_pt: Option<f64>,
    pub max_rich_black_thin_stroke_pt: Option<f64>,
    pub warn_white_knockout_overprint: bool,
    pub warn_opm0_cmyk_overprint: bool,
    /// Optional warning ceiling for composited 4-channel process CMYK TAC (%).
    pub warn_max_process_tac_percent: Option<f64>,
    /// Optional error ceiling for composited 4-channel process CMYK TAC (%).
    pub error_max_process_tac_percent: Option<f64>,
    /// When true, also evaluate a combined process + spot ink TAC limit.
    /// Defaults to false (process-only default).
    pub include_spots_in_tac: bool,
    /// Explicit combined process + spot TAC error limit (%), evaluated only when
    /// `include_spots_in_tac == true`.
    pub error_max_combined_tac_percent: Option<f64>,
    /// Spot plate names excluded from combined TAC (e.g., technical dielines,
    /// varnish, crease, `CutContour`).
    pub tac_excluded_spots: BTreeSet<String>,
    /// Optional minimum total exceeding area (mm^2) required to emit a finding
    /// (`None` = any exceeding pixel triggers).
    pub min_tac_exceeding_area_mm2: Option<f64>,
}

impl InkRules {
    /// True when any composited Total Area Coverage threshold is configured.
    pub fn has_tac_limits(&self) -> bool {
        self.warn_max_process_tac_percent.is_some()
            || self.error_max_process_tac_percent.is_some()
            || self.error_max_combined_tac_percent.is_some()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ProfileError {
    #[error(transparent)]
    Toml(#[from] toml::de::Error),
    #[error("unsupported preflight profile schema version {0}")]
    Schema(u32),
    #[error("invalid preflight profile field {0}")]
    Invalid(&'static str),
    #[error("preflight profile exceeds {MAX_PROFILE_BYTES} bytes")]
    TooLarge,
}

impl PreflightProfile {
    pub fn from_toml(input: &str) -> Result<Self, ProfileError> {
        if input.len() > MAX_PROFILE_BYTES {
            return Err(ProfileError::TooLarge);
        }
        let converted: Self = toml::from_str(input)?;
        converted.validate()?;
        Ok(converted)
    }

    pub fn validate(&self) -> Result<(), ProfileError> {
        if self.schema_version != 1 {
            return Err(ProfileError::Schema(self.schema_version));
        }
        if self.name.trim().is_empty() {
            return Err(ProfileError::Invalid("name"));
        }
        for (key, value) in [
            ("geometry.min_bleed_pt", self.geometry.min_bleed_pt),
            ("images.min_color_gray_ppi", self.images.min_color_gray_ppi),
            (
                "images.warn_color_gray_ppi",
                self.images.warn_color_gray_ppi,
            ),
            (
                "images.min_monochrome_mask_ppi",
                self.images.min_monochrome_mask_ppi,
            ),
            (
                "color.warn_gamut_shift_delta_e00",
                self.color.warn_gamut_shift_delta_e00,
            ),
            (
                "color.error_gamut_shift_delta_e00",
                self.color.error_gamut_shift_delta_e00,
            ),
            (
                "ink_and_overprint.max_rich_black_small_text_pt",
                self.ink_and_overprint.max_rich_black_small_text_pt,
            ),
            (
                "ink_and_overprint.max_rich_black_thin_stroke_pt",
                self.ink_and_overprint.max_rich_black_thin_stroke_pt,
            ),
            (
                "ink_and_overprint.min_tac_exceeding_area_mm2",
                self.ink_and_overprint.min_tac_exceeding_area_mm2,
            ),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value < 0.0) {
                return Err(ProfileError::Invalid(key));
            }
        }
        for (key, value) in [
            (
                "ink_and_overprint.warn_max_process_tac_percent",
                self.ink_and_overprint.warn_max_process_tac_percent,
            ),
            (
                "ink_and_overprint.error_max_process_tac_percent",
                self.ink_and_overprint.error_max_process_tac_percent,
            ),
        ] {
            if value.is_some_and(|value| !value.is_finite() || value <= 0.0 || value > 400.0) {
                return Err(ProfileError::Invalid(key));
            }
        }
        if let (Some(warn), Some(error)) = (
            self.ink_and_overprint.warn_max_process_tac_percent,
            self.ink_and_overprint.error_max_process_tac_percent,
        ) && error < warn
        {
            return Err(ProfileError::Invalid(
                "ink_and_overprint.error_max_process_tac_percent",
            ));
        }
        if self.ink_and_overprint.include_spots_in_tac {
            match self.ink_and_overprint.error_max_combined_tac_percent {
                Some(value) if value.is_finite() && value > 0.0 => {}
                _ => {
                    return Err(ProfileError::Invalid(
                        "ink_and_overprint.error_max_combined_tac_percent",
                    ));
                }
            }
        } else if self
            .ink_and_overprint
            .error_max_combined_tac_percent
            .is_some()
        {
            return Err(ProfileError::Invalid(
                "ink_and_overprint.error_max_combined_tac_percent",
            ));
        }
        if let (Some(min), Some(warn)) = (
            self.images.min_color_gray_ppi,
            self.images.warn_color_gray_ppi,
        ) && warn < min
        {
            return Err(ProfileError::Invalid("images.warn_color_gray_ppi"));
        }
        if let (Some(warn), Some(error)) = (
            self.color.warn_gamut_shift_delta_e00,
            self.color.error_gamut_shift_delta_e00,
        ) && error < warn
        {
            return Err(ProfileError::Invalid("color.error_gamut_shift_delta_e00"));
        }
        Ok(())
    }
}
