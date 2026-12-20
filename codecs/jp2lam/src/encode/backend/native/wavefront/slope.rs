//! Pre-MQ slope allocation helpers for quality-lambda wavefront encodes.
//!
//! Quality-lambda has no byte target to hit, so the allocator cannot wait for
//! the exact packet frontier to reject work: every generated pass is kept.
//! This module evaluates the quantized histogram *before* any MQ work.  For
//! each block the whole-plane estimates are walked from the most significant
//! plane downwards, scoring
//!
//! ```text
//! weight * cumulative_D - lambda * (cumulative_R + first-inclusion header)
//! ```
//!
//! including the empty prefix.  The best estimated hull slope feeds the
//! existing `quality_to_lambda` calibration, in the same normalized units.

use super::super::t1::cursor::BlockCursor;

/// Header bytes for the first inclusion of a block, charged once.
const FIRST_INCLUSION_HEADER_BYTES: f64 = 2.0;

/// Measured adaptation strength for the committed-history byte model.
const ADAPT_STRENGTH: f64 = 0.65;

/// Empirical multiplier on the stored-path λ.
///
/// The pre-MQ histogram slopes are in gain-normalized image-domain squared
/// error per byte, while the stored curve was calibrated on weighted measured
/// ΔMSE. The factor converts between those units; the linear taper over
/// q=90..95 is a smaller correction on the existing high-quality shoulder
/// (validated at 0.19 for q≤90 and 0.165 from q95).
fn lambda_multiplier(quality: u8) -> f64 {
    let excess = f64::from(quality.saturating_sub(90).min(5));
    0.19 - 0.005 * excess
}

/// A document threshold has fixed units. ApproxQuality adapts its
/// quality-to-slope mapping to weak components before the first MQ decision.
#[derive(Clone, Copy)]
pub(crate) enum SlopeTarget {
    ApproxQuality { quality: u8, pixels: u64, depth: u8 },
    Document,
}

impl SlopeTarget {
    pub(crate) fn from_plan(plan: &crate::plan::EncodingPlan) -> Self {
        match plan.rate_mode {
            crate::plan::RateMode::DocumentTrim => Self::Document,
            _ => Self::ApproxQuality {
                quality: plan.quality,
                pixels: u64::from(plan.width) * u64::from(plan.height),
                depth: plan.decomposition_levels,
            },
        }
    }

    pub(crate) fn spatial_lowpass(self) -> bool {
        matches!(
            self,
            Self::ApproxQuality {
                depth: 0..=3,
                quality: 1..=98,
                ..
            }
        )
    }

    /// No histogram walk is required for the document cutoff, the empty
    /// preset or the full-depth preset.
    pub(crate) fn calibration_floor(self) -> f64 {
        match self {
            Self::ApproxQuality {
                quality: 1..=98,
                pixels,
                ..
            } => {
                let floor = crate::dwt::pcrd::quality_to_lambda(1, pixels);
                // In a shallow transform the chroma cutoff can be up to
                // 1.5 times the luminance cutoff. Past this point neither
                // that cutoff nor the weak-component guard needs a new max.
                if self.spatial_lowpass() {
                    2.0 * floor
                } else {
                    floor
                }
            }
            _ => 0.0,
        }
    }

    pub(crate) fn component_tuning(self, max_slope: f64, luma: &mut Option<f64>) -> SlopeTuning {
        let mut tuning = self.tuning(max_slope);
        if self.spatial_lowpass() {
            // A weak chroma plane can otherwise get a very low cutoff and
            // consume more bytes than luminance. Limit this correction by
            // its own peak so a near-neutral color plane stays eligible.
            if let Some(y) = *luma {
                let minimum = (1.5 * y).min(0.98 * max_slope);
                tuning.lambda = tuning.lambda.max(minimum);
            } else {
                *luma = Some(if max_slope > 0.0 { tuning.lambda } else { 0.0 });
            }
        }
        tuning
    }

    pub(crate) fn tuning(self, max_slope: f64) -> SlopeTuning {
        match self {
            Self::Document => SlopeTuning {
                lambda: crate::dwt::pcrd::DOCUMENT_TRIM_LAMBDA,
                document: true,
            },
            Self::ApproxQuality {
                quality,
                pixels,
                depth,
            } => SlopeTuning {
                lambda: calibrated_lambda(quality, pixels, max_slope, depth),
                document: false,
            },
        }
    }
}

/// Runtime state for the adaptive committed-history allocator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SlopeTuning {
    pub(super) lambda: f64,
    pub(super) document: bool,
}

impl SlopeTuning {
    /// Shrunk actual/estimated byte ratio for the last completed plane.
    ///
    /// Only committed history is used. The `+12` prior keeps a tiny plane from
    /// swinging the factor, the clamp bounds a bad histogram, and we move
    /// only partway toward the observed ratio.
    pub(super) fn cost_factor(self, actual_bytes: usize, estimated_bytes: f64) -> f64 {
        let ratio =
            ((actual_bytes as f64 + 12.0) / (estimated_bytes.max(0.0) + 12.0)).clamp(0.45, 1.2);
        1.0 + ADAPT_STRENGTH * (ratio - 1.0)
    }
}

/// Quality-lambda threshold with the stored-path calibration and the empirical
/// normalized-slope conversion.
pub(super) fn calibrated_lambda(quality: u8, pixel_count: u64, max_slope: f64, depth: u8) -> f64 {
    use crate::dwt::pcrd::quality_to_lambda;

    let raw = quality_to_lambda(quality, pixel_count);
    let calibrated = if quality >= 100 || max_slope <= 0.0 {
        raw
    } else {
        // Mirror the stored path: only scale down when the image's best slope
        // is below what quality 1 would ask for, preserving the curve shape.
        let floor_lambda = quality_to_lambda(1, pixel_count);
        let target_floor = max_slope * 1.2;
        if floor_lambda > 0.0 && target_floor < floor_lambda {
            raw * (target_floor / floor_lambda)
        } else {
            raw
        }
    };
    let factor = if depth <= 3 {
        // LL occupies 4^-depth of the coefficients. Its relative share of
        // useful bytes is higher at low quality, where details drop out first.
        let t = ((f64::from(quality) - 25.0) / 30.0).clamp(0.0, 1.0);
        let area = 0.25f64.powi(i32::from(depth));
        0.18 + 0.55 * area.powf(0.5 + t)
    } else {
        lambda_multiplier(quality)
    };
    let lambda = calibrated * factor;
    if lambda.is_nan() {
        0.0
    } else {
        lambda.clamp(0.0, f64::MAX)
    }
}

/// Highest estimated hull slope for one block, ignoring zero-byte prefixes.
pub(super) fn max_hull_slope(cursor: &BlockCursor<'_>, weight: f64) -> f64 {
    max_slope_steps(plane_steps(cursor), weight)
}

/// Best aggregate score over the remaining whole planes, origin included.
///
/// `factor` is the adaptive cost factor and `header` the still-unpaid
/// first-inclusion bytes (zero once the block has committed a pass).
pub(super) fn best_prefix_score(
    cursor: &BlockCursor<'_>,
    weight: f64,
    lambda: f64,
    factor: f64,
    header: f64,
) -> f64 {
    prefix_score_steps(
        remaining_plane_steps(cursor),
        weight,
        lambda,
        factor,
        header,
    )
}

/// Marginal slope with the usual zero/overflow guards.
pub(super) fn slope(gain: f64, rate: f64) -> f64 {
    let gain = finite_non_negative(gain);
    let rate = finite_non_negative(rate);
    if gain <= 0.0 {
        0.0
    } else if rate <= 0.0 {
        f64::INFINITY
    } else {
        gain / rate
    }
}

fn prefix_score_steps(
    steps: impl Iterator<Item = (f64, f64)>,
    weight: f64,
    lambda: f64,
    factor: f64,
    header: f64,
) -> f64 {
    if weight <= 0.0 {
        return 0.0;
    }
    let mut distortion = 0.0;
    let mut rate = 0.0;
    let mut best = 0.0f64;
    for (d, r) in steps {
        distortion += finite_non_negative(d);
        rate += finite_non_negative(r) * factor;
        best = best.max(weight * distortion - lambda * (rate + header));
    }
    best
}

fn max_slope_steps(steps: impl Iterator<Item = (f64, f64)>, weight: f64) -> f64 {
    if weight <= 0.0 {
        return 0.0;
    }
    let mut distortion = 0.0;
    let mut bytes = 0.0;
    let mut best = 0.0f64;
    for (d, r) in steps {
        distortion += finite_non_negative(d);
        bytes += finite_non_negative(r);
        // A prefix with no estimated bytes carries no rate information.
        if bytes <= 0.0 || distortion <= 0.0 {
            continue;
        }
        best = best.max(weight * distortion / (bytes + FIRST_INCLUSION_HEADER_BYTES));
    }
    best
}

/// `(estimated distortion, estimated bytes)` per whole plane, most significant
/// first. The byte estimate is the cursor's histogram model, a scheduling hint.
fn plane_steps<'a>(cursor: &'a BlockCursor<'_>) -> impl Iterator<Item = (f64, f64)> + 'a {
    let planes = cursor.magnitude_bitplanes();
    let available = planes != 0 && planes <= 31;
    (0..planes).rev().filter(move |_| available).map(move |bp| {
        let (distortion, bytes) = cursor.estimate(bp);
        (finite_non_negative(distortion), finite_non_negative(bytes))
    })
}

/// Steps still available to this cursor, from `next_plane` down.
///
/// Unlike [`plane_steps`], this excludes planes already committed: the prefix
/// score must price only the remaining work, or it re-counts history and
/// over-allocates.
fn remaining_plane_steps<'a>(cursor: &'a BlockCursor<'_>) -> impl Iterator<Item = (f64, f64)> + 'a {
    let end = cursor.next_plane().map_or(0, |top| top.saturating_add(1));
    let available = cursor.magnitude_bitplanes() != 0 && cursor.magnitude_bitplanes() <= 31;
    (0..end).rev().filter(move |_| available).map(move |bp| {
        let (distortion, bytes) = cursor.estimate(bp);
        (finite_non_negative(distortion), finite_non_negative(bytes))
    })
}

pub(super) fn finite_non_negative(value: f64) -> f64 {
    if value.is_nan() || value <= 0.0 {
        0.0
    } else if value.is_infinite() {
        f64::MAX
    } else {
        value
    }
}

#[cfg(test)]
mod tests;
