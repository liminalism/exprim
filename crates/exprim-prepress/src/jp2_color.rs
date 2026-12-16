//! `jp2lam::LinearSrgbTransform` adapter backed by `exprim-color`'s `Native` CMM.

use std::sync::OnceLock;

use exprim_color::cie;
use exprim_color::cmm::{self, ColorManagementModule, Intent, Native, Options, Transform};
use exprim_color::icc::{Limits, Profile};
use jp2lam::{Jp2LamError, LinearSrgbTransform};

/// Pure-Rust `jp2lam::LinearSrgbTransform` adapter backed by
/// `exprim_color::cmm::Native` and `exprim_color::icc::Profile`.
///
/// Converts normalized source samples (`0.0..=1.0` per channel, including CMYK,
/// CIELab, and LUT-based v2/v4 ICC profiles) into linear sRGB `f32` rows for
/// perceptual SSIMULACRA2 targeting during JPEG 2000 encoding.
#[derive(Debug)]
pub struct NativeLinearSrgbTransform {
    transform: Transform,
    input_channels: usize,
}

impl NativeLinearSrgbTransform {
    /// Compile a linear-sRGB transform from raw ICC profile bytes using
    /// relative colorimetric intent without black point compensation.
    pub fn from_icc_bytes(profile_bytes: &[u8]) -> jp2lam::Result<Self> {
        Self::from_icc_bytes_with_options(profile_bytes, Intent::RelativeColorimetric, false)
    }

    /// Compile a linear-sRGB transform from raw ICC profile bytes with explicit
    /// rendering intent and black point compensation settings.
    pub fn from_icc_bytes_with_options(
        profile_bytes: &[u8],
        intent: Intent,
        bpc: bool,
    ) -> jp2lam::Result<Self> {
        let profile = Profile::parse(profile_bytes, &Limits::default())
            .map_err(|err| Jp2LamError::InvalidInput(format!("invalid ICC profile: {err}")))?;
        Self::from_profile(&profile, intent, bpc)
    }

    /// Compile a linear-sRGB transform from a parsed `exprim_color::icc::Profile`.
    pub fn from_profile(
        profile: &Profile<'_>,
        intent: Intent,
        bpc: bool,
    ) -> jp2lam::Result<Self> {
        let input_channels = cmm::channels(profile.space)
            .map_err(|err| Jp2LamError::InvalidInput(format!("unsupported ICC space: {err}")))?;
        let srgb_bytes = cmm::builtin("srgb")
            .map_err(|err| Jp2LamError::EncodeFailed(format!("builtin sRGB ICC failed: {err}")))?;
        let srgb_profile = Profile::parse(&srgb_bytes, &Limits::default())
            .map_err(|err| Jp2LamError::EncodeFailed(format!("builtin sRGB parse failed: {err}")))?;
        let transform = Native
            .compile(
                profile,
                &srgb_profile,
                Options {
                    intent,
                    bpc,
                    ..Options::default()
                },
            )
            .map_err(|err| Jp2LamError::InvalidInput(format!("ICC compile failed: {err}")))?;
        Ok(Self {
            transform,
            input_channels,
        })
    }
}

impl LinearSrgbTransform for NativeLinearSrgbTransform {
    fn transform_row_to_linear_srgb(
        &self,
        row: &[&[f32]],
        out_r: &mut [f32],
        out_g: &mut [f32],
        out_b: &mut [f32],
    ) -> jp2lam::Result<()> {
        let width = out_r.len();
        if out_g.len() != width || out_b.len() != width {
            return Err(Jp2LamError::InvalidInput(
                "linear sRGB output channel slices have mismatched lengths".into(),
            ));
        }
        if row.len() < self.input_channels {
            return Err(Jp2LamError::InvalidInput(format!(
                "expected at least {} source channels, got {}",
                self.input_channels,
                row.len()
            )));
        }
        for (c, channel) in row[..self.input_channels].iter().enumerate() {
            if channel.len() != width {
                return Err(Jp2LamError::InvalidInput(format!(
                    "source channel {c} length {} does not match row width {width}",
                    channel.len()
                )));
            }
        }
        if width == 0 {
            return Ok(());
        }

        let mut src_u16 = vec![0u16; width * self.input_channels];
        for (c, channel) in row[..self.input_channels].iter().enumerate() {
            for (x, &sample) in channel[..width].iter().enumerate() {
                src_u16[x * self.input_channels + c] = norm_f32_to_u16(sample);
            }
        }
        let mut dst_u16 = vec![0u16; width * 3];
        self.transform
            .apply(&src_u16, &mut dst_u16)
            .map_err(|err| Jp2LamError::EncodeFailed(format!("CMM row transform failed: {err}")))?;

        let lut = srgb_u16_to_linear_lut();
        for x in 0..width {
            let base = x * 3;
            out_r[x] = lut[usize::from(dst_u16[base])];
            out_g[x] = lut[usize::from(dst_u16[base + 1])];
            out_b[x] = lut[usize::from(dst_u16[base + 2])];
        }
        Ok(())
    }
}

fn norm_f32_to_u16(sample: f32) -> u16 {
    if !sample.is_finite() {
        return 0;
    }
    (sample.clamp(0.0, 1.0) * 65535.0).round() as u16
}

fn srgb_u16_to_linear_lut() -> &'static [f32] {
    static LUT: OnceLock<Vec<f32>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..=u16::MAX)
            .map(|code| {
                cie::srgb_decode(f64::from(code) / 65535.0)
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0) as f32
            })
            .collect()
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
    use super::*;
    use jp2lam::{
        EncodeOptions, EncodeRequest, ExtendedColorEncoding, ExtendedColorSpace,
        ExtendedIccComponentModel, Image, PerceptualEffort, RateControl, encode_with_request,
    };

    #[test]
    fn native_transform_maps_builtin_p3_and_lab_to_linear_srgb() {
        let p3 = cmm::builtin("p3").expect("builtin p3");
        let xf = NativeLinearSrgbTransform::from_icc_bytes(&p3).expect("compile p3");
        let r = [0.0f32, 1.0, 0.5];
        let g = [0.0f32, 1.0, 0.5];
        let b = [0.0f32, 1.0, 0.5];
        let mut out_r = [0.0f32; 3];
        let mut out_g = [0.0f32; 3];
        let mut out_b = [0.0f32; 3];
        xf.transform_row_to_linear_srgb(&[&r, &g, &b], &mut out_r, &mut out_g, &mut out_b)
            .expect("transform p3 row");
        assert!(out_r[0] <= 1e-4 && out_g[0] <= 1e-4 && out_b[0] <= 1e-4);
        assert!((out_r[1] - 1.0).abs() < 1e-3);
        assert!((out_g[1] - 1.0).abs() < 1e-3);
        assert!((out_b[1] - 1.0).abs() < 1e-3);

        let lab = cmm::builtin("lab").expect("builtin lab");
        let lab_xf = NativeLinearSrgbTransform::from_icc_bytes(&lab).expect("compile lab");
        // D50 neutral white in ICC Lab v4 encoding: L*=100 (1.0), a*=0 (~0.5), b*=0 (~0.5).
        let l = [1.0f32, 0.0];
        let a = [0.5f32, 0.5];
        let b_ch = [0.5f32, 0.5];
        let mut lr = [0.0f32; 2];
        let mut lg = [0.0f32; 2];
        let mut lb = [0.0f32; 2];
        lab_xf
            .transform_row_to_linear_srgb(&[&l, &a, &b_ch], &mut lr, &mut lg, &mut lb)
            .expect("transform lab row");
        assert!(lr[0] > 0.9 && lg[0] > 0.9 && lb[0] > 0.9);
        assert!(lr[1] < 0.02 && lg[1] < 0.02 && lb[1] < 0.02);
    }

    #[test]
    fn native_transform_drives_jp2lam_perceptual_encode_for_lab_icc() {
        let lab_icc = cmm::builtin("lab").expect("builtin lab");
        let xf = NativeLinearSrgbTransform::from_icc_bytes(&lab_icc).expect("compile lab");
        let w = 64u32;
        let h = 64u32;
        let mut samples = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let l = ((x + y) * 2) as u8;
                let a = 128u8;
                let b = 128u8;
                samples.extend_from_slice(&[l, a, b]);
            }
        }
        let img = Image::from_rgb_bytes(w, h, &samples).expect("construct rgb carrier image");
        let options = EncodeOptions {
            rate_control: Some(RateControl::Quality {
                level: 70,
                effort: PerceptualEffort::Fast,
            }),
            ..Default::default()
        };
        let encoding = ExtendedColorEncoding::any_icc(lab_icc, ExtendedIccComponentModel::Lab)
            .expect("lab icc encoding");
        let request = EncodeRequest::new(options)
            .with_color_space(ExtendedColorSpace::CieLab)
            .with_color_encoding(encoding)
            .with_linear_transform(&xf);
        let encoded = encode_with_request(&img, &request).expect("perceptual encode with hook");
        assert!(!encoded.is_empty());
    }
}
