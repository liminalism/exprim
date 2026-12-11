use super::{
    ColorManagementModule, Error, Intent, Options, Transform, backend, channels, check, provenance,
};
use crate::icc::{Profile, Signature};
use moxcms::{BarycentricWeightScale, ColorProfile, InterpolationMethod, Layout};
use std::sync::Arc;

/// Optional MoxCMS differential oracle backend (`oracle-mox` feature).
#[derive(Clone, Copy, Debug, Default)]
pub struct Mox;

fn layout(s: Signature) -> Result<Layout, Error> {
    match channels(s)? {
        1 => Ok(Layout::Gray),
        // moxcms uses this four-sample layout for CMYK as well as RGBA.
        4 => Ok(Layout::Rgba),
        _ => Ok(Layout::Rgb),
    }
}

impl ColorManagementModule for Mox {
    fn compile(
        &self,
        a: &Profile<'_>,
        b: &Profile<'_>,
        o: Options<'_>,
    ) -> Result<Transform, Error> {
        check(a, b, o)?;
        if o.bpc {
            return Err(Error::Unsupported("moxcms black point compensation".into()));
        }
        if o.intent == Intent::AbsoluteColorimetric && [a.space, b.space].contains(b"CMYK") {
            return Err(Error::Unsupported(
                "absolute colorimetric CMYK with moxcms 0.9.2; select Native or Little CMS".into(),
            ));
        }
        let src = ColorProfile::new_from_slice(a.bytes()).map_err(backend)?;
        let dst = ColorProfile::new_from_slice(b.bytes()).map_err(backend)?;
        let mox_intent = match o.intent {
            Intent::Perceptual => moxcms::RenderingIntent::Perceptual,
            Intent::RelativeColorimetric => moxcms::RenderingIntent::RelativeColorimetric,
            Intent::Saturation => moxcms::RenderingIntent::Saturation,
            Intent::AbsoluteColorimetric => moxcms::RenderingIntent::AbsoluteColorimetric,
        };
        let mut options = moxcms::TransformOptions {
            rendering_intent: mox_intent,
            prefer_fixed_point: false,
            allow_use_cicp_transfer: false,
            ..Default::default()
        };
        let interpolation = if a.space == *b"RGB " && b.space == *b"CMYK" {
            // Keep adjacent 16-bit inputs distinct and avoid blending across
            // the neutral diagonal of the resampled RGB cube.
            options.barycentric_weight_scale = BarycentricWeightScale::High;
            options.interpolation_method = InterpolationMethod::Tetrahedral;
            "tetrahedral RGB CLUT, full u16 input"
        } else if a.space == *b"CMYK" && [*b"Lab ", *b"RGB "].contains(&b.space) {
            options.barycentric_weight_scale = BarycentricWeightScale::High;
            "linear CLUT, full u16 input"
        } else {
            "linear CLUT"
        };
        let exec: Arc<moxcms::Transform16BitExecutor> = src
            .create_transform_16bit(layout(a.space)?, &dst, layout(b.space)?, options)
            .map_err(backend)?;
        Ok(Transform {
            run: Box::new(move |s, d| exec.transform(s, d).map_err(backend)),
            input: channels(a.space)?,
            output: channels(b.space)?,
            provenance: provenance(a, b, o, "moxcms 0.9.2".into(), interpolation),
        })
    }
}
