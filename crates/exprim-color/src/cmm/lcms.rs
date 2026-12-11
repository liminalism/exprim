use super::{
    ColorManagementModule, Error, Intent, Options, Transform, backend, channels, check, provenance,
};
use crate::icc::{Profile, Signature};
use lcms2::{Flags, PixelFormat as F, ThreadContext};

/// Optional Little CMS 2 differential oracle backend (`oracle-lcms` feature).
#[derive(Clone, Copy, Debug, Default)]
pub struct LittleCms;

impl ColorManagementModule for LittleCms {
    fn compile(
        &self,
        a: &Profile<'_>,
        b: &Profile<'_>,
        o: Options<'_>,
    ) -> Result<Transform, Error> {
        check(a, b, o)?;
        let fmt = |s: Signature| match &s {
            b"RGB " => F::RGB_16,
            b"Lab " => F::Lab_16, // Full-range v4. LabV2_16 is the legacy packing.
            b"CMYK" => F::CMYK_16,
            _ => F::GRAY_16,
        };
        let ctx = ThreadContext::new();
        let src = lcms2::Profile::new_icc_context(&ctx, a.bytes()).map_err(backend)?;
        let dst = lcms2::Profile::new_icc_context(&ctx, b.bytes()).map_err(backend)?;
        let intent = match o.intent {
            Intent::AbsoluteColorimetric => lcms2::Intent::AbsoluteColorimetric,
            Intent::Saturation => lcms2::Intent::Saturation,
            Intent::RelativeColorimetric => lcms2::Intent::RelativeColorimetric,
            Intent::Perceptual => lcms2::Intent::Perceptual,
        };
        let flags = if o.bpc {
            Flags::NO_CACHE | Flags::BLACKPOINT_COMPENSATION
        } else {
            Flags::NO_CACHE
        };
        let tr = lcms2::Transform::<u8, u8, _, _>::new_flags_context(
            &ctx,
            &src,
            fmt(a.space),
            &dst,
            fmt(b.space),
            intent,
            flags,
        )
        .map_err(backend)?;
        drop(src);
        drop(dst);
        let owned = (tr, std::sync::Mutex::new(ctx));
        let run = move |s: &[u16], d: &mut [u16]| {
            let (tr, _keep_alive) = &owned;
            tr.transform_pixels(bytemuck::cast_slice(s), bytemuck::cast_slice_mut(d));
            Ok(())
        };
        Ok(Transform {
            input: channels(a.space)?,
            output: channels(b.space)?,
            run: Box::new(run),
            provenance: provenance(
                a,
                b,
                o,
                format!("Little CMS {}", lcms2::version()),
                "Little CMS default CLUT",
            ),
        })
    }
}
