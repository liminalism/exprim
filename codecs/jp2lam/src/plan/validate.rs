use crate::error::{Jp2LamError, Result};
#[cfg(test)]
use crate::model::Image;
use crate::model::{
    ChannelRole, ComponentWaveletOverride, ExtendedColorSpace, ImageView, MAX_CODESTREAM_COMPONENTS,
};

/// Only used by the `#[cfg(test)]`-gated `EncodingPlan::build`; live callers
/// go through `validate_image_view` via `EncodingPlan::build_view` instead.
#[cfg(test)]
pub(super) fn validate_image(image: &Image) -> Result<()> {
    if image.width == 0 || image.height == 0 {
        return Err(Jp2LamError::InvalidInput(
            "image dimensions must be non-zero".to_string(),
        ));
    }

    let colour = image.colorspace.component_count();
    if image.components.len() != colour && image.components.len() != colour + 1 {
        return Err(Jp2LamError::InvalidInput(format!(
            "{:?} images must have {colour} component(s), or {} with an alpha channel",
            image.colorspace,
            colour + 1
        )));
    }

    for (idx, component) in image.components.iter().enumerate() {
        if component.width != image.width || component.height != image.height {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} dimensions {}x{} do not match image {}x{}",
                component.width, component.height, image.width, image.height
            )));
        }
        if !(8..=16).contains(&component.precision) {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} precision {} is outside the supported 8..=16 range",
                component.precision
            )));
        }
        if component.signed {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} must be unsigned"
            )));
        }
        if component.dx != 1 || component.dy != 1 {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} subsampling {}x{} is unsupported",
                component.dx, component.dy
            )));
        }
        let expected_len = (component.width as usize) * (component.height as usize);
        if component.data.len() != expected_len {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} has {} samples, expected {expected_len}",
                component.data.len()
            )));
        }
        let max_sample = (1i32 << component.precision) - 1;
        if component
            .data
            .iter()
            .any(|&sample| !(0..=max_sample).contains(&sample))
        {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} contains samples outside 0..={max_sample}"
            )));
        }
    }

    Ok(())
}

pub(super) fn validate_image_view(image: &ImageView<'_>) -> Result<()> {
    validate_image_view_for_request(
        image,
        ExtendedColorSpace::from(image.colorspace),
        None,
        None,
    )
}

pub(super) fn validate_image_view_for_request(
    image: &ImageView<'_>,
    colorspace: ExtendedColorSpace,
    channel_roles: Option<&[ChannelRole]>,
    component_transforms: Option<&[ComponentWaveletOverride]>,
) -> Result<()> {
    if image.width == 0 || image.height == 0 {
        return Err(Jp2LamError::InvalidInput(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if image.components.is_empty()
        || image.components.len() > usize::from(MAX_CODESTREAM_COMPONENTS)
    {
        return Err(Jp2LamError::InvalidInput(format!(
            "component count {} is outside 1..={MAX_CODESTREAM_COMPONENTS}",
            image.components.len()
        )));
    }

    let colour = colorspace.component_count();
    if colour == 0 || colour > usize::from(MAX_CODESTREAM_COMPONENTS) {
        return Err(Jp2LamError::InvalidInput(format!(
            "{colorspace:?} color channel count {colour} is invalid"
        )));
    }
    let count_ok = if let Some(roles) = channel_roles {
        roles.len() == image.components.len() && image.components.len() >= colour
    } else {
        image.components.len() == colour || image.components.len() == colour + 1
    };
    if !count_ok {
        return Err(Jp2LamError::InvalidInput(format!(
            "{colorspace:?} images must have {colour} component(s), or {} with an alpha channel (got {})",
            colour + 1,
            image.components.len()
        )));
    }
    if let Some(overrides) = component_transforms
        && overrides.len() != image.components.len()
    {
        return Err(Jp2LamError::InvalidInput(format!(
            "component transform override count {} does not match {} image components",
            overrides.len(),
            image.components.len()
        )));
    }

    for (idx, component) in image.components.iter().enumerate() {
        if component.width != image.width || component.height != image.height {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} dimensions {}x{} do not match image {}x{}",
                component.width, component.height, image.width, image.height
            )));
        }
        if !(8..=16).contains(&component.precision) {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} precision {} is outside the supported 8..=16 range",
                component.precision
            )));
        }
        if component.signed {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} must be unsigned"
            )));
        }
        if component.dx != 1 || component.dy != 1 {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {idx} subsampling {}x{} is unsupported",
                component.dx, component.dy
            )));
        }
    }

    Ok(())
}
