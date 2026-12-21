use crate::error::{Jp2LamError, Result};
use crate::model::{
    ColorSpace, ComponentSampleData, ComponentView, EncodeOptions, EncodeRequest,
    ExtendedColorEncoding, Image, ImageView, LinearSrgbTransform, SamplePrecision,
};
use crate::plan::EncodingPlan;

pub(crate) struct EncodeContext<'a> {
    pub image: ImageView<'a>,
    pub plan: EncodingPlan,
    /// Source the perceptual floor is verified against, when that is not
    /// `image`. A display-resampled encode plans and encodes the downscaled
    /// image, but the floor it promises is against the *original*, conditioned
    /// into the display box - so the search scores its candidates against this
    /// instead. `None` on every other path, which is the hot path.
    pub metric_reference: Option<ImageView<'a>>,
    pub linear_transform: Option<&'a dyn LinearSrgbTransform>,
}

impl<'a> EncodeContext<'a> {
    pub(crate) fn new(image: &'a Image, options: &EncodeOptions) -> Result<Self> {
        Self::new_view(image.as_view()?, options)
    }

    pub(crate) fn new_view(image: ImageView<'a>, options: &EncodeOptions) -> Result<Self> {
        let _p = crate::encode::profile_enter("context::new_view");
        let plan = EncodingPlan::build_view(&image, options)?;
        Ok(Self {
            image,
            plan,
            metric_reference: None,
            linear_transform: None,
        })
    }

    pub(crate) fn new_view_with_request(
        image: ImageView<'a>,
        request: &EncodeRequest<'a>,
    ) -> Result<Self> {
        let _p = crate::encode::profile_enter("context::new_view_with_request");
        let plan = EncodingPlan::build_view_with_request(&image, request)?;
        Ok(Self {
            image,
            plan,
            metric_reference: None,
            linear_transform: request.linear_transform,
        })
    }

    /// Same source, another rung's plan.
    pub(crate) fn with_plan(&self, plan: EncodingPlan) -> Self {
        Self {
            image: self.image.clone(),
            plan,
            metric_reference: self.metric_reference.clone(),
            linear_transform: self.linear_transform,
        }
    }

    /// Verify the perceptual floor against `reference` rather than `image`.
    pub(crate) fn with_metric_reference(mut self, reference: ImageView<'a>) -> Self {
        self.metric_reference = Some(reference);
        self
    }

    /// The image the perceptual floor is measured against.
    pub(crate) fn metric_source(&self) -> &ImageView<'a> {
        self.metric_reference.as_ref().unwrap_or(&self.image)
    }

    pub(crate) fn load_component_i32(&self, index: usize) -> Result<Vec<i32>> {
        let component = self.image.components.get(index).ok_or_else(|| {
            Jp2LamError::EncodeFailed(format!("missing component {index} samples"))
        })?;
        self.load_component_rect_i32(index, 0, 0, component.width, component.height)
    }

    /// Load one component rectangle into a dense row-major `i32` scratch plane.
    ///
    /// This is the Phase 4 tile-source boundary: future tile-by-tile encoding
    /// should call this with the active tile-component rectangle instead of
    /// loading a full image component. The current single-tile path calls it
    /// with the component's full extent, preserving existing behavior while
    /// making the tile-local data movement explicit and testable.
    pub(crate) fn load_component_rect_i32(
        &self,
        index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<i32>> {
        validate_component_rect(&self.image, index, x0, y0, width, height)?;
        if matches!(
            self.plan.extended_color_encoding,
            ExtendedColorEncoding::Sycc
        ) {
            return self.load_raw_component_rect_i32(index, x0, y0, width, height);
        }
        match self.image.colorspace {
            ColorSpace::Gray | ColorSpace::Rgb | ColorSpace::Srgb | ColorSpace::Cmyk => {
                self.load_raw_component_rect_i32(index, x0, y0, width, height)
            }
            ColorSpace::Yuv | ColorSpace::YCbCr => {
                self.load_yuv_family_component_rect_i32(index, x0, y0, width, height)
            }
        }
    }

    fn load_raw_component_rect_i32(
        &self,
        index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<i32>> {
        let component = self.image.components.get(index).ok_or_else(|| {
            Jp2LamError::EncodeFailed(format!("missing component {index} samples"))
        })?;
        let max_sample = SamplePrecision::new(component.precision)?.unsigned_max();
        let rect = SampleRect::new(component, index, x0, y0, width, height)?;
        match component.samples {
            ComponentSampleData::U8(samples) => rect.load(samples, i32::from(u8::MAX), max_sample),
            ComponentSampleData::U16(samples) => {
                rect.load(samples, i32::from(u16::MAX), max_sample)
            }
            ComponentSampleData::I32(samples) => rect.load(samples, i32::MAX, max_sample),
        }
    }

    /// Borrow exactly the requested RGB triples, including a possible gap
    /// between rows. Strides alone do not establish shared channel storage.
    pub(crate) fn packed_rgb8_rect(
        &self,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Option<PackedRgb8<'a>> {
        if !matches!(self.image.colorspace, ColorSpace::Srgb | ColorSpace::Rgb) {
            return None;
        }
        let channels = self.image.components.get(..3)?;
        let first = &channels[0];
        let ComponentSampleData::U8(data) = first.samples else {
            return None;
        };
        for (index, c) in channels.iter().enumerate() {
            let ComponentSampleData::U8(samples) = c.samples else {
                return None;
            };
            if c.precision != 8
                || c.sample_stride != 3
                || c.row_stride != first.row_stride
                || c.offset != first.offset.checked_add(index)?
                || !std::ptr::eq(samples, data)
            {
                return None;
            }
            validate_component_rect(&self.image, index, x0, y0, width, height).ok()?;
        }
        let rect = SampleRect::new(first, 0, x0, y0, width, height).ok()?;
        let row_len = (width as usize).checked_mul(3)?;
        if rect.pitch < row_len {
            return None;
        }
        let bytes = data.get(rect.start..rect.end.checked_add(2)?)?;
        Some(PackedRgb8 {
            bytes,
            pitch: rect.pitch,
            row_len,
            height: height as usize,
        })
    }

    fn load_yuv_family_component_rect_i32(
        &self,
        index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<i32>> {
        if index > 2 {
            return Err(Jp2LamError::EncodeFailed(format!(
                "YUV-family conversion only has components 0..2, got {index}"
            )));
        }
        let y = self.load_raw_component_rect_i32(0, x0, y0, width, height)?;
        let u = self.load_raw_component_rect_i32(1, x0, y0, width, height)?;
        let v = self.load_raw_component_rect_i32(2, x0, y0, width, height)?;
        if y.len() != u.len() || y.len() != v.len() {
            return Err(Jp2LamError::EncodeFailed(
                "YUV-family component lengths differ".to_string(),
            ));
        }

        let mut out = Vec::with_capacity(y.len());
        for ((&yy, &uu), &vv) in y.iter().zip(u.iter()).zip(v.iter()) {
            let d = uu - 128;
            let e = vv - 128;
            // ITU-R BT.601 full-range integer approximation.
            let rr = yy + ((91881 * e) >> 16);
            let gg = yy - ((22554 * d + 46802 * e) >> 16);
            let bb = yy + ((116130 * d) >> 16);
            out.push(match index {
                0 => clamp_u8_range(rr),
                1 => clamp_u8_range(gg),
                2 => clamp_u8_range(bb),
                _ => unreachable!(),
            });
        }
        Ok(out)
    }
}

/// Offsets are in samples. Check the last address before iterating because
/// callers can construct ComponentView directly, bypassing its constructor.
struct SampleRect {
    index: usize,
    start: usize,
    end: usize,
    pitch: usize,
    stride: usize,
    width: usize,
    height: usize,
}

impl SampleRect {
    fn new(
        c: &ComponentView<'_>,
        index: usize,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let invalid =
            || Jp2LamError::EncodeFailed(format!("component {index} has invalid sample bounds"));
        let stride = c.sample_stride;
        let pitch = c.row_stride;
        if stride == 0 || pitch == 0 || width == 0 || height == 0 {
            return Err(invalid());
        }
        let offset = |x: usize, y: usize| {
            c.offset
                .checked_add(y.checked_mul(pitch)?)?
                .checked_add(x.checked_mul(stride)?)
        };
        let start = offset(x as usize, y as usize).ok_or_else(invalid)?;
        let end = offset((x + width - 1) as usize, (y + height - 1) as usize)
            .and_then(|last| last.checked_add(1))
            .ok_or_else(invalid)?;
        Ok(Self {
            index,
            start,
            end,
            pitch,
            stride,
            width: width as usize,
            height: height as usize,
        })
    }

    fn load<T: Copy + Into<i32>>(
        &self,
        samples: &[T],
        storage_max: i32,
        max: i32,
    ) -> Result<Vec<i32>> {
        let data = samples.get(self.start..self.end).ok_or_else(|| {
            Jp2LamError::EncodeFailed(format!(
                "component {} rectangle is outside backing storage",
                self.index
            ))
        })?;
        let len = self
            .width
            .checked_mul(self.height)
            .ok_or_else(|| Jp2LamError::InvalidInput("component area overflow".into()))?;
        let mut out = Vec::with_capacity(len);
        let span = (self.width - 1) * self.stride + 1;
        for y in 0..self.height {
            let start = y * self.pitch;
            let row = &data[start..start + span];
            if self.stride == 1 {
                out.extend(row.iter().copied().map(Into::<i32>::into));
            } else {
                out.extend(
                    row.iter()
                        .step_by(self.stride)
                        .copied()
                        .map(Into::<i32>::into),
                );
            }
        }
        if storage_max > max
            && let Some(sample) = out.iter().find(|&&v| !(0..=max).contains(&v))
        {
            return Err(Jp2LamError::InvalidInput(format!(
                "component {} contains sample {sample} outside 0..={max}",
                self.index
            )));
        }
        Ok(out)
    }
}

pub(crate) struct PackedRgb8<'a> {
    bytes: &'a [u8],
    pitch: usize,
    row_len: usize,
    height: usize,
}

impl PackedRgb8<'_> {
    /// Annex G.1 and G.2/G.3. Shift unsigned values before the transform
    /// and materialize only the output plane currently being encoded.
    pub(crate) fn transform<T>(&self, convert: impl Fn(i32, i32, i32) -> T) -> Vec<T> {
        let mut out = Vec::with_capacity(self.row_len / 3 * self.height);
        for row in self.bytes.chunks(self.pitch) {
            let (pixels, _) = row[..self.row_len].as_chunks::<3>();
            out.extend(pixels.iter().map(|&[r, g, b]| {
                convert(i32::from(r) - 128, i32::from(g) - 128, i32::from(b) - 128)
            }));
        }
        out
    }

    /// Annex G.1 + G.3 forward ICT for one output plane directly from packed RGB8.
    pub(crate) fn forward_ict(&self, component_index: usize) -> Vec<f32> {
        crate::simd::scalar::forward_ict_packed_rgb8(
            self.bytes,
            self.pitch,
            self.row_len,
            self.height,
            component_index,
        )
    }
}

fn validate_component_rect(
    image: &ImageView<'_>,
    index: usize,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Jp2LamError::InvalidInput(
            "component load rectangle must be non-empty".to_string(),
        ));
    }
    let component = image
        .components
        .get(index)
        .ok_or_else(|| Jp2LamError::EncodeFailed(format!("missing component {index} samples")))?;
    let x1 = x0.checked_add(width).ok_or_else(|| {
        Jp2LamError::InvalidInput("component load rectangle x range overflows".to_string())
    })?;
    let y1 = y0.checked_add(height).ok_or_else(|| {
        Jp2LamError::InvalidInput("component load rectangle y range overflows".to_string())
    })?;
    if x1 > component.width || y1 > component.height {
        return Err(Jp2LamError::InvalidInput(format!(
            "component {index} load rectangle ({x0},{y0}) {width}x{height} exceeds component extent {}x{}",
            component.width, component.height
        )));
    }
    Ok(())
}

#[inline]
fn clamp_u8_range(value: i32) -> i32 {
    value.clamp(0, 255)
}

#[cfg(test)]
mod tests {
    use super::EncodeContext;
    use crate::model::{
        ColorSpace, Component, EncodeOptions, Image, ImageView, OutputFormat, Preset,
    };
    use crate::plan::{EncodeLane, QuantizationStyle};

    #[test]
    fn context_exposes_plan_and_loads_samples() {
        let image = Image {
            width: 2,
            height: 2,
            components: vec![Component {
                data: vec![1, 2, 3, 4],
                width: 2,
                height: 2,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            }],
            colorspace: ColorSpace::Gray,
        };
        let context = EncodeContext::new(
            &image,
            &EncodeOptions {
                quality: Preset::DocumentHigh.quality(),
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("build context");
        assert_eq!(context.plan.lane, EncodeLane::GrayLossy);
        assert_eq!(
            context.plan.quantization_style,
            QuantizationStyle::ScalarExpounded
        );
        assert_eq!(context.load_component_i32(0).unwrap(), vec![1, 2, 3, 4]);
        assert!(context.load_component_i32(1).is_err());
    }

    #[test]
    fn context_loads_interleaved_rgb_view_without_source_plane_clone() {
        let data = [
            1u8, 2, 3, //
            4, 5, 6,
        ];
        let view = ImageView::from_rgb8_interleaved(2, 1, &data).expect("rgb view");
        let context = EncodeContext::new_view(
            view,
            &EncodeOptions {
                quality: 100,
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("build context");

        assert_eq!(context.load_component_i32(0).unwrap(), vec![1, 4]);
        assert_eq!(context.load_component_i32(1).unwrap(), vec![2, 5]);
        assert_eq!(context.load_component_i32(2).unwrap(), vec![3, 6]);
    }

    #[test]
    fn context_loads_interleaved_rgb_tile_rect_without_full_component_clone() {
        let data = [
            1u8, 2, 3, //
            4, 5, 6, //
            7, 8, 9, //
            10, 11, 12, //
            13, 14, 15, //
            16, 17, 18,
        ];
        let view = ImageView::from_rgb8_interleaved(3, 2, &data).expect("rgb view");
        let context = EncodeContext::new_view(
            view,
            &EncodeOptions {
                quality: 100,
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("build context");

        assert_eq!(
            context.load_component_rect_i32(0, 1, 0, 2, 2).unwrap(),
            vec![4, 7, 13, 16]
        );
        assert_eq!(
            context.load_component_rect_i32(1, 1, 0, 2, 2).unwrap(),
            vec![5, 8, 14, 17]
        );
    }

    #[test]
    fn strided_u16_checks_only_the_requested_samples() {
        use crate::model::{ComponentSampleData, ComponentView};

        let data = [65535, 1, 65535, 2, 65535, 65535, 3, 65535, 4095];
        let mut view = ImageView::from_gray16(2, 2, &[0; 4], 12).unwrap();
        view.components[0] = ComponentView::new(
            ComponentSampleData::U16(&data),
            1,
            5,
            2,
            2,
            2,
            12,
            false,
            1,
            1,
        )
        .unwrap();
        let mut context = EncodeContext::new_view(view, &EncodeOptions::default()).unwrap();
        assert_eq!(context.load_component_i32(0).unwrap(), [1, 2, 3, 4095]);
        context.image.components[0].precision = 10;
        assert_eq!(
            context.load_component_rect_i32(0, 0, 0, 1, 2).unwrap(),
            [1, 3]
        );
        assert!(context.load_component_i32(0).is_err());
        context.image.components[0].precision = 16;
        context.image.components[0].offset = 0;
        assert_eq!(context.load_component_i32(0).unwrap(), [65535; 4]);
    }

    #[test]
    fn malformed_public_view_does_not_panic_or_read_a_short_row() {
        let view = ImageView::from_rgb8_interleaved(3, 2, &[0; 18]).unwrap();
        let mut context = EncodeContext::new_view(view, &EncodeOptions::default()).unwrap();
        for stride in [0, 4, usize::MAX] {
            context.image.components[2].sample_stride = stride;
            assert!(context.packed_rgb8_rect(0, 0, 3, 2).is_none());
            assert!(context.load_component_i32(2).is_err());
        }
    }

    #[test]
    fn context_rejects_empty_and_out_of_bounds_tile_rects() {
        let data = [1u8, 2, 3, 4];
        let view = ImageView::from_gray8(2, 2, &data).expect("gray view");
        let context =
            EncodeContext::new_view(view, &EncodeOptions::default()).expect("build context");

        let empty = context
            .load_component_rect_i32(0, 0, 0, 0, 1)
            .expect_err("empty tile-component rect should fail");
        assert!(empty.to_string().contains("non-empty"), "{empty}");

        let oob = context
            .load_component_rect_i32(0, 1, 1, 2, 1)
            .expect_err("out-of-bounds tile-component rect should fail");
        assert!(
            oob.to_string().contains("exceeds component extent"),
            "{oob}"
        );
    }

    #[test]
    fn context_rejects_out_of_range_samples_while_loading() {
        let image = Image {
            width: 1,
            height: 1,
            components: vec![Component {
                data: vec![300],
                width: 1,
                height: 1,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            }],
            colorspace: ColorSpace::Gray,
        };

        let context = EncodeContext::new(&image, &EncodeOptions::default()).expect("build context");
        let err = context
            .load_component_i32(0)
            .expect_err("sample range should be checked while loading");
        assert!(err.to_string().contains("outside 0..=255"), "{err}");
    }

    #[test]
    fn context_rejects_ambiguous_ycbcr_input() {
        let image = Image {
            width: 2,
            height: 1,
            components: vec![
                Component {
                    data: vec![64, 200],
                    width: 2,
                    height: 1,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
                Component {
                    data: vec![128, 90],
                    width: 2,
                    height: 1,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
                Component {
                    data: vec![128, 170],
                    width: 2,
                    height: 1,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
            ],
            colorspace: ColorSpace::YCbCr,
        };

        let error = EncodeContext::new(
            &image,
            &EncodeOptions {
                quality: Preset::DocumentHigh.quality(),
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .err()
        .expect("ambiguous YCbCr must be rejected");
        assert!(
            error
                .to_string()
                .contains("not an advertised photographic input")
        );
    }

    #[test]
    fn context_rejects_ambiguous_ycbcr_before_tile_loading() {
        let image = Image {
            width: 3,
            height: 2,
            components: vec![
                Component {
                    data: vec![10, 20, 30, 40, 50, 60],
                    width: 3,
                    height: 2,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
                Component {
                    data: vec![128; 6],
                    width: 3,
                    height: 2,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
                Component {
                    data: vec![128; 6],
                    width: 3,
                    height: 2,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                },
            ],
            colorspace: ColorSpace::YCbCr,
        };

        let error = EncodeContext::new(
            &image,
            &EncodeOptions {
                quality: 100,
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .err()
        .expect("ambiguous YCbCr must be rejected before tile loading");
        assert!(
            error
                .to_string()
                .contains("not an advertised photographic input")
        );
    }
}
