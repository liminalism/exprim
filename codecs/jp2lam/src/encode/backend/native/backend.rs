use super::{rate, t1, t2, wavefront};
use crate::dwt::norms::{band_gain, reversible_exponent};
use crate::dwt::pcrd::{CodeBlockPcrdCurve, LayerSelection, PreparedCurves, select_for_quality};
use crate::encode::backend::CodestreamBackend;
use crate::encode::block_store::{
    EncodedBlockStore, SharedEncodedBlockStore, StoredTier1Layout, store_tier1_layout,
    stored_layout_metadata_bytes,
};
use crate::encode::context::{EncodeContext, PackedRgb8};
use crate::encode::profile_enter;
use crate::error::{Jp2LamError, Result};
use crate::j2k::decode_markers::CodeBlockStyle;
use crate::j2k::{CodestreamParts, TilePart, TilePartHeader, build_main_header_segments};
use crate::model::{
    ColorEncoding, ColorSpace, ExtendedColorEncoding, ExtendedIccComponentModel, OutputFormat,
    SamplePrecision,
};
use crate::perceptual::contrast_mask::build_contrast_mask_map_from_subtractive_ink_u8;
use crate::perceptual::{
    ContrastMaskMap, ContrastMaskParams, build_contrast_mask_map_from_luma_u8,
};
use crate::plan::{
    EncodeLane, EncodingPlan, LayerPlan, OutputRateTarget, QuantizationStyle, SubbandQuant,
    WaveletTransform,
};
use crate::simd::PRIMITIVES;
use crate::tiling::{
    CodeBlockRect, TileRect, codeblock_rects_for_subband, subband_rects, tile_component_rect,
    tile_grid,
};

pub(crate) struct NativeBackend;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrontierPath {
    Exact,
    Multi,
    Quality,
    QualityBounded,
    Stored,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NativeComponentCoefficients {
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
    pub levels: u8,
    pub data: Vec<i32>,
}

/// Unquantized irreversible 9/7 coefficients for one tile-component.
///
/// Retained across perceptual outer quantizer rungs so each probe requantizes
/// this plane instead of rerunning the forward transform.
#[derive(Debug, Clone)]
pub(crate) struct UnquantizedComponentDwt {
    pub component_index: usize,
    pub x0: usize,
    pub y0: usize,
    pub width: usize,
    pub height: usize,
    pub levels: u8,
    pub data: Vec<f32>,
}

/// Unquantized 9/7 planes for every component of one tile.
#[derive(Debug, Clone)]
pub(crate) struct UnquantizedTileDwt {
    pub tile: TileRect,
    pub components: Vec<UnquantizedComponentDwt>,
}

#[cfg(test)]
mod forward_dwt_calls {
    use std::cell::Cell;

    // Thread-local rather than a global so parallel tests do not read each
    // other's encodes. The measured cache path runs the forward DWT on the
    // calling thread; component-parallelism worker increments land on worker
    // threads, where no test reads them.
    thread_local! {
        static CALLS: Cell<u32> = const { Cell::new(0) };
    }

    pub(super) fn inc() {
        CALLS.with(|calls| calls.set(calls.get().wrapping_add(1)));
    }

    pub(crate) fn reset() {
        CALLS.with(|calls| calls.set(0));
    }

    pub(crate) fn get() -> u32 {
        CALLS.with(|calls| calls.get())
    }
}

#[cfg(test)]
pub(crate) fn reset_forward_dwt_calls() {
    forward_dwt_calls::reset();
}

#[cfg(test)]
pub(crate) fn forward_dwt_call_count() -> u32 {
    forward_dwt_calls::get()
}

impl CodestreamBackend for NativeBackend {
    fn supports(&self, context: &EncodeContext<'_>) -> bool {
        // Enable for testing - GrayLossless lane is under development
        self.supports_lane(context)
    }

    fn encode_codestream(&self, context: &EncodeContext<'_>) -> Result<Vec<u8>> {
        let _p = crate::encode::profile_enter("encode_codestream");
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native backend only supports GrayLossless".to_string(),
            ));
        }
        self.prepare_codestream_bytes(context)
    }
}

impl NativeBackend {
    pub(crate) fn emit_plan(&self, plan: &EncodingPlan) -> EncodingPlan {
        native_emit_plan(plan)
    }

    /// Prepare 9/7 irreversible coefficients for a component.
    ///
    /// Pipeline:
    /// 1. DC level-shift (unsigned -> signed-centered).
    /// 2. Optional irreversible MCT for RGB.
    /// 3. Forward 9/7 2-D transform in `f32`.
    /// 4. Per-band scalar-expounded quantization from the plan's QCD metadata.
    /// 4. Return `i32` sign-magnitude coefficients consumable by Tier-1.
    #[cfg(test)]
    pub(crate) fn prepare_component_coefficients_97(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
    ) -> Result<NativeComponentCoefficients> {
        self.prepare_component_coefficients_97_rect(
            context,
            component_index,
            0,
            0,
            context.plan.width,
            context.plan.height,
        )
    }

    /// Prepare 9/7 irreversible coefficients for a tile-component rectangle.
    ///
    /// The returned coefficient plane is tile-local: `(0, 0)` in the plane
    /// corresponds to `(x0, y0)` in the source component.
    pub(crate) fn prepare_component_coefficients_97_rect(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<NativeComponentCoefficients> {
        let _p = crate::encode::profile_enter("prepare_component_coefficients_97");
        let data =
            irreversible_input_component_rect(context, component_index, x0, y0, width, height)?;
        self.prepare_component_coefficients_97_from_input(
            context,
            component_index,
            x0,
            y0,
            width,
            height,
            data,
        )
    }

    /// Finish irreversible coefficient preparation from one already-built
    /// level-shifted (and, where applicable, ICT-transformed) tile plane.
    /// Keeping this boundary explicit lets the RGB path retain its three source
    /// planes once while each ICT output is transformed and Tier-1 encoded.
    fn prepare_component_coefficients_97_from_input(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
        data: Vec<f32>,
    ) -> Result<NativeComponentCoefficients> {
        let _p = crate::encode::profile_enter("dwt::forward");
        let dwt =
            self.forward_dwt_97_from_input(context, component_index, x0, y0, width, height, data)?;
        self.quantize_unquantized_component(context, &dwt)
    }

    /// Forward 9/7 only: keep the unquantized coefficient plane.
    fn forward_dwt_97_from_input(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
        mut data: Vec<f32>,
    ) -> Result<UnquantizedComponentDwt> {
        #[cfg(test)]
        forward_dwt_calls::inc();

        crate::encode::counters::record_tile_samples(data.len() * std::mem::size_of::<f32>());
        crate::encode::counters::record_dwt_coefficients(data.len() * std::mem::size_of::<f32>());

        let width = width as usize;
        let height = height as usize;
        let levels = context.plan.decomposition_levels;

        crate::dwt::forward_97_2d_in_place_at(
            &mut data,
            width,
            height,
            levels,
            x0 as usize,
            y0 as usize,
            context.plan.resource_limits.max_working_memory,
        )?;

        Ok(UnquantizedComponentDwt {
            component_index,
            x0: x0 as usize,
            y0: y0 as usize,
            width,
            height,
            levels,
            data,
        })
    }

    /// Requantize a cached unquantized 9/7 plane with the caller's current QCD.
    pub(crate) fn quantize_unquantized_component(
        &self,
        context: &EncodeContext<'_>,
        dwt: &UnquantizedComponentDwt,
    ) -> Result<NativeComponentCoefficients> {
        let precision = context
            .plan
            .components
            .get(dwt.component_index)
            .map(|component| component.precision)
            .unwrap_or(8);
        let quantized = quantize_97_coefficients(
            &dwt.data,
            dwt.width,
            dwt.height,
            dwt.levels,
            precision,
            context.plan.component_subband_quants(dwt.component_index),
            dwt.x0,
            dwt.y0,
        )?;
        Ok(NativeComponentCoefficients {
            x0: dwt.x0,
            y0: dwt.y0,
            width: dwt.width,
            height: dwt.height,
            levels: dwt.levels,
            data: quantized,
        })
    }

    pub(super) fn supports_lane(&self, context: &EncodeContext<'_>) -> bool {
        matches!(
            context.plan.lane,
            EncodeLane::GrayLossless
                | EncodeLane::RgbLossless
                | EncodeLane::CmykLossless
                | EncodeLane::MultiComponentLossless
                | EncodeLane::GrayLossy
                | EncodeLane::RgbLossy
                | EncodeLane::CmykLossy
                | EncodeLane::MultiComponentLossy
        )
    }

    #[cfg(test)]
    pub(crate) fn prepare_component_coefficients(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
    ) -> Result<NativeComponentCoefficients> {
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native coefficient preparation is not implemented for this lane".to_string(),
            ));
        }

        if matches!(context.plan.transform, WaveletTransform::Irreversible97) {
            return self.prepare_component_coefficients_97(context, component_index);
        }

        self.prepare_component_coefficients_rect(
            context,
            component_index,
            0,
            0,
            context.plan.width,
            context.plan.height,
        )
    }

    /// Prepare reversible or irreversible coefficients for a tile-component
    /// rectangle. This is a Phase 4 staging API for tile-by-tile encoding; the
    /// active path still calls it with the full image dimensions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_component_coefficients_rect(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<NativeComponentCoefficients> {
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native coefficient preparation is not implemented for this lane".to_string(),
            ));
        }

        if matches!(
            context.plan.component_transform(component_index),
            WaveletTransform::Irreversible97
        ) {
            return self.prepare_component_coefficients_97_rect(
                context,
                component_index,
                x0,
                y0,
                width,
                height,
            );
        }

        let mut data =
            reversible_input_component_rect(context, component_index, x0, y0, width, height)?;
        crate::encode::counters::record_tile_samples(data.len() * std::mem::size_of::<i32>());
        crate::encode::counters::record_dwt_coefficients(data.len() * std::mem::size_of::<i32>());

        crate::dwt::forward_53_2d_in_place_at(
            &mut data,
            width as usize,
            height as usize,
            context.plan.decomposition_levels,
            x0 as usize,
            y0 as usize,
            context.plan.resource_limits.max_working_memory,
        )?;

        Ok(NativeComponentCoefficients {
            x0: x0 as usize,
            y0: y0 as usize,
            width: width as usize,
            height: height as usize,
            levels: context.plan.decomposition_levels,
            data,
        })
    }

    #[cfg(test)]
    pub(crate) fn prepare_tier1_encoded_layout(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<t1::NativeEncodedTier1Layout> {
        self.prepare_tier1_encoded_component(context, 0)
    }

    #[cfg(test)]
    pub(crate) fn prepare_tier1_encoded_component(
        &self,
        context: &EncodeContext<'_>,
        component_index: usize,
    ) -> Result<t1::NativeEncodedTier1Layout> {
        self.prepare_tier1_encoded_component_rect(
            context,
            0,
            component_index,
            0,
            0,
            context.plan.width,
            context.plan.height,
        )
    }

    /// Prepare and Tier-1 encode one tile-component rectangle.
    ///
    /// This wires Phase 4's tile-local sample/DWT preparation into the active
    /// Tier-1 code-block encoder. Current production code calls this with
    /// tile 0 and the full image extent; future multi-tile orchestration can
    /// call it once per tile/component and drop each tile coefficient plane
    /// immediately after Tier-1 encoding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_tier1_encoded_component_rect(
        &self,
        context: &EncodeContext<'_>,
        tile_index: u16,
        component_index: usize,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<t1::NativeEncodedTier1Layout> {
        let _p = crate::encode::profile_enter("prepare_tier1_encoded_component");
        let coefficients = self.prepare_component_coefficients_rect(
            context,
            component_index,
            x0,
            y0,
            width,
            height,
        )?;
        self.encode_tier1_coefficients(context, tile_index, component_index, &coefficients)
    }

    fn encode_tier1_coefficients(
        &self,
        context: &EncodeContext<'_>,
        tile_index: u16,
        component_index: usize,
        coefficients: &NativeComponentCoefficients,
    ) -> Result<t1::NativeEncodedTier1Layout> {
        let _p = crate::encode::profile_enter("t1::encode_tier1_coefficients");
        let precision = context
            .plan
            .components
            .get(component_index)
            .map(|c| c.precision)
            .unwrap_or(8);
        let guard_bits = context
            .plan
            .component_quants
            .get(component_index)
            .map(|q| q.guard_bits)
            .unwrap_or(context.plan.guard_bits);
        let comp_transform = context.plan.component_transform(component_index);
        let effective_precision = if native_use_mct(&context.plan)
            && matches!(component_index, 1 | 2)
            && matches!(comp_transform, WaveletTransform::Reversible53)
        {
            precision + 1
        } else {
            precision
        };

        let quant_style = context.plan.component_quant_style(component_index);
        let subband_quants = context.plan.component_subband_quants(component_index);
        // Only the exact byte-target irreversible single-layer encode spends a
        // pass budget by selecting prefixes, so only it pays for interval
        // snapshots; lossless and every other lane keep the conservative rule.
        let length_policy = if quant_style == QuantizationStyle::ScalarExpounded
            && context.plan.layers.len() == 1
            && context.plan.code_block_style == CodeBlockStyle::default()
            && matches!(
                context.plan.output_rate_target,
                Some(OutputRateTarget::Bytes(_))
            ) {
            t1::NativeTier1LengthPolicy::Interval
        } else {
            t1::NativeTier1LengthPolicy::Conservative
        };
        let encoded = match quant_style {
            QuantizationStyle::NoQuantization => {
                t1::encode_component_coefficients_for_tile_with_max_bitplanes(
                    coefficients,
                    tile_index,
                    component_index as u16,
                    context.plan.code_block_size,
                    context.plan.code_block_style,
                    // Single-layer lossless takes all passes. Earlier layers
                    // still need measured distortion to select their prefixes.
                    context.plan.quality < 100
                        || context.plan.layers.len() != 1
                        || !context.plan.is_lossless(),
                    length_policy,
                    |_, band| t1::band_max_bitplanes(effective_precision, guard_bits, band),
                )
            }
            QuantizationStyle::ScalarExpounded => {
                t1::encode_component_coefficients_for_tile_with_max_bitplanes(
                    coefficients,
                    tile_index,
                    component_index as u16,
                    context.plan.code_block_size,
                    context.plan.code_block_style,
                    true,
                    length_policy,
                    |resolution, band| {
                        subband_quants
                            .iter()
                            .find(|quant| quant.resolution == resolution && quant.band == band)
                            .map(|quant| {
                                guard_bits.saturating_sub(1).saturating_add(quant.exponent)
                            })
                            .unwrap_or_else(|| reversible_exponent(precision, band))
                    },
                )
            }
        };
        Ok(encoded)
    }

    /// Prepare all irreversible-MCT tile components from one borrowed RGB
    /// rectangle or at most three expanded inputs and one ICT output plane.
    fn prepare_tier1_encoded_mct_components_rect(
        &self,
        context: &EncodeContext<'_>,
        tile_index: u16,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<Vec<t1::NativeEncodedTier1Layout>> {
        let mut encoded = Vec::with_capacity(3);
        self.visit_tier1_encoded_mct_components_rect(
            context,
            tile_index,
            x0,
            y0,
            width,
            height,
            |_, layout| {
                encoded.push(layout);
                Ok(())
            },
        )?;
        Ok(encoded)
    }

    /// Visit each Tier-1 layout while retaining the RGB source triple. The
    /// store-backed path consumes a layout immediately through this method, so
    /// sharing MCT inputs does not make it retain all three compressed layouts.
    fn visit_tier1_encoded_mct_components_rect(
        &self,
        context: &EncodeContext<'_>,
        tile_index: u16,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
        mut visit: impl FnMut(usize, t1::NativeEncodedTier1Layout) -> Result<()>,
    ) -> Result<()> {
        let inputs = IctTileInputs::load(context, x0, y0, width, height)?;

        // Component-level parallelism is opt-in: `allow_component_parallelism`
        // only returns true when the plan declares a working-memory budget that
        // can hold every component's coefficient plane at once (§3.3, "memory
        // limits control parallelism"). Without that declaration this stays on
        // the bounded-memory path below, where one plane is live at a time.
        //
        // `visit` is `FnMut` and its order is observable in the codestream, so
        // only the transform-and-encode work runs concurrently; the callback is
        // still driven sequentially in component order afterwards. Output is
        // byte-identical either way.
        if allow_component_parallelism(context) {
            use rayon::prelude::*;
            let layouts = (0..3usize)
                .into_par_iter()
                .map(|component_index| {
                    let _cp = crate::encode::profile_enter("per_component_encode");
                    let data = inputs.output_component(component_index)?;
                    let coefficients = self.prepare_component_coefficients_97_from_input(
                        context,
                        component_index,
                        x0,
                        y0,
                        width,
                        height,
                        data,
                    )?;
                    self.encode_tier1_coefficients(
                        context,
                        tile_index,
                        component_index,
                        &coefficients,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            for (component_index, layout) in layouts.into_iter().enumerate() {
                visit(component_index, layout)?;
            }
            return Ok(());
        }

        for component_index in 0..3 {
            let data = inputs.output_component(component_index)?;
            let coefficients = self.prepare_component_coefficients_97_from_input(
                context,
                component_index,
                x0,
                y0,
                width,
                height,
                data,
            )?;
            let layout = self.encode_tier1_coefficients(
                context,
                tile_index,
                component_index,
                &coefficients,
            )?;
            visit(component_index, layout)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn prepare_tier1_encoded_layouts(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<Vec<t1::NativeEncodedTier1Layout>> {
        let _p = crate::encode::profile_enter("prepare_tier1_encoded_layouts");

        let component_count = context.plan.component_count as usize;

        if native_use_mct(&context.plan)
            && matches!(context.plan.transform, WaveletTransform::Irreversible97)
        {
            return self.prepare_tier1_encoded_mct_components_rect(
                context,
                0,
                0,
                0,
                context.plan.width,
                context.plan.height,
            );
        }

        // Phase 4 §8.3/§8.4: the default bounded-memory path encodes transformed
        // components sequentially so only one component coefficient plane is live
        // at a time. Each `prepare_tier1_encoded_component` call transforms one
        // component, encodes its code-blocks (still parallel *within* the
        // component via Tier-1), and drops that component's coefficient plane
        // before the next component begins. Component-level parallelism is opt-in
        // and only taken when the declared resource budget can hold every
        // component coefficient plane at once (§3.3 "memory limits control
        // parallelism").
        if allow_component_parallelism(context) {
            use rayon::prelude::*;
            (0..component_count)
                .into_par_iter()
                .map(|component_index| {
                    let _cp = crate::encode::profile_enter("per_component_encode");
                    self.prepare_tier1_encoded_component(context, component_index)
                })
                .collect()
        } else {
            let mut encoded_layouts = Vec::with_capacity(component_count);
            for component_index in 0..component_count {
                let _cp = crate::encode::profile_enter("per_component_encode");
                encoded_layouts
                    .push(self.prepare_tier1_encoded_component(context, component_index)?);
            }
            Ok(encoded_layouts)
        }
    }

    #[cfg(test)]
    pub(crate) fn prepare_tier1_encoded_layouts_and_selections(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(
        Vec<t1::NativeEncodedTier1Layout>,
        Vec<t1::NativeTier1SelectionLayout>,
    )> {
        let encoded_layouts = self.prepare_tier1_encoded_layouts(context)?;
        let selections = if native_pcrd_enabled() {
            select_layout_passes(&encoded_layouts, context)?
        } else {
            all_pass_selections(&encoded_layouts)
        };
        Ok((encoded_layouts, selections))
    }

    #[cfg(test)]
    pub(crate) fn prepare_tile_part_payload(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<crate::t2::TilePartPayload> {
        let _p = crate::encode::profile_enter("prepare_tile_part_payload");
        let (encoded, selections) = self.prepare_tier1_encoded_layouts_and_selections(context)?;
        t2::build_tile_part_payload_for_tile_components_owned(
            0,
            encoded,
            Some(&selections),
            context.plan.progression_order,
        )
    }

    /// Prepare one tile-part payload from a tile rectangle.
    ///
    /// This is Phase 4 staging for true tile-by-tile encoding: each component is
    /// loaded, transformed, Tier-1 encoded, and released for the requested tile
    /// before Tier-2 packetization. It intentionally selects all passes for now;
    /// Phase 5 will add an encoded block store plus global PCRD across all
    /// tiles/components.
    pub(crate) fn prepare_tile_part_payload_for_tile_rect(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
    ) -> Result<crate::t2::TilePartPayload> {
        let _p = crate::encode::profile_enter("prepare_tile_part_payload_for_tile_rect");
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native tile-part assembly is not implemented for this lane".to_string(),
            ));
        }

        let mut encoded = if native_use_mct(&context.plan)
            && matches!(context.plan.transform, WaveletTransform::Irreversible97)
        {
            self.prepare_tier1_encoded_mct_components_rect(
                context,
                tile.tile_index,
                tile.x0,
                tile.y0,
                tile.width(),
                tile.height(),
            )?
        } else {
            Vec::with_capacity(context.plan.component_count as usize)
        };
        // Components the transform did not cover (all of them without MCT,
        // an alpha channel with it) are coded on their own.
        for (component_index, component) in context
            .plan
            .components
            .iter()
            .enumerate()
            .skip(encoded.len())
        {
            let tc = tile_component_rect(&tile, component_index as u16, component);
            if tc.width() == 0 || tc.height() == 0 {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "tile {} component {component_index} has empty tile-component extent",
                    tile.tile_index
                )));
            }
            encoded.push(self.prepare_tier1_encoded_component_rect(
                context,
                tile.tile_index,
                component_index,
                tc.x0,
                tc.y0,
                tc.width(),
                tc.height(),
            )?);
        }

        let selections = all_pass_selections(&encoded);
        t2::build_tile_part_payload_for_tile_components_owned(
            tile.tile_index,
            encoded,
            Some(&selections),
            context.plan.progression_order,
        )
    }

    /// Encode one tile into the bounded Phase 5 block store.
    ///
    /// Each component layout is consumed by the store before the next
    /// component is prepared, so neither coefficient planes nor Tier-1 payload
    /// vectors accumulate across components or tiles. Only compact pass and
    /// geometry metadata remains resident after this boundary.
    pub(crate) fn prepare_stored_tier1_for_tile_rect(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
        store: &mut EncodedBlockStore,
    ) -> Result<Vec<StoredTier1Layout>> {
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native stored tile encoding is not implemented for this lane".to_string(),
            ));
        }

        // The multiple-component transform covers components 0..3 (Annex
        // G); any component after them - an alpha channel - is coded on its
        // own like a gray plane.
        let mut stored = Vec::with_capacity(context.plan.component_count as usize);
        let first_plain = if native_use_mct(&context.plan)
            && matches!(context.plan.transform, WaveletTransform::Irreversible97)
        {
            self.visit_tier1_encoded_mct_components_rect(
                context,
                tile.tile_index,
                tile.x0,
                tile.y0,
                tile.width(),
                tile.height(),
                |component_index, layout| {
                    stored.push(store_tier1_layout(store, component_index as u16, layout)?);
                    Ok(())
                },
            )?;
            3
        } else {
            0
        };

        for (component_index, component) in
            context.plan.components.iter().enumerate().skip(first_plain)
        {
            let tc = tile_component_rect(&tile, component_index as u16, component);
            if tc.width() == 0 || tc.height() == 0 {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "tile {} component {component_index} has empty tile-component extent",
                    tile.tile_index
                )));
            }
            let encoded = self.prepare_tier1_encoded_component_rect(
                context,
                tile.tile_index,
                component_index,
                tc.x0,
                tc.y0,
                tc.width(),
                tc.height(),
            )?;
            stored.push(store_tier1_layout(store, component_index as u16, encoded)?);
        }
        Ok(stored)
    }

    /// Forward-transform one tile without quantization or Tier-1.
    pub(crate) fn prepare_unquantized_dwt_for_tile_rect(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
    ) -> Result<UnquantizedTileDwt> {
        if !matches!(context.plan.transform, WaveletTransform::Irreversible97) {
            return Err(Jp2LamError::EncodeFailed(
                "unquantized DWT cache supports irreversible 9/7 only".into(),
            ));
        }

        if native_use_mct(&context.plan) {
            let inputs =
                IctTileInputs::load(context, tile.x0, tile.y0, tile.width(), tile.height())?;
            let mut components = Vec::with_capacity(context.plan.components.len());
            for component_index in 0..3 {
                let data = inputs.output_component(component_index)?;
                components.push(self.forward_dwt_97_from_input(
                    context,
                    component_index,
                    tile.x0,
                    tile.y0,
                    tile.width(),
                    tile.height(),
                    data,
                )?);
            }
            for (component_index, component) in context.plan.components.iter().enumerate().skip(3) {
                let tc = tile_component_rect(&tile, component_index as u16, component);
                let data = irreversible_input_component_rect(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                )?;
                components.push(self.forward_dwt_97_from_input(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                    data,
                )?);
            }
            return Ok(UnquantizedTileDwt { tile, components });
        }

        let mut components = Vec::with_capacity(context.plan.component_count as usize);
        for (component_index, component) in context.plan.components.iter().enumerate() {
            let tc = tile_component_rect(&tile, component_index as u16, component);
            if tc.width() == 0 || tc.height() == 0 {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "tile {} component {component_index} has empty tile-component extent",
                    tile.tile_index
                )));
            }
            let data = irreversible_input_component_rect(
                context,
                component_index,
                tc.x0,
                tc.y0,
                tc.width(),
                tc.height(),
            )?;
            components.push(self.forward_dwt_97_from_input(
                context,
                component_index,
                tc.x0,
                tc.y0,
                tc.width(),
                tc.height(),
                data,
            )?);
        }
        Ok(UnquantizedTileDwt { tile, components })
    }

    /// Quantize + Tier-1 encode a cached unquantized tile into the block store.
    pub(crate) fn prepare_stored_tier1_from_unquantized_dwt(
        &self,
        context: &EncodeContext<'_>,
        cached: &UnquantizedTileDwt,
        store: &mut EncodedBlockStore,
    ) -> Result<Vec<StoredTier1Layout>> {
        let mut stored = Vec::with_capacity(cached.components.len());
        for dwt in &cached.components {
            let coefficients = self.quantize_unquantized_component(context, dwt)?;
            let encoded = self.encode_tier1_coefficients(
                context,
                cached.tile.tile_index,
                dwt.component_index,
                &coefficients,
            )?;
            stored.push(store_tier1_layout(
                store,
                dwt.component_index as u16,
                encoded,
            )?);
        }
        Ok(stored)
    }

    /// Retain unquantized 9/7 planes for every tile when the declared working
    /// memory budget can hold the cache plus one tile's source peak. `None`
    /// means fall back to recomputing the forward transform per outer rung.
    pub(crate) fn try_cache_unquantized_dwt(
        &self,
        context: &EncodeContext<'_>,
        tile_rects: &[TileRect],
    ) -> Result<Option<Vec<UnquantizedTileDwt>>> {
        let all_97 = (0..usize::from(context.plan.component_count)).all(|c| {
            matches!(
                context.plan.component_transform(c),
                WaveletTransform::Irreversible97
            )
        });
        if !all_97 {
            return Ok(None);
        }
        if !unquantized_dwt_cache_fits(&context.plan, tile_rects) {
            return Ok(None);
        }
        let mut cache = Vec::with_capacity(tile_rects.len());
        for tile in tile_rects {
            cache.push(self.prepare_unquantized_dwt_for_tile_rect(context, *tile)?);
        }
        Ok(Some(cache))
    }

    fn prepare_codestream_parts(&self, context: &EncodeContext<'_>) -> Result<CodestreamParts> {
        let _p = crate::encode::profile_enter("prepare_codestream_parts");
        if !self.supports_lane(context) {
            return Err(Jp2LamError::EncodeFailed(
                "native codestream assembly is not implemented for this lane".to_string(),
            ));
        }
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let grid = tile_grid(&context.plan);
        // ISO/IEC 15444-1 Annex A.4.2: emit one SOT/SOD tile-part for each
        // raster-order tile. Each tile has exactly one tile-part, so TPsot=0
        // and TNsot=1. Multi-tile payloads are retained once in the bounded
        // Phase 5 store and referenced by packet plans rather than copied into
        // packet-owned body vectors.
        let tile_rects = grid.tile_rects();
        let tile_parts = if tile_rects.len() > 1
            || !context.plan.is_lossless()
            || context.plan.layers.len() > 1
        {
            let mut store = EncodedBlockStore::from_resource_limits(&context.plan.resource_limits);
            let stored_tiles = self.prepare_stored_tiles(context, &tile_rects, None, &mut store)?;
            let metadata_bytes = stored_tiles
                .iter()
                .flat_map(|(_, layouts)| layouts)
                .map(stored_layout_metadata_bytes)
                .sum();
            crate::encode::counters::record_rd_metadata(metadata_bytes);
            let shared_store = store.into_shared();
            if let Some(OutputRateTarget::Bytes(target_bytes)) = context.plan.output_rate_target {
                select_exact_rate_tile_parts(
                    &stored_tiles,
                    context,
                    &emit_plan,
                    &main_header_segments,
                    shared_store,
                    target_bytes,
                )?
            } else {
                let stored_selections = select_stored_tile_passes(&stored_tiles, context, None)?;
                build_stored_tile_parts(&stored_tiles, stored_selections, shared_store, context)?
            }
        } else {
            let tile = tile_rects[0];
            vec![TilePart {
                header: TilePartHeader {
                    tile_index: tile.tile_index,
                    part_index: 0,
                    total_parts: 1,
                },
                header_segments: Vec::new(),
                payload: self.prepare_tile_part_payload_for_tile_rect(context, tile)?,
            }]
        };
        Ok(CodestreamParts {
            main_header_segments,
            tile_parts,
        })
    }

    #[allow(dead_code)]
    pub(crate) fn prepare_codestream_bytes(&self, context: &EncodeContext<'_>) -> Result<Vec<u8>> {
        let _p = crate::encode::profile_enter("prepare_codestream_bytes");
        let (parts, emit_plan) = self.prepare_codestream_parts_and_plan(context)?;
        parts.encode(&emit_plan)
    }

    pub(crate) fn prepare_codestream_parts_and_plan(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(CodestreamParts, EncodingPlan)> {
        let _p = crate::encode::profile_enter("prepare_codestream_parts_and_plan");
        if context.plan.perceptual.is_some() {
            let grid = tile_grid(&context.plan);
            let tile_rects = grid.tile_rects();
            let (tile_parts, winner_plan) =
                self.search_perceptual_tile_parts(context, &tile_rects)?;
            let emit_plan = native_emit_plan(&winner_plan);
            let main_header_segments = build_main_header_segments(&emit_plan)?;
            return Ok((
                CodestreamParts {
                    main_header_segments,
                    tile_parts,
                },
                emit_plan,
            ));
        }
        use crate::plan::{FINE_TARGET_SCALE, RateMode};
        let plan = &context.plan;
        let path = self.frontier_path(context);
        #[cfg(feature = "counters")]
        if path != FrontierPath::Stored {
            crate::encode::counters::record_wavefront_request();
        }
        match path {
            FrontierPath::Exact => return self.prepare_wavefront_codestream(context),
            FrontierPath::Multi => return self.prepare_wavefront_multitile_codestream(context),
            FrontierPath::Quality => return self.prepare_quality_wavefront_codestream(context),
            FrontierPath::QualityBounded => {
                return self.prepare_quality_bounded_codestream(context);
            }
            FrontierPath::Stored => {}
        }
        if let (RateMode::ExplicitTarget, Some(OutputRateTarget::Bytes(target))) =
            (plan.rate_mode, plan.output_rate_target)
            && plan.quant_scale > FINE_TARGET_SCALE
        {
            // Most targets fill on the first encode. Recompute the transform
            // on a rare retry instead of retaining every unquantized plane.
            let parts = self.prepare_codestream_parts(context)?;
            let emit = native_emit_plan(plan);
            let bytes = complete_output_len(context, &emit, &parts)?;
            if u128::from(bytes) * 100 >= u128::from(target) * 98 {
                return Ok((parts, emit));
            }
            // A smooth image may exhaust all passes before filling the cap.
            // Retry once at full precision, including fresh QCD/QCC headers.
            drop(parts);
            let mut fine = plan.clone();
            fine.rescale_quantizers(FINE_TARGET_SCALE);
            let retry = context.with_plan(fine);
            let parts = self.prepare_codestream_parts(&retry)?;
            return Ok((parts, native_emit_plan(&retry.plan)));
        }
        let parts = self.prepare_codestream_parts(context)?;
        Ok((parts, native_emit_plan(&context.plan)))
    }

    /// Choose the path once. The planner's quantization policy also covers
    /// stored encodes. In particular, a byte cap below 2 KiB can carry the
    /// QualityLambda policy, but still needs exact rate control.
    fn frontier_path(&self, context: &EncodeContext<'_>) -> FrontierPath {
        use crate::plan::RateMode;
        let plan = &context.plan;
        let document =
            plan.rate_mode == RateMode::DocumentTrim && plan.output_rate_target.is_none();
        if plan.perceptual.is_some()
            || plan.is_lossless()
            || (!document
                && !matches!(
                    plan.rate_mode,
                    RateMode::ExplicitTarget | RateMode::QualityLambda
                ))
            || plan.code_block_style != CodeBlockStyle::default()
            || !wavefront_structure_eligible(plan)
        {
            return FrontierPath::Stored;
        }

        let tiles = tile_grid(plan).num_tiles();
        if tiles == 0 || tiles > u32::from(u16::MAX) + 1 {
            return FrontierPath::Stored;
        }
        let limited = plan.resource_limits.max_working_memory.is_some();
        let single_layer = matches!(plan.layer_plan, LayerPlan::Single);
        // Each live layer needs one cumulative cut per block. Bound both
        // retained cuts and header recounts, and preserve shared storage for
        // layered requests spanning multiple tiles.
        let direct = !limited
            && (single_layer
                || (tiles == 1
                    && plan.layer_plan.count() <= 8
                    && frontier_working_set_fits(context)));
        match plan.output_rate_target {
            None if document || plan.rate_mode == RateMode::QualityLambda => {
                if direct {
                    FrontierPath::Quality
                } else {
                    FrontierPath::QualityBounded
                }
            }
            Some(OutputRateTarget::Bytes(_)) if direct && tiles == 1 => FrontierPath::Exact,
            Some(OutputRateTarget::Bytes(bytes)) if direct && plan.decomposition_levels >= 3 => {
                // The joint tile budget is calibrated through 4 bpp.
                // Higher gray targets can already give pixel-exact output
                // on the stored path. Check geometry before seeding any tile.
                let pixels = u64::from(plan.width) * u64::from(plan.height);
                if bytes <= pixels / 2 && frontier_working_set_fits(context) {
                    FrontierPath::Multi
                } else {
                    FrontierPath::Stored
                }
            }
            _ => FrontierPath::Stored,
        }
    }

    #[cfg(test)]
    pub(crate) fn wavefront_route(&self, context: &EncodeContext<'_>) -> &'static str {
        match self.frontier_path(context) {
            FrontierPath::Exact => "exact",
            FrontierPath::Multi => "multi",
            FrontierPath::Quality => "quality",
            FrontierPath::QualityBounded => "quality-bounded",
            FrontierPath::Stored => "legacy",
        }
    }
    /// Encode the one eligible tile with the frontier allocator.
    ///
    /// The plan is cloned and rescaled to the finest shared quantizer so every
    /// component uses the same step (no selective chroma QCC), then the
    /// emitted markers and the actual quantization both come from that plan.
    fn prepare_wavefront_codestream(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(CodestreamParts, EncodingPlan)> {
        let _p = crate::encode::profile_enter("native::wavefront_exact_rate");
        let context = context.with_plan(wavefront_fine_plan(&context.plan));
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let grid = tile_grid(&context.plan);
        let tile = grid.tile_rect_at(0).ok_or_else(|| {
            Jp2LamError::EncodeFailed("wavefront path requires exactly one tile".into())
        })?;
        let target = match context.plan.output_rate_target {
            Some(OutputRateTarget::Bytes(target)) => target,
            _ => {
                return Err(Jp2LamError::EncodeFailed(
                    "wavefront path requires an explicit byte target".into(),
                ));
            }
        };

        let cap = wavefront_payload_cap(&context, &main_header_segments, target)?;

        // Flat ids are component -> band -> raster, matching the original T1
        // traversal. Cursors own the packed columns seeded from the floating
        // DWT plane, so no quantized planar copy is retained.
        let depth = context.plan.decomposition_levels;
        // Low-frequency errors are particularly visible on smooth regions
        // at low bitrates. Taper the shallow-LL gain from 9/8 to unity
        // between one and two bits per pixel. At depth zero every band is LL.
        let ll_scale = if (1..=3).contains(&depth) {
            let pixels = f64::from(context.plan.width) * f64::from(context.plan.height);
            1.0 + 0.125 * (2.0 - target as f64 * 8.0 / pixels).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let geometry = wavefront_band_geometry_scaled(&context, tile, ll_scale)?;
        let WavefrontCursorSet {
            mut cursors,
            weights,
            components,
        } = seed_wavefront_cursors(self, &context, tile, &geometry)?;
        if depth <= 3 {
            cursors
                .iter_mut()
                .for_each(t1::cursor::BlockCursor::calibrate_lowpass);
        }

        let layers = &context.plan.layer_plan;
        let order = context.plan.progression_order;
        let payload = if layers.count() == 1 {
            let mut packets = t2::FrontierPackets::new(components, order);
            if packets.payload_len() > cap {
                return Err(Jp2LamError::InvalidInput(format!(
                    "target output size {target} bytes is smaller than mandatory codestream/container overhead"
                )));
            }
            wavefront::allocate(&mut cursors, &weights, &mut packets, cap)?;
            packets.finish(finish_wavefront_cursors(cursors))?
        } else {
            let mut packets = t2::LayeredPackets::new(components, order, layers.count());
            let geometric = matches!(layers, LayerPlan::Geometric(_));
            if geometric {
                for cursor in &mut cursors {
                    cursor.enable_layered_capture();
                }
            }
            wavefront::allocate_layers(&mut cursors, &weights, &mut packets, layers, cap, target)?;
            if geometric && packets.needs_body_split(cap) {
                let header_bytes = main_header_segments.iter().map(Vec::len).sum();
                finish_captured_layers(
                    &context,
                    &geometry,
                    packets,
                    cursors,
                    header_bytes,
                    Some(cap),
                )?
            } else {
                packets.finish(finish_wavefront_cursors(cursors))?
            }
        };
        #[cfg(feature = "counters")]
        crate::encode::counters::record_wavefront_packet_finalization();

        if payload.byte_len() > cap {
            return Err(Jp2LamError::EncodeFailed(format!(
                "wavefront payload {} exceeded cap {cap}",
                payload.byte_len()
            )));
        }
        let parts = CodestreamParts {
            main_header_segments,
            tile_parts: vec![TilePart {
                header: TilePartHeader {
                    tile_index: tile.tile_index,
                    part_index: 0,
                    total_parts: 1,
                },
                header_segments: Vec::new(),
                payload,
            }],
        };
        let output_len = complete_output_len(&context, &emit_plan, &parts)?;
        if output_len > target {
            return Err(Jp2LamError::EncodeFailed(format!(
                "wavefront output {output_len} bytes exceeded target {target}"
            )));
        }
        Ok((parts, emit_plan))
    }

    /// Encode every tile with one global exact-rate wavefront.
    ///
    /// All tiles are seeded into a single flat cursor set in tile-index order,
    /// one global cap is allocated across their combined packet frontier, and
    /// each tile's packet range is emitted as its own tile-part. Nothing is
    /// retried and no stored Tier-1 layout is built.
    fn prepare_wavefront_multitile_codestream(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(CodestreamParts, EncodingPlan)> {
        let _p = crate::encode::profile_enter("native::wavefront_multitile");
        let context = context.with_plan(wavefront_fine_plan(&context.plan));
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let grid = tile_grid(&context.plan);
        let tiles = grid.tile_rects();
        if tiles.len() < 2 {
            return Err(Jp2LamError::EncodeFailed(
                "multi-tile wavefront requires at least two tiles".into(),
            ));
        }
        let target = match context.plan.output_rate_target {
            Some(OutputRateTarget::Bytes(target)) => target,
            _ => {
                return Err(Jp2LamError::EncodeFailed(
                    "multi-tile wavefront requires an explicit byte target".into(),
                ));
            }
        };

        // The global cap covers the main header, EOC and one SOT/SOD per tile
        // before any Tier-1 work starts.
        let cap =
            wavefront_payload_cap_for_tiles(&context, &main_header_segments, target, tiles.len())?;

        // Every tile needs at least one packet per component and resolution,
        // and an empty packet is one header byte. Reject an impossible cap
        // before seeding any coefficient plane; the exact empty pricing below
        // still runs afterwards.
        let minimum_packets = wavefront::tiles::minimum_packet_bytes(
            tiles.len(),
            usize::from(context.plan.component_count),
            context.plan.decomposition_levels,
        );
        if minimum_packets.is_none_or(|minimum| cap < minimum) {
            return Err(Jp2LamError::InvalidInput(format!(
                "target output size {target} bytes is smaller than mandatory codestream/container overhead"
            )));
        }

        // Seed tile by tile in raster order. Each tile's DWT plane is dropped
        // as soon as its packed seeds exist, so only the retained cursor set
        // grows with the tile count (guarded by the eligibility gate). The
        // retained seed total is shared across tiles so the coefficient
        // counter sees the whole simultaneous set.
        let mut cursors = Vec::new();
        let mut weights = Vec::new();
        let mut layouts = Vec::with_capacity(tiles.len());
        let mut retained_bytes = 0usize;
        for tile in &tiles {
            let geometry =
                wavefront_band_geometry_scaled(&context, *tile, std::f64::consts::SQRT_2)?;
            let WavefrontCursorSet {
                cursors: mut tile_cursors,
                weights: tile_weights,
                components,
            } = seed_wavefront_cursors_retained(
                self,
                &context,
                *tile,
                &geometry,
                &mut retained_bytes,
            )?;
            cursors.append(&mut tile_cursors);
            weights.extend(tile_weights);
            layouts.push(components);
        }

        let mut packets =
            t2::FrontierPackets::new_multitile(layouts, context.plan.progression_order);
        if packets.payload_len() > cap {
            return Err(Jp2LamError::InvalidInput(format!(
                "target output size {target} bytes is smaller than mandatory codestream/container overhead"
            )));
        }
        wavefront::allocate(&mut cursors, &weights, &mut packets, cap)?;

        // Every cursor is flushed exactly once at its selected cut, then the
        // packet ranges are cut back into one payload per tile.
        let bodies = finish_wavefront_cursors(cursors);
        let payloads = packets.finish_tiles(bodies)?;
        if payloads.len() != tiles.len() {
            return Err(Jp2LamError::EncodeFailed(format!(
                "multi-tile wavefront emitted {} payloads for {} tiles",
                payloads.len(),
                tiles.len()
            )));
        }
        #[cfg(feature = "counters")]
        crate::encode::counters::record_wavefront_packet_finalization();

        let mut tile_parts = Vec::with_capacity(tiles.len());
        for (tile, payload) in tiles.iter().zip(payloads) {
            tile_parts.push(wavefront_tile_part(tile.tile_index, payload)?);
        }
        let parts = CodestreamParts {
            main_header_segments,
            tile_parts,
        };
        let output_len = complete_output_len(&context, &emit_plan, &parts)?;
        if output_len > target {
            return Err(Jp2LamError::EncodeFailed(format!(
                "multi-tile wavefront output {output_len} bytes exceeded target {target}"
            )));
        }
        Ok((parts, emit_plan))
    }

    /// Encode a fixed-slope quality or document request with the pre-MQ
    /// wavefront allocator.
    ///
    /// The plan's quantizers and marker signaling are used as-is: no rescale,
    /// no byte cap, no retry. Every generated pass is committed and the final
    /// choices are synchronized through one unlimited packet batch.
    fn prepare_quality_wavefront_codestream(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(CodestreamParts, EncodingPlan)> {
        let _p = crate::encode::profile_enter("native::quality_wavefront");
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let header_bytes = main_header_segments.iter().map(Vec::len).sum();
        let tile_parts = tile_grid(&context.plan)
            .tile_rects()
            .into_iter()
            .map(|tile| self.prepare_quality_tile(context, tile, header_bytes))
            .collect::<Result<Vec<_>>>()?;
        #[cfg(feature = "counters")]
        crate::encode::counters::record_wavefront_packet_finalization();
        Ok((
            CodestreamParts {
                main_header_segments,
                tile_parts,
            },
            emit_plan,
        ))
    }

    /// A fixed slope needs no exchange of bytes across tiles. Only one
    /// tile's cursors are live, and every tile uses the image's pixel count
    /// for the quality-to-slope mapping, just like the component visitor.
    fn prepare_quality_tile(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
        header_bytes: usize,
    ) -> Result<TilePart> {
        let geometry = wavefront_band_geometry(context, tile)?;
        let component_blocks: Vec<usize> = geometry
            .iter()
            .map(|bands| bands.iter().map(|band| band.blocks.len()).sum())
            .collect();
        let WavefrontCursorSet {
            mut cursors,
            weights,
            components,
        } = seed_wavefront_cursors(self, context, tile, &geometry)?;
        let target = wavefront::SlopeTarget::from_plan(&context.plan);
        if target.spatial_lowpass() {
            cursors
                .iter_mut()
                .for_each(t1::cursor::BlockCursor::calibrate_lowpass);
        }
        if context.plan.layer_plan.count() > 1 {
            wavefront::commit_quality(&mut cursors, &weights, target, &component_blocks, true)?;
            let packets = t2::LayeredPackets::new(
                components,
                context.plan.progression_order,
                context.plan.layer_plan.count(),
            );
            let payload =
                finish_captured_layers(context, &geometry, packets, cursors, header_bytes, None)?;
            return wavefront_tile_part(tile.tile_index, payload);
        }
        let mut packets = t2::FrontierPackets::new(components, context.plan.progression_order);
        wavefront::allocate_quality(
            &mut cursors,
            &weights,
            &mut packets,
            target,
            &component_blocks,
        )?;

        let payload = packets.finish(finish_wavefront_cursors(cursors))?;
        wavefront_tile_part(tile.tile_index, payload)
    }

    /// Encode a fixed-slope quality or document request through the bounded
    /// component visitor.
    ///
    /// Each component is prepared alone, calibrated from its own blocks, driven
    /// one block per worker, flushed once per block into stored Tier-1 metadata,
    /// and released before the next component. Progressive layers reuse the
    /// existing stored splitter and packet emitter.
    fn prepare_quality_bounded_codestream(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(CodestreamParts, EncodingPlan)> {
        let _p = crate::encode::profile_enter("native::quality_bounded_wavefront");
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let grid = tile_grid(&context.plan);
        let mut store = EncodedBlockStore::from_resource_limits(&context.plan.resource_limits);
        let mut stored_tiles = Vec::new();
        let mut selections = Vec::new();
        // Share one storage limit across all tiles. Release each transform
        // plane as soon as its retained blocks have been added to the store.
        for tile in grid.tile_rects() {
            let layouts = self.store_quality_tile(context, tile, &mut store)?;
            selections.push(
                layouts
                    .iter()
                    .map(stored_all_pass_selection)
                    .collect::<Result<Vec<_>>>()?,
            );
            stored_tiles.push((tile, layouts));
        }
        let tile_parts =
            build_stored_tile_parts(&stored_tiles, selections, store.into_shared(), context)?;
        #[cfg(feature = "counters")]
        crate::encode::counters::record_wavefront_packet_finalization();
        Ok((
            CodestreamParts {
                main_header_segments,
                tile_parts,
            },
            emit_plan,
        ))
    }

    /// Both supported geometries have full-resolution, unsigned components.
    /// The three ICT inputs are shared by the color component transforms.
    fn store_quality_tile(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
        store: &mut EncodedBlockStore,
    ) -> Result<Vec<StoredTier1Layout>> {
        let geometry = wavefront_band_geometry(context, tile)?;
        let inputs = native_use_mct(&context.plan)
            .then(|| IctTileInputs::load(context, tile.x0, tile.y0, tile.width(), tile.height()))
            .transpose()?;
        let mut layouts = Vec::with_capacity(geometry.len());
        let mut luma = None;
        for (component, bands) in geometry.iter().enumerate() {
            let plane = if let Some(inputs) = &inputs {
                self.prepare_component_coefficients_97_from_input(
                    context,
                    component,
                    tile.x0,
                    tile.y0,
                    tile.width(),
                    tile.height(),
                    inputs.output_component(component)?,
                )?
            } else {
                self.prepare_component_coefficients_97_rect(
                    context,
                    component,
                    tile.x0,
                    tile.y0,
                    tile.width(),
                    tile.height(),
                )?
            };
            let layout =
                self.encode_quality_component_bounded(context, tile, &plane, bands, &mut luma)?;
            layouts.push(store_tier1_layout(store, component as u16, layout)?);
        }
        Ok(layouts)
    }

    /// Slope-encode one component plane block by block.
    ///
    /// λ is calibrated from this component's own pre-MQ histogram. Up to one
    /// cursor per worker is live at a time, and each block is flushed once.
    fn encode_quality_component_bounded(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
        plane: &NativeComponentCoefficients,
        bands: &[WavefrontBandGeometry],
        luma: &mut Option<f64>,
    ) -> Result<t1::NativeEncodedTier1Layout> {
        let target = wavefront::SlopeTarget::from_plan(&context.plan);
        let quality_floor = target.calibration_floor();
        let seed = |rect, max_bitplanes| {
            let mut cursor = make_wavefront_cursor(plane, rect, max_bitplanes)?;
            if target.spatial_lowpass() {
                cursor.calibrate_lowpass();
            }
            Ok::<_, Jp2LamError>(cursor)
        };
        let mut max_slope = 0.0f64;
        'calibrate: for band in bands {
            for &rect in &band.blocks {
                if max_slope * 1.2 >= quality_floor {
                    break 'calibrate;
                }
                let cursor = seed(rect, band.max_bitplanes)?;
                max_slope = max_slope.max(wavefront::block_max_hull_slope(&cursor, band.weight));
            }
        }
        let tuning = target.component_tuning(max_slope, luma);

        let mut jobs: Vec<(usize, CodeBlockRect, u8, f64)> = Vec::new();
        for (band_index, band) in bands.iter().enumerate() {
            for &rect in &band.blocks {
                jobs.push((band_index, rect, band.max_bitplanes, band.weight));
            }
        }
        let encode =
            |&(band_index, rect, max_bitplanes, weight): &(usize, CodeBlockRect, u8, f64)| {
                let mut cursor = seed(rect, max_bitplanes)?;
                wavefront::drive_quality_block(&mut cursor, weight, tuning, true);
                #[cfg(feature = "counters")]
                wavefront::record_stats(std::slice::from_ref(&cursor), true);
                layered_code_block(cursor, &bands[band_index], rect, tile.tile_index)
            };
        let encoded: Vec<t1::NativeEncodedTier1CodeBlock> = if wavefront_block_parallel(context)
            && jobs.len() >= WAVEFRONT_PARALLEL_BLOCK_THRESHOLD
        {
            use rayon::prelude::*;
            jobs.par_iter().map(encode).collect::<Result<Vec<_>>>()?
        } else {
            jobs.iter().map(encode).collect::<Result<Vec<_>>>()?
        };

        let mut encoded_bands: Vec<t1::NativeEncodedTier1Band> = bands
            .iter()
            .map(|band| t1::NativeEncodedTier1Band {
                resolution: band.resolution,
                band: band.band,
                blocks: Vec::new(),
            })
            .collect();
        for (job, block) in jobs.iter().zip(encoded) {
            encoded_bands[job.0].blocks.push(block);
        }
        Ok(t1::NativeEncodedTier1Layout {
            bands: encoded_bands,
        })
    }

    /// Build the one tile's quantized coefficient planes, in component order.
    ///
    /// Uses the same source loading, DWT and quantization as the stored path,
    /// including the packed RGB8 ICT fast path. Only the planes are retained;
    /// no Tier-1 layout or encoded block store is built. The production
    /// wavefront paths seed cursors straight from the floating plane instead.
    #[cfg(test)]
    fn prepare_wavefront_coefficient_planes(
        &self,
        context: &EncodeContext<'_>,
        tile: TileRect,
    ) -> Result<Vec<NativeComponentCoefficients>> {
        let component_count = usize::from(context.plan.component_count);
        let mut planes = Vec::with_capacity(component_count);
        if native_use_mct(&context.plan) {
            let inputs =
                IctTileInputs::load(context, tile.x0, tile.y0, tile.width(), tile.height())?;
            if wavefront_parallel(context) {
                // Three independent ICT outputs: the existing Rayon pool runs
                // their DWT and quantization concurrently. Each job owns its
                // input and output planes, so no extra full-plane copy is made.
                use rayon::prelude::*;
                let encoded: Vec<NativeComponentCoefficients> = (0..3)
                    .into_par_iter()
                    .map(|component_index| {
                        let data = inputs.output_component(component_index)?;
                        self.prepare_component_coefficients_97_from_input(
                            context,
                            component_index,
                            tile.x0,
                            tile.y0,
                            tile.width(),
                            tile.height(),
                            data,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?;
                planes.extend(encoded);
            } else {
                for component_index in 0..3 {
                    let data = inputs.output_component(component_index)?;
                    planes.push(self.prepare_component_coefficients_97_from_input(
                        context,
                        component_index,
                        tile.x0,
                        tile.y0,
                        tile.width(),
                        tile.height(),
                        data,
                    )?);
                }
            }
            for (component_index, component) in context.plan.components.iter().enumerate().skip(3) {
                let tc = tile_component_rect(&tile, component_index as u16, component);
                planes.push(self.prepare_component_coefficients_97_rect(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                )?);
            }
        } else {
            for (component_index, component) in context.plan.components.iter().enumerate() {
                let tc = tile_component_rect(&tile, component_index as u16, component);
                planes.push(self.prepare_component_coefficients_97_rect(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                )?);
            }
        }
        // The quantized i32 planes stay live for every cursor, so their total
        // is the retained coefficient storage (the transform's own f32 scratch
        // peaks were recorded separately). This counter covers coefficient
        // storage only: flag grids, other cursor metadata and allocator
        // overhead are excluded.
        let coefficient_bytes = planes
            .iter()
            .map(|plane| plane.data.len() * std::mem::size_of::<i32>())
            .sum();
        crate::encode::counters::record_dwt_coefficients(coefficient_bytes);
        Ok(planes)
    }

    /// Test-only: build the same packed cursor frontier as
    /// [`Self::prepare_wavefront_codestream`] and audit every pass cut against
    /// an independent planar reference.
    ///
    /// Returns `(blocks, cuts, conservative, exact)`. The geometry loop is
    /// deliberately identical to production; keep them in step. The reference
    /// comes from the pre-fusion quantization path, never from the cursor under
    /// audit.
    #[cfg(test)]
    pub(crate) fn audit_wavefront_cursors(
        &self,
        context: &EncodeContext<'_>,
    ) -> Result<(usize, usize, usize, usize)> {
        let context = context.with_plan(wavefront_fine_plan(&context.plan));
        let grid = tile_grid(&context.plan);
        let tile = grid.tile_rect_at(0).ok_or_else(|| {
            Jp2LamError::EncodeFailed("wavefront audit requires exactly one tile".into())
        })?;
        let geometry = wavefront_band_geometry(&context, tile)?;
        let planes = self.prepare_wavefront_coefficient_planes(&context, tile)?;
        let WavefrontCursorSet { cursors, .. } =
            seed_wavefront_cursors(self, &context, tile, &geometry)?;

        let mut blocks = 0usize;
        let mut cuts = 0usize;
        let mut conservative = 0usize;
        let mut exact = 0usize;
        let mut seeded = cursors.into_iter();
        for (component, bands) in geometry.iter().enumerate() {
            for band in bands {
                for &rect in &band.blocks {
                    let cursor = seeded.next().expect("seeded cursor count matches geometry");
                    let reference = block_reference(&planes[component], rect);
                    let (block_cuts, block_conservative, block_exact) =
                        cursor.audit_real_block(&reference);
                    blocks += 1;
                    cuts += block_cuts;
                    conservative += block_conservative;
                    exact += block_exact;
                }
            }
        }
        Ok((blocks, cuts, conservative, exact))
    }

    /// Test-only rate-distortion trace for one RGB8 corpus image.
    ///
    /// For every requested bits-per-pixel this drives the real allocator on
    /// fresh cursors and prints one CSV row per non-empty block. The `passes`
    /// column is a full-depth oracle curve from a separate cursor, so each
    /// allocator choice can be compared with every achievable truncation
    /// point. Compiled only for tests; it never runs in the library.
    #[cfg(test)]
    pub(crate) fn wavefront_rd_trace(
        &self,
        context: &EncodeContext<'_>,
        rates: &[f32],
    ) -> Result<()> {
        let context = context.with_plan(wavefront_fine_plan(&context.plan));
        let emit_plan = native_emit_plan(&context.plan);
        let main_header_segments = build_main_header_segments(&emit_plan)?;
        let grid = tile_grid(&context.plan);
        let tile = grid.tile_rect_at(0).ok_or_else(|| {
            Jp2LamError::EncodeFailed("wavefront trace requires exactly one tile".into())
        })?;
        let planes = self.prepare_wavefront_coefficient_planes(&context, tile)?;
        let geometry = wavefront_band_geometry(&context, tile)?;

        struct TraceBlock {
            component: usize,
            resolution: u8,
            band: crate::plan::BandOrientation,
            rect: CodeBlockRect,
            max_bitplanes: u8,
            weight: f64,
        }
        let mut blocks = Vec::new();
        for (component, bands) in geometry.iter().enumerate() {
            for band in bands {
                for &rect in &band.blocks {
                    blocks.push(TraceBlock {
                        component,
                        resolution: band.resolution,
                        band: band.band,
                        rect,
                        max_bitplanes: band.max_bitplanes,
                        weight: band.weight,
                    });
                }
            }
        }
        let weights: Vec<f64> = blocks.iter().map(|block| block.weight).collect();
        let pixel_count = u64::from(context.plan.width) * u64::from(context.plan.height);

        // Full-depth oracle curve per block, computed once: every pass in
        // Annex D order with its exact cumulative bytes and raw distortion,
        // plus the whole-plane estimate that preceded it.
        let mut oracle: Vec<String> = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let mut cursor =
                make_wavefront_cursor(&planes[block.component], block.rect, block.max_bitplanes)?;
            let mut tokens = Vec::new();
            while let Some(bitplane) = cursor.next_plane() {
                let (estimated_distortion, estimated_bytes) = cursor.estimate(bitplane);
                cursor.advance();
                let count = cursor.pending().len();
                let mut endpoints = [t1::cursor::PassPoint::default(); 3];
                endpoints[..count].copy_from_slice(cursor.pending());
                for point in &endpoints[..count] {
                    cursor.commit(point.passes);
                    tokens.push(format!(
                        "{}:{:.9}:{:.6}:{:.9}",
                        point.bytes, point.distortion, estimated_bytes, estimated_distortion
                    ));
                }
            }
            oracle.push(tokens.join(";"));
        }

        for &bpp in rates {
            let target = ((f64::from(bpp) * pixel_count as f64) / 8.0).round() as u64;
            let cap = wavefront_payload_cap(&context, &main_header_segments, target)?;
            let mut cursors = blocks
                .iter()
                .map(|block| {
                    make_wavefront_cursor(&planes[block.component], block.rect, block.max_bitplanes)
                })
                .collect::<Result<Vec<_>>>()?;
            let components = frontier_components(&geometry, &cursors);
            let mut packets = t2::FrontierPackets::new(components, context.plan.progression_order);
            wavefront::allocate(&mut cursors, &weights, &mut packets, cap)?;

            for (id, block) in blocks.iter().enumerate() {
                let cursor = &cursors[id];
                let magnitude = cursor.magnitude_bitplanes();
                if magnitude == 0 {
                    continue;
                }
                let selected_k = cursor.selected().passes;
                let generated_k = cursor
                    .pending()
                    .last()
                    .map_or(selected_k, |point| point.passes);
                println!(
                    "RD,{bpp},{id},{component},{resolution},{orientation},{samples},{magnitude},{weight:.9},{cap},{selected_k},{generated_k},{passes}",
                    component = block.component,
                    resolution = block.resolution,
                    orientation = orientation_name(block.band),
                    samples = cursor.samples(),
                    weight = block.weight,
                    passes = oracle[id],
                );
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    fn encode_perceptual_bytes(&self, context: &EncodeContext<'_>) -> Result<Vec<u8>> {
        let (parts, emit_plan) = self.prepare_codestream_parts_and_plan(context)?;
        parts.encode(&emit_plan)
    }

    fn search_perceptual_tile_parts(
        &self,
        context: &EncodeContext<'_>,
        tile_rects: &[TileRect],
    ) -> Result<(Vec<TilePart>, EncodingPlan)> {
        let dwt_cache = self.try_cache_unquantized_dwt(context, tile_rects)?;
        self.search_perceptual_tile_parts_with_optional_cache(
            context,
            tile_rects,
            dwt_cache.as_deref(),
        )
    }

    /// This image's unquantized 9/7 statistics: the near-zero coefficient fraction and
    /// the two band energies per source pixel, the per-source terms of the first-probe
    /// crossing predictor and of the display scale.
    ///
    /// `None` only for a transform that has no unquantized 9/7 planes to read. The DWT
    /// cache is a memory optimisation and must not move the winner, so when it is refused
    /// this recomputes the same coefficients one tile at a time and drops them again --
    /// one extra forward DWT per tile, and only on the memory-capped path.
    fn source_bands(
        &self,
        context: &EncodeContext<'_>,
        tile_rects: &[TileRect],
        dwt_cache: Option<&[UnquantizedTileDwt]>,
    ) -> Result<Option<crate::encode::ssim::SourceBands>> {
        let all_97 = (0..usize::from(context.plan.component_count)).all(|c| {
            matches!(
                context.plan.component_transform(c),
                WaveletTransform::Irreversible97
            )
        });
        if !all_97 {
            return Ok(None);
        }
        let mut near = 0u64;
        let mut total = 0u64;
        let mut ll = 0.0;
        let mut high = 0.0;
        let mut accumulate = |stats: (u64, u64, f64, f64)| {
            near += stats.0;
            total += stats.1;
            ll += stats.2;
            high += stats.3;
        };
        match dwt_cache {
            Some(cache) => {
                for tile in cache {
                    accumulate(crate::encode::ssim_oracle::source_band_stats(tile));
                }
            }
            None => {
                for tile in tile_rects {
                    let dwt = self.prepare_unquantized_dwt_for_tile_rect(context, *tile)?;
                    accumulate(crate::encode::ssim_oracle::source_band_stats(&dwt));
                }
            }
        }
        if total == 0 {
            return Ok(None);
        }
        #[allow(clippy::cast_precision_loss)]
        let samples = total as f64;
        #[allow(clippy::cast_precision_loss)]
        Ok(Some(crate::encode::ssim::SourceBands {
            near_zero: near as f64 / samples,
            ll_per_sample: ll / samples,
            highpass_per_sample: high / samples,
            samples,
        }))
    }

    /// Quantizes and Tier-1 codes every tile of one search rung into `store`:
    /// from the cached unquantized DWT when there is one, otherwise from the
    /// source, one tile at a time.
    fn prepare_stored_tiles(
        &self,
        rung_context: &EncodeContext<'_>,
        tile_rects: &[TileRect],
        dwt_cache: Option<&[UnquantizedTileDwt]>,
        store: &mut EncodedBlockStore,
    ) -> Result<Vec<(TileRect, Vec<StoredTier1Layout>)>> {
        let mut stored_tiles = Vec::with_capacity(tile_rects.len());
        let Some(cache) = dwt_cache else {
            for tile in tile_rects {
                stored_tiles.push((
                    *tile,
                    self.prepare_stored_tier1_for_tile_rect(rung_context, *tile, store)?,
                ));
            }
            return Ok(stored_tiles);
        };
        if cache.len() != tile_rects.len() {
            return Err(Jp2LamError::EncodeFailed(
                "unquantized DWT cache tile count does not match the tile grid".into(),
            ));
        }
        for (cached, tile) in cache.iter().zip(tile_rects) {
            if cached.tile != *tile {
                return Err(Jp2LamError::EncodeFailed(
                    "unquantized DWT cache tile does not match the tile grid".into(),
                ));
            }
            stored_tiles.push((
                cached.tile,
                self.prepare_stored_tier1_from_unquantized_dwt(rung_context, cached, store)?,
            ));
        }
        Ok(stored_tiles)
    }

    pub(crate) fn search_perceptual_tile_parts_with_optional_cache(
        &self,
        context: &EncodeContext<'_>,
        tile_rects: &[TileRect],
        dwt_cache: Option<&[UnquantizedTileDwt]>,
    ) -> Result<(Vec<TilePart>, EncodingPlan)> {
        use crate::encode::ssim::{QualityBudget, StreamEvaluator};
        use crate::plan::perceptual_quant_scale_for_quality;

        let target = context.plan.perceptual.ok_or_else(|| {
            Jp2LamError::EncodeFailed("perceptual search requires a perceptual target".into())
        })?;
        // A display-resampled encode plans the downscaled image but owes its floor
        // to the original: score against that, conditioned into the same box.
        let mut evaluator = StreamEvaluator::for_target_with_encoding(
            context.metric_source(),
            &target,
            &context.plan.extended_color_encoding,
            context.linear_transform,
        )?;
        let budget = QualityBudget::for_target(&target).max_evaluations();
        // The per-source term of the first-probe predictor, once per encode. The DWT
        // cache is a memory optimisation and must not change the winner, so the uncached
        // path recomputes the same coefficients one tile at a time and drops them again;
        // with the cache (the default) this is one pass over planes already in memory.
        let bands = self.source_bands(context, tile_rects, dwt_cache)?;
        let mut best: Option<(u64, Vec<TilePart>, EncodingPlan)> = None;
        let mut finest_score = f64::NEG_INFINITY;
        let outer_rungs = crate::encode::ssim::outer_rungs_for_target(target.score);
        for quality in outer_rungs {
            if evaluator.evaluations() >= budget {
                break;
            }
            let scale = perceptual_quant_scale_for_quality(quality);
            let mut plan = context.plan.clone();
            plan.quality = quality;
            plan.rescale_quantizers(scale);
            let rung_emit = native_emit_plan(&plan);
            let rung_headers = build_main_header_segments(&rung_emit)?;
            let rung_context = context.with_plan(plan.clone());
            let mut store =
                EncodedBlockStore::from_resource_limits(&rung_context.plan.resource_limits);
            let stored_tiles =
                self.prepare_stored_tiles(&rung_context, tile_rects, dwt_cache, &mut store)?;
            let shared_store = store.into_shared();
            match select_perceptual_tile_parts(
                &stored_tiles,
                &rung_context,
                &rung_emit,
                &rung_headers,
                shared_store,
                &mut evaluator,
                budget,
                bands,
                &mut finest_score,
            ) {
                Ok((parts, score)) => {
                    let bytes = complete_output_len_slices(
                        &rung_context,
                        &rung_emit,
                        &rung_headers,
                        &parts,
                    )?;
                    if best
                        .as_ref()
                        .is_none_or(|(best_bytes, _, _)| bytes < *best_bytes)
                    {
                        best = Some((bytes, parts, plan));
                        crate::encode::ssim::record_achieved_score(score);
                    }
                    // This rung landed inside the accept band, and the rungs are
                    // ordered byte-cheapest first: re-searching a finer one only pays
                    // probes to confirm the answer we already measured (JPXL's N3
                    // trusted stop). Out of band, the spill is still worth its probes.
                    if score - target.score <= crate::encode::ssim::accept_band(&target) {
                        break;
                    }
                    // A finer rung needs its ceiling plus two probes to beat this one;
                    // with less budget left the spill only buys wasted evaluations.
                    if budget.saturating_sub(evaluator.evaluations()) < 3 {
                        break;
                    }
                }
                Err(Jp2LamError::PerceptualTargetMissed { status, .. })
                    if status == "SaturatedTop" =>
                {
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        best.map(|(_, parts, plan)| (parts, plan))
            .ok_or(Jp2LamError::PerceptualTargetMissed {
                achieved: finest_score,
                target: target.score,
                status: if finest_score < target.score && finest_score.is_finite() {
                    "SaturatedTop"
                } else {
                    "UnderTargetWorkCap"
                },
            })
    }

    /// Measure the encoded result using the crate's decoder.
    ///
    /// Decoding the exact returned JP2/J2K bytes makes this valid for every tile
    /// layout and rate-selection path, including tile-local transform boundaries.
    /// This remains entirely in-process; it does not depend on an external tool.
    pub(crate) fn compute_quality_metrics(
        &self,
        context: &EncodeContext<'_>,
        encoded: &[u8],
    ) -> Result<crate::encode::EncodeMetrics> {
        if context.plan.quality >= 100 {
            return Ok(crate::encode::EncodeMetrics {
                psnr_db: f64::INFINITY,
                ssim: 1.0,
            });
        }
        if !matches!(context.plan.transform, WaveletTransform::Irreversible97) {
            return Err(Jp2LamError::EncodeFailed(
                "quality metrics only supported for irreversible 9/7 encodes".to_string(),
            ));
        }
        if matches!(
            context.plan.color_encoding,
            crate::model::ColorEncoding::IccProfile { .. }
        ) {
            return Err(Jp2LamError::EncodeFailed(
                "quality metrics require an enumerated Gray or sRGB color model".into(),
            ));
        }
        let decoded = crate::decode::decode_jp2(encoded)?;
        metrics_from_decoded_image(context, &decoded)
    }
}

fn metrics_from_decoded_image(
    context: &EncodeContext<'_>,
    decoded: &crate::model::Image,
) -> Result<crate::encode::EncodeMetrics> {
    if decoded.width != context.image.width || decoded.height != context.image.height {
        return Err(Jp2LamError::EncodeFailed(format!(
            "quality-metric decode dimensions {}x{} do not match source {}x{}",
            decoded.width, decoded.height, context.image.width, context.image.height
        )));
    }

    let width = usize::try_from(context.image.width)
        .map_err(|_| Jp2LamError::EncodeFailed("metric width exceeds usize".into()))?;
    let height = usize::try_from(context.image.height)
        .map_err(|_| Jp2LamError::EncodeFailed("metric height exceeds usize".into()))?;
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| Jp2LamError::EncodeFailed("metric image area overflows usize".into()))?;
    let precision = context
        .plan
        .components
        .first()
        .map(|component| component.precision)
        .unwrap_or(8);
    let max_val = ((1u32 << precision) - 1) as f64;
    let mut original_luma = vec![0.0f32; pixel_count];
    let mut decoded_luma = vec![0.0f32; pixel_count];
    let mut total_sse = 0.0f64;
    let sample_count;

    match context.image.colorspace {
        crate::model::ColorSpace::Gray => {
            let original = context.load_component_i32(0)?;
            let reconstructed = decoded.components.first().ok_or_else(|| {
                Jp2LamError::EncodeFailed("quality-metric decode is missing grayscale data".into())
            })?;
            if original.len() != pixel_count || reconstructed.data.len() != pixel_count {
                return Err(Jp2LamError::EncodeFailed(
                    "quality-metric grayscale sample count does not match image area".into(),
                ));
            }
            sample_count = pixel_count;
            for index in 0..pixel_count {
                let actual = reconstructed.data[index] as f32;
                let expected = original[index] as f32;
                let difference = actual - expected;
                total_sse += f64::from(difference * difference);
                original_luma[index] = expected;
                decoded_luma[index] = actual;
            }
        }
        crate::model::ColorSpace::Srgb if decoded.components.len() == 3 => {
            let original_r = context.load_component_i32(0)?;
            let original_g = context.load_component_i32(1)?;
            let original_b = context.load_component_i32(2)?;
            let reconstructed_r = &decoded.components[0].data;
            let reconstructed_g = &decoded.components[1].data;
            let reconstructed_b = &decoded.components[2].data;
            if [
                original_r.len(),
                original_g.len(),
                original_b.len(),
                reconstructed_r.len(),
                reconstructed_g.len(),
                reconstructed_b.len(),
            ]
            .iter()
            .any(|&len| len != pixel_count)
            {
                return Err(Jp2LamError::EncodeFailed(
                    "quality-metric RGB sample count does not match image area".into(),
                ));
            }
            sample_count = pixel_count * 3;
            for index in 0..pixel_count {
                let actual_r = reconstructed_r[index] as f32;
                let actual_g = reconstructed_g[index] as f32;
                let actual_b = reconstructed_b[index] as f32;
                let expected_r = original_r[index] as f32;
                let expected_g = original_g[index] as f32;
                let expected_b = original_b[index] as f32;
                total_sse += f64::from((actual_r - expected_r).powi(2))
                    + f64::from((actual_g - expected_g).powi(2))
                    + f64::from((actual_b - expected_b).powi(2));
                original_luma[index] = 0.299 * expected_r + 0.587 * expected_g + 0.114 * expected_b;
                decoded_luma[index] = 0.299 * actual_r + 0.587 * actual_g + 0.114 * actual_b;
            }
        }
        _ => {
            return Err(Jp2LamError::EncodeFailed(
                "quality metrics not implemented for this colorspace configuration".into(),
            ));
        }
    }

    let mse = total_sse / sample_count as f64;
    let psnr_db = if mse < 1e-10 {
        100.0
    } else {
        20.0 * (max_val / mse.sqrt()).log10()
    };
    let ssim = mssim_8x8(&original_luma, &decoded_luma, width, height, max_val);
    Ok(crate::encode::EncodeMetrics { psnr_db, ssim })
}

/// Level-shifted (and optionally ICT-transformed) irreversible input samples for
/// a tile-component rectangle.
///
/// Phase 4 §8.3: the active single-tile path passes the full-image extent, but
/// this rectangle form lets a future tile encoder prepare one tile-component at
/// a time. Each JPEG 2000 tile transforms independently, so preparing a
/// rectangle here is self-contained.
fn irreversible_input_component_rect(
    context: &EncodeContext<'_>,
    component_index: usize,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
) -> Result<Vec<f32>> {
    // The colour transform covers components 0..3; an alpha component past
    // them is level-shifted on its own.
    if !native_use_mct(&context.plan) || component_index >= 3 {
        let source = context.load_component_rect_i32(component_index, x0, y0, width, height)?;
        let mut out = vec![0.0f32; source.len()];
        let precision = SamplePrecision::new(context.plan.components[component_index].precision)?;
        (PRIMITIVES.color.level_shift_f32)(&source, precision.unsigned_level_shift(), &mut out);
        return Ok(out);
    }

    IctTileInputs::load(context, x0, y0, width, height)?.output_component(component_index)
}

/// Packed RGB8 can feed the transform directly. For other input layouts,
/// reuse the expanded input planes across all three outputs.
enum IctTileInputs<'a> {
    Packed(PackedRgb8<'a>),
    Planar {
        r: Vec<i32>,
        g: Vec<i32>,
        b: Vec<i32>,
        level_shift: i32,
    },
}

impl<'a> IctTileInputs<'a> {
    fn load(
        context: &EncodeContext<'a>,
        x0: u32,
        y0: u32,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        if let Some(rgb) = context.packed_rgb8_rect(x0, y0, width, height) {
            return Ok(Self::Packed(rgb));
        }
        // The transform covers components 0..3; a fourth (alpha) is coded
        // outside it.
        if context.plan.component_count < 3 {
            return Err(Jp2LamError::EncodeFailed(
                "irreversible MCT requires three colour components".to_string(),
            ));
        }
        let r = context.load_component_rect_i32(0, x0, y0, width, height)?;
        let g = context.load_component_rect_i32(1, x0, y0, width, height)?;
        let b = context.load_component_rect_i32(2, x0, y0, width, height)?;
        if r.len() != g.len() || r.len() != b.len() {
            return Err(Jp2LamError::EncodeFailed(
                "component sample lengths differ for irreversible MCT".to_string(),
            ));
        }
        let precision = SamplePrecision::new(context.plan.components[0].precision)?;
        Ok(Self::Planar {
            r,
            g,
            b,
            level_shift: precision.unsigned_level_shift(),
        })
    }

    fn output_component(&self, component_index: usize) -> Result<Vec<f32>> {
        if component_index > 2 {
            return Err(Jp2LamError::EncodeFailed(format!(
                "irreversible MCT only supports component index 0..2, got {component_index}"
            )));
        }
        match self {
            Self::Packed(rgb) => Ok(rgb.transform(|r, g, b| {
                crate::simd::scalar::forward_ict_sample(
                    r as f32,
                    g as f32,
                    b as f32,
                    component_index,
                )
            })),
            Self::Planar {
                r,
                g,
                b,
                level_shift,
            } => {
                let mut out = vec![0.0f32; r.len()];
                (PRIMITIVES.color.forward_ict_component)(
                    r,
                    g,
                    b,
                    component_index,
                    *level_shift,
                    &mut out,
                );
                Ok(out)
            }
        }
    }
}

/// Level-shifted (and optionally RCT-transformed) reversible input samples for a
/// tile-component rectangle. See `irreversible_input_component_rect`.
fn reversible_input_component_rect(
    context: &EncodeContext<'_>,
    component_index: usize,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
) -> Result<Vec<i32>> {
    if !native_use_mct(&context.plan) || component_index >= 3 {
        let source = context.load_component_rect_i32(component_index, x0, y0, width, height)?;
        let mut out = vec![0i32; source.len()];
        let precision = SamplePrecision::new(context.plan.components[component_index].precision)?;
        (PRIMITIVES.color.level_shift_i32)(&source, precision.unsigned_level_shift(), &mut out);
        return Ok(out);
    }
    if context.plan.component_count < 3 {
        return Err(Jp2LamError::EncodeFailed(
            "reversible MCT requires three colour components".to_string(),
        ));
    }
    if let Some(rgb) = context.packed_rgb8_rect(x0, y0, width, height) {
        return Ok(rgb.transform(|r, g, b| {
            crate::simd::scalar::forward_rct_sample(r, g, b, component_index)
        }));
    }
    let r = context.load_component_rect_i32(0, x0, y0, width, height)?;
    let g = context.load_component_rect_i32(1, x0, y0, width, height)?;
    let b = context.load_component_rect_i32(2, x0, y0, width, height)?;
    if r.len() != g.len() || r.len() != b.len() {
        return Err(Jp2LamError::EncodeFailed(
            "component sample lengths differ for reversible MCT".to_string(),
        ));
    }
    if component_index > 2 {
        return Err(Jp2LamError::EncodeFailed(format!(
            "reversible MCT only supports component index 0..2, got {component_index}"
        )));
    }
    let mut out = vec![0i32; r.len()];
    let precision = SamplePrecision::new(context.plan.components[component_index].precision)?;
    (PRIMITIVES.color.forward_rct_component)(
        &r,
        &g,
        &b,
        component_index,
        precision.unsigned_level_shift(),
        &mut out,
    );
    Ok(out)
}

fn quantize_97_coefficients(
    data: &[f32],
    width: usize,
    height: usize,
    levels: u8,
    precision: u32,
    subband_quants: &[SubbandQuant],
    x0: usize,
    y0: usize,
) -> Result<Vec<i32>> {
    let _p = profile_enter("quantize_97_coefficients");
    if data.len() != width.saturating_mul(height) {
        return Err(Jp2LamError::EncodeFailed(
            "irreversible quantization received mismatched coefficient geometry".to_string(),
        ));
    }
    // subband_quants already carry quality-scaled step sizes from the plan.
    let mut out = vec![0i32; data.len()];
    if width == 0 || height == 0 {
        return Ok(out);
    }

    let resolutions = crate::tiling::phase_resolution_sizes(x0, y0, width, height, levels);

    let ll = resolutions[0];
    let ll_step = subband_quant_step(
        precision,
        0,
        crate::plan::BandOrientation::Ll,
        subband_quants,
    )?;
    quantize_subband_rect(data, &mut out, width, 0, 0, ll.0, ll.1, ll_step);

    for (index, w) in resolutions.windows(2).enumerate() {
        let (low, full) = (w[0], w[1]);
        let resolution = (index + 1) as u8;
        let hl_step = subband_quant_step(
            precision,
            resolution,
            crate::plan::BandOrientation::Hl,
            subband_quants,
        )?;
        let lh_step = subband_quant_step(
            precision,
            resolution,
            crate::plan::BandOrientation::Lh,
            subband_quants,
        )?;
        let hh_step = subband_quant_step(
            precision,
            resolution,
            crate::plan::BandOrientation::Hh,
            subband_quants,
        )?;

        quantize_subband_rect(data, &mut out, width, low.0, 0, full.0, low.1, hl_step);
        quantize_subband_rect(data, &mut out, width, 0, low.1, low.0, full.1, lh_step);
        quantize_subband_rect(data, &mut out, width, low.0, low.1, full.0, full.1, hh_step);
    }

    Ok(out)
}

fn quantize_subband_rect(
    data: &[f32],
    out: &mut [i32],
    stride: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    step: f32,
) {
    (PRIMITIVES.quant.quantize_f32_rect)(data, out, stride, x0, y0, x1, y1, step);
}

fn subband_quant_step(
    precision: u32,
    resolution: u8,
    band: crate::plan::BandOrientation,
    subband_quants: &[SubbandQuant],
) -> Result<f32> {
    let quant = subband_quants
        .iter()
        .find(|quant| quant.resolution == resolution && quant.band == band)
        .ok_or_else(|| {
            Jp2LamError::EncodeFailed(format!(
                "missing quantization parameters for resolution={resolution} band={band:?}"
            ))
        })?;
    let numbps = (precision + u32::from(band_gain(band))) as i32;
    let exponent = i32::from(quant.exponent);
    let base = 1.0 + f32::from(quant.mantissa) / 2048.0;
    Ok((base * 2f32.powi(numbps - exponent)).max(1e-6))
}

#[cfg(test)]
fn native_pcrd_enabled() -> bool {
    true
}

fn all_pass_selections(
    layouts: &[t1::NativeEncodedTier1Layout],
) -> Vec<t1::NativeTier1SelectionLayout> {
    layouts
        .iter()
        .map(|layout| t1::NativeTier1SelectionLayout {
            bands: layout
                .bands
                .iter()
                .map(|band| t1::NativeTier1SelectionBand {
                    resolution: band.resolution,
                    band: band.band,
                    selected_passes: band
                        .blocks
                        .iter()
                        .map(|block| sanitized_selected_passes(block, block.passes.len()))
                        .collect(),
                })
                .collect(),
        })
        .collect()
}

#[cfg(test)]
fn select_layout_passes(
    layouts: &[t1::NativeEncodedTier1Layout],
    context: &EncodeContext<'_>,
) -> Result<Vec<t1::NativeTier1SelectionLayout>> {
    let quality = context.plan.quality;

    if quality >= 100 {
        return Ok(all_pass_selections(layouts));
    }

    let pixel_count = u64::from(context.image.width) * u64::from(context.image.height);
    let document_trim = matches!(context.plan.rate_mode, crate::plan::RateMode::DocumentTrim);
    let build_perceptual =
        !document_trim && rate::perceptual_weighting_candidate(context.plan.quality);
    let contrast_mask = build_perceptual
        .then(|| build_luma_contrast_mask(context))
        .flatten();

    let mut all_selections = Vec::with_capacity(layouts.len());
    for (component_index, layout) in layouts.iter().enumerate() {
        let taubman_weights: Option<Vec<f64>> = None;
        let component_weight = pcrd_component_weight(context, component_index);

        let precision = context
            .plan
            .components
            .first()
            .map(|c| c.precision)
            .unwrap_or(8);
        let baseline_curves = rate::curves_from_tier1_layout(
            layout,
            context.plan.num_resolutions,
            &context.plan.subband_quants,
            precision,
            quality,
            component_weight,
            contrast_mask.as_ref(),
            taubman_weights.as_deref(),
            false,
        )
        .map_err(|err| Jp2LamError::EncodeFailed(err.to_string()))?;
        let perceptual_curves = if !build_perceptual {
            None
        } else {
            Some(
                rate::curves_from_tier1_layout(
                    layout,
                    context.plan.num_resolutions,
                    &context.plan.subband_quants,
                    precision,
                    quality,
                    component_weight,
                    contrast_mask.as_ref(),
                    taubman_weights.as_deref(),
                    true,
                )
                .map_err(|err| Jp2LamError::EncodeFailed(err.to_string()))?,
            )
        };

        let selection = if document_trim {
            crate::dwt::pcrd::select_for_document_trim(&baseline_curves)
        } else {
            let baseline = select_for_quality(&baseline_curves, quality, pixel_count)
                .map_err(|err| Jp2LamError::EncodeFailed(err.to_string()))?;
            if rate::perceptual_weighting_enabled(quality, baseline.actual_bytes, pixel_count) {
                crate::dwt::pcrd::select_for_target_bytes(
                    perceptual_curves
                        .as_deref()
                        .expect("perceptual curves exist when weighting is enabled"),
                    baseline.actual_bytes,
                )
            } else {
                Ok(baseline)
            }
        }
        .map_err(|err| Jp2LamError::EncodeFailed(err.to_string()))?;

        let mut flat_selected_passes = vec![0u16; baseline_curves.len()];
        for block in selection.selections {
            if let Some(slot) = flat_selected_passes.get_mut(block.block_id) {
                *slot = block.passes;
            } else {
                return Err(Jp2LamError::EncodeFailed(
                    "PCRD block selection index out of range".to_string(),
                ));
            }
        }
        all_selections.push(selection_layout_from_flat(layout, &flat_selected_passes)?);
    }
    Ok(all_selections)
}

pub(crate) fn select_stored_tile_passes(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    target_body_bytes: Option<u32>,
) -> Result<Vec<Vec<t1::NativeTier1SelectionLayout>>> {
    let _p = crate::encode::profile_enter("rate::select_stored_tile_passes");
    if context.plan.quality >= 100 {
        return stored_tiles
            .iter()
            .map(|(_, layouts)| {
                layouts
                    .iter()
                    .map(stored_all_pass_selection)
                    .collect::<Result<Vec<_>>>()
            })
            .collect();
    }

    let document_trim = matches!(context.plan.rate_mode, crate::plan::RateMode::DocumentTrim);
    let pixel_count = u64::from(context.image.width) * u64::from(context.image.height);
    let build_perceptual =
        !document_trim && rate::perceptual_weighting_candidate(context.plan.quality);
    let (curves, baseline_curves) = stored_curves(
        stored_tiles,
        context,
        build_perceptual,
        build_perceptual && target_body_bytes.is_none(),
    )?;
    let selection = if let Some(target_body_bytes) = target_body_bytes {
        // Explicit-rate plans use quality 99 as their quantizer precision, so
        // `build_perceptual` is false and `curves` is the measured-MSE baseline.
        // Preserve exact-rate behavior until the API exposes an independent
        // perceptual policy for byte/bpp/ratio targets.
        crate::dwt::pcrd::select_for_target_bytes(&curves, target_body_bytes)
    } else if document_trim {
        crate::dwt::pcrd::select_for_document_trim(&curves)
    } else if build_perceptual {
        let baseline = select_for_quality(&baseline_curves, context.plan.quality, pixel_count)
            .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
        if rate::perceptual_weighting_enabled(
            context.plan.quality,
            baseline.actual_bytes,
            pixel_count,
        ) {
            crate::dwt::pcrd::select_for_target_bytes(&curves, baseline.actual_bytes)
        } else {
            Ok(baseline)
        }
    } else {
        select_for_quality(&curves, context.plan.quality, pixel_count)
    }
    .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;

    stored_layouts_for_selection(stored_tiles, curves.len(), selection)
}

fn stored_curves(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    build_perceptual: bool,
    include_baseline: bool,
) -> Result<(Vec<CodeBlockPcrdCurve>, Vec<CodeBlockPcrdCurve>)> {
    let contrast_mask = build_perceptual
        .then(|| build_luma_contrast_mask(context))
        .flatten();
    let mut curves = Vec::new();
    let mut baseline_curves = Vec::new();
    for (tile, layouts) in stored_tiles {
        for layout in layouts {
            let component_index = usize::from(layout.component);
            let precision = context
                .plan
                .components
                .get(component_index)
                .map(|component| component.precision)
                .unwrap_or(8);
            let mut component_curves = rate::curves_from_stored_layout(
                layout,
                curves.len(),
                context.plan.num_resolutions,
                context.plan.component_subband_quants(component_index),
                precision,
                pcrd_component_weight(context, component_index),
                context.plan.quality,
                contrast_mask.as_ref(),
                tile.x0 as usize,
                tile.y0 as usize,
                build_perceptual,
                matches!(
                    context.plan.rate_mode,
                    crate::plan::RateMode::ExplicitTarget
                ),
            )
            .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
            if include_baseline {
                let mut baseline_component_curves = rate::curves_from_stored_layout(
                    layout,
                    baseline_curves.len(),
                    context.plan.num_resolutions,
                    context.plan.component_subband_quants(component_index),
                    precision,
                    pcrd_component_weight(context, component_index),
                    context.plan.quality,
                    contrast_mask.as_ref(),
                    tile.x0 as usize,
                    tile.y0 as usize,
                    false,
                    false,
                )
                .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
                baseline_curves.append(&mut baseline_component_curves);
            }
            curves.append(&mut component_curves);
        }
    }

    Ok((curves, baseline_curves))
}

fn stored_layouts_for_selection(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    block_count: usize,
    selection: LayerSelection,
) -> Result<Vec<Vec<t1::NativeTier1SelectionLayout>>> {
    let mut flat_selected_passes = vec![0u16; block_count];
    for block in selection.selections {
        let slot = flat_selected_passes
            .get_mut(block.block_id)
            .ok_or_else(|| {
                Jp2LamError::EncodeFailed("global PCRD block selection index out of range".into())
            })?;
        *slot = block.passes;
    }

    let mut next_block = 0usize;
    stored_tiles
        .iter()
        .map(|(_, layouts)| {
            layouts
                .iter()
                .map(|layout| {
                    stored_selection_layout_from_flat(
                        layout,
                        &flat_selected_passes,
                        &mut next_block,
                    )
                })
                .collect::<Result<Vec<_>>>()
        })
        .collect()
}

pub(crate) fn build_stored_tile_parts(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    stored_selections: Vec<Vec<t1::NativeTier1SelectionLayout>>,
    shared_store: SharedEncodedBlockStore,
    context: &EncodeContext<'_>,
) -> Result<Vec<TilePart>> {
    let _p = crate::encode::profile_enter("t2::build_stored_tile_parts");
    let layered = layer_stored_selections(stored_tiles, context, stored_selections, &shared_store)?;
    build_layered_stored_tile_parts(
        stored_tiles,
        &layered,
        shared_store,
        context.plan.progression_order,
    )
}

fn build_layered_stored_tile_parts(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    layered: &[Vec<Vec<t1::NativeTier1SelectionLayout>>],
    shared_store: SharedEncodedBlockStore,
    order: crate::plan::ProgressionOrder,
) -> Result<Vec<TilePart>> {
    stored_tiles
        .iter()
        .zip(layered)
        .map(|((tile, layouts), layers)| {
            Ok(TilePart {
                header: TilePartHeader {
                    tile_index: tile.tile_index,
                    part_index: 0,
                    total_parts: 1,
                },
                header_segments: Vec::new(),
                payload: t2::build_stored_tile_part_payload(
                    tile.tile_index,
                    shared_store.clone(),
                    layouts,
                    layers,
                    order,
                )?,
            })
        })
        .collect()
}

/// Split the final pass selection into the plan's quality layers:
/// `[tile][layer][component]`, each layer a cumulative selection no larger
/// than the next.
///
/// The final layer is the selection the rate control chose, untouched. Each
/// layer below it is the rate-distortion-optimal prefix of that selection for
/// a smaller body budget (Annex J.10's PCRD run again on curves truncated at
/// the final pass counts, with measured mean-squared-error slopes), so
/// truncating the stream after any layer gives the best picture that many
/// bytes can carry. Budgets come from the plan: geometric fractions of the
/// final body, or explicit output sizes less the stream's fixed overhead.
fn layer_stored_selections(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    final_selections: Vec<Vec<t1::NativeTier1SelectionLayout>>,
    shared_store: &SharedEncodedBlockStore,
) -> Result<Vec<Vec<Vec<t1::NativeTier1SelectionLayout>>>> {
    let layer_count = usize::from(context.plan.layer_plan.count());
    if layer_count <= 1 {
        return Ok(final_selections
            .into_iter()
            .map(|tile| vec![tile])
            .collect());
    }

    // The final selection, flattened in the global block order PCRD uses
    // (tiles, then components, bands, blocks), with its body size.
    let mut final_counts = Vec::new();
    let mut final_body = 0u64;
    for ((_, layouts), selections) in stored_tiles.iter().zip(&final_selections) {
        for (layout, selection) in layouts.iter().zip(selections) {
            final_body += push_selected_counts(&mut final_counts, layout, selection);
        }
    }

    let body_targets = layer_body_targets(&context.plan.layer_plan, final_body, || {
        // Fixed overhead of the stream as a single layer: headers, boxes,
        // packet headers. Intermediate layers add packet headers of their
        // own, so their output sizes land a little above the targets.
        let single: Vec<_> = final_selections
            .iter()
            .cloned()
            .map(|tile| vec![tile])
            .collect();
        let parts = build_layered_stored_tile_parts(
            stored_tiles,
            &single,
            shared_store.clone(),
            context.plan.progression_order,
        )?;
        let emit_plan = native_emit_plan(&context.plan);
        let complete = complete_output_len(
            context,
            &emit_plan,
            &CodestreamParts {
                main_header_segments: build_main_header_segments(&emit_plan)?,
                tile_parts: parts,
            },
        )?;
        Ok(complete.saturating_sub(final_body))
    })?;

    // Measured-MSE curves, cut at the final selection so no layer can reach
    // past it.
    let mut curves = Vec::with_capacity(final_counts.len());
    for (tile, layouts) in stored_tiles {
        for layout in layouts {
            let component_index = usize::from(layout.component);
            let precision = context
                .plan
                .components
                .get(component_index)
                .map(|component| component.precision)
                .unwrap_or(8);
            let component_curves = rate::curves_from_stored_layout(
                layout,
                curves.len(),
                context.plan.num_resolutions,
                context.plan.component_subband_quants(component_index),
                precision,
                pcrd_component_weight(context, component_index),
                context.plan.quality,
                None,
                tile.x0 as usize,
                tile.y0 as usize,
                false,
                false,
            )
            .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
            curves.extend(component_curves);
        }
    }
    if curves.len() != final_counts.len() {
        return Err(Jp2LamError::EncodeFailed(
            "quality layer curve count does not match the block count".into(),
        ));
    }
    for curve in &mut curves {
        let limit = final_counts[curve.block_id];
        curve.points.retain(|point| point.passes <= limit);
    }

    let counts_per_layer = nested_layer_counts(&curves, final_counts, &body_targets)?;

    let mut layered = Vec::with_capacity(stored_tiles.len());
    let mut tile_block_offset = 0usize;
    for ((_, layouts), final_tile) in stored_tiles.iter().zip(final_selections) {
        let mut layers = Vec::with_capacity(layer_count);
        let mut tile_blocks = 0usize;
        for counts in counts_per_layer.iter().take(layer_count - 1) {
            let mut next_block = tile_block_offset;
            let selections = layouts
                .iter()
                .map(|layout| stored_selection_layout_from_flat(layout, counts, &mut next_block))
                .collect::<Result<Vec<_>>>()?;
            tile_blocks = next_block - tile_block_offset;
            layers.push(selections);
        }
        layers.push(final_tile);
        tile_block_offset += tile_blocks;
        layered.push(layers);
    }
    Ok(layered)
}

fn layer_body_targets(
    plan: &LayerPlan,
    final_body: u64,
    overhead: impl FnOnce() -> Result<u64>,
) -> Result<Vec<u64>> {
    Ok(match plan {
        LayerPlan::Single => Vec::new(),
        LayerPlan::Geometric(n) => (1..*n)
            .rev()
            .map(|steps| (final_body as f64 * 0.5f64.powi(i32::from(steps))).round() as u64)
            .collect(),
        LayerPlan::OutputBytes(targets) => {
            let fixed = overhead()?;
            targets
                .iter()
                .map(|target| target.saturating_sub(fixed).min(final_body))
                .collect()
        }
    })
}

/// Work backwards from the retained passes. Each layer is a prefix of the
/// one above it, even if adjacent targets lie on the same hull segment.
fn nested_layer_counts(
    curves: &[CodeBlockPcrdCurve],
    final_counts: Vec<u16>,
    body_targets: &[u64],
) -> Result<Vec<Vec<u16>>> {
    let prepared = PreparedCurves::new(curves)
        .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
    let mut layers = Vec::with_capacity(body_targets.len() + 1);
    layers.push(final_counts);
    for &budget in body_targets.iter().rev() {
        let selection = prepared
            .select(u32::try_from(budget).unwrap_or(u32::MAX))
            .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
        let above = layers.last().expect("final layer");
        let mut counts = vec![0; above.len()];
        for block in selection.selections {
            counts[block.block_id] = block.passes.min(above[block.block_id]);
        }
        layers.push(counts);
    }
    layers.reverse();
    Ok(layers)
}

/// Appends one component's selected pass counts to `counts`, in band and
/// block order, and returns the body bytes those passes take.
fn push_selected_counts(
    counts: &mut Vec<u16>,
    layout: &StoredTier1Layout,
    selection: &t1::NativeTier1SelectionLayout,
) -> u64 {
    let mut body = 0u64;
    for (band, selected) in layout.bands.iter().zip(&selection.bands) {
        for (block, &count) in band.blocks.iter().zip(&selected.selected_passes) {
            counts.push(count);
            if count > 0 {
                body += block.passes[usize::from(count) - 1].cumulative_length as u64;
            }
        }
    }
    body
}

pub(crate) fn max_stored_body_bytes(stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)]) -> u32 {
    stored_tiles
        .iter()
        .flat_map(|(_, layouts)| layouts)
        .flat_map(|layout| &layout.bands)
        .flat_map(|band| &band.blocks)
        .filter_map(|block| block.passes.last())
        .fold(0u64, |total, pass| {
            total.saturating_add(pass.cumulative_length as u64)
        })
        .min(u64::from(u32::MAX)) as u32
}

fn select_perceptual_tile_parts(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    emit_plan: &EncodingPlan,
    main_header_segments: &[Vec<u8>],
    shared_store: SharedEncodedBlockStore,
    evaluator: &mut crate::encode::ssim::StreamEvaluator,
    budget: u32,
    bands: Option<crate::encode::ssim::SourceBands>,
    finest_score: &mut f64,
) -> Result<(Vec<TilePart>, f64)> {
    use crate::encode::ssim::{
        MIN_BRACKET_STEP, PriorFeatures, accept_band, aim_body_bytes, aim_score,
        display_prior_scale, interpolate_body_bytes, prior_body_fraction, safe_ceiling_for_rung,
        shrink_body_bytes,
    };

    let target = context.plan.perceptual.ok_or_else(|| {
        Jp2LamError::EncodeFailed("perceptual search requires a perceptual target".into())
    })?;
    let max_body = max_stored_body_bytes(stored_tiles).max(1);

    let mut probed: Vec<PerceptualObservation> = Vec::new();
    let mut best_winner: Option<(u64, f64, Vec<TilePart>)> = None;

    let ceiling_score = match safe_ceiling_for_rung(context.plan.quality) {
        // Target far enough below this rung's all-pass score: skip the ceiling probe and
        // aim from the corpus estimate. A miss still surfaces as UnderTargetWorkCap.
        Some(safe) if target.score <= safe => safe,
        _ => {
            let ceiling = probe_perceptual_body(
                max_body,
                max_body,
                target.score,
                stored_tiles,
                context,
                emit_plan,
                main_header_segments,
                &shared_store,
                &mut probed,
                &mut best_winner,
                evaluator,
            )?;
            *finest_score = finest_score.max(probed[ceiling].score);
            if probed[ceiling].score < target.score {
                return Err(Jp2LamError::PerceptualTargetMissed {
                    achieved: probed[ceiling].score,
                    target: target.score,
                    status: "SaturatedTop",
                });
            }
            probed[ceiling].score
        }
    };

    // Corrections aim one effort-sized margin above the floor and stop anywhere inside
    // twice it, so a landing on the aim ends the search instead of costing a probe.
    let aim = aim_score(&target);
    let band = accept_band(&target);
    // First probe: this rung's own stored pass bytes scaled by the corpus crossing
    // fraction, falling back to the loss-model aim from the ceiling when out of range.
    // A display-conditioned target scores the same body far higher, so its crossing
    // sits well below the source-resolution one.
    let features = PriorFeatures {
        bands,
        body_bytes: f64::from(max_body),
    };
    let prior_body = (prior_body_fraction(context.plan.quality, aim, features)
        * display_prior_scale(&target, context.image.width, context.image.height, bands)
        * f64::from(max_body))
    .round();
    let mut next_body = if prior_body >= 1.0 && prior_body < f64::from(max_body) {
        prior_body as u32
    } else {
        aim_body_bytes(max_body, ceiling_score, aim).min(max_body.saturating_sub(1).max(1))
    };
    let mut consecutive_infeasible = 0_i32;
    while evaluator.evaluations() < budget {
        if probed
            .iter()
            .any(|obs| obs.body == next_body.clamp(1, max_body))
        {
            break;
        }
        let index = probe_perceptual_body(
            next_body,
            max_body,
            target.score,
            stored_tiles,
            context,
            emit_plan,
            main_header_segments,
            &shared_store,
            &mut probed,
            &mut best_winner,
            evaluator,
        )?;
        consecutive_infeasible = if probed[index].score >= target.score {
            0
        } else {
            consecutive_infeasible + 1
        };
        let (best_feasible, worst_infeasible) = perceptual_bracket(&probed, target.score);
        if best_feasible.is_some_and(|(_, score)| score - target.score <= band) {
            break;
        }
        if let (Some(lo), Some(hi)) = (worst_infeasible, best_feasible) {
            // Bracket tighter than one minimum step: take the feasible side. The step
            // escalates with each consecutive infeasible probe so a flat plateau just
            // under target cannot absorb the whole budget in 5% increments.
            let step = MIN_BRACKET_STEP.powi(consecutive_infeasible.max(1));
            let step_floor = (f64::from(lo.0) * step).round() as u32;
            if hi.0 <= step_floor {
                break;
            }
            match interpolate_body_bytes(lo, hi, aim) {
                Some(body) if body != lo.0 && body != hi.0 => {
                    // The crossing fit creeps by <1%/probe when the feasible side is far
                    // away (the ceiling), burning the budget just under target; force a
                    // minimum relative climb from the largest infeasible probe.
                    next_body = body.max(step_floor).min(hi.0 - 1);
                }
                _ => break,
            }
        } else if probed[index].score >= target.score {
            next_body = shrink_body_bytes(probed[index].body, probed[index].score, aim);
            if next_body == probed[index].body {
                break;
            }
        } else {
            let body = probed[index].body;
            next_body = aim_body_bytes(body, probed[index].score, aim)
                .max((f64::from(body) * MIN_BRACKET_STEP).round() as u32)
                .clamp(1, max_body);
            if next_body == body {
                break;
            }
        }
    }

    // The aimed search ended with nothing feasible. Spend one rescue probe on the rung
    // ceiling -- the best this rung can do -- rather than fail the encode outright: a fat
    // verified stream still honours the floor, and an infeasible ceiling turns the miss
    // into an honest SaturatedTop the outer loop can answer with a finer rung. Display
    // targets need this most: they get one correction, and the metric is not monotone in
    // body bytes once both sides are downscaled to a small panel.
    if !probed.iter().any(|obs| obs.score >= target.score)
        && !probed.iter().any(|obs| obs.body == max_body)
    {
        let rescue = probe_perceptual_body(
            max_body,
            max_body,
            target.score,
            stored_tiles,
            context,
            emit_plan,
            main_header_segments,
            &shared_store,
            &mut probed,
            &mut best_winner,
            evaluator,
        )?;
        *finest_score = finest_score.max(probed[rescue].score);
    }

    let saturated = probed
        .iter()
        .any(|obs| obs.body == max_body && obs.score < target.score);
    best_winner
        .map(|(_, score, parts)| (parts, score))
        .ok_or_else(|| Jp2LamError::PerceptualTargetMissed {
            achieved: probed
                .iter()
                .map(|obs| obs.score)
                .fold(f64::NEG_INFINITY, f64::max),
            target: target.score,
            status: if saturated {
                "SaturatedTop"
            } else {
                "UnderTargetWorkCap"
            },
        })
}

struct PerceptualObservation {
    body: u32,
    score: f64,
    #[allow(dead_code)]
    output_bytes: u64,
}

type BodyScore = (u32, f64);

fn perceptual_bracket(
    probed: &[PerceptualObservation],
    target_score: f64,
) -> (Option<BodyScore>, Option<BodyScore>) {
    let mut best_feasible: Option<(u32, f64)> = None;
    let mut worst_infeasible: Option<(u32, f64)> = None;
    for obs in probed {
        if obs.score >= target_score {
            if best_feasible.is_none_or(|(body, _)| obs.body < body) {
                best_feasible = Some((obs.body, obs.score));
            }
        } else if worst_infeasible.is_none_or(|(body, _)| obs.body > body) {
            worst_infeasible = Some((obs.body, obs.score));
        }
    }
    (best_feasible, worst_infeasible)
}

#[allow(clippy::too_many_arguments)]
fn probe_perceptual_body(
    body: u32,
    max_body: u32,
    target_score: f64,
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    emit_plan: &EncodingPlan,
    main_header_segments: &[Vec<u8>],
    shared_store: &SharedEncodedBlockStore,
    probed: &mut Vec<PerceptualObservation>,
    best_winner: &mut Option<(u64, f64, Vec<TilePart>)>,
    evaluator: &mut crate::encode::ssim::StreamEvaluator,
) -> Result<usize> {
    let body = body.clamp(1, max_body);
    if let Some(index) = probed.iter().position(|obs| obs.body == body) {
        return Ok(index);
    }
    crate::encode::ssim::PERCEPTUAL_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

    let selections = select_stored_tile_passes(stored_tiles, context, Some(body))?;
    let observation =
        evaluator.score_with_linear_writer(context.plan.width, context.plan.height, |linear| {
            let reconstruct_started = std::time::Instant::now();
            crate::encode::ssim_recon::reconstruct_stored_selection_into_linear(
                &context.plan,
                context.linear_transform,
                stored_tiles,
                &selections,
                shared_store.as_ref(),
                linear,
            )?;
            Ok(u64::try_from(reconstruct_started.elapsed().as_millis()).unwrap_or(u64::MAX))
        })?;
    let tile_parts =
        build_stored_tile_parts(stored_tiles, selections, shared_store.clone(), context)?;
    let output_bytes =
        complete_output_len_slices(context, emit_plan, main_header_segments, &tile_parts)?;
    let score = observation.score;
    probed.push(PerceptualObservation {
        body,
        score,
        output_bytes,
    });
    if score >= target_score
        && best_winner
            .as_ref()
            .is_none_or(|(best_bytes, _, _)| output_bytes < *best_bytes)
    {
        *best_winner = Some((output_bytes, score, tile_parts));
    }
    Ok(probed.len() - 1)
}

fn select_exact_rate_tile_parts(
    stored_tiles: &[(TileRect, Vec<StoredTier1Layout>)],
    context: &EncodeContext<'_>,
    emit_plan: &EncodingPlan,
    main_header_segments: &[Vec<u8>],
    shared_store: SharedEncodedBlockStore,
    target_output_bytes: u64,
) -> Result<Vec<TilePart>> {
    let max_body_bytes = stored_tiles
        .iter()
        .flat_map(|(_, layouts)| layouts)
        .flat_map(|layout| &layout.bands)
        .flat_map(|band| &band.blocks)
        .filter_map(|block| block.passes.last())
        .fold(0u64, |total, pass| {
            total.saturating_add(pass.cumulative_length as u64 + 2)
        })
        .min(u64::from(u32::MAX)) as u32;

    // Explicit rates use the measured distortion curves. Packet headers
    // still need to be priced at each candidate body size.
    let (curves, _) = stored_curves(stored_tiles, context, false, false)?;
    // Repeated exact probes reuse the same curves; index them once when the
    // declared memory budget does not ask for the bounded representation.
    let prepared = if context.plan.resource_limits.max_working_memory.is_none() {
        PreparedCurves::new_indexed(&curves)
    } else {
        PreparedCurves::new(&curves)
    }
    .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
    let target = if matches!(context.plan.layer_plan, LayerPlan::Single) {
        let mut probe =
            t2::SingleLayerProbe::new(stored_tiles.iter().flat_map(|(_, layouts)| layouts));
        let mut selected = vec![0; curves.len()];
        let mut indices = Vec::with_capacity(curves.len());
        // SOC, EOC and one SOT/SOD per tile. No tile header segments.
        let fixed =
            4 + main_header_segments.iter().map(Vec::len).sum::<usize>() + 14 * stored_tiles.len();
        let overhead = complete_output_len_for_codestream(context, fixed)? - fixed as u64;
        best_body_target(max_body_bytes, target_output_bytes, |target| {
            prepared
                .select_into(target, &mut indices, &mut selected)
                .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
            let payload = probe.payload_len(&selected);
            #[cfg(test)]
            {
                let full = prepared.select(target).unwrap();
                let layouts = stored_layouts_for_selection(stored_tiles, curves.len(), full)?;
                let parts =
                    build_stored_tile_parts(stored_tiles, layouts, shared_store.clone(), context)?;
                assert_eq!(
                    payload,
                    parts
                        .iter()
                        .map(|part| part.payload.byte_len())
                        .sum::<usize>()
                );
            }
            let len = fixed
                .checked_add(payload)
                .ok_or_else(|| Jp2LamError::EncodeFailed("codestream length overflow".into()))?;
            // An extended JP2 box may require an additional length field.
            if len > (u32::MAX as usize) - 8 {
                return complete_output_len_for_codestream(context, len);
            }
            Ok(len as u64 + overhead)
        })?
    } else {
        best_body_target(max_body_bytes, target_output_bytes, |body_target| {
            let selection = prepared
                .select(body_target)
                .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
            let selections = stored_layouts_for_selection(stored_tiles, curves.len(), selection)?;
            let tile_parts =
                build_stored_tile_parts(stored_tiles, selections, shared_store.clone(), context)?;
            complete_output_len_slices(context, emit_plan, main_header_segments, &tile_parts)
        })?
    };
    let selection = prepared
        .select(target)
        .map_err(|e| Jp2LamError::EncodeFailed(e.to_string()))?;
    let selections = stored_layouts_for_selection(stored_tiles, curves.len(), selection)?;
    build_stored_tile_parts(stored_tiles, selections, shared_store, context)
}

fn best_body_target(
    max_body_bytes: u32,
    target_output_bytes: u64,
    mut price: impl FnMut(u32) -> Result<u64>,
) -> Result<u32> {
    let mut low = 0u32;
    let mut high = max_body_bytes;
    let mut best: Option<(u64, u32)> = None;

    while low <= high {
        let body_target = low + (high - low) / 2;
        let output_bytes = price(body_target)?;
        if output_bytes <= target_output_bytes {
            if best
                .as_ref()
                .is_none_or(|(best_bytes, _)| output_bytes > *best_bytes)
            {
                best = Some((output_bytes, body_target));
            }
            if body_target == u32::MAX {
                break;
            }
            low = body_target + 1;
        } else if body_target == 0 {
            break;
        } else {
            high = body_target - 1;
        }
    }

    best.map(|(_, target)| target).ok_or_else(|| {
        Jp2LamError::InvalidInput(format!(
            "target output size {target_output_bytes} bytes is smaller than mandatory codestream/container overhead"
        ))
    })
}

pub(crate) fn complete_output_len(
    context: &EncodeContext<'_>,
    emit_plan: &EncodingPlan,
    parts: &CodestreamParts,
) -> Result<u64> {
    let codestream_len = parts.byte_len(emit_plan)?;
    complete_output_len_for_codestream(context, codestream_len)
}

fn complete_output_len_slices(
    context: &EncodeContext<'_>,
    emit_plan: &EncodingPlan,
    main_header_segments: &[Vec<u8>],
    tile_parts: &[TilePart],
) -> Result<u64> {
    if emit_plan.component_count == 0 {
        return Err(Jp2LamError::EncodeFailed(
            "cannot emit codestream with zero components".to_string(),
        ));
    }
    let mut codestream_len = 2usize;
    for segment in main_header_segments {
        codestream_len = codestream_len
            .checked_add(segment.len())
            .ok_or_else(|| Jp2LamError::EncodeFailed("codestream header overflow".into()))?;
    }
    for tp in tile_parts {
        let segs_len: usize = tp.header_segments.iter().map(Vec::len).sum();
        let tp_len = 12usize
            .checked_add(segs_len)
            .and_then(|n| n.checked_add(2))
            .and_then(|n| n.checked_add(tp.payload.byte_len()))
            .ok_or_else(|| Jp2LamError::EncodeFailed("codestream tile-part overflow".into()))?;
        codestream_len = codestream_len
            .checked_add(tp_len)
            .ok_or_else(|| Jp2LamError::EncodeFailed("codestream length overflow".into()))?;
    }
    codestream_len = codestream_len
        .checked_add(2)
        .ok_or_else(|| Jp2LamError::EncodeFailed("codestream length overflow".into()))?;
    complete_output_len_for_codestream(context, codestream_len)
}

fn complete_output_len_for_codestream(
    context: &EncodeContext<'_>,
    codestream_len: usize,
) -> Result<u64> {
    match context.plan.output_format {
        OutputFormat::J2k => Ok(codestream_len as u64),
        OutputFormat::Jp2 => {
            let roles = context.plan.channel_roles.as_deref();
            let header_len = crate::jp2::jp2_header_len_extended(
                &context.image,
                &context.plan.extended_color_encoding,
                roles,
                codestream_len,
            )?;
            Ok(header_len as u64 + codestream_len as u64)
        }
    }
}

/// Largest tile-part payload whose complete output (codestream plus any JP2
/// boxes) still fits `target_bytes`, clamped to a representable `Psot`.
///
/// The fixed part is SOC, the main header, one SOT/SOD tile-part, and EOC.
/// JP2 accounts for the possible extended jp2c header before subtracting
/// the fixed codestream overhead. `Psot` is a 32-bit unsigned
/// length covering SOT, SOD and the payload, so the cap is additionally
/// clamped to `u32::MAX - 14` before any Tier-1 work starts.
fn wavefront_payload_cap(
    context: &EncodeContext<'_>,
    main_header_segments: &[Vec<u8>],
    target_bytes: u64,
) -> Result<usize> {
    wavefront_payload_cap_for_tiles(context, main_header_segments, target_bytes, 1)
}

/// [`wavefront_payload_cap`] for a codestream with `tile_count` tile-parts.
///
/// Every tile-part costs its own SOT(12) + SOD(2), and the per-tile payload is
/// bounded by the same `Psot` limit because the global cap bounds each part.
fn wavefront_payload_cap_for_tiles(
    context: &EncodeContext<'_>,
    main_header_segments: &[Vec<u8>],
    target_bytes: u64,
    tile_count: usize,
) -> Result<usize> {
    let main_header_len: usize = main_header_segments.iter().map(Vec::len).sum();
    // SOC(2) + main header + tile_count * SOT/SOD(12 + 2) + EOC(2).
    let fixed = 2usize
        .checked_add(main_header_len)
        .and_then(|len| {
            tile_count
                .checked_mul(14)
                .and_then(|parts| len.checked_add(parts))
        })
        .and_then(|len| len.checked_add(2))
        .ok_or_else(|| Jp2LamError::EncodeFailed("codestream header overflow".into()))?;
    // One tile-part, no tile header segments: Psot = 12 + 2 + payload.
    let max_psot_payload = (u32::MAX as usize).saturating_sub(14);
    let max_payload = u64::try_from(usize::MAX)
        .unwrap_or(u64::MAX)
        .saturating_sub(fixed as u64)
        .min(max_psot_payload as u64);

    let stream = match context.plan.output_format {
        OutputFormat::J2k => Some(target_bytes),
        OutputFormat::Jp2 => crate::jp2::codestream_capacity(
            &context.image,
            &context.plan.extended_color_encoding,
            context.plan.channel_roles.as_deref(),
            target_bytes,
        )?,
    };
    stream.and_then(|bytes| bytes.checked_sub(fixed as u64))
        .map(|payload| payload.min(max_payload) as usize)
        .ok_or_else(|| {
            Jp2LamError::InvalidInput(format!(
                "target output size {target_bytes} bytes is smaller than mandatory codestream/container overhead"
            ))
        })
}

/// Retained working-set check for a global multi-tile or layered frontier.
///
/// A cheap checked preflight from tile-component dimensions and the code-block
/// area runs before any code-block rectangle is materialized. Only while its
/// lower bound stays under the ceiling is the exact per-tile geometry folded
/// into [`GeometrySummary`] (packed seed columns, stripe flags, fixed
/// per-cursor state, per-tile packet state) plus the target byte count as the
/// bound on MQ output. Transient DWT source planes are one tile at a time,
/// exactly as in the single-tile path, so they do not scale with the tile
/// count. Both bounds only grow as tiles are added, so the loop stops as soon
/// as either cannot come back under the ceiling.
fn frontier_working_set_fits(context: &EncodeContext<'_>) -> bool {
    use wavefront::tiles::{GeometrySummary, MULTI_TILE_WORKING_SET_CEILING, Preflight};

    let target = match context.plan.output_rate_target {
        Some(OutputRateTarget::Bytes(target)) => target,
        // No declared memory budget. Estimate two bytes per coefficient for
        // the retained codewords when deciding whether to keep layer cuts
        // in memory. Larger presets use the component-at-a-time visitor.
        None => u64::from(context.plan.width)
            .saturating_mul(u64::from(context.plan.height))
            .saturating_mul(u64::from(context.plan.component_count))
            .saturating_mul(2),
    };
    let Ok(mq_output) = usize::try_from(target) else {
        return false;
    };
    let grid = tile_grid(&context.plan);
    // `TileRect::tile_index` is a u16, so a larger grid cannot be emitted.
    if grid.num_tiles() == 0 || grid.num_tiles() > u32::from(u16::MAX) + 1 {
        return false;
    }
    let mut preflight = Preflight::new(grid.num_tiles() as usize);
    let mut summary = GeometrySummary::default();
    let mut tiles = 0usize;
    for tile_index in 0..grid.num_tiles() {
        let Some(tile) = grid.tile_rect_at(tile_index) else {
            return false;
        };
        for (component_index, component) in context.plan.components.iter().enumerate() {
            let tc = tile_component_rect(&tile, component_index as u16, component);
            if !preflight_subbands(context, &tc, &mut preflight) {
                return false;
            }
        }
        tiles += 1;
        // Reject from dimensions alone before materializing rectangles.
        if !preflight
            .upper_bound(mq_output)
            .is_some_and(|bound| bound <= MULTI_TILE_WORKING_SET_CEILING)
        {
            return false;
        }
        if !fold_tile_geometry(context, tile, &mut summary) {
            return false;
        }
        if !summary
            .estimate(tiles, mq_output)
            .is_some_and(|estimate| estimate <= MULTI_TILE_WORKING_SET_CEILING)
        {
            return false;
        }
    }
    true
}

/// Folds one tile-component's subband limits into the cheap preflight.
///
/// `subband_rects` is the same Annex B ladder the exact geometry uses, but it
/// yields only `1 + 3 * levels` rectangles and no code-block partition.
fn preflight_subbands(
    context: &EncodeContext<'_>,
    tc: &crate::tiling::TileComponentRect,
    preflight: &mut wavefront::tiles::Preflight,
) -> bool {
    let block = context.plan.code_block_size;
    for subband in subband_rects(tc, context.plan.decomposition_levels) {
        let Some(width) = subband.x1.checked_sub(subband.x0) else {
            return false;
        };
        let Some(height) = subband.y1.checked_sub(subband.y0) else {
            return false;
        };
        if preflight
            .add_subband(width, height, block.width, block.height)
            .is_none()
        {
            return false;
        }
    }
    true
}

/// Folds one tile's code-block rectangles into the aggregate summary.
fn fold_tile_geometry(
    context: &EncodeContext<'_>,
    tile: TileRect,
    summary: &mut wavefront::tiles::GeometrySummary,
) -> bool {
    let Ok(geometry) = wavefront_band_geometry(context, tile) else {
        return false;
    };
    geometry
        .iter()
        .flatten()
        .flat_map(|band| band.blocks.iter())
        .all(|rect| {
            rect.x1
                .checked_sub(rect.x0)
                .zip(rect.y1.checked_sub(rect.y0))
                .is_some_and(|(width, height)| summary.add_block(width, height).is_some())
        })
}

/// Structural gate shared by the exact-rate and quality-lambda wavefront paths.
///
/// Conventional unsigned 8-bit gray or ICT RGB, irreversible scalar-expounded,
/// one precinct per subband. Tiling is checked by the caller so the multi-tile
/// path can reuse the same structure rules; subsampled components are
/// rejected here because the packed seed plane is gathered with dx = dy = 1.
fn wavefront_structure_eligible(plan: &EncodingPlan) -> bool {
    let component_count = usize::from(plan.component_count);
    if !matches!(component_count, 1 | 3) {
        return false;
    }
    if plan.components.iter().any(|component| {
        component.precision != 8 || component.signed || component.dx != 1 || component.dy != 1
    }) {
        return false;
    }
    for component_index in 0..component_count {
        if !matches!(
            plan.component_transform(component_index),
            WaveletTransform::Irreversible97
        ) || plan.component_quant_style(component_index) != QuantizationStyle::ScalarExpounded
        {
            return false;
        }
    }
    match component_count {
        1 => matches!(plan.extended_color_encoding, ExtendedColorEncoding::Gray),
        3 => {
            native_use_mct(plan)
                && matches!(plan.extended_color_encoding, ExtendedColorEncoding::Srgb)
        }
        _ => false,
    }
}

/// Restore the finest shared quantizer for the wavefront path.
///
/// `ExplicitTarget`'s derived scale bottoms out at `FINE_TARGET_SCALE`
/// (`explicit_quant_scale`), so this normally selects the same 1/32 step for
/// every component and drops any selective chroma QCC. The `min` is
/// defensive: a caller-specified step finer than 1/32 is preserved, never
/// coarsened.
fn wavefront_fine_plan(plan: &EncodingPlan) -> EncodingPlan {
    let mut fine = plan.clone();
    if matches!(fine.output_rate_target, Some(OutputRateTarget::Bytes(_))) {
        fine.rate_mode = crate::plan::RateMode::ExplicitTarget;
    }
    fine.rescale_quantizers(fine.quant_scale.min(crate::plan::FINE_TARGET_SCALE));
    fine
}

/// Minimum block count before seeding is worth a parallel dispatch.
const WAVEFRONT_PARALLEL_BLOCK_THRESHOLD: usize = 32;

/// Whether wavefront work may use more than one thread of the existing pool.
///
/// A frozen one-worker configuration stays sequential so it pays no
/// scheduling cost.
fn wavefront_parallel(context: &EncodeContext<'_>) -> bool {
    context.plan.resource_limits.max_threads != Some(1) && rayon::current_num_threads() > 1
}

/// Block-level parallelism for the bounded quality path.
///
/// A declared working-memory budget allows only one active block: one `Packed`
/// column set, one flag grid, one MQ coder and one capture history. Without a
/// declared budget (and with more than one pool thread) independent blocks may
/// run concurrently. Component preparation itself stays one plane at a time.
fn wavefront_block_parallel(context: &EncodeContext<'_>) -> bool {
    context.plan.resource_limits.max_working_memory.is_none() && wavefront_parallel(context)
}

/// Measured empirical trim for chroma detail in the wavefront allocator.
///
/// On matched-size trials a small SSIMULACRA2 gain came from slightly
/// de-emphasizing Cb/Cr while PSNR stayed put: the measured-MSE weights
/// overspend on high-frequency chroma detail. This is a corpus observation,
/// not a universal law, and applies only to the eligible wavefront geometry.
const WAVEFRONT_CHROMA_WEIGHT: f64 = 0.95;

/// Measured empirical trim for the finest-resolution detail bands.
///
/// Same matched-size trials: the finest HL/LH/HH bands were slightly
/// over-weighted relative to their perceptual contribution. LL is excluded,
/// so a zero-level transform is unaffected. Not a universal claim.
const WAVEFRONT_FINEST_DETAIL_WEIGHT: f64 = 0.96;

/// Apply the measured wavefront perceptual trims in the validated order:
/// chroma first, then finest detail.
///
/// Keeping the sequential multiplications (rather than pre-multiplying the
/// constants) preserves the exact floating-point order of the tuned trial.
fn wavefront_detail_weight(
    base: f64,
    component_index: usize,
    resolution: u8,
    band: crate::plan::BandOrientation,
    num_resolutions: u8,
) -> f64 {
    let mut weight = base;
    if component_index == 1 || component_index == 2 {
        weight *= WAVEFRONT_CHROMA_WEIGHT;
    }
    if band != crate::plan::BandOrientation::Ll && resolution == num_resolutions.saturating_sub(1) {
        weight *= WAVEFRONT_FINEST_DETAIL_WEIGHT;
    }
    weight
}

/// One subband's wavefront geometry: packet band metadata plus the code-block
/// rectangles that will become cursors.
struct WavefrontBandGeometry {
    resolution: u8,
    band: crate::plan::BandOrientation,
    quant: SubbandQuant,
    max_bitplanes: u8,
    weight: f64,
    blocks: Vec<CodeBlockRect>,
}

/// Derive the per-component band geometry exactly as the original Tier-1
/// traversal does: reference-grid phase, then tile-local packed-plane
/// coordinates, then Annex B.7 code-block partitioning in raster order.
fn wavefront_band_geometry(
    context: &EncodeContext<'_>,
    tile: TileRect,
) -> Result<Vec<Vec<WavefrontBandGeometry>>> {
    wavefront_band_geometry_scaled(context, tile, 1.0)
}

/// [`wavefront_band_geometry`] with an LL weight scale for the multi-tile path.
fn wavefront_band_geometry_scaled(
    context: &EncodeContext<'_>,
    tile: TileRect,
    ll_scale: f64,
) -> Result<Vec<Vec<WavefrontBandGeometry>>> {
    let mut components = Vec::with_capacity(context.plan.components.len());
    for (component_index, component) in context.plan.components.iter().enumerate() {
        let precision = component.precision;
        let guard_bits = context
            .plan
            .component_quants
            .get(component_index)
            .map(|quant| quant.guard_bits)
            .unwrap_or(context.plan.guard_bits);
        let subband_quants = context.plan.component_subband_quants(component_index);
        let component_weight = pcrd_component_weight(context, component_index);
        let tc = tile_component_rect(&tile, component_index as u16, component);
        let mut subbands = subband_rects(&tc, context.plan.decomposition_levels);
        for subband in &mut subbands {
            subband.x0 -= tc.x0;
            subband.x1 -= tc.x0;
            subband.y0 -= tc.y0;
            subband.y1 -= tc.y0;
        }

        let mut bands = Vec::with_capacity(subbands.len());
        let mut next_block_id = 0usize;
        for subband in subbands {
            let quant = subband_quants
                .iter()
                .find(|quant| quant.resolution == subband.resolution && quant.band == subband.band)
                .copied()
                .ok_or_else(|| {
                    Jp2LamError::EncodeFailed(format!(
                        "missing quantization parameters for resolution={} band={:?}",
                        subband.resolution, subband.band
                    ))
                })?;
            let base_weight = rate::wavefront_weight(
                context.plan.num_resolutions,
                subband.resolution,
                subband.band,
                quant,
                precision,
                component_weight,
                context.plan.rate_mode != crate::plan::RateMode::DocumentTrim,
            );
            // Additional detail weighting was calibrated for hard caps only.
            let weight = if matches!(
                context.plan.rate_mode,
                crate::plan::RateMode::ExplicitTarget
            ) {
                wavefront_detail_weight(
                    base_weight,
                    component_index,
                    subband.resolution,
                    subband.band,
                    context.plan.num_resolutions,
                )
            } else {
                base_weight
            };
            // LL calibration for shallow or tiled requests.
            let weight = scale_ll_weight(subband.band, weight, ll_scale);
            bands.push(WavefrontBandGeometry {
                resolution: subband.resolution,
                band: subband.band,
                quant,
                max_bitplanes: guard_bits.saturating_sub(1).saturating_add(quant.exponent),
                weight,
                blocks: codeblock_rects_for_subband(
                    &subband,
                    context.plan.code_block_size,
                    &mut next_block_id,
                ),
            });
        }
        components.push(bands);
    }
    Ok(components)
}

/// Construct one wavefront cursor, rejecting geometry and magnitudes the lazy
/// cursor cannot represent honestly.
///
/// [`t1::cursor::BlockCursor::new`] marks an out-of-bounds rectangle as
/// unavailable but reports zero magnitude bit planes for a plane whose stride
/// or length does not cover the rectangle, which would silently encode an
/// all-zero block. Reject those here instead. A magnitude bit-plane count of
/// 32 means a sample was `i32::MIN` (no sign bit left in the packed form) or
/// otherwise unsupported.
fn make_wavefront_cursor<'a>(
    plane: &'a NativeComponentCoefficients,
    rect: CodeBlockRect,
    max_bitplanes: u8,
) -> Result<t1::cursor::BlockCursor<'a>> {
    let width = rect.x1.saturating_sub(rect.x0) as usize;
    let height = rect.y1.saturating_sub(rect.y0) as usize;
    let plane_len = plane
        .width
        .checked_mul(plane.height)
        .ok_or_else(|| Jp2LamError::EncodeFailed("coefficient plane size overflow".into()))?;
    if width == 0
        || height == 0
        || rect.x1 as usize > plane.width
        || rect.y1 as usize > plane.height
        || plane.data.len() != plane_len
    {
        return Err(Jp2LamError::EncodeFailed(format!(
            "wavefront code-block {}x{}..{}x{} is invalid for a {}x{} coefficient plane of {} samples",
            rect.x0,
            rect.y0,
            rect.x1,
            rect.y1,
            plane.width,
            plane.height,
            plane.data.len()
        )));
    }
    let cursor = t1::cursor::BlockCursor::new(&plane.data, plane.width, rect, max_bitplanes);
    if cursor.magnitude_bitplanes() == 32 {
        return Err(Jp2LamError::EncodeFailed(format!(
            "wavefront code-block {}x{}..{}x{} has a coefficient magnitude outside the supported range",
            rect.x0, rect.y0, rect.x1, rect.y1
        )));
    }
    Ok(cursor)
}

/// Seeded cursors plus their flat weights and packet band tree.
struct WavefrontCursorSet<'a> {
    cursors: Vec<t1::cursor::BlockCursor<'a>>,
    weights: Vec<f64>,
    components: Vec<Vec<t2::FrontierBand>>,
}

/// Seed one owned cursor per code block straight from the floating-point DWT
/// plane, fusing quantization and the packed gather.
///
/// The first three components (the colour transform) are prepared in parallel
/// when the old wavefront parallelism is allowed, and each component job drops
/// its own floating plane as soon as its seeds complete, so no full raw
/// coefficient set is retained. Block seeding is a pure per-block reduction
/// and runs on the pool too. Ordered indexed collections keep the flat raster
/// order the packet bands require, and seeds are moved, never duplicated, into
/// the final cursor set.
fn seed_wavefront_cursors(
    backend: &NativeBackend,
    context: &EncodeContext<'_>,
    tile: TileRect,
    geometry: &[Vec<WavefrontBandGeometry>],
) -> Result<WavefrontCursorSet<'static>> {
    let mut retained_bytes = 0usize;
    seed_wavefront_cursors_retained(backend, context, tile, geometry, &mut retained_bytes)
}

/// [`seed_wavefront_cursors`] sharing retained seed storage across tiles.
///
/// `retained_bytes` starts as the packed seed columns still live from earlier
/// tiles and is advanced by this tile's seeds, so every recorded peak includes
/// the whole simultaneous cursor set rather than one tile in isolation.
fn seed_wavefront_cursors_retained(
    backend: &NativeBackend,
    context: &EncodeContext<'_>,
    tile: TileRect,
    geometry: &[Vec<WavefrontBandGeometry>],
    retained_bytes: &mut usize,
) -> Result<WavefrontCursorSet<'static>> {
    let mct = native_use_mct(&context.plan) && context.plan.component_count >= 3;
    let inputs = if mct {
        Some(IctTileInputs::load(
            context,
            tile.x0,
            tile.y0,
            tile.width(),
            tile.height(),
        )?)
    } else {
        None
    };
    let head = if mct { 3.min(geometry.len()) } else { 0 };

    // Returns the component's seeded cursors and the f32 plane bytes it held.
    let work = |component_index: usize| -> Result<(Vec<t1::cursor::BlockCursor<'static>>, usize)> {
        let bands = &geometry[component_index];
        let component = &context.plan.components[component_index];
        let dwt = match inputs.as_ref().filter(|_| component_index < 3) {
            Some(inputs) => {
                let data = inputs.output_component(component_index)?;
                backend.forward_dwt_97_from_input(
                    context,
                    component_index,
                    tile.x0,
                    tile.y0,
                    tile.width(),
                    tile.height(),
                    data,
                )?
            }
            None => {
                let tc = tile_component_rect(&tile, component_index as u16, component);
                let data = irreversible_input_component_rect(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                )?;
                backend.forward_dwt_97_from_input(
                    context,
                    component_index,
                    tc.x0,
                    tc.y0,
                    tc.width(),
                    tc.height(),
                    data,
                )?
            }
        };

        let jobs = wavefront_seed_jobs(
            bands,
            component.precision,
            context.plan.component_subband_quants(component_index),
            &dwt,
        )?;

        let seeded: Vec<t1::cursor::BlockCursor<'static>> = {
            let make = |job: &SeedJob| {
                t1::cursor::BlockCursor::from_quantized_plane(
                    &dwt.data,
                    dwt.width,
                    job.rect,
                    job.max_bitplanes,
                    job.step,
                )
            };
            if wavefront_parallel(context) && jobs.len() >= WAVEFRONT_PARALLEL_BLOCK_THRESHOLD {
                use rayon::prelude::*;
                jobs.par_iter().map(make).collect()
            } else {
                jobs.iter().map(make).collect()
            }
        };

        let plane_bytes = dwt.data.len().saturating_mul(std::mem::size_of::<f32>());
        drop(dwt);
        Ok((seeded, plane_bytes))
    };

    let mut seeded_components: Vec<Vec<t1::cursor::BlockCursor<'static>>> =
        Vec::with_capacity(geometry.len());
    if wavefront_parallel(context) && head > 0 {
        use rayon::prelude::*;
        // Indexed parallel collection keeps component order deterministic.
        let seeded: Vec<(Vec<t1::cursor::BlockCursor<'static>>, usize)> =
            (0..head).into_par_iter().map(work).collect::<Result<_>>()?;
        let planes = seeded
            .iter()
            .fold(0usize, |sum, (_, plane)| sum.saturating_add(*plane));
        let seeds = (0..head).fold(0usize, |sum, component_index| {
            sum.saturating_add(packed_seed_bytes(&geometry[component_index]))
        });
        // Conservative upper bound on coefficient storage while the head runs:
        // every still-live seed from earlier tiles, every head plane and every
        // head seed set could be live at once. The counter covers coefficient
        // storage only (packed seed columns and floating planes); it excludes
        // stripe flag grids, other cursor metadata, allocator overhead and the
        // colour transform's inputs, and it is not process RSS.
        crate::encode::counters::record_dwt_coefficients(
            retained_bytes.saturating_add(planes).saturating_add(seeds),
        );
        *retained_bytes = retained_bytes.saturating_add(seeds);
        seeded_components.extend(seeded.into_iter().map(|(blocks, _)| blocks));
    } else {
        // One worker, or no colour transform: the original serial order.
        for (component_index, bands) in geometry.iter().enumerate().take(head) {
            let (blocks, plane_bytes) = work(component_index)?;
            *retained_bytes = retained_bytes.saturating_add(packed_seed_bytes(bands));
            // Exact coefficient storage for one job at a time: retained seeds
            // plus its plane.
            crate::encode::counters::record_dwt_coefficients(
                retained_bytes.saturating_add(plane_bytes),
            );
            seeded_components.push(blocks);
        }
    }
    for (component_index, bands) in geometry.iter().enumerate().skip(head) {
        let (blocks, plane_bytes) = work(component_index)?;
        *retained_bytes = retained_bytes.saturating_add(packed_seed_bytes(bands));
        crate::encode::counters::record_dwt_coefficients(
            retained_bytes.saturating_add(plane_bytes),
        );
        seeded_components.push(blocks);
    }

    let set = assemble_wavefront_cursors(geometry, seeded_components)?;
    // Every floating plane is gone; only the packed seed columns (coefficient
    // storage) are retained.
    crate::encode::counters::record_dwt_coefficients(*retained_bytes);
    Ok(set)
}

/// Flatten the ordered seeded components into the cursor set and packet tree.
fn assemble_wavefront_cursors(
    geometry: &[Vec<WavefrontBandGeometry>],
    seeded_components: Vec<Vec<t1::cursor::BlockCursor<'static>>>,
) -> Result<WavefrontCursorSet<'static>> {
    let block_count: usize = geometry
        .iter()
        .flat_map(|bands| bands.iter())
        .map(|band| band.blocks.len())
        .sum();
    let mut cursors = Vec::with_capacity(block_count);
    let mut weights = Vec::with_capacity(block_count);
    let mut components = Vec::with_capacity(geometry.len());
    let mut seeded_components = seeded_components.into_iter();
    for bands in geometry {
        let mut seeded = seeded_components
            .next()
            .expect("seeded component count matches geometry")
            .into_iter();
        let mut frontier_bands = Vec::with_capacity(bands.len());
        for band in bands {
            let mut frontier_blocks = Vec::with_capacity(band.blocks.len());
            for &rect in &band.blocks {
                let cursor = seeded.next().expect("seeded cursor count matches geometry");
                push_seeded_block(
                    cursor,
                    rect,
                    band.weight,
                    &mut frontier_blocks,
                    &mut cursors,
                    &mut weights,
                )?;
            }
            frontier_bands.push(t2::FrontierBand {
                resolution: band.resolution,
                blocks: frontier_blocks,
            });
        }
        components.push(frontier_bands);
    }
    debug_assert!(seeded_components.next().is_none());
    debug_assert_eq!(cursors.len(), block_count);
    Ok(WavefrontCursorSet {
        cursors,
        weights,
        components,
    })
}

/// Append one seeded block, rejecting magnitudes the packed form cannot hold.
fn push_seeded_block(
    cursor: t1::cursor::BlockCursor<'static>,
    rect: CodeBlockRect,
    weight: f64,
    frontier_blocks: &mut Vec<(usize, u8)>,
    cursors: &mut Vec<t1::cursor::BlockCursor<'static>>,
    weights: &mut Vec<f64>,
) -> Result<()> {
    if cursor.magnitude_bitplanes() == 32 {
        return Err(Jp2LamError::EncodeFailed(format!(
            "wavefront code-block {}x{}..{}x{} has a coefficient magnitude outside the supported range",
            rect.x0, rect.y0, rect.x1, rect.y1
        )));
    }
    frontier_blocks.push((rect.y0 as usize, cursor.zero_bitplanes()));
    cursors.push(cursor);
    weights.push(weight);
    Ok(())
}

/// One code block's quantized seed parameters.
struct SeedJob {
    rect: CodeBlockRect,
    max_bitplanes: u8,
    step: f32,
}

/// Build the per-block seed jobs for one component, validating every rectangle
/// against the floating plane it will be gathered from.
fn wavefront_seed_jobs(
    bands: &[WavefrontBandGeometry],
    precision: u32,
    subband_quants: &[SubbandQuant],
    dwt: &UnquantizedComponentDwt,
) -> Result<Vec<SeedJob>> {
    let plane_len = dwt
        .width
        .checked_mul(dwt.height)
        .ok_or_else(|| Jp2LamError::EncodeFailed("coefficient plane size overflow".into()))?;
    let mut jobs = Vec::new();
    for band in bands {
        let step = subband_quant_step(precision, band.resolution, band.band, subband_quants)?;
        for &rect in &band.blocks {
            // Inverted rectangles saturate to zero and are rejected below.
            let width = rect.x1.saturating_sub(rect.x0);
            let height = rect.y1.saturating_sub(rect.y0);
            let width_usize = width as usize;
            let height_usize = height as usize;
            if width_usize == 0
                || height_usize == 0
                || rect.x1 as usize > dwt.width
                || rect.y1 as usize > dwt.height
                || dwt.data.len() != plane_len
            {
                return Err(Jp2LamError::EncodeFailed(format!(
                    "wavefront code-block {}x{}..{}x{} is invalid for a {}x{} coefficient plane of {} samples",
                    rect.x0,
                    rect.y0,
                    rect.x1,
                    rect.y1,
                    dwt.width,
                    dwt.height,
                    dwt.data.len()
                )));
            }
            jobs.push(SeedJob {
                rect,
                max_bitplanes: band.max_bitplanes,
                step,
            });
        }
    }
    Ok(jobs)
}

/// One code block's samples copied row-major into a block-local plane.
#[cfg(test)]
fn block_reference(plane: &NativeComponentCoefficients, rect: CodeBlockRect) -> Vec<i32> {
    let width = (rect.x1 - rect.x0) as usize;
    let height = (rect.y1 - rect.y0) as usize;
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        let start = (rect.y0 as usize + y) * plane.width + rect.x0 as usize;
        out.extend_from_slice(&plane.data[start..start + width]);
    }
    out
}

/// Bytes of a component's packed seed columns: one `[u32; 4]` per four rows.
fn packed_seed_bytes(bands: &[WavefrontBandGeometry]) -> usize {
    bands
        .iter()
        .flat_map(|band| band.blocks.iter())
        .fold(0usize, |sum, rect| {
            let width = rect.x1.saturating_sub(rect.x0) as usize;
            let height = rect.y1.saturating_sub(rect.y0) as usize;
            sum.saturating_add(
                width
                    .saturating_mul(height.div_ceil(4))
                    .saturating_mul(std::mem::size_of::<[u32; 4]>()),
            )
        })
}

/// Apply the multi-tile LL weight calibration to one band weight.
///
/// Scope: multi-tile exact-rate only. It is applied to the final weight, after
/// the empirical finest-detail and chroma factors have been folded in, so the
/// multiplication order matches the calibrated measurement. One global lambda
/// serves every tile, so a smooth coarse tile can lose most of its rate to
/// highly textured neighbours; boosting the LL band by `sqrt(2)` was measured
/// to counteract that. `1.0` leaves every weight bit-identical, so single-tile
/// paths are unchanged. No other subband is scaled.
fn scale_ll_weight(band: crate::plan::BandOrientation, weight: f64, ll_scale: f64) -> f64 {
    if band != crate::plan::BandOrientation::Ll || ll_scale == 1.0 {
        return weight;
    }
    // The calibration was measured with f32 LL weights, so round the product
    // through f32 to reproduce those measured decisions. Non-LL weights and the
    // unit scale never enter this branch.
    f64::from((weight as f32) * (ll_scale as f32))
}

/// Group an already committed selection into nested prefixes. Only
/// pass positions and cumulative distortion survive alongside the codewords.
fn finish_captured_layers(
    context: &EncodeContext<'_>,
    geometry: &[Vec<WavefrontBandGeometry>],
    mut packets: t2::LayeredPackets,
    mut cursors: Vec<t1::cursor::BlockCursor<'_>>,
    header_bytes: usize,
    cap: Option<usize>,
) -> Result<crate::t2::TilePartPayload> {
    let plan = &context.plan;
    let mut captures = Vec::with_capacity(cursors.len());
    let mut counts = Vec::with_capacity(cursors.len());
    for cursor in &mut cursors {
        let passes = cursor.selected().passes;
        let history = cursor.take_capture();
        if history.len() != usize::from(passes) {
            return Err(Jp2LamError::EncodeFailed(
                "incomplete progressive pass capture".into(),
            ));
        }
        captures.push(history);
        counts.push(passes);
    }
    let bodies = finish_wavefront_cursors(cursors);
    let total = bodies.iter().map(|b| b.len() as u64).sum();
    let targets = layer_body_targets(&plan.layer_plan, total, || {
        let headers = packets.single_header_bytes(&counts, &bodies);
        // One tile. SOC + SOT + SOD + EOC cost 2 + 12 + 2 + 2 bytes.
        let stream = header_bytes
            .checked_add(18)
            .and_then(|n| n.checked_add(headers))
            .and_then(|n| n.checked_add(usize::try_from(total).ok()?))
            .ok_or_else(|| Jp2LamError::EncodeFailed("progressive length overflow".into()))?;
        Ok(complete_output_len_for_codestream(context, stream)? - total)
    })?;
    let mut curves = Vec::with_capacity(counts.len());
    for (component, bands) in geometry.iter().enumerate() {
        let precision = plan.components[component].precision;
        let weight = pcrd_component_weight(context, component);
        for band in bands {
            for _ in &band.blocks {
                let id = curves.len();
                let curve = rate::captured_curve(
                    id,
                    &captures[id],
                    &bodies[id],
                    plan.num_resolutions,
                    band.quant,
                    precision,
                    weight,
                )
                .map_err(|error| Jp2LamError::EncodeFailed(error.to_string()))?;
                curves.push(curve);
            }
        }
    }
    let layers = nested_layer_counts(&curves, counts, &targets)?;
    packets.finish_captured(&layers, &captures, bodies, cap)
}

/// Terminate every cursor once, counting only bodies that actually emit bytes.
fn finish_wavefront_cursors(cursors: Vec<t1::cursor::BlockCursor<'_>>) -> Vec<Vec<u8>> {
    let mut bodies = Vec::with_capacity(cursors.len());
    for cursor in cursors {
        let body = cursor.finish();
        #[cfg(feature = "counters")]
        if !body.is_empty() {
            crate::encode::counters::record_wavefront_flush();
        }
        bodies.push(body);
    }
    bodies
}

/// One SOT/SOD tile-part with a checked `Psot` length.
fn wavefront_tile_part(tile_index: u16, payload: crate::t2::TilePartPayload) -> Result<TilePart> {
    let tile_part_len = 14usize
        .checked_add(payload.byte_len())
        .ok_or_else(|| Jp2LamError::EncodeFailed("wavefront tile-part length overflow".into()))?;
    u32::try_from(tile_part_len).map_err(|_| {
        Jp2LamError::EncodeFailed("wavefront tile-part length exceeds Psot range".into())
    })?;
    Ok(TilePart {
        header: TilePartHeader {
            tile_index,
            part_index: 0,
            total_parts: 1,
        },
        header_segments: Vec::new(),
        payload,
    })
}

/// Convert one driven cursor into a stored Tier-1 code block.
///
/// The cursor is flushed exactly once here, at its selected endpoint.
fn layered_code_block(
    mut cursor: t1::cursor::BlockCursor<'_>,
    band: &WavefrontBandGeometry,
    rect: CodeBlockRect,
    tile_index: u16,
) -> Result<t1::NativeEncodedTier1CodeBlock> {
    let selected = cursor.selected().passes;
    let magnitude = cursor.magnitude_bitplanes();
    let zero = cursor.zero_bitplanes();
    let captures = cursor.take_capture();
    if captures.len() != usize::from(selected) {
        return Err(Jp2LamError::EncodeFailed(format!(
            "layered slope captured {} passes but committed {selected}",
            captures.len()
        )));
    }
    let payload = cursor.finish();
    #[cfg(feature = "counters")]
    if !payload.is_empty() {
        crate::encode::counters::record_wavefront_flush();
    }
    Ok(t1::NativeEncodedTier1CodeBlock {
        tile_index,
        resolution: band.resolution,
        band: band.band,
        x0: rect.x0 as usize,
        y0: rect.y0 as usize,
        x1: rect.x1 as usize,
        y1: rect.y1 as usize,
        magnitude_bitplanes: magnitude,
        zero_bitplanes: zero,
        // QualityLambda only (never perceptual): layer splitting calls
        // `curves_from_stored_layout(..., perceptual=false)`, so `block_class`
        // and `distortion_hint` are never consulted. `newly_significant` /
        // `significant_before` are PCRD metadata too; packet headers use only
        // `length` and `is_terminated`.
        block_class: crate::profile::BlockClass::Flat,
        passes: captured_passes(&captures, &payload, magnitude)?,
        payload,
    })
}

/// Turn captured cursor passes into stored Tier-1 pass metadata.
///
/// Intermediate lengths are the conservative MQ continuation prefix
/// (`numbytes + MQ_PASS_PENDING_BYTES`, clipped to the terminated payload),
/// never the exact flush length. The last retained pass owns the remainder of
/// the single terminated segment, so the terminal bytes are signaled once.
fn captured_passes(
    captures: &[t1::cursor::CapturedPass],
    payload: &[u8],
    magnitude_bitplanes: u8,
) -> Result<Vec<t1::NativeEncodedTier1Pass>> {
    let total = payload.len();
    let top = magnitude_bitplanes.saturating_sub(1);
    let last = captures.len().saturating_sub(1);
    let mut passes = Vec::with_capacity(captures.len());
    let mut previous_length = 0usize;
    let mut previous_distortion = 0.0f64;
    for (index, captured) in captures.iter().enumerate() {
        let cumulative_length = if index == last {
            total
        } else {
            captured
                .conservative_prefix_end(payload, previous_length)
                .max(previous_length)
        };
        if cumulative_length < previous_length || cumulative_length > total {
            return Err(Jp2LamError::EncodeFailed(format!(
                "layered pass {index} length {cumulative_length} is outside {previous_length}..={total}"
            )));
        }
        let (kind, bitplane) = pass_kind_and_plane(index, top);
        let pass_index = u16::try_from(index)
            .map_err(|_| Jp2LamError::EncodeFailed("pass index exceeds u16".into()))?;
        passes.push(t1::NativeEncodedTier1Pass {
            kind,
            bitplane,
            pass_index,
            coding_mode: t1::NativeTier1PassCodingMode::Mq,
            termination: t1::NativeTier1PassTermination::TermAll,
            segmark: false,
            is_terminated: index == last,
            newly_significant: 0,
            significant_before: 0,
            length: cumulative_length - previous_length,
            cumulative_length,
            distortion_hint: 0,
            mse_numerator: (captured.distortion - previous_distortion).max(0.0),
        });
        previous_length = cumulative_length;
        previous_distortion = captured.distortion;
    }
    Ok(passes)
}

/// Annex D pass kind and bit plane for a zero-based pass index.
fn pass_kind_and_plane(index: usize, top: u8) -> (t1::NativeTier1PassKind, u8) {
    if index == 0 {
        return (t1::NativeTier1PassKind::Cleanup, top);
    }
    let step = index - 1;
    let kind = match step % 3 {
        0 => t1::NativeTier1PassKind::SignificancePropagation,
        1 => t1::NativeTier1PassKind::MagnitudeRefinement,
        _ => t1::NativeTier1PassKind::Cleanup,
    };
    let drop = u8::try_from(step / 3).unwrap_or(u8::MAX);
    (kind, top.saturating_sub(1).saturating_sub(drop))
}

/// Build the packet-frontier component tree from flat cursors and geometry.
///
/// Cursors and geometry share the component -> band -> raster order, so one
/// running index reconstructs each band's block list.
#[cfg(test)]
fn frontier_components(
    geometry: &[Vec<WavefrontBandGeometry>],
    cursors: &[t1::cursor::BlockCursor<'_>],
) -> Vec<Vec<t2::FrontierBand>> {
    let mut components = Vec::with_capacity(geometry.len());
    let mut next = 0usize;
    for bands in geometry {
        let mut frontier_bands = Vec::with_capacity(bands.len());
        for band in bands {
            let mut blocks = Vec::with_capacity(band.blocks.len());
            for &rect in &band.blocks {
                blocks.push((rect.y0 as usize, cursors[next].zero_bitplanes()));
                next += 1;
            }
            frontier_bands.push(t2::FrontierBand {
                resolution: band.resolution,
                blocks,
            });
        }
        components.push(frontier_bands);
    }
    components
}

#[cfg(test)]
fn orientation_name(band: crate::plan::BandOrientation) -> &'static str {
    use crate::plan::BandOrientation;
    match band {
        BandOrientation::Ll => "LL",
        BandOrientation::Hl => "HL",
        BandOrientation::Lh => "LH",
        BandOrientation::Hh => "HH",
    }
}

fn stored_all_pass_selection(layout: &StoredTier1Layout) -> Result<t1::NativeTier1SelectionLayout> {
    let mut next_block = 0usize;
    let selected = layout
        .bands
        .iter()
        .flat_map(|band| &band.blocks)
        .map(|block| u16::try_from(block.passes.len()))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| Jp2LamError::EncodeFailed("Tier-1 pass count exceeds u16".into()))?;
    stored_selection_layout_from_flat(layout, &selected, &mut next_block)
}

fn stored_selection_layout_from_flat(
    layout: &StoredTier1Layout,
    flat_selected_passes: &[u16],
    next_block: &mut usize,
) -> Result<t1::NativeTier1SelectionLayout> {
    let mut bands = Vec::with_capacity(layout.bands.len());
    for band in &layout.bands {
        let mut selected_passes = Vec::with_capacity(band.blocks.len());
        for block in &band.blocks {
            let desired = flat_selected_passes
                .get(*next_block)
                .copied()
                .ok_or_else(|| {
                    Jp2LamError::EncodeFailed("global PCRD block count mismatch".into())
                })?;
            *next_block += 1;
            let mut retain = usize::from(desired).min(block.passes.len());
            while retain > 0 && block.passes[retain - 1].cumulative_length == 0 {
                retain -= 1;
            }
            selected_passes.push(retain as u16);
        }
        bands.push(t1::NativeTier1SelectionBand {
            resolution: band.resolution,
            band: band.band,
            selected_passes,
        });
    }
    Ok(t1::NativeTier1SelectionLayout { bands })
}

#[cfg(test)]
fn selection_layout_from_flat(
    layout: &t1::NativeEncodedTier1Layout,
    flat_selected_passes: &[u16],
) -> Result<t1::NativeTier1SelectionLayout> {
    let expected_block_count = layout
        .bands
        .iter()
        .map(|band| band.blocks.len())
        .sum::<usize>();
    if flat_selected_passes.len() != expected_block_count {
        return Err(Jp2LamError::EncodeFailed(format!(
            "PCRD block count mismatch: expected {expected_block_count}, got {}",
            flat_selected_passes.len()
        )));
    }

    let mut block_id = 0usize;
    let mut bands = Vec::with_capacity(layout.bands.len());
    for band in &layout.bands {
        let mut selected_passes = Vec::with_capacity(band.blocks.len());
        for block in &band.blocks {
            selected_passes.push(sanitized_selected_passes(
                block,
                usize::from(flat_selected_passes[block_id]),
            ));
            block_id += 1;
        }
        bands.push(t1::NativeTier1SelectionBand {
            resolution: band.resolution,
            band: band.band,
            selected_passes,
        });
    }
    Ok(t1::NativeTier1SelectionLayout { bands })
}

fn sanitized_selected_passes(block: &t1::NativeEncodedTier1CodeBlock, desired: usize) -> u16 {
    let mut retain = desired.min(block.passes.len());
    while retain > 0 && block.passes[retain - 1].cumulative_length == 0 {
        retain -= 1;
    }
    retain as u16
}

fn pcrd_component_weight(context: &EncodeContext<'_>, component_index: usize) -> f64 {
    if matches!(
        context.plan.extended_color_encoding,
        ExtendedColorEncoding::Sycc
    ) {
        return crate::dwt::norms::sycc_component_weight(component_index);
    }
    if !context.plan.use_mct
        || !matches!(
            context.plan.extended_color_encoding,
            ExtendedColorEncoding::Srgb
        )
        || !matches!(context.plan.color_encoding, ColorEncoding::Srgb)
    {
        return 1.0;
    }

    match component_index {
        0 => 1.0,
        // Annex G inverse ICT maps component errors into RGB as:
        //   eR = eY + 1.402 eCr
        //   eG = eY - 0.34413 eCb - 0.71414 eCr
        //   eB = eY + 1.772 eCb
        // Under the additive/uncorrelated-error approximation in Annex J.14.3,
        // RGB squared-error weights are the squared column norms of that matrix.
        // Normalize by Y's norm²=3 so the quality-lambda scale remains stable.
        1 => (0.344_13f64.powi(2) + 1.772f64.powi(2)) / 3.0,
        2 => (1.402f64.powi(2) + 0.714_14f64.powi(2)) / 3.0,
        _ => 1.0,
    }
}

/// Build contrast mask map from the luma component (or subtractive ink density for CMYK).
fn build_luma_contrast_mask(context: &EncodeContext<'_>) -> Option<ContrastMaskMap> {
    let width = context.image.width as usize;
    let height = context.image.height as usize;
    if matches!(
        context.plan.extended_color_encoding,
        ExtendedColorEncoding::IccProfile {
            component_model: ExtendedIccComponentModel::Rgb,
            ..
        }
    ) {
        return None;
    }
    let precision = context.plan.components.first()?.precision;
    let sample_max = ((1u32 << precision) - 1) as f64;
    let to_mask_u8 = |sample: f64| (sample * 255.0 / sample_max).clamp(0.0, 255.0) as u8;
    let params = ContrastMaskParams::default();

    match context.image.colorspace {
        ColorSpace::Gray | ColorSpace::YCbCr | ColorSpace::Yuv => {
            let luma: Vec<u8> = context
                .load_component_i32(0)
                .ok()?
                .into_iter()
                .map(|value| to_mask_u8(f64::from(value)))
                .collect();
            if luma.len() != width * height {
                return None;
            }
            Some(build_contrast_mask_map_from_luma_u8(
                &luma, width, height, params,
            ))
        }
        ColorSpace::Srgb => {
            if context.image.components.len() < 3 {
                return None;
            }
            let r = context.load_component_i32(0).ok()?;
            let g = context.load_component_i32(1).ok()?;
            let b = context.load_component_i32(2).ok()?;
            let luma: Vec<u8> = r
                .iter()
                .zip(g.iter())
                .zip(b.iter())
                .map(|((&r, &g), &b)| {
                    to_mask_u8(0.299 * r as f64 + 0.587 * g as f64 + 0.114 * b as f64)
                })
                .collect();
            if luma.len() != width * height {
                return None;
            }
            Some(build_contrast_mask_map_from_luma_u8(
                &luma, width, height, params,
            ))
        }
        ColorSpace::Cmyk => build_cmyk_contrast_mask(context, width, height, sample_max, params),
        _ => None,
    }
}

fn build_cmyk_contrast_mask(
    context: &EncodeContext<'_>,
    width: usize,
    height: usize,
    sample_max: f64,
    params: ContrastMaskParams,
) -> Option<ContrastMaskMap> {
    if context.image.components.len() < 4 || sample_max <= 0.0 {
        return None;
    }
    let c = context.load_component_i32(0).ok()?;
    let m = context.load_component_i32(1).ok()?;
    let y = context.load_component_i32(2).ok()?;
    let k = context.load_component_i32(3).ok()?;
    let to_u8 = |sample: f64| (sample * 255.0 / sample_max).clamp(0.0, 255.0) as u8;
    let ink: Vec<u8> = c
        .iter()
        .zip(m.iter())
        .zip(y.iter())
        .zip(k.iter())
        .map(|(((&c, &m), &y), &k)| {
            let k_frac = (k as f64 / sample_max).clamp(0.0, 1.0);
            let cmy_luma = 0.299 * c as f64 + 0.587 * m as f64 + 0.114 * y as f64;
            let density = cmy_luma * (1.0 - k_frac) + k as f64;
            to_u8(density)
        })
        .collect();
    if ink.len() != width * height {
        return None;
    }
    Some(build_contrast_mask_map_from_subtractive_ink_u8(
        &ink, width, height, params,
    ))
}

#[cfg(test)]
fn contrast_weight_for_stored_block(
    mask: &ContrastMaskMap,
    layout: &StoredTier1Layout,
    tile: TileRect,
    num_resolutions: u8,
    block_id: usize,
) -> Option<f64> {
    rate::contrast_weight_for_stored_block(
        layout,
        Some(mask),
        tile.x0 as usize,
        tile.y0 as usize,
        num_resolutions,
        block_id,
    )
}

fn native_emit_plan(plan: &EncodingPlan) -> EncodingPlan {
    let mut adjusted = plan.clone();
    adjusted.use_mct = native_use_mct(plan);
    adjusted
}

fn native_use_mct(plan: &EncodingPlan) -> bool {
    plan.use_mct
}

/// Bytes retained for a full-image unquantized 9/7 cache, plus the largest
/// tile's source peak while the cache is being filled. `None` means overflow.
pub(crate) fn unquantized_dwt_retention_bytes(
    plan: &EncodingPlan,
    tile_rects: &[TileRect],
) -> Option<usize> {
    let sample = std::mem::size_of::<f32>();
    let mut cache_bytes = 0usize;
    let mut max_source_peak = 0usize;
    let mct = native_use_mct(plan);
    for tile in tile_rects {
        let mut tile_cache = 0usize;
        let mut tile_source = 0usize;
        let trailing_start = if mct {
            let pixels = usize::try_from(tile.width())
                .ok()?
                .checked_mul(usize::try_from(tile.height()).ok()?)?;
            let plane = pixels.checked_mul(sample)?;
            tile_cache = plane.checked_mul(3)?;
            tile_source = plane.checked_mul(3)?;
            3usize
        } else {
            0usize
        };
        for (component_index, component) in plan.components.iter().enumerate().skip(trailing_start)
        {
            let tc = tile_component_rect(tile, component_index as u16, component);
            let pixels = usize::try_from(tc.width())
                .ok()?
                .checked_mul(usize::try_from(tc.height()).ok()?)?;
            let plane = pixels.checked_mul(sample)?;
            tile_cache = tile_cache.checked_add(plane)?;
            tile_source = tile_source.max(plane);
        }
        cache_bytes = cache_bytes.checked_add(tile_cache)?;
        max_source_peak = max_source_peak.max(tile_source);
    }
    cache_bytes.checked_add(max_source_peak)
}

/// Whether the perceptual search may keep unquantized DWT planes for every tile.
///
/// No declared `max_working_memory` means the default unbounded path: cache.
/// A declared budget that cannot hold the cache plus one tile's source peak
/// falls back to recomputing the forward transform per outer rung.
pub(crate) fn unquantized_dwt_cache_fits(plan: &EncodingPlan, tile_rects: &[TileRect]) -> bool {
    match plan.resource_limits.max_working_memory {
        None => true,
        Some(limit) => unquantized_dwt_retention_bytes(plan, tile_rects)
            .map(|required| required <= limit)
            .unwrap_or(false),
    }
}

/// Whether component-level Rayon jobs are permitted for this encode.
///
/// Conservative by construction: it needs more than one component, no
/// `max_threads == 1` pin, and an explicitly declared `max_working_memory` that
/// can hold every component's preparation floor at once. With no declared
/// budget it returns `false`, so the default remains the bounded-memory
/// sequential path.
fn allow_component_parallelism(context: &EncodeContext<'_>) -> bool {
    let component_count = usize::from(context.plan.component_count);
    if component_count <= 1 || context.plan.resource_limits.max_threads == Some(1) {
        return false;
    }

    let Some(limit) = context.plan.resource_limits.max_working_memory else {
        return false;
    };

    component_parallel_working_memory_floor(&context.plan)
        .map(|required| limit >= required)
        .unwrap_or(false)
}

/// Conservative lower bound for enabling component-level parallelism.
///
/// The active native component encoder still materializes a full transformed
/// component plane. During sample preparation it also overlaps a source-load
/// `i32` plane with the transformed output. For irreversible RGB ICT, producing
/// any one output component currently loads R, G, and B at once. Only enable
/// component-level Rayon jobs when the declared working-memory budget can hold
/// every component's full-component preparation floor at the same time.
fn component_parallel_working_memory_floor(plan: &EncodingPlan) -> Option<usize> {
    let pixels = usize::try_from(plan.width)
        .ok()?
        .checked_mul(usize::try_from(plan.height).ok()?)?;
    let components = usize::from(plan.component_count);
    let bytes_per_sample_plane = std::mem::size_of::<i32>();
    let preparation_planes_per_component = if native_use_mct(plan) {
        // R + G + B i32 inputs and one f32 ICT output. f32 and i32 are both 4
        // bytes, so this is four full planes per parallel component job.
        4usize
    } else {
        // One loaded i32 source plane plus one transformed coefficient plane.
        2usize
    };

    pixels
        .checked_mul(bytes_per_sample_plane)?
        .checked_mul(preparation_planes_per_component)?
        .checked_mul(components)
}

/// Sums of x, y, x², y² and xy over the 8×8 block whose top-left sample is
/// (`x0`, `y0`), in raster order.
#[inline]
fn block_moments_8x8(orig: &[f32], recon: &[f32], width: usize, y0: usize, x0: usize) -> [f64; 5] {
    const BLOCK: usize = 8;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut sum_xx = 0.0f64;
    let mut sum_yy = 0.0f64;
    let mut sum_xy = 0.0f64;

    for dy in 0..BLOCK {
        for dx in 0..BLOCK {
            let idx = (y0 + dy) * width + (x0 + dx);
            let x = orig[idx] as f64;
            let y = recon[idx] as f64;
            sum_x += x;
            sum_y += y;
            sum_xx += x * x;
            sum_yy += y * y;
            sum_xy += x * y;
        }
    }
    [sum_x, sum_y, sum_xx, sum_yy, sum_xy]
}

/// Mean SSIM over non-overlapping 8×8 luma blocks.
/// Wang et al. (2004), constants from the standard formulation.
fn mssim_8x8(orig: &[f32], recon: &[f32], width: usize, height: usize, sample_peak: f64) -> f64 {
    const BLOCK: usize = 8;
    let c1 = (0.01 * sample_peak).powi(2);
    let c2 = (0.03 * sample_peak).powi(2);

    let block_rows = height / BLOCK;
    let block_cols = width / BLOCK;
    if block_rows == 0 || block_cols == 0 {
        return 1.0;
    }

    let mut ssim_sum = 0.0f64;
    let n = (BLOCK * BLOCK) as f64;

    for br in 0..block_rows {
        for bc in 0..block_cols {
            let [sum_x, sum_y, sum_xx, sum_yy, sum_xy] =
                block_moments_8x8(orig, recon, width, br * BLOCK, bc * BLOCK);

            let ux = sum_x / n;
            let uy = sum_y / n;
            let sx2 = (sum_xx / n - ux * ux).max(0.0);
            let sy2 = (sum_yy / n - uy * uy).max(0.0);
            let sxy = sum_xy / n - ux * uy;

            let num = (2.0 * ux * uy + c1) * (2.0 * sxy + c2);
            let den = (ux * ux + uy * uy + c1) * (sx2 + sy2 + c2);
            ssim_sum += num / den;
        }
    }

    ssim_sum / (block_rows * block_cols) as f64
}

#[cfg(test)]
mod tests {
    use super::{
        IctTileInputs, NativeBackend, allow_component_parallelism,
        component_parallel_working_memory_floor, contrast_weight_for_stored_block,
        forward_dwt_call_count, forward_dwt_calls, irreversible_input_component_rect,
        reset_forward_dwt_calls,
    };
    use crate::encode::block_store::EncodedBlockStore;
    use crate::encode::context::EncodeContext;
    use crate::model::{
        ColorSpace, Component, EncodeOptions, Image, OutputFormat, Preset, ResourceLimits,
    };
    use crate::perceptual::{ContrastMask, ContrastMaskMap};
    use crate::tiling::TileRect;

    #[test]
    fn equivalent_explicit_budgets_share_quantizers_and_bytes() {
        use crate::model::RateControl;
        let pixels = (0..128 * 128 * 3)
            .map(|i| (i * 37 + i / 17) as u8)
            .collect::<Vec<_>>();
        let image = Image::from_rgb_bytes(128, 128, &pixels).unwrap();
        let encode = |rate| {
            let options = EncodeOptions {
                rate_control: Some(rate),
                ..Default::default()
            };
            let ctx = EncodeContext::new(&image, &options).unwrap();
            assert_eq!(ctx.plan.quant_scale, 0.5);
            NativeBackend.prepare_codestream_bytes(&ctx).unwrap()
        };
        let bytes = encode(RateControl::TargetBytes(2048));
        assert!(bytes.len() <= 2048);
        assert_eq!(bytes, encode(RateControl::TargetBitsPerPixel(1.0)));
        assert_eq!(bytes, encode(RateControl::CompressionRatio(24.0)));
    }

    #[test]
    fn underfill_retries_once_with_fine_headers_under_both_memory_limits() {
        use crate::model::RateControl;
        let mut pixels = vec![240; 128 * 128];
        for row in pixels.chunks_exact_mut(128) {
            row[38] = 8;
        }
        let image = Image::from_gray_bytes(128, 128, &pixels).unwrap();
        let encode = |max_working_memory| {
            let options = EncodeOptions {
                rate_control: Some(RateControl::TargetBytes(8192)),
                resource_limits: ResourceLimits {
                    max_working_memory,
                    ..Default::default()
                },
                ..Default::default()
            };
            let ctx = EncodeContext::new(&image, &options).unwrap();
            assert_eq!(ctx.plan.quant_scale, 0.25);
            let (parts, winner) = NativeBackend
                .prepare_codestream_parts_and_plan(&ctx)
                .unwrap();
            assert_eq!(winner.quant_scale, crate::plan::FINE_TARGET_SCALE);
            let bytes = parts.encode(&winner).unwrap();
            let mut fine = ctx.plan.clone();
            fine.rescale_quantizers(crate::plan::FINE_TARGET_SCALE);
            assert_eq!(
                bytes,
                NativeBackend
                    .prepare_codestream_bytes(&ctx.with_plan(fine))
                    .unwrap()
            );
            bytes
        };
        assert_eq!(encode(None), encode(Some(65536)));
    }

    #[test]
    fn uncalibrated_targets_keep_legacy_quantizers() {
        use crate::model::{RateControl, TilePolicy};
        let options = EncodeOptions {
            rate_control: Some(RateControl::TargetBytes(2048)),
            ..Default::default()
        };
        let check = |image: &Image, options: &EncodeOptions| {
            let ctx = EncodeContext::new(image, options).unwrap();
            assert_eq!(ctx.plan.rate_mode, crate::plan::RateMode::QualityLambda);
        };
        let data = vec![0; 128 * 128 * 4];
        check(&Image::from_rgba_bytes(128, 128, &data).unwrap(), &options);
        check(&Image::from_cmyk_bytes(128, 128, &data).unwrap(), &options);
        let mut gray = Image::from_gray_bytes(128, 128, &data[..128 * 128]).unwrap();
        gray.components[0].precision = 16;
        check(&gray, &options);
        gray.components[0].precision = 8;
        let mut layered = options.clone();
        layered.coding.layers = crate::model::QualityLayers::Count(2);
        check(&gray, &layered);
        let mut tiled = EncodeOptions {
            tile_policy: TilePolicy::Fixed {
                width: 64,
                height: 64,
            },
            ..options
        };
        assert_eq!(
            EncodeContext::new(&gray, &tiled).unwrap().plan.rate_mode,
            crate::plan::RateMode::ExplicitTarget
        );
        tiled.rate_control = Some(RateControl::TargetBytes(4097));
        check(&gray, &tiled);
    }

    #[test]
    fn only_finest_ict_chroma_uses_coarser_steps() {
        let image = Image::from_rgb_bytes(512, 512, &vec![128; 512 * 512 * 3]).unwrap();
        let mut options = EncodeOptions {
            rate_control: Some(crate::model::RateControl::TargetBytes(38_911)),
            coding: crate::model::CodingOptions {
                decomposition_levels: Some(5),
                ..Default::default()
            },
            ..Default::default()
        };
        let small = EncodeContext::new(&image, &options).unwrap().plan;
        assert_eq!(
            small.component_subband_quants(0),
            small.component_subband_quants(1)
        );
        options.rate_control = Some(crate::model::RateControl::TargetBytes(38_912));
        let mut plan = EncodeContext::new(&image, &options).unwrap().plan;
        let mut uniform = plan.clone();
        uniform.rescale_quantizers(0.25);
        for (i, component) in plan.component_quants.iter().enumerate() {
            for (q, reference) in component
                .subband_quants
                .iter()
                .zip(uniform.component_subband_quants(i))
            {
                assert_eq!(q.mantissa, reference.mantissa);
                assert_eq!(
                    q.exponent + u8::from(i != 0 && q.resolution == 5),
                    reference.exponent
                );
            }
        }
        plan.rescale_quantizers(crate::plan::FINE_TARGET_SCALE);
        uniform.rescale_quantizers(crate::plan::FINE_TARGET_SCALE);
        for (actual, expected) in plan.component_quants.iter().zip(&uniform.component_quants) {
            assert_eq!(actual.subband_quants, expected.subband_quants);
        }
    }

    fn rgb_context(
        width: u32,
        height: u32,
        quality: u8,
        limits: ResourceLimits,
    ) -> EncodeContext<'static> {
        let samples = usize::try_from(width)
            .unwrap()
            .saturating_mul(usize::try_from(height).unwrap());
        let image = Box::leak(Box::new(Image {
            width,
            height,
            components: (0..3)
                .map(|_| Component {
                    data: vec![0; samples],
                    width,
                    height,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                })
                .collect(),
            colorspace: ColorSpace::Srgb,
        }));
        EncodeContext::new(
            image,
            &EncodeOptions {
                quality,
                format: OutputFormat::J2k,
                profile: Default::default(),
                resource_limits: limits,
                ..Default::default()
            },
        )
        .expect("build context")
    }

    fn gray_context(width: u32, height: u32, quality: u8) -> EncodeContext<'static> {
        let samples = usize::try_from(width)
            .unwrap()
            .saturating_mul(usize::try_from(height).unwrap());
        let image = Box::leak(Box::new(Image {
            width,
            height,
            components: vec![Component {
                data: (0..samples).map(|i| (i % 251) as i32).collect(),
                width,
                height,
                precision: 8,
                signed: false,
                dx: 1,
                dy: 1,
            }],
            colorspace: ColorSpace::Gray,
        }));
        EncodeContext::new(
            image,
            &EncodeOptions {
                quality,
                format: OutputFormat::J2k,
                profile: Default::default(),
                ..Default::default()
            },
        )
        .expect("build context")
    }

    fn explicit_rgb_context(
        width: u32,
        height: u32,
        format: OutputFormat,
        limits: ResourceLimits,
    ) -> EncodeContext<'static> {
        let samples = usize::try_from(width)
            .unwrap()
            .saturating_mul(usize::try_from(height).unwrap());
        let image = Box::leak(Box::new(Image {
            width,
            height,
            components: (0..3)
                .map(|channel| Component {
                    data: (0..samples)
                        .map(|i| ((i * 37 + i / 17 + channel * 11) % 251) as i32)
                        .collect(),
                    width,
                    height,
                    precision: 8,
                    signed: false,
                    dx: 1,
                    dy: 1,
                })
                .collect(),
            colorspace: ColorSpace::Srgb,
        }));
        EncodeContext::new(
            image,
            &EncodeOptions {
                rate_control: Some(crate::model::RateControl::TargetBitsPerPixel(1.0)),
                format,
                resource_limits: limits,
                ..Default::default()
            },
        )
        .expect("build context")
    }

    #[test]
    fn wavefront_route_engages_for_exact_rgb_ict() {
        let context = explicit_rgb_context(256, 256, OutputFormat::J2k, ResourceLimits::default());
        assert_eq!(
            context.plan.rate_mode,
            crate::plan::RateMode::ExplicitTarget
        );
        assert_eq!(
            NativeBackend.frontier_path(&context),
            super::FrontierPath::Exact
        );
    }

    #[test]
    fn wavefront_route_respects_declared_memory_budget() {
        let limits = ResourceLimits {
            max_working_memory: Some(1024),
            ..ResourceLimits::default()
        };
        let context = explicit_rgb_context(256, 256, OutputFormat::J2k, limits);
        assert_eq!(
            NativeBackend.frontier_path(&context),
            super::FrontierPath::Stored
        );
    }

    #[test]
    fn wavefront_route_limits_progressive_state_and_preserves_edge_modes() {
        let lossless = rgb_context(64, 64, 100, ResourceLimits::default());
        assert_eq!(
            NativeBackend.frontier_path(&lossless),
            super::FrontierPath::Stored
        );

        let mut styled =
            explicit_rgb_context(256, 256, OutputFormat::J2k, ResourceLimits::default());
        styled.plan.code_block_style.bypass = true;
        assert_eq!(
            NativeBackend.frontier_path(&styled),
            super::FrontierPath::Stored
        );

        let mut layered =
            explicit_rgb_context(256, 256, OutputFormat::J2k, ResourceLimits::default());
        layered.plan.layer_plan = crate::plan::LayerPlan::Geometric(2);
        assert_eq!(
            NativeBackend.frontier_path(&layered),
            super::FrontierPath::Exact
        );
        layered.plan.layer_plan = crate::plan::LayerPlan::Geometric(9);
        assert_eq!(
            NativeBackend.frontier_path(&layered),
            super::FrontierPath::Stored
        );
        layered.plan.layer_plan = crate::plan::LayerPlan::Geometric(3);
        layered.plan.resource_limits.max_working_memory = Some(64 << 20);
        assert_eq!(
            NativeBackend.frontier_path(&layered),
            super::FrontierPath::Stored
        );
    }

    #[test]
    fn wavefront_layered_caps_include_all_headers_and_segment_continuations() {
        let mut context =
            explicit_rgb_context(257, 245, OutputFormat::Jp2, ResourceLimits::default());
        let Some(crate::plan::OutputRateTarget::Bytes(cap)) = context.plan.output_rate_target
        else {
            panic!("expected a byte target");
        };
        use crate::plan::{LayerPlan, ProgressionOrder as P};
        for order in [P::Lrcp, P::Rlcp, P::Rpcl, P::Pcrl, P::Cprl] {
            context.plan.progression_order = order;
            for layers in [
                LayerPlan::Geometric(2),
                LayerPlan::Geometric(4),
                LayerPlan::Geometric(8),
                LayerPlan::OutputBytes(vec![cap / 4, cap / 2, cap * 2]),
            ] {
                context.plan.layer_plan = layers;
                let (parts, emit) = NativeBackend
                    .prepare_codestream_parts_and_plan(&context)
                    .unwrap();
                let length = super::complete_output_len(&context, &emit, &parts).unwrap();
                assert!(
                    length <= cap && length * 100 >= cap * 95,
                    "got {length} of {cap}"
                );
                let bytes = parts.encode(&emit).unwrap();
                crate::decode::decode_jp2(&bytes).unwrap();
            }
        }
    }

    #[test]
    fn wavefront_route_fills_the_exact_byte_target() {
        let context = explicit_rgb_context(256, 256, OutputFormat::Jp2, ResourceLimits::default());
        let target = match context.plan.output_rate_target {
            Some(crate::plan::OutputRateTarget::Bytes(target)) => target,
            other => panic!("expected byte target, got {other:?}"),
        };
        let (parts, emit) = NativeBackend
            .prepare_codestream_parts_and_plan(&context)
            .expect("wavefront encode");
        let length = super::complete_output_len(&context, &emit, &parts).expect("length");
        assert!(length <= target, "target {target}, actual {length}");
        assert!(
            length * 100 >= target * 95,
            "underfilled target {target}, actual {length}"
        );
        let bytes = parts.encode(&emit).expect("encode parts");
        crate::decode::decode_jp2(&bytes).expect("decode wavefront output");
    }

    #[test]
    fn wavefront_payload_cap_accounts_for_jp2_boxes() {
        let context = explicit_rgb_context(256, 256, OutputFormat::Jp2, ResourceLimits::default());
        let target = match context.plan.output_rate_target {
            Some(crate::plan::OutputRateTarget::Bytes(target)) => target,
            other => panic!("expected byte target, got {other:?}"),
        };
        let emit = super::native_emit_plan(&context.plan);
        let main_header = super::build_main_header_segments(&emit).expect("main header");
        let cap = super::wavefront_payload_cap(&context, &main_header, target).expect("cap");
        let fixed = 2 + main_header.iter().map(Vec::len).sum::<usize>() + 12 + 2 + 2;
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + cap).expect("length")
                <= target
        );
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + cap + 1).expect("length")
                > target
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn wavefront_payload_cap_is_tight_across_the_extended_box_boundary() {
        let context = explicit_rgb_context(256, 256, OutputFormat::Jp2, ResourceLimits::default());
        let emit = super::native_emit_plan(&context.plan);
        let main = super::build_main_header_segments(&emit).unwrap();
        let fixed = 2 + main.iter().map(Vec::len).sum::<usize>() + 14 + 2;
        let size = |len| super::complete_output_len_for_codestream(&context, len).unwrap();
        let last_short = size(u32::MAX as usize - 8);
        for target in last_short - 16..=last_short + 16 {
            let cap = super::wavefront_payload_cap(&context, &main, target).unwrap();
            assert!(size(fixed + cap) <= target);
            assert!(size(fixed + cap + 1) > target);
        }
    }

    #[test]
    fn wavefront_multitile_ll_weight_is_scaled_exactly_once() {
        use crate::plan::BandOrientation;

        let sqrt2 = std::f64::consts::SQRT_2;
        assert_eq!(
            super::scale_ll_weight(BandOrientation::Ll, 1.0, sqrt2),
            f64::from(std::f32::consts::SQRT_2)
        );
        assert_eq!(super::scale_ll_weight(BandOrientation::Hl, 1.0, sqrt2), 1.0);
        assert_eq!(super::scale_ll_weight(BandOrientation::Hh, 1.0, sqrt2), 1.0);
        // A unit scale is bit-exact for every band.
        for band in [
            BandOrientation::Ll,
            BandOrientation::Hl,
            BandOrientation::Lh,
            BandOrientation::Hh,
        ] {
            assert_eq!(super::scale_ll_weight(band, 0.95, 1.0), 0.95);
        }
    }

    #[test]
    fn wavefront_payload_cap_charges_every_tile_part() {
        let context = explicit_rgb_context(256, 256, OutputFormat::Jp2, ResourceLimits::default());
        let target = match context.plan.output_rate_target {
            Some(crate::plan::OutputRateTarget::Bytes(target)) => target,
            other => panic!("expected byte target, got {other:?}"),
        };
        let emit = super::native_emit_plan(&context.plan);
        let main_header = super::build_main_header_segments(&emit).expect("main header");
        let header = main_header.iter().map(Vec::len).sum::<usize>();

        let one =
            super::wavefront_payload_cap_for_tiles(&context, &main_header, target, 1).expect("cap");
        let many =
            super::wavefront_payload_cap_for_tiles(&context, &main_header, target, 7).expect("cap");
        assert!(many <= one, "more tile-parts must not raise the cap");

        // The chosen cap is tight for the seven-part codestream and safe.
        let fixed = 2 + header + 7 * 14 + 2;
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + many).expect("length")
                <= target
        );
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + many + 1).expect("length")
                > target
        );

        // A budget below the mandatory per-tile overhead is rejected, never
        // retried with fewer tile-parts.
        let error = super::wavefront_payload_cap_for_tiles(&context, &[], 0, 7)
            .expect_err("target too small");
        assert!(matches!(error, crate::error::Jp2LamError::InvalidInput(_)));
    }

    #[test]
    fn wavefront_payload_cap_guards_mandatory_overhead() {
        let context = gray_context(8, 8, 75);
        let error = super::wavefront_payload_cap(&context, &[], 0).expect_err("target too small");
        assert!(matches!(error, crate::error::Jp2LamError::InvalidInput(_)));
    }

    #[test]
    fn wavefront_payload_cap_clamps_to_psot_range() {
        let context = explicit_rgb_context(256, 256, OutputFormat::Jp2, ResourceLimits::default());
        let emit = super::native_emit_plan(&context.plan);
        let main_header = super::build_main_header_segments(&emit).expect("main header");

        let cap = super::wavefront_payload_cap(&context, &main_header, u64::MAX).expect("cap");
        assert_eq!(cap, u32::MAX as usize - 14);
        assert!(u32::try_from(14 + cap).is_ok(), "Psot must fit u32");

        // JP2 length-threshold pricing still applies below the Psot clamp.
        let target = 1_000_000u64;
        let small = super::wavefront_payload_cap(&context, &main_header, target).expect("cap");
        let fixed = 2 + main_header.iter().map(Vec::len).sum::<usize>() + 14 + 2;
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + small).expect("len")
                <= target
        );
        assert!(
            super::complete_output_len_for_codestream(&context, fixed + small + 1).expect("len")
                > target
        );
    }

    #[test]
    fn wavefront_fine_plan_never_coarsens_a_finer_step() {
        let context = explicit_rgb_context(64, 64, OutputFormat::J2k, ResourceLimits::default());

        let mut finer = context.plan.clone();
        finer.rescale_quantizers(crate::plan::FINE_TARGET_SCALE / 4.0);
        assert_eq!(
            super::wavefront_fine_plan(&finer).quant_scale,
            crate::plan::FINE_TARGET_SCALE / 4.0
        );

        let mut coarse = context.plan.clone();
        coarse.rescale_quantizers(0.5);
        assert_eq!(
            super::wavefront_fine_plan(&coarse).quant_scale,
            crate::plan::FINE_TARGET_SCALE
        );
    }

    #[test]
    fn wavefront_detail_weights_are_scoped() {
        use crate::plan::BandOrientation::{Hh, Hl, Ll};
        let base = 1000.0;
        // LL never takes the finest-detail trim.
        assert_eq!(super::wavefront_detail_weight(base, 0, 5, Ll, 6), base);
        // Only the finest resolution takes it, and only for detail bands.
        assert_eq!(super::wavefront_detail_weight(base, 0, 4, Hl, 6), base);
        assert_eq!(
            super::wavefront_detail_weight(base, 0, 5, Hl, 6),
            base * 0.96
        );
        // Chroma is trimmed first, then finest detail, for components 1 and 2.
        assert_eq!(
            super::wavefront_detail_weight(base, 1, 5, Hl, 6),
            base * 0.95 * 0.96
        );
        assert_eq!(
            super::wavefront_detail_weight(base, 2, 5, Hh, 6),
            base * 0.95 * 0.96
        );
        // levels = 0: one LL resolution, so only chroma applies.
        assert_eq!(super::wavefront_detail_weight(base, 0, 0, Ll, 1), base);
        assert_eq!(
            super::wavefront_detail_weight(base, 1, 0, Ll, 1),
            base * 0.95
        );
    }

    #[test]
    fn forward_dwt_call_count_is_thread_local() {
        reset_forward_dwt_calls();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..7 {
                    forward_dwt_calls::inc();
                }
                assert_eq!(forward_dwt_call_count(), 7);
            });
        });
        assert_eq!(
            forward_dwt_call_count(),
            0,
            "another thread's encodes must not pollute this thread's count"
        );
    }

    #[test]
    fn component_parallelism_is_disabled_by_default_for_bounded_memory() {
        let context = rgb_context(8, 8, 100, ResourceLimits::default());

        assert!(!allow_component_parallelism(&context));
    }

    #[test]
    fn component_parallelism_requires_declared_memory_budget() {
        let mut context = rgb_context(
            8,
            8,
            Preset::DocumentHigh.quality(),
            ResourceLimits {
                max_threads: Some(3),
                ..Default::default()
            },
        );
        let required =
            component_parallel_working_memory_floor(&context.plan).expect("memory estimate");

        assert!(!allow_component_parallelism(&context));

        context.plan.resource_limits.max_working_memory = Some(required - 1);
        assert!(!allow_component_parallelism(&context));

        context.plan.resource_limits.max_working_memory = Some(required);
        assert!(allow_component_parallelism(&context));
    }

    #[test]
    fn component_parallelism_honors_single_thread_limit() {
        let mut context = rgb_context(
            8,
            8,
            100,
            ResourceLimits {
                max_threads: Some(1),
                ..Default::default()
            },
        );
        let required =
            component_parallel_working_memory_floor(&context.plan).expect("memory estimate");
        context.plan.resource_limits.max_working_memory = Some(required);

        assert!(!allow_component_parallelism(&context));
    }

    #[test]
    fn full_component_coefficients_delegate_to_rect_path() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let full = backend
            .prepare_component_coefficients(&context, 0)
            .expect("full coefficients");
        let rect = backend
            .prepare_component_coefficients_rect(&context, 0, 0, 0, 16, 16)
            .expect("full-rect coefficients");

        assert_eq!(full, rect);
    }

    #[test]
    fn reversible_tile_rect_coefficients_are_tile_local() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let rect = backend
            .prepare_component_coefficients_rect(&context, 0, 4, 4, 8, 8)
            .expect("tile-rect coefficients");

        assert_eq!(rect.width, 8);
        assert_eq!(rect.height, 8);
        assert_eq!(rect.data.len(), 64);
    }

    #[test]
    fn irreversible_ict_tile_rect_coefficients_are_tile_local() {
        let context = rgb_context(
            16,
            16,
            Preset::DocumentHigh.quality(),
            ResourceLimits::default(),
        );
        let backend = NativeBackend;

        let rect = backend
            .prepare_component_coefficients_97_rect(&context, 1, 4, 4, 8, 8)
            .expect("ICT tile-rect coefficients");

        assert_eq!(rect.width, 8);
        assert_eq!(rect.height, 8);
        assert_eq!(rect.data.len(), 64);
    }

    #[test]
    fn annex_g_packed_rgb_matches_planar_on_padded_offset_tiles() {
        use crate::model::{ComponentSampleData, ImageView};

        let data: Vec<u8> = (0..286).map(|i| (37 * i + i / 17) as u8).collect();
        let mut image = ImageView::from_rgb8_interleaved(17, 5, &data[..255]).unwrap();
        for c in &mut image.components {
            c.offset += 3;
            c.row_stride = 58;
            c.samples = ComponentSampleData::U8(&data);
        }
        let options = EncodeOptions::default();
        let packed = EncodeContext::new_view(image.clone(), &options).unwrap();
        let planes: Vec<Vec<u8>> = image
            .components
            .iter()
            .map(|c| {
                (0..85)
                    .map(|i| c.sample_at(i % 17, i / 17).unwrap() as u8)
                    .collect()
            })
            .collect();
        for (c, samples) in image.components.iter_mut().zip(&planes) {
            *c = crate::model::ComponentView::planar_u8(17, 5, samples).unwrap();
        }
        let planar = EncodeContext::new_view(image, &options).unwrap();
        assert!(packed.plan.use_mct);
        assert!(packed.packed_rgb8_rect(1, 1, 16, 4).is_some());
        assert!(planar.packed_rgb8_rect(1, 1, 16, 4).is_none());
        for component in 0..3 {
            let rct = |c: &EncodeContext<'_>| {
                super::reversible_input_component_rect(c, component, 1, 1, 16, 4).unwrap()
            };
            let ict = |c: &EncodeContext<'_>| {
                irreversible_input_component_rect(c, component, 1, 1, 16, 4)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(rct(&packed), rct(&planar));
            assert_eq!(ict(&packed), ict(&planar));
        }
    }

    #[test]
    fn shared_ict_inputs_match_per_component_preparation() {
        let context = rgb_context(
            16,
            16,
            Preset::DocumentHigh.quality(),
            ResourceLimits::default(),
        );
        let inputs = IctTileInputs::load(&context, 4, 4, 8, 8).expect("shared RGB inputs");
        for component in 0..3 {
            assert_eq!(
                inputs
                    .output_component(component)
                    .expect("shared ICT output"),
                irreversible_input_component_rect(&context, component, 4, 4, 8, 8)
                    .expect("per-component ICT output"),
            );
        }
    }

    #[test]
    fn shared_ict_tile_encoding_matches_component_by_component_encoding() {
        let context = rgb_context(
            16,
            16,
            Preset::DocumentHigh.quality(),
            ResourceLimits::default(),
        );
        let backend = NativeBackend;
        let shared = backend
            .prepare_tier1_encoded_mct_components_rect(&context, 2, 4, 4, 8, 8)
            .expect("shared ICT tile encoding");
        let individual = (0..3)
            .map(|component| {
                backend
                    .prepare_tier1_encoded_component_rect(&context, 2, component, 4, 4, 8, 8)
                    .expect("individual ICT tile encoding")
            })
            .collect::<Vec<_>>();
        assert_eq!(shared, individual);
    }

    #[test]
    fn full_tier1_component_encoding_delegates_to_tile_rect_path() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let full = backend
            .prepare_tier1_encoded_component(&context, 0)
            .expect("full Tier-1");
        let rect = backend
            .prepare_tier1_encoded_component_rect(&context, 0, 0, 0, 0, 16, 16)
            .expect("full-rect Tier-1");

        assert_eq!(full, rect);
    }

    #[test]
    fn tile_rect_tier1_component_encoding_preserves_tile_index() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let encoded = backend
            .prepare_tier1_encoded_component_rect(&context, 5, 0, 4, 4, 8, 8)
            .expect("tile-rect Tier-1");

        assert!(
            encoded
                .bands
                .iter()
                .flat_map(|band| &band.blocks)
                .all(|block| { block.tile_index == 5 && block.x1 <= 8 && block.y1 <= 8 })
        );
    }

    #[test]
    fn full_tile_part_payload_delegates_to_tile_rect_payload_for_lossless() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let full = backend
            .prepare_tile_part_payload(&context)
            .expect("full tile payload");
        let tile_rect = backend
            .prepare_tile_part_payload_for_tile_rect(
                &context,
                TileRect {
                    tile_index: 0,
                    x0: 0,
                    y0: 0,
                    x1: 16,
                    y1: 16,
                },
            )
            .expect("full tile-rect payload");

        let mut full_bytes = Vec::new();
        full.write_to(&mut full_bytes).expect("write full payload");
        let mut rect_bytes = Vec::new();
        tile_rect
            .write_to(&mut rect_bytes)
            .expect("write tile-rect payload");
        assert_eq!(full_bytes, rect_bytes);
    }

    #[test]
    fn tile_rect_payload_encodes_tile_local_component_extent() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;

        let payload = backend
            .prepare_tile_part_payload_for_tile_rect(
                &context,
                TileRect {
                    tile_index: 4,
                    x0: 4,
                    y0: 4,
                    x1: 12,
                    y1: 12,
                },
            )
            .expect("tile-rect payload");

        assert!(payload.packet_count() > 0);
    }

    #[test]
    fn stored_tile_boundary_spills_payloads_and_preserves_tile_identity() {
        let context = gray_context(16, 16, 100);
        let backend = NativeBackend;
        let limits = ResourceLimits {
            encoded_store_memory_limit: Some(1),
            ..Default::default()
        };
        let mut store = EncodedBlockStore::from_resource_limits(&limits);

        let layouts = backend
            .prepare_stored_tier1_for_tile_rect(
                &context,
                TileRect {
                    tile_index: 7,
                    x0: 0,
                    y0: 0,
                    x1: 16,
                    y1: 16,
                },
                &mut store,
            )
            .expect("store tile");

        assert_eq!(layouts.len(), 1);
        assert_eq!(layouts[0].tile_index, 7);
        assert!(
            layouts[0]
                .bands
                .iter()
                .flat_map(|band| &band.blocks)
                .all(|block| block.id.tile_index == 7 && block.id.component == 0)
        );
        let stats = store.stats();
        assert!(stats.payload_count > 0);
        assert!(stats.spilled_payload_count > 0);
        assert!(stats.memory_bytes <= 1);
    }

    #[test]
    fn perceptual_block_mapping_includes_tile_origin() {
        let context = gray_context(32, 16, 75);
        let mask = ContrastMaskMap {
            blocks_x: 4,
            blocks_y: 2,
            masks: (0..8)
                .map(|index| ContrastMask {
                    weighted_energy: 0.0,
                    edge_delta: 0.0,
                    masking_energy: 0.0,
                    normalized_masking: 0.0,
                    visibility_weight: if index % 4 < 2 { 0.25 } else { 1.0 },
                })
                .collect(),
        };
        let backend = NativeBackend;
        let tile = TileRect {
            tile_index: 1,
            x0: 16,
            y0: 0,
            x1: 32,
            y1: 16,
        };
        let mut store = EncodedBlockStore::from_resource_limits(&ResourceLimits::default());
        let layouts = backend
            .prepare_stored_tier1_for_tile_rect(&context, tile, &mut store)
            .expect("stored tile");
        let weight = contrast_weight_for_stored_block(
            &mask,
            &layouts[0],
            tile,
            context.plan.num_resolutions,
            0,
        )
        .expect("first block weight");
        let weight_without_tile_origin = contrast_weight_for_stored_block(
            &mask,
            &layouts[0],
            TileRect { x0: 0, ..tile },
            context.plan.num_resolutions,
            0,
        )
        .expect("first block weight without tile origin");

        assert_eq!(weight, 1.0);
        assert_eq!(weight_without_tile_origin, 0.25);
    }

    #[test]
    fn underfilled_geometric_layers_follow_actual_codewords() {
        use crate::model::{CodingOptions, QualityLayers, RateControl};
        use crate::t2::TilePartPayload;

        // The complete staircase costs less than one eighth of the cap.
        // Scheduling every layer against that cap puts most of the image
        // in layer zero, leaving too little for subsequent refinements.
        let data: Vec<u8> = (0..512 * 512)
            .map(|i| ((i % 512 / 64) * 25 + (i / 512 / 64) * 4) as u8)
            .collect();
        let image = Image::from_gray_bytes(512, 512, &data).unwrap();
        let options = EncodeOptions {
            rate_control: Some(RateControl::TargetBytes(131_072)),
            coding: CodingOptions {
                layers: QualityLayers::Count(4),
                ..Default::default()
            },
            ..Default::default()
        };
        let context = EncodeContext::new(&image, &options).unwrap();
        let (parts, _) = NativeBackend
            .prepare_wavefront_codestream(&context)
            .unwrap();
        let TilePartPayload::PacketSequence(sequence) = &parts.tile_parts[0].payload else {
            panic!("expected direct packets");
        };
        let bytes = sequence.byte_len();
        assert!(bytes < 131_072 / 8);
        let packets = usize::from(context.plan.num_resolutions);
        assert_eq!(sequence.packet_count(), packets * 4);
        for (index, fraction) in [0.125, 0.25, 0.5].into_iter().enumerate() {
            let upto = packets * (index + 1);
            let earlier: usize = sequence.packet_lengths().take(upto).sum();
            let share = earlier as f64 / bytes as f64;
            assert!((share - fraction).abs() < 0.06, "{share} vs {fraction}");
        }
    }

    /// The layers below the final one must nest and sit near the geometric
    /// (or explicit) body budgets the plan asks for; the final layer is the
    /// rate control's own selection.
    #[test]
    fn quality_layers_nest_and_track_their_budgets() {
        use super::{layer_stored_selections, push_selected_counts, select_stored_tile_passes, t1};
        use crate::encode::block_store::EncodedBlockStore;
        use crate::encode::context::EncodeContext;
        use crate::model::{CodingOptions, EncodeOptions, Image, QualityLayers, RateControl};
        use crate::tiling::tile_grid;

        let (width, height) = (160u32, 120u32);
        let data: Vec<u8> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                ((x * 13 + y * 7 + (x ^ y)) & 0xff) as u8
            })
            .collect();
        let image = Image::from_gray_bytes(width, height, &data).expect("gray");

        for (layers, expected_fractions) in [
            (QualityLayers::Count(4), vec![0.125, 0.25, 0.5]),
            (QualityLayers::Count(2), vec![0.5]),
        ] {
            let options = EncodeOptions {
                rate_control: Some(RateControl::ApproxQuality(80)),
                coding: CodingOptions {
                    layers,
                    ..CodingOptions::default()
                },
                ..EncodeOptions::default()
            };
            let context = EncodeContext::new(&image, &options).expect("context");
            let backend = NativeBackend;
            let mut store = EncodedBlockStore::from_resource_limits(&context.plan.resource_limits);
            let mut stored_tiles = Vec::new();
            for tile in tile_grid(&context.plan).tile_rects() {
                stored_tiles.push((
                    tile,
                    backend
                        .prepare_stored_tier1_for_tile_rect(&context, tile, &mut store)
                        .expect("t1"),
                ));
            }
            let shared = store.into_shared();
            let final_selections =
                select_stored_tile_passes(&stored_tiles, &context, None).expect("final");
            let layered =
                layer_stored_selections(&stored_tiles, &context, final_selections.clone(), &shared)
                    .expect("layers");

            assert_eq!(layered.len(), 1);
            let layers = &layered[0];
            assert_eq!(layers.len(), expected_fractions.len() + 1);
            assert_eq!(layers.last(), final_selections.first());

            let body_bytes = |selection: &Vec<t1::NativeTier1SelectionLayout>| -> u64 {
                let mut counts = Vec::new();
                stored_tiles[0]
                    .1
                    .iter()
                    .zip(selection)
                    .map(|(layout, selected)| push_selected_counts(&mut counts, layout, selected))
                    .sum()
            };
            let final_body = body_bytes(layers.last().expect("final layer")) as f64;
            for (index, fraction) in expected_fractions.iter().enumerate() {
                let body = body_bytes(&layers[index]) as f64;
                let achieved = body / final_body;
                assert!(
                    (achieved - fraction).abs() < 0.08,
                    "layer {index}: {achieved:.3} of the final body, wanted {fraction}"
                );
                assert_layers_nest(&layers[index], &layers[index + 1]);
            }
        }
    }

    /// Nesting: no block loses passes from one layer to the next.
    fn assert_layers_nest(
        lower_layer: &[super::t1::NativeTier1SelectionLayout],
        upper_layer: &[super::t1::NativeTier1SelectionLayout],
    ) {
        for (lower, upper) in lower_layer.iter().zip(upper_layer) {
            for (a, b) in lower.bands.iter().zip(&upper.bands) {
                assert!(
                    a.selected_passes
                        .iter()
                        .zip(&b.selected_passes)
                        .all(|(x, y)| x <= y)
                );
            }
        }
    }

    #[test]
    fn b4_rgba_mct_retention_bytes_accounts_for_fourth_component() {
        let (w, h) = (16u32, 16u32);
        let rgba = Image::from_rgba_bytes(w, h, &vec![128u8; (w * h * 4) as usize]).expect("rgba");
        let opts = EncodeOptions {
            rate_control: Some(crate::model::RateControl::ApproxQuality(75)),
            ..Default::default()
        };
        let plan = crate::plan::EncodingPlan::build(&rgba, &opts).expect("plan");
        assert!(plan.use_mct);
        let tiles = crate::tiling::tile_grid(&plan).tile_rects();
        let bytes = crate::encode::backend::native::unquantized_dwt_retention_bytes(&plan, &tiles)
            .expect("bytes");
        // 4 cached f32 planes + max 3-plane ICT source peak = 7 * 16 * 16 * 4 bytes
        assert_eq!(
            bytes,
            7 * (w as usize) * (h as usize) * std::mem::size_of::<f32>()
        );
    }
}
