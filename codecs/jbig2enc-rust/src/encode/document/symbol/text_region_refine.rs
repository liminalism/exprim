use super::text_region::{
    PlacedExtent, compute_instance_strip_coords, log2up, plan_text_region_geometry,
    select_optimal_ds_offset, symbol_id_from_dense_maps,
};
use super::types::SymbolInstance;
use crate::jbig2arith::{IntProc, Jbig2ArithCoder};
use crate::jbig2structs::{Jbig2Config, TextRegionParams};
use crate::jbig2sym::BitImage;
use anyhow::{Result, anyhow};

#[derive(Clone)]
struct RefinedInstance {
    strip_base: i32,
    s: i32,
    t_offset: i32,
    symbol_id: u32,
    s_advance: i32,
    needs_refinement: bool,
    orig_idx: usize,
}

fn select_refine_template(instances: &[SymbolInstance], config: &Jbig2Config) -> u8 {
    if config.text_refine_template != 0 {
        return config.text_refine_template.min(1);
    }
    if !(config.symbol_mode && config.uses_v064_symbol_optimizations()) {
        return 0;
    }
    let mut refined_count = 0usize;
    let mut refined_pixels = 0u64;
    for inst in instances {
        if inst.needs_refinement {
            refined_count += 1;
            refined_pixels = refined_pixels.saturating_add(
                (inst.instance_bitmap.width as u64).saturating_mul(inst.instance_bitmap.height as u64),
            );
        }
    }
    if refined_count <= 32 || refined_pixels < 8_192 {
        1
    } else {
        0
    }
}

/// Encodes a text region with Soft Pattern Matching (SPM / refinement coding).
///
/// This is the SBREFINE=1 variant of text region encoding. For each symbol instance:
/// - Encode the symbol ID and position (same as non-refinement)
/// - Encode RI (refinement indicator) via IARI
///   - RI=0: direct substitution of the dictionary symbol (no refinement)
///   - RI=1: encode size deltas (IARDW, IARDH), position offsets (IARDX, IARDY),
///     then a pixel-by-pixel refinement region using the dictionary symbol as reference
///
/// This allows lossy symbol clustering (small dictionary) while preserving
/// per-instance fidelity through the refinement residual.
pub fn encode_text_region_with_refinement(
    instances: &[SymbolInstance],
    config: &Jbig2Config,
    all_symbols: &[BitImage],
    global_sym_to_dict_pos: &[u32],
    num_global_dict_symbols: u32,
    local_sym_to_dict_pos: &[u32],
    num_local_dict_symbols: u32,
) -> Result<Vec<u8>> {
    if instances.is_empty() {
        return Err(anyhow!("No symbol instances provided for text region"));
    }

    let num_total_dict_symbols = num_global_dict_symbols + num_local_dict_symbols;

    let mut payload = Vec::new();
    let mut coder = Jbig2ArithCoder::new();

    // Compute region bounds and placed extents. For refined instances, use the
    // actual trimmed instance bitmap size (which may differ from the prototype).
    let extents: Vec<PlacedExtent> = instances
        .iter()
        .map(|instance| {
            let (w, h) = if instance.needs_refinement {
                let (_, trimmed) = instance.instance_bitmap.trim();
                (trimmed.width as u32, trimmed.height as u32)
            } else {
                let sym = &all_symbols[instance.symbol_index];
                (sym.width as u32, sym.height as u32)
            };
            PlacedExtent {
                x: instance.position.x,
                y: instance.position.y,
                w,
                h,
            }
        })
        .collect();

    let geom = plan_text_region_geometry(&extents, config);
    let strip_width = geom.strip_width;
    let refine_template = select_refine_template(instances, config);

    let mut encoded_instances = Vec::with_capacity(instances.len());
    for (orig_idx, (instance, &ext)) in instances.iter().zip(&extents).enumerate() {
        let gs_idx = instance.symbol_index;
        let symbol_id = symbol_id_from_dense_maps(
            gs_idx,
            global_sym_to_dict_pos,
            num_global_dict_symbols,
            local_sym_to_dict_pos,
        )
        .ok_or_else(|| {
            anyhow!(
                "Symbol instance (global_symbols index {}) not found in any dictionary!",
                gs_idx
            )
        })?;

        let (strip_base, s, t_offset, s_advance) = compute_instance_strip_coords(ext, &geom);
        encoded_instances.push(RefinedInstance {
            strip_base,
            s,
            t_offset,
            symbol_id,
            s_advance,
            needs_refinement: instance.needs_refinement,
            orig_idx,
        });
    }

    encoded_instances.sort_by_key(|e| (e.strip_base, e.s));
    let ds_offset = select_optimal_ds_offset(
        encoded_instances
            .iter()
            .map(|e| (e.strip_base, e.s, e.s_advance)),
        config,
    );

    // SBREFINE=1 in the text region params
    let params = TextRegionParams {
        width: geom.region_width,
        height: geom.region_height,
        x: geom.region_x,
        y: geom.region_y,
        ds_offset,
        refine: true, // SBREFINE = 1
        log_strips: geom.log_strips,
        ref_corner: geom.ref_corner,
        transposed: geom.transposed,
        comb_op: config.text_comb_op,
        refine_template,
    };

    payload.extend(params.to_bytes());
    payload.extend_from_slice(&(instances.len() as u32).to_be_bytes());

    // T.88 §7.4.3.1.7 / §6.5.8.2.3 (SDHUFF=0): arithmetic text-region IAID uses
    // SBSYMCODELEN = ceil(log2(SBNUMSYMS)) with NO floor of 1.
    let symbol_id_bits = log2up(num_total_dict_symbols.max(1));

    let mut strip_t = 0i32;
    let mut first_s = 0i32;
    let mut idx = 0usize;
    let sbdsoffset = params.ds_offset as i32;

    // Default refinement AT pixel: (-1, -1), matching jbig2enc convention
    let grat: [(i8, i8); 1] = [(-1, -1)];

    // §6.4.5 step 1: initial STRIPT value (decoder reads one IADT before the loop)
    coder.encode_integer(IntProc::Iadt, 0)?;

    while idx < encoded_instances.len() {
        let current_strip = encoded_instances[idx].strip_base;
        let delta_t = current_strip - strip_t;
        coder.encode_integer(IntProc::Iadt, delta_t.div_euclid(strip_width))?;
        strip_t = current_strip;

        let mut first_symbol_in_strip = true;
        let mut current_s = 0i32;

        while idx < encoded_instances.len() && encoded_instances[idx].strip_base == current_strip {
            let item = &encoded_instances[idx];
            if first_symbol_in_strip {
                let delta_fs = item.s - first_s;
                coder.encode_integer(IntProc::Iafs, delta_fs)?;
                first_s += delta_fs;
                current_s = first_s;
                first_symbol_in_strip = false;
            } else {
                // Bug B8 fix: T.88 §6.4.5 step 4d computes CURS = CURS + IADS + SBDSOFFSET.
                let delta_s = item.s - current_s - sbdsoffset;
                coder.encode_integer(IntProc::Iads, delta_s)?;
                current_s += delta_s + sbdsoffset;
            }

            if strip_width > 1 {
                coder.encode_integer(IntProc::Iait, item.t_offset)?;
            }

            // Symbol ID
            if symbol_id_bits > 0 {
                coder.encode_iaid(item.symbol_id, symbol_id_bits as u8)?;
            }

            // ── SPM: Refinement indicator (RI) ──
            let ri = if item.needs_refinement { 1i32 } else { 0i32 };
            coder.encode_integer(IntProc::Iari, ri)?;

            if item.needs_refinement {
                encode_instance_refinement(
                    &mut coder,
                    &instances[item.orig_idx],
                    all_symbols,
                    refine_template,
                    &grat,
                )?;
            }

            // §6.4.5 step 3c xi): CURS += advance where advance is the *placed*
            // bitmap extent along S minus 1, matching the decoder.
            current_s += item.s_advance;
            idx += 1;
        }
        coder.encode_oob(IntProc::Iads)?;
    }

    coder.flush_with_termination(true, config.canonical_arithmetic_termination);
    payload.extend(coder.as_bytes());

    Ok(payload)
}

/// Codes one refined instance's size deltas, reference offsets and
/// refinement region against its prototype (T.88 §6.4.11).
fn encode_instance_refinement(
    coder: &mut Jbig2ArithCoder,
    orig_instance: &SymbolInstance,
    all_symbols: &[BitImage],
    refine_template: u8,
    grat: &[(i8, i8); 1],
) -> Result<()> {
    // Get the original instance data and the prototype
    let prototype = &all_symbols[orig_instance.symbol_index];

    // Trim the instance bitmap to get the actual glyph
    let (_, trimmed_instance) = orig_instance.instance_bitmap.trim();

    // Size deltas: how much wider/taller is the instance vs prototype
    let rdwi = trimmed_instance.width as i32 - prototype.width as i32;
    let rdhi = trimmed_instance.height as i32 - prototype.height as i32;

    coder.encode_integer(IntProc::Iardw, rdwi)?;
    coder.encode_integer(IntProc::Iardh, rdhi)?;

    // Bug B9 fix: `Comparator` outputs `(dx, dy)` in `GRDX/GRDY` space, whereas
    // §6.4.11.3.2 decodes `GRDX = floor(RDWI / 2) + RDXI` and `GRDY = floor(RDHI / 2) + RDYI`.
    // Convert desired GRDX/GRDY into IARDX/IARDY space after applying the PDFium
    // short-reference guard to desired_grdy.
    let desired_grdx = orig_instance.refinement_dx;
    let mut desired_grdy = orig_instance.refinement_dy;
    let proto_h = i64::from(prototype.height as u32);
    if i64::from(desired_grdy) <= -proto_h || i64::from(desired_grdy) >= proto_h {
        desired_grdy = 0;
    }

    let rdxi = desired_grdx
        .checked_sub(rdwi.div_euclid(2))
        .ok_or_else(|| anyhow!("refinement horizontal offset overflow"))?;
    let rdyi = desired_grdy
        .checked_sub(rdhi.div_euclid(2))
        .ok_or_else(|| anyhow!("refinement vertical offset overflow"))?;

    coder.encode_integer(IntProc::Iardx, rdxi)?;
    coder.encode_integer(IntProc::Iardy, rdyi)?;

    let grdx = rdwi
        .div_euclid(2)
        .checked_add(rdxi)
        .ok_or_else(|| anyhow!("refinement horizontal offset overflow"))?;
    let grdy = rdhi
        .div_euclid(2)
        .checked_add(rdyi)
        .ok_or_else(|| anyhow!("refinement vertical offset overflow"))?;

    // Encode the refinement region: pixel-by-pixel difference
    // between the trimmed instance and the prototype
    coder.encode_refinement_region(
        &trimmed_instance,
        prototype,
        grdx,
        grdy,
        refine_template,
        grat,
    )?;

    // Do NOT reset the refinement (GR) contexts between symbol
    // instances. T.88 §6.4.11 codes each instance's refinement with the
    // generic refinement procedure using the text region's shared GR
    // statistics; jbig2dec carries them across instances, so resetting
    // here desynchronises every refinement after the first.
    Ok(())
}
