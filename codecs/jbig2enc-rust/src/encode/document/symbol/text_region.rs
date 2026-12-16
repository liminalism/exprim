use super::dictionary::{
    build_dictionary_and_get_instances, encode_symbol_dictionary_segments,
    plan_symbol_dictionary_layout,
};
use super::text_region_refine::encode_text_region_with_refinement;
use super::types::SymbolInstance;
use crate::jbig2arith::{IntProc, Jbig2ArithCoder};
#[cfg(feature = "symboldict")]
use crate::jbig2cc::analyze_page;
use crate::jbig2comparator::Comparator;
use crate::jbig2structs::{Jbig2Config, Segment, SegmentType, TextRegionParams};
use crate::jbig2sym::{BitImage, Rect};
use crate::{debug, trace};
use anyhow::{Result, anyhow};

// (The previous `encode_refine` helper was removed: it built only 4 refinement
// contexts instead of the 8192-state GRREF template required by T.88 §6.3, so
// any output it produced was not decodable. It had no callers in the crate.
// Use `Jbig2ArithCoder::encode_refinement_region` (called from
// `encode_text_region_with_refinement`) for spec-compliant refinement coding.)

/// Encodes a text region segment using pre-computed dictionary position maps.
///
/// Unlike `encode_text_region` which maps by list position, this function uses
/// explicit global_symbols_index → dictionary_position maps that account for the
/// canonical (filter/dedup/sort) order produced by `encode_symbol_dict_with_order`.
///
/// The decoder concatenates dictionary exports: global_dict[0..N] then local_dict[0..M].
/// Symbol IDs 0..N-1 map to the global dict, N..N+M-1 map to the local dict.
#[inline]
pub(crate) fn symbol_id_from_dense_maps(
    symbol_index: usize,
    global_sym_to_dict_pos: &[u32],
    num_global_dict_symbols: u32,
    local_sym_to_dict_pos: &[u32],
) -> Option<u32> {
    let global = global_sym_to_dict_pos
        .get(symbol_index)
        .copied()
        .unwrap_or(u32::MAX);
    if global != u32::MAX {
        return Some(global);
    }
    let local = local_sym_to_dict_pos
        .get(symbol_index)
        .copied()
        .unwrap_or(u32::MAX);
    if local != u32::MAX {
        Some(num_global_dict_symbols + local)
    } else {
        None
    }
}

/// Placed glyph bounding box in page coordinates.
#[derive(Clone, Copy)]
pub(crate) struct PlacedExtent {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) w: u32,
    pub(crate) h: u32,
}

/// Planned geometry, orientation, strip width and phase for a text region.
pub(crate) struct TextRegionGeometry {
    pub(crate) region_x: u32,
    pub(crate) region_y: u32,
    pub(crate) region_width: u32,
    pub(crate) region_height: u32,
    pub(crate) ref_corner: u8,
    pub(crate) transposed: bool,
    pub(crate) log_strips: u8,
    pub(crate) strip_width: i32,
}

/// One text-region instance in coding order: its strip, S coordinate, T
/// offset within the strip, symbol ID and S advance.
#[derive(Clone, Copy)]
struct EncodedInstance {
    strip_base: i32,
    s: i32,
    t_offset: i32,
    symbol_id: u32,
    s_advance: i32,
}

fn detect_vertical_cjk_columns(extents: &[PlacedExtent]) -> bool {
    let n = extents.len();
    if n < 12 {
        return false;
    }
    let total_w: u64 = extents.iter().map(|e| u64::from(e.w.max(1))).sum();
    let total_h: u64 = extents.iter().map(|e| u64::from(e.h.max(1))).sum();
    let avg_w = ((total_w / n as u64) as i32).max(2);
    let avg_h = ((total_h / n as u64) as i32).max(2);

    let horiz_links = count_axis_links(extents, avg_w, avg_h, false);
    let vert_links = count_axis_links(extents, avg_w, avg_h, true);
    vert_links >= 8 && vert_links > horiz_links.saturating_mul(2)
}

fn count_axis_links(extents: &[PlacedExtent], avg_w: i32, avg_h: i32, vertical: bool) -> usize {
    let mut order: Vec<usize> = (0..extents.len()).collect();
    let (band_tol, gap_max) = if vertical {
        ((avg_w / 2).max(4), (avg_h * 2).max(16))
    } else {
        ((avg_h / 2).max(4), (avg_w * 2).max(16))
    };
    order.sort_unstable_by_key(|&idx| {
        let e = extents[idx];
        if vertical {
            ((e.x as i32 + e.w as i32 / 2) / band_tol, e.y)
        } else {
            ((e.y as i32 + e.h as i32 / 2) / band_tol, e.x)
        }
    });

    let mut links = 0usize;
    for pair in order.windows(2) {
        let a = extents[pair[0]];
        let b = extents[pair[1]];
        if is_axis_adjacent(a, b, band_tol, gap_max, vertical) {
            links += 1;
        }
    }
    links
}

#[inline]
fn is_axis_adjacent(
    a: PlacedExtent,
    b: PlacedExtent,
    band_tol: i32,
    gap_max: i32,
    vertical: bool,
) -> bool {
    if vertical {
        let ax = a.x as i32 + a.w as i32 / 2;
        let bx = b.x as i32 + b.w as i32 / 2;
        let gap = b.y as i32 - (a.y as i32 + a.h as i32);
        (ax - bx).abs() <= band_tol && (-2..=gap_max).contains(&gap)
    } else {
        let ay = a.y as i32 + a.h as i32 / 2;
        let by = b.y as i32 + b.h as i32 / 2;
        let gap = b.x as i32 - (a.x as i32 + a.w as i32);
        (ay - by).abs() <= band_tol && (-2..=gap_max).contains(&gap)
    }
}

fn estimate_strip_phase_cost(
    unique_t: &[(i32, usize)],
    total_instances: usize,
    log_strips: u8,
    strip_width: i32,
    phase: i32,
) -> usize {
    let mut num_strips = 0usize;
    let mut prev_strip = i32::MIN;
    let mut off_counts = [0usize; 8];
    for &(t, count) in unique_t {
        let shifted = t + phase;
        let strip_base = shifted.div_euclid(strip_width) * strip_width;
        if strip_base != prev_strip {
            num_strips += 1;
            prev_strip = strip_base;
        }
        let off = (shifted - strip_base) as usize;
        off_counts[off & 7] += count;
    }

    let strip_cost = num_strips.saturating_mul(20);
    if log_strips == 0 {
        return strip_cost;
    }
    let modal_count = off_counts[..strip_width as usize]
        .iter()
        .copied()
        .max()
        .unwrap_or(0);
    let non_modal = total_instances.saturating_sub(modal_count);
    let iait_cost = modal_count
        .saturating_mul(2)
        .saturating_add(non_modal.saturating_mul(usize::from(log_strips) + 1));
    strip_cost.saturating_add(iait_cost)
}

fn build_unique_rel_t(
    extents: &[PlacedExtent],
    min_x: u32,
    min_y: u32,
    ref_corner: u8,
    transposed: bool,
) -> Vec<(i32, usize)> {
    let right = ref_corner == 2 || ref_corner == 3;
    let bottom = ref_corner == 0 || ref_corner == 2;
    let mut rel_ts: Vec<i32> = extents
        .iter()
        .map(|&ext| {
            if transposed {
                (ext.x - min_x) as i32 + if right { ext.w.max(1) as i32 - 1 } else { 0 }
            } else {
                (ext.y - min_y) as i32 + if bottom { ext.h.max(1) as i32 - 1 } else { 0 }
            }
        })
        .collect();
    rel_ts.sort_unstable();

    let mut unique = Vec::new();
    for t in rel_ts {
        if let Some(last) = unique.last_mut().filter(|(prev, _): &&mut (i32, usize)| *prev == t) {
            last.1 += 1;
        } else {
            unique.push((t, 1));
        }
    }
    unique
}

fn select_strips_and_phase(
    extents: &[PlacedExtent],
    min_x: u32,
    min_y: u32,
    ref_corner: u8,
    transposed: bool,
) -> (u8, i32) {
    let unique_t = build_unique_rel_t(extents, min_x, min_y, ref_corner, transposed);
    let max_phase = if transposed { min_x } else { min_y };
    let mut best_cost = usize::MAX;
    let mut best_log = 0u8;
    let mut best_phase = 0i32;

    for log_strips in [0u8, 2, 3] {
        let strip_width = 1i32 << log_strips;
        let phase_limit = (strip_width as u32).min(max_phase.saturating_add(1)) as i32;
        for phase in 0..phase_limit {
            let cost = estimate_strip_phase_cost(
                &unique_t,
                extents.len(),
                log_strips,
                strip_width,
                phase,
            );
            if cost < best_cost {
                best_cost = cost;
                best_log = log_strips;
                best_phase = phase;
            }
        }
    }
    (best_log, best_phase)
}

pub(crate) fn plan_text_region_geometry(
    extents: &[PlacedExtent],
    config: &Jbig2Config,
) -> TextRegionGeometry {
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for &ext in extents {
        min_x = min_x.min(ext.x);
        min_y = min_y.min(ext.y);
        max_x = max_x.max(ext.x.saturating_add(ext.w));
        max_y = max_y.max(ext.y.saturating_add(ext.h));
    }

    let v064 = config.symbol_mode && config.uses_v064_symbol_optimizations();
    let transposed = if config.text_transposed {
        true
    } else if v064 && config.text_ref_corner == 1 && config.text_log_strips == 0 {
        detect_vertical_cjk_columns(extents)
    } else {
        false
    };
    let ref_corner = if config.text_ref_corner != 1 {
        config.text_ref_corner.min(3)
    } else if v064 && !transposed {
        0 // BOTTOMLEFT baseline alignment
    } else {
        1 // TOPLEFT
    };
    let (log_strips, phase) = if config.text_log_strips != 0 {
        (config.text_log_strips.min(3), 0)
    } else if v064 {
        select_strips_and_phase(extents, min_x, min_y, ref_corner, transposed)
    } else {
        (0, 0)
    };

    let (region_x, region_y) = if transposed {
        (min_x.saturating_sub(phase as u32), min_y)
    } else {
        (min_x, min_y.saturating_sub(phase as u32))
    };
    TextRegionGeometry {
        region_x,
        region_y,
        region_width: max_x.saturating_sub(region_x),
        region_height: max_y.saturating_sub(region_y),
        ref_corner,
        transposed,
        log_strips,
        strip_width: 1i32 << log_strips,
    }
}

/// Computes `(strip_base, s, t_offset, s_advance)` for one glyph extent under `geom` (T.88 §6.4.5).
#[inline]
pub(crate) fn compute_instance_strip_coords(
    ext: PlacedExtent,
    geom: &TextRegionGeometry,
) -> (i32, i32, i32, i32) {
    let right = geom.ref_corner == 2 || geom.ref_corner == 3;
    let bottom = geom.ref_corner == 0 || geom.ref_corner == 2;
    let rel_x = ext.x as i32 - geom.region_x as i32;
    let rel_y = ext.y as i32 - geom.region_y as i32;
    let w_adv = ext.w.max(1) as i32 - 1;
    let h_adv = ext.h.max(1) as i32 - 1;
    let (s, t, s_advance) = if !geom.transposed {
        (rel_x, rel_y + if bottom { h_adv } else { 0 }, w_adv)
    } else {
        (rel_y, rel_x + if right { w_adv } else { 0 }, h_adv)
    };
    let strip_base = t.div_euclid(geom.strip_width) * geom.strip_width;
    let t_offset = t - strip_base;
    (strip_base, s, t_offset, s_advance)
}

#[inline]
fn iads_decision_bits(delta: i32) -> u32 {
    match delta {
        0 => 2,
        1 => 3,
        -3..=-1 | 2..=3 => 4,
        -19..=-4 | 4..=19 => 7,
        -83..=-20 | 20..=83 => 10,
        _ => 13,
    }
}

/// Selects the optimal 5-bit signed `SBDSOFFSET` (`-16..=15`) over consecutive intra-strip gaps.
pub(crate) fn select_optimal_ds_offset(
    strip_s_adv: impl Iterator<Item = (i32, i32, i32)>,
    config: &Jbig2Config,
) -> i8 {
    if !(config.symbol_mode && config.uses_v064_symbol_optimizations()) || config.text_ds_offset != 0
    {
        return config.text_ds_offset;
    }

    const HIST_MIN: i32 = -32;
    const HIST_LEN: usize = 96; // -32..=63
    let mut hist = [0u32; HIST_LEN];
    let mut gap_count = 0usize;
    let mut prev_strip = i32::MIN;
    let mut expected_s = 0i32;

    for (strip_base, s, s_advance) in strip_s_adv {
        if strip_base == prev_strip {
            let gap = s - expected_s;
            if (HIST_MIN..HIST_MIN + HIST_LEN as i32).contains(&gap) {
                hist[(gap - HIST_MIN) as usize] += 1;
            }
            gap_count += 1;
        } else {
            prev_strip = strip_base;
        }
        expected_s = s + s_advance;
    }

    if gap_count < 4 {
        return 0;
    }

    let mut best_offset = 0i8;
    let mut best_cost = u64::MAX;
    for off in -16i8..=15 {
        let off_i32 = i32::from(off);
        let mut cost = 0u64;
        for (bucket, &count) in hist.iter().enumerate() {
            if count > 0 {
                let gap = HIST_MIN + bucket as i32;
                cost += u64::from(count) * u64::from(iads_decision_bits(gap - off_i32));
            }
        }
        if cost < best_cost
            || (cost == best_cost
                && (off.unsigned_abs(), off < 0)
                    < (best_offset.unsigned_abs(), best_offset < 0))
        {
            best_cost = cost;
            best_offset = off;
        }
    }
    best_offset
}

/// Replays the T.88 §6.4.5 decoding of the coded instances and logs, for
/// the first 60 and for any mismatch, where the decoder would place each
/// against where the encoder meant it.
fn push_decode_simulation_lines(
    enc_debug_lines: &mut Vec<String>,
    encoded_instances: &[EncodedInstance],
    strip_width: i32,
    sbdsoffset: i32,
    min_x: u32,
    min_y: u32,
) {
    enc_debug_lines.push(String::new());
    enc_debug_lines.push(format!("=== DECODE SIMULATION ==="));
    enc_debug_lines.push(format!(
        "{:<6} {:<10} {:<10} {:<10} {:<10} {:<10} {:<10} {:<8}",
        "Idx", "ExpX", "ExpY", "DecS", "DecT", "AbsX", "AbsY", "Match?"
    ));

    // Collect the IADT, IAFS, IADS, IAIT values and symbol_ids in encoding order for replay
    let sbstrips = strip_width;
    let mut dec_stript = 0i32;
    let mut dec_firsts = 0i32;
    let mut sim_idx = 0usize;
    let mut strip_start = 0usize;

    // Group instances by strip_base (they're already sorted)
    while sim_idx < encoded_instances.len() {
        let current_strip = encoded_instances[sim_idx].strip_base;

        // §6.4.5 step 2: STRIPT = STRIPT + IADT × SBSTRIPS
        if sim_idx == strip_start || sim_idx == 0 {
            let iadt_value = (current_strip - dec_stript) / sbstrips;
            dec_stript += iadt_value * sbstrips;
        }

        let mut first_in_strip = true;
        let mut dec_curs = 0i32;
        let strip_base = current_strip;

        while sim_idx < encoded_instances.len()
            && encoded_instances[sim_idx].strip_base == strip_base
        {
            let item = encoded_instances[sim_idx];

            if first_in_strip {
                // §6.4.5: FIRSTS = FIRSTS + IAFS; CURS = FIRSTS
                let iafs = item.s - dec_firsts;
                dec_firsts += iafs;
                dec_curs = dec_firsts;
                first_in_strip = false;
            } else {
                // §6.4.5: encoder emits IADS = item.s - dec_curs - SBDSOFFSET so that
                // the decoder's CURS = CURS + IADS + SBDSOFFSET lands on item.s.
                let iads = item.s - dec_curs - sbdsoffset;
                dec_curs += iads + sbdsoffset;
            }

            // §6.4.5: TI = STRIPT * SBSTRIPS + IAIT (IAIT=0 when SBSTRIPS=1)
            let dec_ti = dec_stript;
            let dec_si = dec_curs;

            // Absolute page coords the decoder would compute
            let abs_x = dec_si + min_x as i32;
            let abs_y = dec_ti + min_y as i32;

            // Expected absolute coords (what we intended)
            let exp_x = item.s + min_x as i32;
            let exp_y = item.strip_base + min_y as i32;

            let ok = abs_x == exp_x && abs_y == exp_y;
            let tag = if ok { "OK" } else { "MISMATCH!" };

            if !ok || sim_idx < 60 {
                enc_debug_lines.push(format!(
                    "{:<6} {:<10} {:<10} {:<10} {:<10} {:<10} {:<10} {:<8}",
                    sim_idx, exp_x, exp_y, dec_si, dec_ti, abs_x, abs_y, tag
                ));
            }

            // §6.4.5 step 4g: CURS = CURS + WI - 1
            dec_curs += item.s_advance;
            sim_idx += 1;
        }
        strip_start = sim_idx;
    }
}

/// Appends the page 0 encoding log to the matching log file, ignoring I/O
/// failures.
fn append_encoding_log(enc_debug_lines: &[String]) {
    let log_path = std::path::Path::new("jbig2_debug_page0.log");
    // Append to same file as matching log
    let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    else {
        return;
    };
    use std::io::Write;
    let _ = writeln!(f, "");
    for line in enc_debug_lines {
        let _ = writeln!(f, "{}", line);
    }
}

pub fn encode_text_region_mapped(
    instances: &[SymbolInstance],
    config: &Jbig2Config,
    all_symbols: &[BitImage],
    global_sym_to_dict_pos: &[u32],
    num_global_dict_symbols: u32,
    local_sym_to_dict_pos: &[u32],
    page_num: usize,
    num_local_dict_symbols: u32,
) -> Result<Vec<u8>> {
    if instances.is_empty() {
        return Err(anyhow!("No symbol instances provided for text region"));
    }

    let debug_encoding = page_num == 0 && std::env::var("JBIG2_DEBUG").map_or(false, |v| v == "1");
    let mut enc_debug_lines: Vec<String> = Vec::new();

    let num_total_dict_symbols = num_global_dict_symbols + num_local_dict_symbols;

    let mut payload = Vec::new();
    let mut coder = Jbig2ArithCoder::new();

    let extents: Vec<PlacedExtent> = instances
        .iter()
        .map(|instance| {
            let sym = &all_symbols[instance.symbol_index];
            PlacedExtent {
                x: instance.position.x,
                y: instance.position.y,
                w: sym.width as u32,
                h: sym.height as u32,
            }
        })
        .collect();
    let geom = plan_text_region_geometry(&extents, config);
    let strip_width = geom.strip_width;
    let mut encoded_instances = Vec::with_capacity(instances.len());

    for (instance, &ext) in instances.iter().zip(&extents) {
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
        encoded_instances.push(EncodedInstance {
            strip_base,
            s,
            t_offset,
            symbol_id,
            s_advance,
        });
    }

    encoded_instances.sort_by_key(|e| (e.strip_base, e.s));
    let ds_offset = select_optimal_ds_offset(
        encoded_instances
            .iter()
            .map(|e| (e.strip_base, e.s, e.s_advance)),
        config,
    );

    let params = TextRegionParams {
        width: geom.region_width,
        height: geom.region_height,
        x: geom.region_x,
        y: geom.region_y,
        ds_offset,
        refine: config.text_refine,
        log_strips: geom.log_strips,
        ref_corner: geom.ref_corner,
        transposed: geom.transposed,
        comb_op: config.text_comb_op,
        refine_template: config.text_refine_template,
    };

    payload.extend(params.to_bytes());
    payload.extend_from_slice(&(instances.len() as u32).to_be_bytes());

    // T.88 §7.4.3.1.7 / §6.5.8.2.3 (SDHUFF=0): arithmetic text-region IAID uses
    // SBSYMCODELEN = ceil(log2(SBNUMSYMS)) with NO floor of 1. The formulas differ
    // only at SBNUMSYMS == 1, where the decoder reads zero ID bits; emitting a
    // spurious 1-bit IAID there desyncs the arithmetic decoder for every later
    // symbol (S-coordinate corruption). encode_iaid is skipped when this is 0.
    let symbol_id_bits = log2up(num_total_dict_symbols.max(1));

    if debug_encoding {
        enc_debug_lines.push(format!("=== PAGE 0 ENCODING LOG ==="));
        enc_debug_lines.push(format!(
            "Region: {}x{} at ({},{})",
            params.width, params.height, params.x, params.y
        ));
        enc_debug_lines.push(format!(
            "min_x={} min_y={} strip_width={}",
            geom.region_x, geom.region_y, strip_width
        ));
        enc_debug_lines.push(format!(
            "Total instances: {}, dict symbols: {}",
            encoded_instances.len(),
            num_total_dict_symbols
        ));
        enc_debug_lines.push(String::new());

        // Show mapping from symbol_id to dimensions for reference
        enc_debug_lines.push("Symbol ID -> dimensions lookup (first 30):".to_string());
        for (dict_id, sym) in all_symbols.iter().enumerate().take(30) {
            let dict_pos = symbol_id_from_dense_maps(
                dict_id,
                global_sym_to_dict_pos,
                num_global_dict_symbols,
                local_sym_to_dict_pos,
            )
            .unwrap_or(u32::MAX);
            enc_debug_lines.push(format!(
                "  gs_idx={} -> dict_pos={} ({}x{})",
                dict_id, dict_pos, sym.width, sym.height
            ));
        }
        enc_debug_lines.push(String::new());

        enc_debug_lines.push(format!(
            "{:<6} {:<8} {:<8} {:<10} {:<8} {:<10} {:<10} {:<10}",
            "Idx", "SymID", "SymAdv", "StripBase", "TOffset", "RelS", "DeltaT", "DeltaS"
        ));
    }

    let mut strip_t = 0i32;
    let mut first_s = 0i32;
    let mut idx = 0usize;

    // §6.4.5 step 1: initial STRIPT value (decoder reads one IADT before the loop)
    coder.encode_integer(IntProc::Iadt, 0)?;

    let sbdsoffset = params.ds_offset as i32;

    while idx < encoded_instances.len() {
        let current_strip = encoded_instances[idx].strip_base;
        let delta_t = current_strip - strip_t;
        coder.encode_integer(IntProc::Iadt, delta_t.div_euclid(strip_width))?;

        if debug_encoding && delta_t != 0 {
            enc_debug_lines.push(format!(
                "--- strip break: IADT delta_t={} (strip_t {} → {})",
                delta_t, strip_t, current_strip
            ));
        }
        strip_t = current_strip;

        let mut first_symbol_in_strip = true;
        let mut current_s = 0i32;
        while idx < encoded_instances.len() && encoded_instances[idx].strip_base == current_strip {
            let item = encoded_instances[idx];
            let delta_s;
            if first_symbol_in_strip {
                delta_s = item.s - first_s;
                coder.encode_integer(IntProc::Iafs, delta_s)?;
                first_s += delta_s;
                current_s = first_s;
                first_symbol_in_strip = false;
            } else {
                // T.88 §6.4.5 step 4d: decoder computes CURS = CURS + IADS + SBDSOFFSET.
                // Therefore encode IADS = (item.s - current_s) - sbdsoffset so the
                // decoder lands on item.s.
                delta_s = item.s - current_s - sbdsoffset;
                coder.encode_integer(IntProc::Iads, delta_s)?;
                current_s += delta_s + sbdsoffset;
            }

            if debug_encoding {
                enc_debug_lines.push(format!(
                    "{:<6} {:<8} {:<8} {:<10} {:<8} {:<10} {:<10} {:<10}",
                    idx,
                    item.symbol_id,
                    item.s_advance,
                    item.strip_base,
                    item.t_offset,
                    item.s,
                    delta_t,
                    delta_s
                ));
            }

            if strip_width > 1 {
                coder.encode_integer(IntProc::Iait, item.t_offset)?;
            }
            if symbol_id_bits > 0 {
                coder.encode_iaid(item.symbol_id, symbol_id_bits as u8)?;
            }
            current_s += item.s_advance;
            idx += 1;
        }
        coder.encode_oob(IntProc::Iads)?;
    }

    // Decode simulation: replay §6.4.5 from the encoder's perspective
    // to verify positions match what the decoder will compute.
    if debug_encoding {
        push_decode_simulation_lines(
            &mut enc_debug_lines,
            &encoded_instances,
            strip_width,
            params.ds_offset as i32,
            geom.region_x,
            geom.region_y,
        );
    }

    // Write encoding debug log for page 0
    if debug_encoding && !enc_debug_lines.is_empty() {
        append_encoding_log(&enc_debug_lines);
    }

    coder.flush_with_termination(true, config.canonical_arithmetic_termination);
    payload.extend(coder.as_bytes());

    Ok(payload)
}
/// Encodes a text region segment to the output.
///
/// This function takes a list of symbols and their instances in the text region,
/// and encodes them according to JBIG2 spec §6.4.10. It supports both absolute coordinates
/// and IADW/IADH delta encoding for more efficient compression.
pub fn encode_text_region(
    instances: &[SymbolInstance],
    config: &Jbig2Config,
    all_known_symbols: &[&BitImage],
    global_dict_indices: &[usize],
    local_dict_indices: &[usize],
) -> Result<Vec<u8>> {
    // Validate instances
    if instances.is_empty() {
        return Err(anyhow!("No symbol instances provided for text region"));
    }

    // Validate global dictionary indices
    if global_dict_indices
        .iter()
        .any(|&idx| idx >= all_known_symbols.len())
    {
        return Err(anyhow!("Invalid global dictionary index in text region"));
    }

    // Validate local dictionary indices if provided
    if !local_dict_indices.is_empty() {
        if local_dict_indices
            .iter()
            .any(|&idx| idx >= all_known_symbols.len())
        {
            return Err(anyhow!("Invalid local dictionary index in text region"));
        }
    }

    // Validate each instance
    for (i, instance) in instances.iter().enumerate() {
        if instance.symbol_index >= all_known_symbols.len() {
            return Err(anyhow!(
                "Symbol instance {} references invalid symbol index {} (max {})",
                i,
                instance.symbol_index,
                all_known_symbols.len() - 1
            ));
        }

        let symbol = &all_known_symbols[instance.symbol_index];
        if instance.position.x as u64 + symbol.width as u64 > u32::MAX as u64
            || instance.position.y as u64 + symbol.height as u64 > u32::MAX as u64
        {
            return Err(anyhow!(
                "Symbol instance {} at position ({}, {}) would overflow 32-bit coordinates",
                i,
                instance.position.x,
                instance.position.y
            ));
        }
    }
    let mut payload = Vec::new();
    let mut coder = Jbig2ArithCoder::new();

    let extents: Vec<PlacedExtent> = instances
        .iter()
        .map(|instance| {
            let sym = &all_known_symbols[instance.symbol_index()];
            PlacedExtent {
                x: instance.position().x,
                y: instance.position().y,
                w: sym.width as u32,
                h: sym.height as u32,
            }
        })
        .collect();
    let geom = plan_text_region_geometry(&extents, config);
    let strip_width = geom.strip_width;
    let mut encoded_instances = Vec::with_capacity(instances.len());

    for (instance, &ext) in instances.iter().zip(&extents) {
        let sym_idx_in_all_known_list = instance.symbol_index();
        let symbol_id_to_encode = if let Some(pos_global) = global_dict_indices
            .iter()
            .position(|&idx| idx == sym_idx_in_all_known_list)
        {
            pos_global as u32
        } else if let Some(pos_local) = local_dict_indices
            .iter()
            .position(|&idx| idx == sym_idx_in_all_known_list)
        {
            (global_dict_indices.len() + pos_local) as u32
        } else {
            anyhow::bail!(
                "Symbol instance (index {}) not found in referred dictionaries!",
                sym_idx_in_all_known_list
            );
        };

        let (strip_base, s, t_offset, s_advance) = compute_instance_strip_coords(ext, &geom);
        encoded_instances.push(EncodedInstance {
            strip_base,
            s,
            t_offset,
            symbol_id: symbol_id_to_encode,
            s_advance,
        });
    }

    // Sort strip-wise (along T), then along S inside each strip.
    encoded_instances.sort_by_key(|e| (e.strip_base, e.s));
    let ds_offset = select_optimal_ds_offset(
        encoded_instances
            .iter()
            .map(|e| (e.strip_base, e.s, e.s_advance)),
        config,
    );

    let params = TextRegionParams {
        width: geom.region_width,
        height: geom.region_height,
        x: geom.region_x,
        y: geom.region_y,
        ds_offset,
        refine: config.text_refine,
        log_strips: geom.log_strips,
        ref_corner: geom.ref_corner,
        transposed: geom.transposed,
        comb_op: config.text_comb_op,
        refine_template: config.text_refine_template,
    };
    if cfg!(debug_assertions) {
        trace!("encode_text_region: TextRegionParams details: {:?}", params);
    }
    // Write text-region header and number of instances (SBNUMINSTANCES).
    payload.extend(params.to_bytes());
    payload.extend_from_slice(&(instances.len() as u32).to_be_bytes());

    // Number of bits used by IAID symbol coding.
    let num_total_dict_symbols = (global_dict_indices.len() + local_dict_indices.len()) as u32;
    // T.88 §7.4.3.1.7 / §6.5.8.2.3 (SDHUFF=0): arithmetic text-region IAID uses
    // SBSYMCODELEN = ceil(log2(SBNUMSYMS)) with NO floor of 1. The formulas differ
    // only at SBNUMSYMS == 1, where the decoder reads zero ID bits; emitting a
    // spurious 1-bit IAID there desyncs the arithmetic decoder for every later
    // symbol (S-coordinate corruption). encode_iaid is skipped when this is 0.
    let symbol_id_bits = log2up(num_total_dict_symbols.max(1));

    let mut strip_t = 0i32;
    let mut first_s = 0i32;
    let mut idx = 0usize;
    let sbdsoffset = params.ds_offset as i32;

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
            let item = encoded_instances[idx];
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
            if symbol_id_bits > 0 {
                coder.encode_iaid(item.symbol_id, symbol_id_bits as u8)?;
            }
            current_s += item.s_advance;
            idx += 1;
        }
        coder.encode_oob(IntProc::Iads)?;
    }

    coder.flush_with_termination(true, config.canonical_arithmetic_termination);
    payload.extend(coder.as_bytes());

    Ok(payload)
}
// ── Union-Find helpers for symbol clustering ──────────────────────────

pub(crate) fn uf_find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]]; // path halving
        i = parent[i];
    }
    i
}

pub(crate) fn uf_union(parent: &mut [usize], rank: &mut [u32], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return;
    }
    if rank[ra] < rank[rb] {
        parent[ra] = rb;
    } else if rank[ra] > rank[rb] {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] += 1;
    }
}

pub(crate) fn log2up(v: u32) -> u32 {
    if v == 0 {
        return 0;
    }
    let is_pow_of_2 = (v & (v - 1)) == 0;
    let mut r = 0;
    let mut val = v;
    while val > 1 {
        val >>= 1;
        r += 1;
    }
    r + if is_pow_of_2 { 0 } else { 1 }
}
/// Encodes a single page image using a symbol dictionary.
/// This is a high-level function that demonstrates the new encoding pipeline.
pub fn encode_page_with_symbol_dictionary(
    image: &BitImage,
    config: &Jbig2Config,
    next_segment_num: u32,
) -> Result<(Vec<u8>, u32)> {
    // 1. Extract symbols from the page image using CC analysis
    #[cfg(feature = "symboldict")]
    let extracted_symbols = {
        let dpi = 300; // Default DPI
        let losslevel = if config.is_lossless { 0 } else { 1 };
        let cc_image = analyze_page(image, dpi, losslevel);
        let shapes = cc_image.extract_shapes();
        // Convert to (Rect, BitImage) format
        shapes
            .into_iter()
            .map(|(bitmap, bbox)| {
                let rect = Rect {
                    x: bbox.xmin as u32,
                    y: bbox.ymin as u32,
                    width: bbox.width() as u32,
                    height: bbox.height() as u32,
                };
                (rect, bitmap)
            })
            .collect::<Vec<_>>()
    };
    // Without `symboldict` there is no CC analysis to extract symbols with, so
    // this page contributes no text region. Bind `image` so the signature stays
    // honest in both configurations.
    #[cfg(not(feature = "symboldict"))]
    let extracted_symbols: Vec<(Rect, BitImage)> = {
        debug_assert!(image.width > 0 && image.height > 0);
        Vec::new()
    };

    if extracted_symbols.is_empty() {
        return Ok((Vec::new(), next_segment_num));
    }

    // 2. Build the symbol dictionary and get symbol instances
    let mut comparator = Comparator::default();
    let (dictionary_symbols, text_region_instances) =
        build_dictionary_and_get_instances(&extracted_symbols, &mut comparator);
    debug!(
        "Built dictionary with {} symbols and {} instances",
        dictionary_symbols.len(),
        text_region_instances.len()
    );

    let mut output = Vec::new();
    let mut current_segment_number = next_segment_num;

    // 3. Encode the symbol dictionary segment, getting the final symbol-ID mapping.
    let dict_refs: Vec<&BitImage> = dictionary_symbols.iter().collect();
    let dict_layout = plan_symbol_dictionary_layout(&dict_refs, config, None)?;
    let encoded_dict = encode_symbol_dictionary_segments(&dict_refs, config, &dict_layout)?;
    let dict_segment_number = current_segment_number;
    current_segment_number += 1;
    Segment {
        number: dict_segment_number,
        seg_type: SegmentType::SymbolDictionary,
        referred_to: Vec::new(),
        page: Some(1),
        payload: encoded_dict.payload.clone(),
        ..Default::default()
    }
    .write_into(&mut output)?;

    // 4. Encode the text region segment using canonical symbol IDs.
    let mut symbol_instances: Vec<SymbolInstance> = text_region_instances
        .iter()
        .map(|instance| {
            let orig_id = instance.symbol_id as usize;
            let symbol_bitmap = if orig_id < dictionary_symbols.len() {
                &dictionary_symbols[orig_id]
            } else {
                &dictionary_symbols[0]
            };
            SymbolInstance {
                symbol_index: orig_id,
                position: instance.position(),
                instance_bitmap: symbol_bitmap.clone(),
                needs_refinement: instance.is_refinement,
                refinement_dx: instance.dx,
                refinement_dy: instance.dy,
            }
        })
        .collect();

    for (orig_idx, refinement) in dict_layout.refinements.iter().enumerate() {
        let Some(refinement) = refinement else {
            continue;
        };
        for instance in &mut symbol_instances {
            if instance.symbol_index == orig_idx {
                instance.symbol_index = refinement.prototype_input_index;
                instance.needs_refinement = true;
                instance.refinement_dx = refinement.refinement_dx;
                instance.refinement_dy = refinement.refinement_dy;
            }
        }
    }

    let region_payload = if !config.uses_lossy_symbol_dictionary()
        && (config.refine || symbol_instances.iter().any(|inst| inst.needs_refinement))
    {
        encode_text_region_with_refinement(
            &symbol_instances,
            config,
            &dictionary_symbols,
            &encoded_dict.input_to_exported_pos,
            encoded_dict.exported_symbol_count,
            &[],
            0,
        )?
    } else {
        encode_text_region_mapped(
            &symbol_instances,
            config,
            &dictionary_symbols,
            &encoded_dict.input_to_exported_pos,
            encoded_dict.exported_symbol_count,
            &[],
            0,
            0,
        )?
    };

    let region_segment = Segment {
        number: current_segment_number,
        seg_type: SegmentType::ImmediateTextRegion,
        retain_flags: 0,
        referred_to: vec![dict_segment_number],
        page: Some(1), // Assuming page 1
        payload: region_payload,
        ..Default::default()
    };

    // You might want to log text_region_params here too if they are accessible
    region_segment.write_into(&mut output)?;
    current_segment_number += 1;

    Ok((output, current_segment_number))
}
