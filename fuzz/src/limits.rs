//! Tight, fuzz-safe resource bounds shared across all targets and oracles.
//!
//! These ceilings keep single-input memory and runtime small (so libFuzzer
//! achieves high execs/sec and never triggers benign OOMs under ASan) while
//! still admitting every realistic small/medium PDF feature combination.

use exprim::SessionOptions;
use exprim::document::DocumentLimits;
use exprim::image::codec::DecodeLimits;
use exprim::prepress::InspectLimits;
use exprim::print_ir::PrintRetentionLimits;
use exprim::print_ir::coverage::CoverageLimits;

/// Document parsing bounds for general fuzzing.
pub fn document_limits() -> DocumentLimits {
    DocumentLimits {
        max_reference_chain: 64,
        max_decoded_bytes_per_context: 16 << 20, // 16 MiB
        max_pages: 32,
        max_revisions: 16,
        max_objects: 1 << 15,
        ..DocumentLimits::default()
    }
}

/// Tighter document bounds for resource-limit stress fuzzing.
pub fn stress_document_limits() -> DocumentLimits {
    DocumentLimits {
        max_reference_chain: 32,
        max_decoded_bytes_per_context: 2 << 20, // 2 MiB
        max_pages: 16,
        max_revisions: 8,
        max_objects: 1 << 14,
        ..DocumentLimits::default()
    }
}

/// Single-pass `RenderSession` options (strips disabled).
pub fn session_whole_options() -> SessionOptions {
    let mut opts = SessionOptions::default();
    opts.cached_pages = 4;
    opts.cached_page_bytes = 16 << 20;
    opts.image_cache_bytes = 8 << 20;
    opts.font_cache_bytes = 8 << 20;
    opts.glyph_cache_bytes = 4 << 20;
    opts.surface_pool_bytes = 8 << 20;
    opts.strip_bytes = 0;
    opts
}

/// Forced-strip and minimal-cache `RenderSession` options for equivalence checks.
///
/// With `strip_bytes = 4 KiB` (strip floor is 256 rows or triggered whenever
/// `working_surface > 2 * strip_bytes`), a 192×192 RGBA surface (~147 KiB)
/// exercises the strip path on small fuzz rasters.
pub fn session_striped_tight_options() -> SessionOptions {
    let mut opts = SessionOptions::default();
    opts.cached_pages = 4;
    opts.cached_page_bytes = 1;
    opts.image_cache_bytes = 0;
    opts.font_cache_bytes = 0;
    opts.glyph_cache_bytes = 0;
    opts.surface_pool_bytes = 0;
    opts.strip_bytes = 16 * 1024;
    opts
}

/// Bounded print retention limits for `print_ir` and `prepress`.
pub fn print_retention_limits() -> PrintRetentionLimits {
    PrintRetentionLimits {
        max_draws: 4096,
        max_states: 1024,
        max_paints: 4096,
        max_icc_bytes: 2 << 20,
        ..PrintRetentionLimits::default()
    }
}

/// Bounded `exprim-prepress` inspection / preflight / plate limits.
pub fn inspect_limits() -> InspectLimits {
    InspectLimits {
        max_pages: 16,
        max_draws: 8192,
        max_findings: 512,
        max_action_nodes: 4096,
        max_unique_paints_evaluated: 1024,
        max_image_samples_per_xobject: 1024,
        max_image_samples: 8192,
        max_codec_pixels: 2_000_000,
        max_simulation_profiles: 8,
        cancellation: None,
        retention: print_retention_limits(),
    }
}

/// Bounded native plate coverage limits.
pub fn coverage_limits() -> CoverageLimits {
    CoverageLimits {
        max_page_pixels: 512 * 512,
        max_codec_pixels: 2_000_000,
        scratch_budget_bytes: 16 << 20,
        clip_mask_budget_bytes: 4 << 20,
        ..CoverageLimits::default()
    }
}

/// Bounded codec limits for standalone `image_jpx` / codec fuzz targets.
pub fn codec_decode_limits(max_pixels: u64, max_working_bytes: u64) -> DecodeLimits {
    DecodeLimits {
        max_input_bytes: 4 << 20,
        max_pixels,
        max_output_bytes: max_working_bytes,
        max_working_bytes,
        should_cancel: None,
    }
}
