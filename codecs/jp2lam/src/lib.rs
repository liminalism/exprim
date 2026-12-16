mod batch;
pub mod content;
pub mod decode;
mod dwt;
mod encode;
mod error;
#[cfg(feature = "image")]
mod image_encoder;
mod j2k;
mod jp2;
mod model;
mod mq;
mod perceptual;
mod plan;
mod profile;
mod simd;
mod t2;
mod tier1;
mod tiling;

pub use batch::{
    BatchComponentProfile, BatchDecoder, BatchEncoder, BatchProfile, decode_batch, encode_batch,
};
pub use content::{ContentClass, ContentStats, analyze as analyze_content, auto_quality};
pub use decode::{
    DEFAULT_DECODE_BUFFER_POOL_BYTES, DecodeConcurrency, DecodeIntoInfo, DecodeLimits,
    DecodeMetadata, DecodeOutputFormat, DecodeRegion, DecodeRequest, DecodeResolution,
    DecodeResult, DecodeTarget, DecodedRaster, ExtendedDecodeMetadata, InDataAlpha, Jp2BufferPool,
    Jp2DecodeStats, Jp2Decoder, Jp2StripDecoder, PreparedJp2, decode_from_reader,
    decode_from_reader_request,
    decode_jp2, decode_jp2_request, decode_jp2_with_stats, inspect_jp2,
    inspect_jp2_extended_with_limits, inspect_jp2_header_for_reduction, inspect_jp2_with_limits,
    prepare_jp2,
};
#[cfg(feature = "counters")]
pub use encode::counters::{
    CLEANUP_PASSES, EMPTY_BLOCKS, MQ_SYMBOLS, MR_PASSES, MemoryCounterSnapshot, SP_PASSES,
    TOTAL_BLOCKS, TOTAL_PASS_BYTES, memory_snapshot, print, reset,
};
pub use encode::ssim::{PERCEPTUAL_PROBES, StreamEvaluator, last_achieved_score};
pub use encode::ssim_oracle::{
    OracleConfig, OracleFeatures, OracleLabel, OracleProbe, OracleStatus, OracleSweepResult,
    default_oracle_body_fractions, default_oracle_quant_qualities, default_oracle_targets,
    reduce_labels, sweep_source,
};
pub use encode::{
    EncodeMetrics, clear_timing_data, encode, encode_to_writer, encode_view, encode_view_to_writer,
    encode_view_to_writer_with_request, encode_view_with_request, encode_with_psnr,
    encode_with_request, print_timing_data,
};
pub use error::{Jp2LamError, Result};
#[cfg(feature = "image")]
pub use image_encoder::Jp2Encoder;
pub use j2k::decode_markers::{CodeBlockStyle, ProgressionOrder};
/// Pinned production SSIMULACRA2 identity, shared with JPXL.
///
/// A perceptual encode is only comparable across codecs when both score with
/// this string. Bumping it is an encoder-behaviour change.
pub use jpxl_perceptual::METRIC_VERSION;
pub use model::{
    ChannelRole, CodingOptions, ColorEncoding, ColorSpace, Component, ComponentSampleData,
    ComponentTransform, ComponentView, ComponentWaveletOverride, ContainerConformance,
    ContentProfile, DisplayColor, DisplayProfile, EncodeOptions, EncodeRequest,
    ExtendedColorEncoding, ExtendedColorSpace, ExtendedIccComponentModel, IccComponentModel,
    Image, ImageView, LinearSrgbTransform, OutputFormat, PerceptualEffort, PerceptualObservation,
    PerceptualProbe, PerceptualTarget, PerceptualTrace, Preset, QualityLayers, QualityStatus,
    RateControl, ResourceLimits, SamplePrecision, TilePolicy,
};
