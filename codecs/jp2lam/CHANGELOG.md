# Changelog

## 0.5.1 — 2026-12-24

- Charge `DecodeLimits::max_working_bytes` for what a request decodes, not
  for the full-size image. The old estimate, 20 bytes for every sample at
  full resolution, refused RGB images above about 18 megapixels under the
  default 1 GiB limit even when the request reduced them, cropped them or
  read them tile by tile. The new per-sample costs are checked against
  allocator peaks in `tests/working_set_limit.rs`.
- Decode fewer tiles at once when the full worker budget would exceed the
  limit. The output is unchanged.
- `inspect_*` and `prepare_jp2` check only the memory parsing needs.
- Add `Jp2LamError::LimitExceeded` and `is_limit_exceeded`. Requests over a
  `DecodeLimits` ceiling returned `DecodeFailed` before, so a valid stream
  looked corrupt. `is_decode_failure` still covers both.

## 0.5.0 — 2026-12-20

### Single-pass lossy encoding

- Encode ordinary unsigned 8-bit gray and sRGB images on demand. Byte,
  total-bpp and compression-ratio targets price terminated MQ codewords and
  packet headers against the complete J2K or JP2 limit. Each active block
  can have at most one uncommitted bitplane.
- Choose photographic and document preset passes before arithmetic coding.
  Every generated pass on these paths contributes to the final file. Preset
  sizes and decoded pixels can change, especially at shallow decompositions.
  Use an explicit byte target when size is a hard constraint.
- Write packets once on the default single-tile path. Progressive output can
  continue the same cursors for up to eight layers. Counted layers follow
  the selected body size even when an image finishes far below its cap.
  Eligible multi-tile images share a file budget across tiles.
- Keep the stored allocator for explicit memory limits on byte targets,
  non-default coding styles and layouts outside the direct path. Verified
  perceptual targets still decode and score candidates. Lossless encoding
  retains its existing behavior.

### Diagnostics

The optional `counters` feature reports generated and retained passes,
sample scans, MQ terminations, packet emission and block storage. Timing
builds can leave the feature disabled.

## 0.4.2 — 2026-12-15

SemVer-compatible `0.4.x` release adding non-standard color space and
unrestricted ICC support, per-component `QCC`/`COC` markers, streaming and
windowed low-memory decoding, native `aarch64` NEON and expanded AVX2 kernels,
Tier-1/Tier-2 speedups, and six latent bug fixes (`B1`–`B6`).

### Bug fixes (`B1`–`B6`)

- **CMYK planning & decode scope (`B1`):** Mapped `(None, ColorSpace::Cmyk)` to
  `ColorEncoding::Cmyk`, separated CMYK/multi-component encoding lanes from RGB
  MCT misclassification, and lifted the decoder component count ceiling to
  accept 5-component CMYK+Alpha and `DeviceN` streams.
- **Perceptual linearizer dispatch (`B2`):** `RateControl::Quality` now honors
  `options.color_encoding` and `EncodeRequest`, routing matrix-shaper ICC
  profiles through a D50→D65 Bradford linearizer or delegating to
  `LinearSrgbTransform` rather than silently scoring wide-gamut inputs through
  the 8-bit sRGB LUT.
- **Mixed-precision validation & `QCC` (`B3`):** Removed the 3-component-only
  restriction on mixed-precision handling and added per-component `QCC`
  markers so mixed bit-depths (e.g., 16-bit Gray + 8-bit Alpha) roundtrip
  accurately.
- **4-component RGBA `MCT = 1` (`B4`):** Retained and encoded trailing alpha in
  `prepare_unquantized_dwt_for_tile_rect` and `unquantized_dwt_retention_bytes`,
  applied `inverse_ict` to `&mut planes[..3]` when `planes.len() >= 3`, and
  restricted `precision + 1` RCT range expansion to chroma components `1..=2`.
- **`YCbCr` domain & CMYK contrast masking (`B5`):** Preserved `YCbCr` in
  `ColorSpace::encoding_domain()` separately from `is_mct_rgb_domain()` so
  `YCbCr` encodes emit `MCT = 0`, and adapted paper-white contrast masking for
  subtractive CMYK ink values.
- **Multi-`colr` `PREC` & ICC retention (`B6`):** Parsed all `colr` boxes in
  `jp2h`, selecting the highest-`PREC` supported entry and retaining raw ICC
  bytes across both `METH = 2` and `METH = 3` for Gray, RGB, CMYK, Lab, and
  multi-channel profiles with `XYZ ` or `Lab ` PCS.

### Memory & `Jp2BufferPool` (JP2-A: `M1`–`M6`)

- **Windowed ROI & streaming strip decoder (`M1`):** Added
  `WindowedSplitSubbands` for region-clipped (`DecodeRegion`) decodes and
  additive `Jp2StripDecoder` (`new`, `with_buffer_pool`, `next_strip_into`,
  `decoded_dimensions`, `remaining_rows`) for bounded-memory top-to-bottom
  striped decoding.
- **Zero-subband elision & parallel gap zeroing (`M2`):** Added
  `SubbandBuf::Zero` to avoid allocating all-zero subbands, unscrubbed pool
  checkouts (`take_unscrubbed_f32` / `take_unscrubbed_i32`), and parallel
  worker zeroing of zero-pass code-block gaps.
- **`Jp2BufferPool` unification (`M3`):** Unified `f32`/`i32` parked planes onto
  `Vec<u32>` storage with geometric ~12.5% size-class buckets, raised
  `DEFAULT_DECODE_BUFFER_POOL_BYTES` to `192 MiB`, and parked `coarse` DWT
  buffers early during 9/7 synthesis.
- **Alpha-first RGBA & streaming non-fast paths (`M4`):** Reconstructed 4-comp
  RGBA `MCT = 1` alpha before RGB Tier-1 planes and streamed `>8-bit`, `sYCC`,
  and palette (`pclr`/`cmap`) outputs without full-frame planar `i32`
  intermediates.
- **Zero-clone preparation & flat arenas (`M5`):** Stored `ParsedJp2Core` in
  `Arc` inside `PreparedJp2`, moved Tier-2 segment/tag-tree allocations into
  reusable flat arenas on `DecodeScratch`, and cached `LevelSynthScratch` /
  `LevelSynth53Scratch`.
- **Encoder peak memory (`M6`):** Streamed tile `f32` reconstructions directly
  into `StreamEvaluator::linear`, dropped `Observation::tile_parts` cloning
  during rate probing, and avoided redundant codestream re-parsing during JP2
  wrapping.

### Decoding CPU efficiency, SIMD & concurrency (JP2-B: `P1`–`P5`)

- **Tier-1 (`P1`):** Extracted `MqLocal` with `#[cold] fill_slow`, added
  const-unrolled 4-row stripe decoders, fused `LUT_CTXNO_SC`/`LUT_SPB` into a
  256-byte table, skipped `scratch.reset` on zero-pass code-blocks, and reduced
  per-worker `max_abs` once after the parallel loop.
- **Native `aarch64` NEON (`P2`):** Added `std::arch::aarch64` NEON kernels
  (active under `--no-default-features`) for 4×4 transpose/dequantization, 5/3
  and non-FMA 9/7 lifting + interleave, `inverse_ict`/`inverse_rct`, and
  RGB/RGBA/Gray packing.
- **Tier-2 (`P3`):** Added progression early-exit for `RLCP`/`RPCL`/single-layer
  `LRCP`, `PLT`/`TLM` marker parsing and fast-skipping, and a 64-bit buffered
  `PacketBioReader`.
- **DWT & packers (`P4`):** Added L1D strip-blocked (`STRIP_W = 256`) 9/7 and
  5/3 synthesis, explicit non-FMA AVX2 `stream97` kernels, AVX2 `inverse_ict` /
  `finalize_gray_row_*` / `sycc_to_rgb`, and parallel packing for non-tight
  target strides and ROIs.
- **Scheduling (`P5`):** Weighted Tier-1 work by compressed bytes, cache-line
  aligned the worker cursor, parallelized Gray8 `build_prefix`, and enabled
  multi-tile parallel dispatch when `tile_count >= 2 && workers > 1`.

### Non-standard color spaces, unrestricted ICC & `QCC`/`COC` (JP2-C)

- **Additive `0.4.2` API:** Added `ContainerConformance`, `ExtendedColorSpace`,
  `ExtendedIccComponentModel`, `ChannelRole`, `ExtendedColorEncoding`,
  `ComponentWaveletOverride`, `LinearSrgbTransform`, `EncodeRequest`,
  `encode_with_request`, `encode_view_with_request`,
  `encode_view_to_writer_with_request`, `ExtendedDecodeMetadata`,
  `inspect_jp2_extended_with_limits`, `PreparedJp2::{icc_profile_bytes,
  extended_colorspace, channel_roles}`, and `Image`/`ImageView` CMYK,
  CMYK+Alpha, and `sYCC` constructors while keeping all `0.4.1` enums and
  all-`pub` structs unchanged.
- **Container & codestream:** Defaulted Part-2 ICC (`METH = 3`), `CIELab`
  (`EnumCS = 14`), and `DeviceN` to ISO 15444-2 (`ftyp = "jpx "` + `rreq`),
  with opt-in `ContainerConformance::LegacyJp2Icc` (`ftyp = "jp2 "` +
  `METH = 2`); enabled `sYCC` (`EnumCS = 18`) with BT.601 PCRD weights, rich
  `cdef` role encoding/decoding, per-component `QCC`/`COC` (hybrid 9/7 + 5/3
  CMYK and lossless RGB `RCT`), and upgraded `box_downscale_view` and built-in
  linearizers.

## 0.4.1 — 2026-12-14

### Decoding performance and memory

- `Jp2BufferPool` (`DEFAULT_DECODE_BUFFER_POOL_BYTES` = 128 MiB) parks and
  reuses large Tier-1 subband (`SplitSubbands` and monolithic coefficient
  planes) and streaming 9/7 and 5/3 inverse-DWT intermediate buffers across
  `Jp2Decoder` calls (`Jp2Decoder::with_buffer_pool`, `buffer_pool`,
  `set_buffer_pool`, `release_idle_memory`). Reused Tier-1 planes are zeroed in
  user space without OS page unmap/soft-fault churn, while fully overwritten
  DWT planes skip zeroing. Measured bit-identical across five scanned-page
  codestreams: wall time drops 22–34% on 9–10.5 MP colour 9/7 scans (for
  example 109.7 → 72.4 ms single-threaded, 40.7 → 27.4 ms at four threads) and
  31–50% on a grayscale 5/3 scan (21.6 → 15.0 ms single-threaded, 11.6 → 5.8 ms
  at four threads).

## 0.4.0 — 2026-11-24

Decoded output is bit-identical to 0.3.1 on every stream 0.3.1 decoded; the
public API gains `PreparedJp2` / `prepare_jp2`,
`inspect_jp2_header_for_reduction`, `Jp2LamError::Cancelled`, and cancellable
`Jp2Decoder` entry points.

### Decoding performance

- MQ decoder in the software-conventions form (ITU-T T.88 Annex G) with a
  64-bit code register that buffers input a few bytes ahead: an MPS that
  needs no renormalisation is one subtraction and one compare, and the
  exchange and renormalisation path has no data-dependent branches. A
  context holds its whole probability state, so a decision is one load.
- The three Tier-1 passes derive, from each stripe column's flag word, the
  set of samples they code and visit only those, instead of testing every
  sample in every pass. Block scratch is kept in coding order (the four
  samples of a column adjacent).
- Gray output runs in row bands across the worker budget: the finest 9/7
  level with its conversion to bytes, and the 5/3 and planar 9/7 writers.
  The eight-bit conversion loop is separate from the rescaling one so the
  compiler vectorises it (about 3% of a 9/7 gray decode).
- Streaming four-row inverse 5/3 wavelet with runtime AVX2 lifting and fused
  finest-level RCT plus byte packing (active without the `simd` feature):
  reversible decodes drop coarse subbands as `LL1` is built, track the integer
  safety bound during Tier-1 block output instead of scanning full planes, and
  reconstruct the finest level directly into the caller's packed destination
  across budgeted row bands (`dwt_ms` 154 → 96 ms on 12.5 MP lossless RGB).
- Subband-tight Tier-1 planes (`LL1` separate from `HL1` and `LH1/HH1`), inline
  per-block merge state in Tier-2 (no per-tile hash map), pooled per-worker
  Tier-1 scratch on `Jp2Decoder`, AVX2 8×4 stripe-to-row block transpose and
  IEEE-754 midpoint dequantisation, active-component filtering when trailing
  alpha is ignored, and single-component-at-a-time packed reconstruction when
  `COD` signals no multiple-component transform (`4 B/px` working storage
  instead of `8–16 B/px`).
- Measured on 11-megapixel OpenJPEG-encoded streams, single thread, against
  0.3.1: lossless 5/3 RGB 3260 → about 2000-2300 ms, lossless gray scan
  1130 → 650 ms, 9/7 gray 276 → about 200 ms, 9/7 RGB 499 → 415 ms. With
  four workers 9/7 gray goes 107 → 62 ms.

### API

- `PreparedJp2` and `prepare_jp2` parse container and codestream framing once
  without copying embedded ICC profiles, paired with
  `Jp2Decoder::decode_prepared` and `Jp2Decoder::decode_prepared_into`.
  `inspect_jp2_header_for_reduction` computes wavelet reduction levels from the
  main header up to the first `SOT` marker without walking tile-parts.
- Cooperative cancellation via `Jp2LamError::Cancelled` (`is_cancelled`) and
  `Jp2Decoder::{decode_cancellable, decode_into_cancellable,
  decode_prepared_cancellable, decode_prepared_into_cancellable}`, polled
  across Tier-2 packet reading, serial and parallel Tier-1 code-blocks, and
  post-Tier-1 synthesis bands.
- Post-Tier-1 parallel synthesis and packing bands strictly honour
  `DecodeConcurrency::Budgeted(n)` instead of fanning out to the full Rayon
  pool when `n >= 2`.

### Decoding robustness

- Bytes after a tile's last packet are ignored instead of rejected, and a
  code block signalled with more coding passes than its bit-planes hold is
  decoded up to its last bit-plane (as OpenJPEG does). The OpenJPEG
  conformance stream `kodak_2layers_lrcp.j2c` needs both.
- `JP2LAM_TRACE_T2` is read once per process, not once per packet.

## 0.3.1 — 2026-11-09

Changes since 0.3.0 (published 2026-11-03). The decoder is bit-identical to
0.3.0 on every stream in the renderer's corpus (20 streams, two reduction
levels each) and on the crate's own test suite; the public API gains one
function and one `DecodeMetadata` method.

### Decoding performance (serial)

- Streaming inverse 9/7 wavelet: each resolution level is synthesised in one
  pass, so full-resolution subband planes are never materialised.
- Tier-1 on OpenJPEG-style packed stripe-column flags with an inlined MQ
  decoder; the three passes run on exact-length stripe slices so the compiler
  can elide bounds checks (measured neutral against unchecked indexing).
- The finest wavelet level is fused with the inverse ICT and byte packing.
- AVX2 row kernels for the lifting steps and the packer, selected at runtime
  on x86-64 regardless of the `simd` cargo feature (the renderer builds
  jp2lam with default features off). The `simd` feature's `wide` kernels
  were measured neutral on the decode path and stay off by default.
- Result: single-threaded decode is 2.0–2.3× faster at full resolution and
  1.9–2.0× at one reduction level on the two reference layers (first
  layer: 385 → 167 ms; second layer: 200 → 92 ms), under
  hayro-jpeg2000 0.5.0 on all 40 corpus measurements. Numbers and method in
  `lege-misc/dev-misc/jpxbench/`.

### API

- `decode_with_stats` returns per-stage timings beside the decoded image.
- `DecodeMetadata::reduce_levels` reports how many wavelet levels a decode
  at a given `DecodeResolution` drops, using the rule every decode path
  applies. Decodes that agree on it are identical, so a cache of reduced
  decodes (the PDF renderer's) can key on the level rather than on the
  requested footprint.

### Encoder fix

- Non-terminated coding passes in segmentation-symbol styled streams reported
  the arithmetic coder's byte count at the pass boundary, up to three bytes
  short of what a decoder needs for that pass; any layer ending one or two
  passes after a cleanup pass tripped the marker check. Lengths now carry
  OpenJPEG's +3 (MQ) / +2 (raw) correction, capped at the segment. A test
  decodes every pass prefix of segmark-styled blocks across five coding styles.
  The default single-segment path is unchanged.

### Decoder fix

- A `Serial` or `Budgeted(1)` decode now stays on the calling thread after
  Tier-1 too. The per-plane 9/7 synthesis and the fused RGB(A) packers used
  to fan out over whatever Rayon pool was ambient, so a decode on a worker
  of the PDF renderer's pool spread across that whole pool. They now follow
  the request's worker budget. Output bytes are unchanged for every budget.
  A test decodes beside a work-stealing thief worker and checks it gets no job.

## 0.3.0 — 2026-11-03

First crates.io release with multiple quality layers, the six code-block
coding switches, an alpha channel, and the exposed coding parameters.
