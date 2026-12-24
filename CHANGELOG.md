# Changelog

exprim was developed inside the Lege repository as the renderer workspace
(`lege-pdf/render/crates/*`, versioned as a unit) with the `lege-pdf-read`,
`lege-pdf-print` and `lege-pdf-agent` crates over it. Versions below 0.4.0
were internal and never published.

## 0.6.0 — 2026-12-24

- Fixed blank pages in JBIG2 scans whose shared `/JBIG2Globals` chain
  cumulative symbol dictionaries: re-exported symbols no longer count
  repeatedly against the decoder's 256 MiB retained-bytes limit.
- Raised the decoded-globals cache ceiling from 32 to 64 MiB, so such globals
  are decoded once per document instead of once per page.
- Fixed blank pages for large JPEG 2000 images, such as a 600 dpi colour A4
  scan. The memory check now follows the resolution, region and tiles being
  decoded instead of the full-size image. A decode that is still refused
  reports a decode limit rather than a corrupt stream.
- Added `RenderSession::render_with_report`, which returns the raster with a
  `RenderReport`: images and operations dropped, whether a resource limit was
  the cause, and whether the page came out blank. `render` and the other
  methods are unchanged and still succeed on such pages.
- Added reports for printed sheets: `compose_sheet_with_report`,
  `compose_sheet_banded_with_report`, `Spooler::submit_with_reports` and
  `print_document_with_reports`, whose callback can stop the job.
- **Breaking:** added `ImageError::LimitExceeded`. JPEG 2000 and JBIG2 decodes
  stopped by a resource limit returned `ImageError::Decode` before.
- `doctor` says that it did not decode images, and does with
  `pdfr doctor --decode-images` or `doctor::examine_with_options`.
- `pdfr render` fails when a page lost content and nothing was painted. It
  still writes the image, and only warns about partial losses.
- Undecodable pattern cells, shading meshes, soft masks and `/JBIG2Globals`
  streams are recorded instead of ignored, so `doctor` can now call such pages
  degraded.
- Fixed the `profiling` feature, which did not compile.
- Fixed soft native plates: a JPEG too large for the coverage budget, such as
  a 300 dpi A4 page without chroma subsampling, was decoded at half its
  resolution without an error. An image is now shrunk only while it still
  covers the plate's resolution, and refused otherwise.
- Native plates decode and charge a repeated image once per page, count
  bilevel pixels at their density, and budget codec working memory apart from
  the pixels a plan keeps. Pages with many repeated images and JPEG 2000 pages
  above about 180 dpi no longer fail.
- Raised the default `CoverageLimits::scratch_budget_bytes` from 64 to
  256 MiB, which holds an A4 page at 600 dpi in CMYK.
- Repeated Form XObjects, annotation appearances, soft-mask groups, and Type 3
  CharProcs are now decompressed and charged against the decode budget once per
  page instead of once per invocation.
- `CompiledPage::approx_retained_bytes` now weighs shared image and mask
  buffers once per page instead of once per draw, preventing pages with many
  repeated images from evicting other pages from the compiled-page cache.
- Added `RenderSession::render_in_place_with_report`,
  `ProofSession::proof_page_buffer_with_report`,
  `ProofSession::proof_page_with_report`, `PrintDocument::proof_with_report`,
  and `doctor::examine_snapshot_with_options`. Soft proofs (`pdfr proof` and
  `exprim-review`), `exprim print`, and `exprim check` (with `--decode-images`
  and an explicit note when images are not decoded) now report render losses
  and undecodable images.
- Added `PageCoveragePlan::prepare_with_caches` and a document-scoped
  `Jbig2Codec` on `PrintDocument` (and `NativePlateOptions::jbig2_codec`) so
  decoded `/JBIG2Globals` are shared across a document's native plates rather
  than decoded once per page.
- Fixed embedded CMap `>` scan hangs and progressive JPEG shift-overflow panics
  discovered during fuzzing.
- Added a bounded (256-entry) negative-decode cache in `SharedImageCache` so
  repeated draws of corrupt or limit-exceeding images do not re-run the codec
  while preserving exact `RenderReport` drop counts.
- Pre-promoted bounded (`<= 1 Mpx`) 8-bit `DeviceCMYK` images once before
  `paint_image_generic`, avoiding per-tap 4D LUT timeouts on rotated or scaled
  CMYK images.
- Hardened `ObjectParser` to tolerate unknown keywords in dictionary value
  position (e.g. corrupted `/Length` values), valueless trailing keys, and
  corrupt non-stream `endobj` delimiters; required `PdfObject::Dictionary` for
  page-tree nodes per ISO 32000-1 §7.7.3 so stream objects cannot masquerade as
  empty pages.
- **Breaking:** added `PageRef::placeholder: bool` to distinguish synthesized
  blank placeholder pages from real page dictionaries.
- Propagated compile-time losses into `RenderReport` for unresolved patterns
  and shadings, missing or unreadable XObjects, synthesized placeholder pages,
  truncated Flate streams, and dangling or non-stream `/Contents` entries, and
  guarded `covered_pixels` accounting on `alpha > 0` so transparent unresolved
  pattern draws report `blank = true`.

## 0.5.0 — 2026-12-14

### Unified color management, ink, measurement, and prepress modules

- Unified the pure-Rust color and prepress stack behind opt-in features on the
  single `exprim` facade crate, backed by workspace crates `exprim-core`,
  `exprim-color`, `exprim-ink`, `exprim-prepress`, and the audited C11 ABI
  crate `exprim-ffi` (`include/exprim.h`).
- **`color` (`exprim::{cie, icc, cmm}`):** zero-`unsafe` CIE colorimetry
  (`Xyz`, `Lab`, `Lch`, `XyY`, Bradford adaptation, CIEDE2000/ΔE76/ΔE94/CMC,
  raster statistics), bounded zero-copy ICC v2/v4 profile parser (`mft1`,
  `mft2`, `mAB `, `mBA `, `curv`, `para`, `ncl2`, `clrt`), built-in ICC v4
  profiles (`"srgb"`, `"p3"`, `"lab"`), `CmykDeviceLink`, and pure-Rust
  stage-compiled `cmm::Native`. Default and `full` builds pull zero C or
  foreign CMM dependencies; `moxcms` (`oracle-mox`) and `lcms2`
  (`oracle-lcms`) exist strictly as optional differential test oracles.
- **`ink` (`exprim::{gamut, ink}`):** press round-trip ΔE00 assessment,
  bounded gamut search, TAC/GCR ink tables with optional 4D smoothness
  regularization, binary artifact serialization, and ICC v2/v4 DeviceLink
  export.
- **`measure` (`exprim::measure`):** bounded CGATS measurement parser with
  strict condition compatibility checks (M0–M3, illuminant, observer, backing)
  and ISO 12647-7 verification profiles.
- **`prepress` (`exprim::prepress`):** static PDF colour inventory (output
  intents, embedded ICC profiles, spot colorants, draw/paint attribution, page
  boxes), TOML-configured print preflight rules with bundled profiles,
  gamut-shift simulation, and bounded `PrintDocument` sessions.
- **`proof` (`exprim::proof`):** approximate press-to-display soft proofing
  (`ProofSession`, paper-white and media-relative modes, `Rgb8`/`Rgb16`/`RgbF16`
  buffers) and multipage `ExportWorker`.
- **`separation` (`exprim::{plates, separation}`):** bounded native
  strip-composited ink plate preparation (`PlateStrip`, `PlateSet`,
  `PlateProofSession`), composited TAC scanning, provenance-labeled spot
  previews, and atomic plate separation orchestration with typed native-to-
  Ghostscript fallback on `Unsupported` refusals.
- **`full` and `office-print` features:** `full` enables all pure-Rust color
  and prepress features without foreign CMM dependencies; `office-print`
  aliases `print` to distinguish desktop/office spooling from prepress.

### Inspection and authored print capture

- Exposed `exprim::inspect` (stable read-only AST, resource, geometry, codec,
  and diagnostics facade) and `exprim::print_ir` (authored PDF colour,
  overprint, output-intent, paired semantic geometry, and monochrome strip
  coverage extraction) without extra feature flags.
- Fixed double-application of CTM to `BeginGroup` bounds in monochrome print
  coverage.

### Image decoding, memory, and fuzzing

- Each `CpuBackend` (`JpxCodec`) owns one shared 128 MiB `jp2lam::Jp2BufferPool`
  attached to worker-local `Jp2Decoder`s only for the duration of a decode and
  emptied by `RenderSession::release_idle_memory` or session drop, avoiding
  per-thread coefficient retention while cutting `/JPXDecode` wall time 22–34%
  on large colour scans and up to 50% on grayscale scans with bit-identical
  output.
- Added the `icc_profile` fuzz target (bringing the fuzz suite to ten targets).

### Licensing and dependencies

- Changed workspace licensing from `MIT` to dual **`MIT OR Apache-2.0`**
  (`LICENSE-MIT`, `LICENSE-APACHE`).
- Updated `jp2lam` to `0.5.0` for single-pass lossy rate control and
  `jbig2enc-rust` to `0.6.4`.

## 0.4.5 — 2026-11-24

Output is byte-identical throughout across the repository test suites and
synthetic and corpus verification gates.

### Image decoding and memory, 2026-11-24

- Axis-aligned 8-bit grayscale images paint directly from their single-channel
  plane across nearest, bilinear, opaque box-average, and masked area-min
  resamplers (scalar and AVX2), removing the three-byte-per-pixel RGB8
  promotion allocation and cutting grayscale resampling work three-fold.
  Minified CMYK row-band conversion allocates only the strip's touched rows
  instead of a full-image backing buffer.
- Codec-backed images that promote to RGB8 (indexed palettes, ICC RGB/CMYK,
  Lab, DeviceN tint LUTs, and eligible 16-bit rasters) are keyed in the shared
  image cache before promotion so only the single 3-byte-per-pixel RGB8 raster
  is retained and raw uncompressed pixels are never hashed.
- `/JPXDecode` streams with `/SMaskInData 0` skip trailing opacity channels at
  Tier-2/Tier-1 instead of decoding four channels and de-interleaving, inspect
  wavelet reduction levels from the main header without walking tile-parts or
  copying embedded ICC profiles, parse container framing once per cold decode
  via `jp2lam::prepare_jp2`, and honour cooperative render cancellation inside
  the codec.
- The render scheduler's per-job estimate projects DCT image draws through each
  placement transform so scaled JPEG scans are budgeted at their reduced decode
  footprint rather than full native size, and drops the obsolete RGB8 promotion
  charge on 8-bit grayscale images.
- Text extraction owns a session-scoped glyph-cache pool instead of a
  process-lifetime thread-local, and `RenderSession::clear_resource_caches` /
  `release_idle_memory` release JBIG2 global-segment caches, JPX worker
  scratch, and CPU auxiliary caches.

### Dependencies, 2026-11-24

- `jp2lam` 0.4.0: streaming four-row reversible 5/3 wavelet with runtime AVX2
  lifting and fused RCT byte packing (active with default features off),
  subband-tight Tier-1 planes, inline Tier-2 block merging, single-component
  streaming for non-MCT packed decodes, `PreparedJp2`, and cooperative
  cancellation.

## 0.4.1 — 2026-11-20

### Gray8 output, 2026-11-20

- The Gray8 output conversion is integer arithmetic instead of
  floating-point, and a large page is converted across the thread pool when
  no other page is rendering. Every output byte is the one the floating-point
  form produced, checked over all 16.7 million colours. A text page at
  600 dpi renders to Gray8 in 13 ms instead of 54 ms (27 ms when the cores
  are busy with other pages), at 300 dpi in 3.6 ms instead of 13.5 ms. The
  600 dpi page takes 9.5 ms as RGBA.

### Peak memory, 2026-11-20

Output is byte-identical throughout: page hashes are unchanged across the
repository fixtures, a set of synthetic clip, group and image documents, and
twenty large local documents (scans with JPEG 2000, JPEG, JBIG2 and CCITT
images, a mixed-raster-content book, vector and text documents).

- Clip masks no longer accumulate for the whole page. Identical clip paths
  share one mask, a mask is dropped after the last draw that uses it, and the
  rest stay under a budget of eight page-sized planes (at least 64 MiB),
  rebuilt on demand beyond it. A page that re-established one page-sized clip
  200 times peaked at 3.6 GB at 600 dpi and now peaks at 158 MB; it also
  renders about ten times faster. `RenderStats::clip_mask_peak_bytes` reports
  the most mask bytes held at once.
- A non-isolated, fully opaque, Normal-blend transparency group with no soft
  mask in force (the wrapper most producers put around a page or a form)
  paints directly on its parent instead of a group-sized offscreen. A page
  with one page-sized wrapper at 600 dpi drops from 260 MB to 140 MB.
- An image whose placement lies outside the rendered window is no longer
  decoded. A degraded-draw note is therefore no longer recorded for an
  undecodable image that could not have been seen.
- Finished page buffers kept for reuse now belong to the `CpuBackend` (the
  three most recent sizes, at most 256 MiB,
  `CpuBackend::with_surface_pool_bytes`) instead of to each thread, and `RenderSession` owns its worker contexts instead of keeping
  them in thread-locals: both are released with the session, or earlier with
  `RenderSession::release_idle_memory`.
- `RenderSession::open_path` memory-maps the file instead of holding it on
  the heap; `RenderSession::open_source` takes any `PdfSource`.
- Opening a document whose cross-reference table has to be rebuilt no longer
  reads the whole file. The rebuild scan steps over a stream body when the
  stream's `/Length` is a direct number that lands on `endstream` (the
  condition under which the object parser trusts it); other streams are
  scanned as before. A 781 MB scanned book whose `startxref` was off by 13 KB
  opened in 3.3 s with all 781 MB resident; it now opens in 15 ms with 14 MB.
  Bytes inside such a stream that look like an object header or a trailer
  (an embedded PDF stored uncompressed, say) are no longer indexed as objects
  of the document.
- When `startxref` is missing or wrong, the search for the last `xref`
  keyword covers the last megabyte backwards and only then the rest of the
  file, forwards, stepping over verified stream bodies; it used to read every
  byte backwards, which for a file with cross-reference streams only read the
  whole file to find nothing.
- The scheduler's job estimate charges clip masks: one output-sized plane per
  non-rectangular clip (`PageComplexity::path_clip_count`), up to the
  backend's mask budget.
- A page is painted in chunks while it is lowered: once 16 MiB of flattened
  draw geometry and decoded image samples are pending and no group or
  soft-mask scope is open, the ops lowered so far are painted and dropped.
  The whole page's stroke outlines and every one of its decoded images are
  no longer held at once before the first pixel is painted.
- `RenderSession::render_in_place` packs an RGB raster inside the surface it
  was rendered on (four bytes per pixel at the peak instead of seven); export
  and print use it. Its `RgbSurface::pixels` may be longer than
  `stride * height`; `RgbSurface::as_bytes` gives exactly the pixels.
- Large Gray8 and RGB pages are rendered in horizontal strips, each converted
  straight into the output buffer, so the RGBA working surface of the whole
  page never exists. A page is rendered that way when that surface would
  exceed 64 MiB, in strips of at most 32 MiB
  (`SessionOptions::strip_bytes`, `CpuBackend::with_strip_target_bytes`,
  `PDF_RENDERER_STRIP_MB`; 0 turns it off). Group, soft-mask and tiling
  intermediates shrink to the strip with it. At 600 dpi, US Letter: a text
  page as Gray8 peaks at 67 MB instead of 175 MB and as RGB through
  `RenderSession::render` at 134 MB instead of 242 MB; a page with tiling
  fills, groups and a soft mask at 94 MB instead of 309 MB. Wall time on the
  pages measured is within -37% and +10% of one pass. The pixels are
  identical. For such a page `RenderStats::surface_bytes` is the strip and
  the per-draw counters count each strip's work.
- A page rendered in strips builds and holds each clip mask over the
  strip's rows only, not over the clip's whole extent once per strip. At
  600 dpi as Gray8 a page of 500 rotated clipped forms peaks at 81 MB
  instead of 122 MB and renders 11% faster; a page that re-establishes one
  large clip 200 times at 67 MB instead of 78 MB.
- `RenderSession::render` no longer converts an RGB page from a finished
  RGBA one in the session: the backend produces the exact-length RGB buffer
  (`CpuBackend::render_rgb_with_options`), in strips for a large page. A
  large page rendered with `render_in_place` now comes back in a buffer of
  the exact length as well.
- An 8-bit gray image is expanded to RGB8 (which the fast image paths read)
  only over the source rows a draw paints, not over the whole image on every
  draw. The CMYK-to-RGB8 conversion of a minified CMYK image likewise.
- A large RGBA page is rendered in strips too, each copied into the page,
  when its transparency-group and soft-mask intermediates would exceed
  64 MiB at page size: it then holds the page, one strip and strip-sized
  intermediates. At 600 dpi a page with tiling fills, groups and a soft mask
  peaks at 202 MB instead of 309 MB (+4% wall), a page of groups at 206 MB
  instead of 258 MB (-6%). An RGBA page without such intermediates renders
  in one pass as before.
- `SessionOptions` (with `RenderSession::open_source_with_options`) sets the
  per-document bounds: compiled pages by count and now also by bytes
  (256 MiB), the image, font and glyph caches, and the buffer pool.
  `RenderSession::clear_resource_caches` empties the three caches.
- `RenderScheduler` bounds finished pages waiting for in-order emission in
  bytes as well as in pages (`SchedulerOptions::reorder_backlog_bytes`,
  256 MiB by default): a page that would finish out of order is not started
  while the backlog is over the limit; the page needed next always is. A
  200-page document with a slow first page held 2.6 GB of finished surfaces
  at 300 dpi and now peaks at 688 MiB, in the same wall time. A panic in the
  `emit` callback now propagates instead of hanging `render_range`.
- The scheduler's per-job estimate charges the RGBA surface for every output
  format, the peak of nested transparency groups scaled to the render
  resolution, and every decoded image at its true depth. It is clamped to the
  whole budget, so an oversized page runs alone instead of failing.
  `PageComplexity::estimated_peak_bytes` and
  `estimated_image_decode_peak_bytes` change meaning accordingly.
- The scheduler budgets a job for the plane its backend paints on
  (`RenderBackend::working_surface_bytes`, the whole RGBA surface by
  default; `estimate_job_bytes_on`). The CPU backend reports one strip for a
  Gray8 page it renders in strips, so such a page is charged its output plus
  a strip instead of five bytes per pixel, and its group estimate is capped
  by the strip. More large Gray8 pages run at once under the same
  `memory_limit_bytes`: 32 pages at 600 dpi under a 256 MiB budget took 2.8 s
  and now take 1.2 s on one document, 7.6 s and 6.8 s on another. The budget
  is then actually used, so the process holds more at that setting than it
  did when one job filled it on paper.
- The job estimate charges soft masks and tiling fills, which it did not
  count at all: `PageComplexity::estimated_soft_mask_peak_bytes` (four bytes
  per square unit of a mask's content while it is rendered, one while it
  stays in force, the peak of what is live together) and
  `estimated_tiling_peak_bytes` (five per square unit of the largest tiling
  fill). It no longer charges a transparency group that is painted straight
  onto its parent. `PageComplexity::offscreen_bytes` and `tiling_bytes` give
  the device figures; `estimated_peak_bytes` changes meaning accordingly.
- Filter-decoded (Flate, LZW, RunLength, raw) image samples decode into one
  exactly-sized buffer instead of a doubling one that was then copied, PNG
  predictors are undone in place, and pages compiled at the same time share
  one decoded copy of an image XObject.
- Multi-scan (progressive) JPEG frees each component's coefficients as soon
  as its plane is built.
- A worker's parse cache no longer keeps decrypted stream bodies over 64 KiB
  past the page job that read them.
- Print: the Windows spooler composes bands straight into the device bitmap
  and the file and CUPS spoolers stream bands into the PNG encoder, so no
  second full-sheet copy exists. PNG files written by those two spoolers
  decode to the same pixels but are no longer byte-identical (the image data
  is split into 1 MiB chunks). A print job keeps one compiled page instead of
  eight.

## 0.4.0 — 2026-11-10

### Dependencies, 2026-11-10

- `jbig2enc-rust` 0.6.1 (the faster generic-region decoder) and `skrifa`
  0.49. Page hashes are unchanged across the repository fixtures and the
  local corpus.

### API documentation, 2026-11-10

- Every public item at the crate root and in `print` is documented, and the
  crate warns on new undocumented ones (`missing_docs`).
- The crate front page has a quick start that runs as a test, a table of
  entry points, and sections on units, repeated rendering, errors, threads
  and memory, and encrypted files. `print` has a guide with a print and a
  preview example. The main entry points carry examples.

### Dense-vector rendering and a text fix, 2026-11-10

- Fixed: composite (Type 0) fonts whose `/W`, `/W2`, `/DW` or `/DW2` hold
  indirect references had no glyph widths, so every glyph advanced by the
  default and words ran into each other. Acrobat's ClearScan output writes
  `/W [0 n 0 R]`. Rendering and text extraction both use the corrected
  advances.
- Tiling-pattern fills no longer lower and rasterize tiles that cannot reach
  the fill's shape (pattern-painted strokes especially). Output is
  byte-identical; a dense map page renders about twice as fast.
- Clip masks and clipped draws rasterize only the rows they keep. Output is
  byte-identical; a page with thousands of small clips under page-sized clip
  paths renders more than ten times faster.
- `RenderStats` work counters (`commands`, `edges`, `rows_rasterized`,
  `covered_pixels`) now count the work actually done, so they are lower on
  pages where the two changes above skip work.
- The `profiling` feature attributes render time to lowering, path drawing,
  tiling, clip masks and the coverage kernel's phases, with
  `profiling::ProfileDetail` selecting how much timing is collected and
  `RenderSession::render_profiled` covering the session path.

### Renamed and consolidated, 2026-11-09

- One package, `exprim`, replaces the 21 `pdf-*` engine crates and
  `lege-pdf-read`. Each former crate is a module (`pdf-render-cpu` is
  `exprim::render_cpu`, `pdf-read` is `exprim::doctor`); `lege-pdf-read`'s
  document API is the crate root. `lege-pdf-print` is `exprim::print` behind
  the `print` feature; `pdf-test-support` is `exprim::test_support` behind
  `test-support`.
- Licence: MIT. The bundled PDFium data and Foxit faces keep their BSD-3
  notice in `THIRD-PARTY-NOTICES.md`.
- The package is an allowlist: library sources, the build script and the
  data it embeds, and the notices. Tests, fixtures, benches, examples, the
  corpus, fuzz targets and tools stay in the repository.
- The wgpu image backend and the GPU postprocess executor depend on
  `lege-gpu` and moved to Lege as `lege-render-wgpu`; `pdfr` renders on the
  CPU only.
- Renamed: the agent CLI and MCP server `lege-pdf` → `exprim` (package
  `exprim-agent`, schema `exprim.agent/v1`), `pdf-cli` → `exprim-cli`,
  `lege-render-demo` → `exprim-demo`, `pdf-chaos-tests` →
  `exprim-chaos-tests`, and the `LEGE_PDF_PASSWORD` variable →
  `EXPRIM_PASSWORD`.

First numbered release of the renderer workspace. The number reflects the
work since the native renderer was promoted on 2026-07-26: three performance
passes with byte-identical output, a hardened codec boundary, and the read,
print and agent surfaces built on it.

### Hardening, 2026-11-08 (Type 1 fonts)

Valid Type 1 fonts render byte-identically. Over 26 real faces, a digest of
every subroutine, charstring, encoding entry, outline and advance is
unchanged, and so are the hashes of 52 pages that embed them.

- `/Subrs` (B9 in the 2026-11-08 performance review): an index from the font
  sized a dense table. `dup 10000000000000000` aborted the process on the
  allocation, which no `catch_unwind` contains; `dup 18446744073709551615`
  panicked; `dup 1000000` grew a ~24 MB table that the font cache did not
  charge for. Subroutines are now stored sparsely, an index `callsubr` cannot
  reach is skipped, at most 65,536 definitions are read, and an entry length
  near `usize::MAX` no longer overflows.
- Charstrings: a glyph executes at most 2^18 tokens across its subroutines
  and `seac` components. Call depth was capped, fan-out was not: a
  subroutine calling itself eight times took 10.7 s and 2.5 GB to render one
  page, and nine times aborted under a 2 GB limit. A glyph over the budget
  is dropped. The heaviest real glyph measured uses about 2,500 tokens.
- The cleartext `/Encoding` is parsed in one pass. 20,000 entries took 4.2 s.
- The document font cache retains every parsed Type 1 program and charges
  its parsed size, not only its bytes. The faster parse had pushed real faces
  under the 400 µs retention gate, which made a 40-page document 28% slower.
  With Type 1 always retained, that document is 13–17% faster than before
  these changes. One whose StandardEncoding faces the gate never retained is
  about 34% faster. Peak RSS is the same.

### Fixes, 2026-11-08

- Image cache: reduced decodes are keyed by the scale the codec decodes
  at. The DCT codec decodes a minified draw at 1/2, 1/4 or 1/8 scale, but
  the shared image cache kept the draw footprint in its key only for JPX,
  so a page's first render fixed its JPEG resolution for every later
  render through the same backend: a thumbnail, a zoomed-out view, or
  Lege's 800-pixel analysis render followed by a full-size render magnified
  the small decode, and output depended on render history. Codecs now
  report the level a draw selects (`ImageCodec::reduction_level`: the DCT
  scale from the frame header, the JPX wavelet level from the main header
  through jp2lam's own rule, 0 for JBIG2 and CCITT), and the cache keys by
  that level, so draw sizes that select one level still share a decode. An
  injected codec that reports no level is keyed by the raw footprint. A
  page rendered once is unchanged unless it draws one JPEG at two sizes
  that select different scales (it used the first draw's decode for both);
  a page rendered at two such sizes now decodes the JPEG once per scale.
- Image cache: the declared colour space is part of a decode's identity.
  The JPX codec reads its family (an `/Indexed` space bypasses a container
  palette) and component count (two keep a duotone's channels), so two
  images with byte-identical JPX streams under different `/ColorSpace`
  entries shared one entry and the second drawn got the first one's raster.
- Decode reference (`CpuRenderOptions::image_decode_reference`, through
  `CpuBackend::render_with_options`): a request can name another raster of
  the same page whose image footprints set the lowest resolution its images
  decode at. Renders that share a reference decode each JPEG or JPX image
  once and render from the same source pixels; a draw larger than the
  reference keeps its own resolution, tiling cells inherit the reference,
  and the decoded resolution follows from the request alone, with the
  cache on or off. `lege_pdf_read::RasterProduct::with_decode_reference`
  carries it; Lege's page plan names the base output raster for every
  product of a page, so the analysis render no longer decodes a smaller
  copy of each scan before the base render. On a synthetic six-page book
  of 2550x3300 JPEG scans (debug-fast build) the analysis-plus-base
  sequence takes 398 ms against 569 ms with per-size decoding (medians of
  five). Base, region and OCR rasters are unchanged; the 800-px analysis
  raster changes, and is closer to one area-averaged from a full-resolution
  decode (mean channel distance 1.7 against 6.2).

### Performance, 2026-11-04, round 4 (follow-ups to round 3)

Byte-identical to round 3 on the full private corpus except where noted;
the one output change is the glyph outline flattening, which is kept
reproducible through an override.

- Scheduler: the reorder window now scales with the worker counts
  (`SchedulerOptions::reorder_window_for`, four slots per worker, floor 12)
  instead of a fixed 12. A finished page waits in the reorder buffer holding
  a window slot, so a window near the worker count starved the render
  workers on short documents: a 22-page book at eight workers went from
  0.62× hayro to level with it (best of three: 45 → 38 ms against hayro's
  39 ms). Long documents are unaffected. The page feed is sized to the
  window too, and the window's unbudgeted reorder-buffer memory is
  documented on the option.
- Fonts: the document-scoped font resource cache resolves each font once
  even when several compile workers reach it at the same time (a per-font
  slot with an in-flight lock), where before every compile worker starting
  on a different page of the same book parsed the same programs in
  parallel. Type 3 fonts take no slot.
- Glyphs: outline curves are flattened adaptively — the fewest uniform
  segments whose chords stay within 1/16 px of the curve (FreeType's smooth
  rasterizer threshold) — instead of a fixed eight per curve. Body text at
  screen resolution rasterises one or two segments per curve, display sizes
  more than eight. The miss path of the glyph coverage cache, which was
  about 7 µs per glyph at 72 DPI with 200 edges for a 7-pixel glyph, drives
  a three-page test document from 22.7 to 14.7 ms serially at 72 DPI
  (0.77× → 1.31× hayro). Output changes at anti-aliased glyph edges only:
  on the text documents 2–7% of pixels move by 4 levels on average, none by
  more than 28, and no image document changes.
  `PDF_RENDERER_OUTLINE_SEGMENTS=8` restores the previous fixed subdivision
  byte for byte (every other change in this pass verifies identical under
  it).
- Masked area minification: the alpha pass walks the mask union row's set
  texels and fills whole runs of clear boxes at once, a box known to reach
  a set texel takes only the all-set half of the uniform test, and the
  mixed-box filter reads prepared row offsets and weights. A scanned book's
  masked draw: 7.7 → 7.3 ms per page serially (the alpha pass 2.66 → 2.33 s
  over the 632 pages). Profiling showed the horizontal pass named in the
  round-3 hand-off at 2% of the draw, so it was left alone; the remaining
  cost is per visible pixel (mask coverage, box average, composite) and
  memory-bound.
- Low-bit-depth images: a 1-, 2- or 4-bit single-component image drawn
  axis-aligned at or above its own resolution — the bilevel JBIG2 or CCITT
  page of a scan, an MRC producer or Lege's own output — now reads its
  packed source row through the image's prepared lookup table
  (`paint_axis_aligned_lut_nearest_opaque`), where before it fell into the
  generic per-pixel loop at ~30 ns a pixel. Lege 1.5.1's own JBIG2 output
  (737×1200 text layers): 105 → 5.5 ms per page serially at 144 DPI (hayro
  8.3) and 27.5 → 1.9 ms at 72 DPI (hayro 3.9); its halftone-region pages
  175–205 → 9–10 ms (hayro 12.5–14.5). Byte-identical: a unit test holds the
  path to the generic sampler at 1:1, magnified, fractionally placed and
  partly off the surface, at 1, 2 and 4 bits, with and without an inverting
  `/Decode`, and the corpus hashes are unchanged.
- JBIG2 halftone regions, exercised rather than changed: a halftone-region
  PDF made with Lege 1.5.1 (`--halftone --text-format jbig2`; 4×4 cells, 16
  patterns, arithmetic gray planes) renders identically to hayro, and
  synthetic HENSKIP=1 streams (T.88 §6.6.5.1 skipped cells) decode
  identically to hayro too. The one defect found was in jbig2enc-rust's
  test-only stream writer, which fed the values of skipped cells into later
  contexts where the standard has 0 (fixed there; the decoder is
  unchanged). Lege's own encoder never sets HENSKIP and no corpus stream
  has a halftone region.
- Examined and left unchanged: the JPEG Huffman decoder already carries a
  10-bit lookahead, a combined code-and-magnitude AC table and batched
  refills, and the residual against zune-jpeg needs a stream-level harness
  to attribute; page composition already works a word at a time with
  full-cover regions swapped in without a copy.

### Performance, 2026-11-04, round 3 (per-core, byte-identical)

- Glyph blit: one `blend_mask_rect` call per glyph (AVX2 with a scalar
  fallback) that also returns the coverage count, removing the second pass
  over every coverage byte; the glyph-run timer on the text pages drops
  49–60%.
- Solid fills: scanline rows reach solid fills as coverage runs, constant
  runs are painted with one fill or blend, and repeated all-vertical rows
  are re-emitted without recomputation; page-sized fills on one test document
  fall from about 35% of the document profile to under half of that.
- Indexed images are expanded once at lowering and kept in the content-keyed
  image cache (key: sample hash, palette, `/Decode`, bits per component).
- Masked and opaque area minification: per-row mask summaries paint
  all-clear and all-set boxes without per-tap work, mixed boxes read one
  64-bit window per mask row, and an exact whole-row box filter (AVX2 finish
  with a scalar reference) replaces the per-pixel averaging. A scanned book's
  image-draw stage falls from 47–49 to 12–17 ms per page; a second test document's first page
  from 88 to 46 ms warm.
- JBIG2: jbig2enc-rust 0.6.1's windowed generic-region decoder (3.7–11×
  faster on page-sized masks), and the renderer packs and inverts the decoded
  rows in one pass straight into the output buffer. A scanned book's mask decode
  falls from 36–41 to about 8 ms per page.
- Correction: one benchmark document, previously described as a vector document, is three
  JPEG pages; its remaining gap is the JPEG decoder.

### Performance, 2026-11-04 (per-core, against hayro 0.9.0)

Measured per page, serial, P-core pinned, with dated notes under
`dev-notes/lege-pdf/render-refinement/performance-history/`. Every change in
this pass is byte-identical to the previous build on the full private corpus
(3698 page renders at 72 and 144 DPI).

- Text and vector: a document-scoped font resource cache (fonts were
  re-resolved per page); sparse scanline rows that write untouched cells as
  constant runs; an AVX2 `blend_mask` for the glyph blit with a runtime scalar
  fallback (`PDF_RENDERER_KERNELS=scalar` for A/B).
- Image draws: separable SIMD bilinear with a shared horizontal-lerp cache
  and a unit blit for integer placements; Indexed, ICC-RGB, ICC-CMYK, Lab and
  tint-table images resolved to RGB8 once and kept in the content-keyed image
  cache; a soft-masked area-minification painter; AVX2 JPEG chroma upsampling
  for 4:2:0, 4:2:2 and 4:4:0, a vectorised colour store, and a lookahead
  Huffman decoder.
- JPX: decode headroom dropped from 2× to 1× (`PDF_RENDERER_JPX_HEADROOM`),
  so 144 DPI takes the one-level decode; jp2lam 0.3.1's serial decoder.
- Fonts: the system font index is built lazily from sparse reads of the
  `name` and `OS/2` tables instead of loading every installed font file.
- Whole-document throughput at 144 DPI, serial, against the 2026-11-04
  morning build: 1.0× (a three-page JPEG document) to 3.9× (JPEG scans, text
  with Indexed images); Lege now leads hayro 0.9.0 on four of eight corpus documents.

### Performance, 2026-09-04

- Page-surface reuse across renders and load-aware image row fan-out
  (`PDF_RENDERER_IMAGE_ROW_PAR`).

### Performance and hardening, 2026-08

- MRC masked-draw fast path for area minification; final image buffer copies
  eliminated; JPX decode into caller buffers.
- Panic isolation restored per page; hot-path allocations cut; the audited
  memory defects in the renderer and jp2lam closed.
- Gray scans take the RGB8 fast paths; coverage by area average.

### Surfaces

- `lege-pdf-read` session crate: header, identity, signature coverage, XMP
  lineage; compiled-artifact LRU shared with printing.
- Office printing end to end (imposition, sheet composition, CUPS and
  winspool spooling).
- The `lege-pdf` agent CLI; feature-gated Android port with a JNI cdylib.
- Windows DX12 validation of the wgpu backend.

### Performance, 2026-07-20

- Signed-area raster kernel; glyph coverage-bitmap cache with sub-pixel
  bucketing; opaque axis-aligned area-minification fast path (RGB8, CMYK);
  CCITT row-band compositing; JPEG decode passes 1–3; JPX decoder integration
  with a load-aware budget.
