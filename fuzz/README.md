# Fuzzing (`cargo-fuzz` / libFuzzer + Structure-Aware Oracles)

This directory is its **own Cargo workspace**, deliberately excluded from the
main workspace (`[workspace]` in `fuzz/Cargo.toml` and `exclude = ["fuzz"]` in
the root manifest). `libfuzzer-sys`, `arbitrary`, and codec encoders are
sanctioned dev-only dependencies confined here; the stable, always-on mutation
gate in the main workspace lives in `crates/exprim-chaos-tests`.

## Architecture

1. **Structure-aware PDF generator (`fuzz/src/pdf_gen.rs` + `fuzz/src/stream_enc.rs`)**
   - `PdfDocSpec` (`#[derive(Arbitrary)]`) synthesizes valid-by-construction PDFs
     spanning classic/xref-stream/hybrid/object-stream layouts, incremental updates,
     leading garbage, RC4/AES-256 encryption, multi-page rotation/CropBox/UserUnit,
     OCGs, outlines, page labels, annotations, XMP, Type 1 / Type 3 / Type 0+ToUnicode
     fonts, ExtGState (all 16 blend modes, alpha, overprint, Alpha/Luminosity `/SMask`
     with `/TR`), all color spaces (`DeviceGray`/`RGB`/`CMYK`, `Lab`, `CalRGB`,
     `Indexed`, `ICCBased`, `Separation`, `Separation /All`, `DeviceN`), colored &
     uncolored tiling patterns, Type 2/3/4 shadings, nested/cyclic/grouped/repeated
     Form XObjects, real encoded images (raw, Flate, JPEG Gray/RGB/CMYK, JP2,
     JBIG2 standalone & `/JBIG2Globals`, CCITT G4, ImageMask, soft/color-key masks,
     inline images), and controlled corruptions.
   - `StressSpec` (`#[derive(Arbitrary)]`) targets the exact resource-limit and
     caching failure modes that evade naive byte-mutation fuzzers: repeated large
     forms, repeated raw/JPEG images, multi-page shared `/JBIG2Globals`, high-aspect
     JP2 scans, and deep transparency group nesting.
2. **In-process semantic, equivalence, and resource-limit oracles (`fuzz/src/oracles.rs`)**
   - **Render equivalence:** `render` == `render_in_place` == `render_with_report`
     == `render_in_place_with_report` == forced-strip / tight-cache render across
     `Rgb8` & `Gray8` plus crops.
   - **Report honesty:** `RenderReport::blank` implies `has_dropped_content()` and
     all-white output; valid structured PDFs under generous limits must not
     silently drop content; repeated shared images stay bounded in page cache.
   - **Print composition equivalence:** `compose_sheet_with_report` ==
     `compose_sheet_banded_with_report` (pixels and reports) for 1-up and 2-up.
   - **Prepress & native plates:** `PrintDocument::inspect`, `preflight`,
     `ProofSession::proof_page_buffer_with_report`, `PageCoveragePlan`, full vs
     8-row strip `NativePagePlates` plane byte-equality, `trace_pixel`, and
     single-decode `/JBIG2Globals` across pages.
   - **Doctor & text:** `examine_with_options` (`decode_images: false` and `true`),
     zero undecodable images on valid structured PDFs, outlines, metadata, and
     text extraction.
3. **Curated libFuzzer dictionary (`fuzz/pdf.dict`)** for raw-byte PDF targets.
4. **Stable-Rust helper binaries** (work on Windows, macOS, and Linux via
   `--no-default-features`, without nightly Rust or libFuzzer):
   - `gen_seeds` — populates compact, deterministic seed corpora under `fuzz/corpus/`.
   - `corpus_check` — runs all oracles over files/directories, reproduces
     `structured_pdf_full` / `structured_limits_stress` crash artifacts locally
     (and dumps `.pdf` via `--dump-pdf`), and drives Stage 2 PyMuPDF differential
     checks (`--out-json` / `--render-pngs`).

## Targets (17 total)

| Tier | Target | Input | Surface & Oracles |
| --- | --- | --- | --- |
| 1 | `structured_pdf_full` | `Arbitrary` `PdfDocSpec` | Full PDF grammar -> all 4 semantic/equivalence/limit oracles |
| 1 | `structured_limits_stress` | `Arbitrary` `StressSpec` | Repeated forms/images, shared JBIG2, JP2 aspect, deep groups -> all 4 oracles |
| 1 | `session_multipage` | Raw PDF bytes | Multi-page `RenderSession` whole vs forced-strip/tight-cache, crops, reports |
| 1 | `print_and_prepress` | Raw PDF bytes | Print imposition full vs banded, `PrintDocument`, preflight, soft proof, native plates |
| 1 | `doctor_full` | Raw PDF bytes | `exprim::doctor` quick + full image decode, outlines, metadata, text APIs |
| 1 | `image_jpx` | Raw bytes + header | `/JPXDecode` (`jp2lam`): metadata, `reduction_level`, full & region decode |
| 1 | `font_parse` | Raw bytes | `FontProgram`, `Type1Font`, `wrap_bare_cff`, `cid_to_gid_from_cff`, CMaps, ToUnicode |
| 2 | `open_render` | Raw PDF bytes | Open -> compile page 0 -> `CpuBackend` 64×64 raster |
| 2 | `content_compile` | Raw PDF bytes | `DocumentSnapshot::open` + `PageCompiler::compile` |
| 2 | `structure_load` | Raw PDF bytes | Header scan, xref chains, recovery |
| 2 | `text_extract` | Raw PDF bytes | Semantic compile + `TextPage` UTF-16/word/rect queries |
| 2 | `image_jpeg` | Raw bytes | In-house JPEG (`/DCTDecode`) decoder |
| 2 | `image_jbig2` | Raw bytes | JBIG2 decoder (optional split globals + page stream) |
| 2 | `image_ccitt` | Raw bytes | CCITT G3/G4 fax decoder |
| 2 | `icc_profile` | Raw bytes | ICC profile parser & CMM transforms |
| 2 | `structure_decode` | Raw bytes | Stream filter chain decoder |
| 2 | `syntax_lexer` | Raw bytes | `pdf_syntax::Lexer` token stream |

## Running Locally (Stable Rust — Windows / macOS / Linux)

```sh
# Verify zero false positives in the generator + all 4 semantic oracles
cargo test --manifest-path fuzz/Cargo.toml --no-default-features --lib

# Regenerate deterministic seed corpora
cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin gen_seeds

# Run all oracles over a corpus directory or single PDF
cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin corpus_check -- \
  fuzz/corpus/session_multipage --check-oracles

# Reproduce a Colab crash from `structured_pdf_full` and dump its PDF for inspection
cargo run --manifest-path fuzz/Cargo.toml --no-default-features --bin corpus_check -- \
  path/to/crash-xxxx --structured --check-oracles --dump-pdf repro.pdf
```

## Running libFuzzer Locally (Linux / macOS, Nightly Rust)

```sh
rustup toolchain install nightly
cargo install cargo-fuzz
cd fuzz
cargo +nightly fuzz list
cargo +nightly fuzz run structured_pdf_full -- -rss_limit_mb=4096 -timeout=10
cargo +nightly fuzz run session_multipage -- -dict=pdf.dict -rss_limit_mb=4096 -timeout=10
cargo +nightly fuzz tmin structured_pdf_full artifacts/structured_pdf_full/crash-xxxx
```

## Running Long Campaigns on Google Colab

Two entry points live in `fuzz/colab/`:

- **Notebook:** upload or open `fuzz/colab/exprim_fuzz.ipynb` in Google Colab
  (High-RAM CPU runtime recommended). It mounts Google Drive, clones/updates the
  repo, installs nightly Rust + `cargo-fuzz`, runs a short smoke test, and then
  launches a multi-hour checkpointed campaign.
- **CLI / `colab exec`:** run `fuzz/colab/run_fuzz.py` directly on Colab or any
  Linux host:

```sh
# One-time setup + 15s/target Tier-1 smoke check
python3 fuzz/colab/run_fuzz.py --setup --smoke --drive-dir /content/drive/MyDrive/exprim-fuzz

# 8-hour ASan campaign across all 17 targets + Stage 2 PyMuPDF differential check
python3 fuzz/colab/run_fuzz.py \
  --drive-dir /content/drive/MyDrive/exprim-fuzz \
  --total-hours 8 \
  --round-secs 900 \
  --sanitizer address \
  --diff-mupdf

# Maximum-throughput mode (no sanitizer overhead)
python3 fuzz/colab/run_fuzz.py --drive-dir /content/drive/MyDrive/exprim-fuzz --sanitizer none
```

After every target round, `run_fuzz.py` syncs `corpus/` and `artifacts/` to
`--drive-dir`, minimizes new crashes with `cargo +nightly fuzz tmin` (60s cap),
and updates `status.json` and `crashes.md`. With `--diff-mupdf`, Stage 2 renders
evolved PDF corpora through both `exprim` (`corpus_check`) and PyMuPDF (`fitz`)
and writes any silent-blanking candidates (MuPDF non-white > 1%, `exprim` white
with `has_dropped_content() == false`) to `diff_findings.json`.
