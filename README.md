# exprim

A read-only, memory-bounded, concurrent PDF engine in Rust — with optional
pure-Rust color management, ink optimization, CGATS measurement verification,
prepress preflight, soft proofing, and plate separation.

The core engine is a semantic port of PDFium's rendering and text-extraction
behaviour built on an immutable document snapshot. All execution state and
scratch memory belong to the worker rendering a page, so many threads can
render one document at once and produce byte-identical output regardless of
thread count.

## Quick start

```sh
cargo add exprim
```

Default features include PDF parsing, text extraction, structural inspection,
and CPU rasterization with no C or foreign CMM dependencies:

```rust
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bytes: Arc<[u8]> = std::fs::read("in.pdf")?.into();
    let session = exprim::RenderSession::open(bytes, None)?;

    println!("{} pages", session.page_count());
    println!("{}", exprim::page_text(&session, 0)?);

    let png = session.export_page(0, &exprim::ExportOptions::png(150.0))?;
    std::fs::write("page-1.png", png)?;
    Ok(())
}
```

To enable the pure-Rust color management, ink, measurement, prepress, soft
proofing, and plate separation modules, opt into individual features or `full`:

```sh
cargo add exprim --features full
```

```rust
use exprim::cmm::{Intent, Options, builtin, production_backend};
use exprim::icc::{Limits, Profile};
use exprim::prepress::{PreflightRequest, preflight};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Pure-Rust ICC v4 color conversion (sRGB -> Display P3, 16-bit precision).
    let srgb = Profile::parse(&builtin("srgb")?, &Limits::default())?;
    let p3 = Profile::parse(&builtin("p3")?, &Limits::default())?;
    let xform = production_backend().compile(
        &srgb,
        &p3,
        Options { intent: Intent::RelativeColorimetric, ..Options::default() },
    )?;
    let mut dst = [0u16; 3];
    xform.apply(&[65_535, 0, 0], &mut dst)?;

    // Static PDF colour inventory and print preflight.
    let pdf = std::fs::read("in.pdf")?;
    let envelope = preflight(&PreflightRequest::new(&pdf))?;
    println!("{} preflight findings", envelope.report.findings.len());
    Ok(())
}
```

## Core PDF engine

Included by default (no extra features required):

- **Document structure:** classic and stream xrefs, incremental updates,
  object streams, damaged-file recovery, and resource limits on every walk.
- **Encryption:** RC4 and AES, revisions 2 to 6, user and owner passwords.
- **Filters:** Flate, LZW, ASCII85, ASCIIHex, RunLength, DCT, CCITT, JBIG2,
  and JPX, with PNG and TIFF predictors.
- **Painting:** paths, clipping, all PDF colour spaces including ICCBased and
  DeviceN, shading types 1 to 7, tiling and shading patterns, transparency
  groups, soft masks, and every blend mode.
- **Fonts:** Type 1, CFF, TrueType, OpenType, and Type 3, CJK CMaps, and
  vertical text. The standard 14 faces are bundled, so rendering does not
  depend on host fonts.
- **Text:** PDFium-parity character order, bidi, Unicode normalization, word
  boxes, and text-in-rectangle queries.
- **Annotations and optional content:** appearance streams and OCG visibility.
- **Read-only inspection (`exprim::inspect`, `exprim::print_ir`):** typed
  access to the document snapshot, object model, resources, geometry, codecs,
  authored print colour/overprint metadata, and monochrome strip coverage.

**Not rendered by the display rasterizer:** 3D and multimedia annotations,
JavaScript, generated form-field appearances, and spot-colour overprint
simulation in RGB display compositing. For spot-colorant inventory, preflight,
and ink-plate workflows, see the prepress modules below.

## Color management and prepress modules

Version 0.5.0 unifies a pure-Rust, zero-`unsafe` color and prepress stack behind
opt-in Cargo features on the `exprim` crate. Default and `full` builds pull
zero C or foreign CMM dependencies.

- **Colorimetry, ICC parsing, and Native CMM (`color` → `exprim::{cie, icc, cmm}`):**
  - `cie`: white-point-typed `Xyz`, `Lab`, `Lch`, and `XyY` coordinates,
    Bradford chromatic adaptation, sRGB transfer functions, colour-difference
    metrics (CIEDE2000, ΔE76, ΔE94, CMC), and raster difference statistics.
  - `icc`: bounded, zero-copy ICC v2/v4 profile parser supporting tag
    directories, `mft1`/`mft2`/`mAB `/`mBA ` LUTs, `curv`/`para` TRCs,
    `ncl2` named-colour tables, and `clrt` colorant tables.
  - `cmm`: pure-Rust stage-compiled `cmm::Native` color management module,
    built-in ICC v4 profiles (`"srgb"`, `"p3"`, `"lab"`), and
    `CmykDeviceLink`.
- **Gamut search and ink optimization (`ink` → `exprim::{gamut, ink}`):**
  - `gamut`: press round-trip ΔE00 assessment and bounded gamut search in ICC
    device coordinates.
  - `ink`: Total Area Coverage (TAC) limiting and Gray Component Replacement
    (GCR) ink tables with optional 4D smoothness regularization, binary
    artifacts, and ICC v2/v4 DeviceLink export.
- **Measurement verification (`measure` → `exprim::measure`):**
  - Bounded CGATS measurement parsing with explicit condition validation
    (M0–M3, illuminant, standard observer, backing) and ISO 12647-7
    verification tolerance profiles.
- **PDF prepress inventory and preflight (`prepress` → `exprim::prepress`):**
  - Static PDF colour inventory (output intents, embedded ICC profiles, spot
    colorants, page boxes, draw/paint attribution), TOML-driven preflight rules
    with bundled profiles, press gamut-shift simulation, and bounded
    `PrintDocument` sessions.
- **Soft proofing (`proof` → `exprim::proof`):**
  - Press-to-display soft proofing (`ProofSession`, paper-white and
    media-relative modes, `Rgb8`, `Rgb16`, and IEEE-754 `RgbF16` buffers) and
    a multipage `ExportWorker`. Soft proofs are explicitly labeled as
    approximate display previews, not physical measurements; spot inks and
    plate overprint are not simulated on the RGB soft-proof surface.
- **Plate separations and plate proofing (`separation` → `exprim::{plates, separation}`):**
  - `plates`: bounded native strip-composited ink plate preparation
    (`PlateStrip`, `PlateSet`, `PlateProofSession`), composited TAC scanning,
    and provenance-labeled spot previews.
  - `separation`: atomic plate separation orchestration supporting
    `NativeOnly`, `GhostscriptOnly`, or typed fallback where Ghostscript is
    invoked only on an explicit `Unsupported` refusal from the native engine.

## Office printing

- **`print` (alias `office-print` → `exprim::print`):** desktop and office
  printing — paper sizes, margins, scaling, N-up imposition, booklets, duplex
  planning, sheet composition, and CUPS (Unix) or winspool (Windows) spooling.
  Use `office-print` if you want to distinguish office spooling from the
  `prepress` features in your manifest.

## Features

| Feature | Implies | Modules / effect |
|---|---|---|
| *(default)* | — | Core PDF reader, text extraction, CPU rasterizer, `inspect`, `print_ir` |
| `print` (`office-print`) | — | Office imposition, sheet composition, and CUPS / winspool spooling (`print`) |
| `profiling` | — | Per-stage rendering timers |
| `color` | — | Pure-Rust CIE colorimetry, ICC v2/v4 parser, and `Native` CMM (`cie`, `icc`, `cmm`) |
| `ink` | `color` | Press round trips, gamut search, TAC/GCR ink tables, DeviceLink export (`gamut`, `ink`) |
| `measure` | `color` | CGATS measurement parsing and ISO 12647-7 verification (`measure`) |
| `prepress` | `color` | PDF colour inventory, print preflight, and `PrintDocument` sessions (`prepress`) |
| `proof` | `prepress` | Approximate press-to-display soft proofing and export worker (`proof`) |
| `separation` | `prepress`, `proof` | Native/Ghostscript plate separations, plate proofing, spot previews (`plates`, `separation`) |
| `full` | `color`, `ink`, `measure`, `prepress`, `proof`, `separation` | All pure-Rust color and prepress capabilities (zero foreign CMM dependencies) |

Non-production features (never enabled by `default` or `full`):

- `oracle-mox` and `oracle-lcms`: optional differential test oracles linking
  `moxcms` or `lcms2` to verify `cmm::Native`.
- `test-support`: synthetic PDF builders and corpus helpers for in-tree tests
  (no semver promise).

## Guarantees

These are tested properties of the library:

- **No panic crosses a page boundary.** A malformed page becomes a typed error
  for that page. Library crates deny `unwrap`, `expect`, and `panic`, and a
  chaos mutation suite plus ten fuzz targets (including `icc_profile`) check
  the invariant. Keep `panic = "unwind"` in your release profile: the per-page
  guards rely on it.
- **Memory and time are bounded.** Object counts, reference chains, decoded
  bytes, content nesting, raster sizes, ICC payloads, and prepress inspections
  all enforce explicit limits, and every codec input and output has a ceiling.
- **Work can be cancelled.** Cancellation tokens are checked by the scheduler,
  the rasterizer, image decoders, and prepress/plate pipelines.
- **Output is deterministic.** The same input and options produce the same
  bytes regardless of thread count, worker assignment, or cache state.
- **Isolated `unsafe`.** `exprim-color`, `exprim-ink`, and `exprim-prepress`
  use `#![forbid(unsafe_code)]`. `exprim-core` confines `unsafe` to SIMD
  kernels, memory-mapped file I/O, and uninitialized buffer setup; `exprim-ffi`
  isolates the C ABI boundary.

## Workspace layout

Rust consumers should depend on the single `exprim` facade crate and select
features rather than depending on internal crates directly:

- `exprim` (`src/`) — top-level facade crate re-exporting all public APIs.
- `crates/exprim-core` — PDF parsing, text extraction, CPU rasterizer,
  `inspect`, `print_ir`, and `print`.
- `crates/exprim-color` — CIE colorimetry, ICC v2/v4 parsing, and `Native` CMM.
- `crates/exprim-ink` — gamut search, TAC/GCR ink tables, DeviceLink export,
  and CGATS verification.
- `crates/exprim-prepress` — PDF colour inventory, preflight, soft proofing,
  and plate separation.
- `crates/exprim-ffi` — audited C11 ABI (`include/exprim.h`) for prepress
  inspection, preflight, proofing, and plate rendering.
- `cli/`, `chaos-tests/`, `fuzz/`, `apps/` — in-repo binaries, mutation gate,
  fuzz targets, and review tooling (not published to crates.io).

## Stability

The crate root (`RenderSession`, `page_text`, `positioned_words`,
`extract_outline`, `extract_metadata`, `ExportOptions`, `encode_plane`),
`inspect`, `print_ir`, `print`, and the feature-gated modules (`cie`, `icc`,
`cmm`, `gamut`, `ink`, `measure`, `prepress`, `proof`, `plates`, `separation`)
form the supported public surface. Lower-level engine layers (`syntax`,
`document`, `content`, `render_cpu`, etc.) are re-exported as `#[doc(hidden)]`
modules so specialized tools can use them without forking, but they carry no
semver promise before 1.0.

- API documentation: <https://docs.rs/exprim>
- MSRV: Rust 1.97

## License

Dual-licensed under **MIT OR Apache-2.0** ([`LICENSE-MIT`](LICENSE-MIT),
[`LICENSE-APACHE`](LICENSE-APACHE)).

The bundled standard-14 font faces and build-time Unicode tables come from
PDFium and are BSD-3-Clause; see
[`THIRD-PARTY-NOTICES.md`](THIRD-PARTY-NOTICES.md).

`codecs/djvulibrust` (`djvu_encoder`) is a separate **AGPL-3.0-only** crate
excluded from the Cargo workspace and crates.io package; it is never built or
linked by `exprim` unless explicitly invoked standalone.
