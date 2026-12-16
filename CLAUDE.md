# CLAUDE.md

exprim is a read-only, memory-bounded, concurrent PDF engine (reading, text,
rendering, office printing, and optional pure-Rust color management, ink
optimization, measurement verification, prepress preflight, soft proofing, and
plate separation), published to crates.io as the `exprim` facade over
`exprim-core`, `exprim-color`, `exprim-ink`, and `exprim-prepress` (plus
`exprim-ffi` for the C ABI). It was extracted from the Lege repository
(`../Lege-ecosystem`) on 2026-11-09; Lege and Liminaldoc consume it by path.

## Layout

| Path | What |
|---|---|
| `src/` | Top-level `exprim` facade crate re-exporting `exprim-core` and feature-gated `exprim-color`, `exprim-ink`, `exprim-prepress`. |
| `crates/exprim-core/` | Core PDF engine (`render_cpu`, `content`, `font`, …), `reader/`, `inspect`, `print_ir`, `print` (`print`/`office-print`), `test_support` (`test-support`), `build.rs`, `upstream/pdfium/`, `fonts/`. |
| `crates/exprim-color/` | Pure-Rust, zero-`unsafe` CIE colorimetry (`cie`), ICC v2/v4 parser (`icc`), and `Native` CMM (`cmm`). |
| `crates/exprim-ink/` | Gamut search (`gamut`), TAC/GCR ink tables & DeviceLink export (`ink`), CGATS/ISO 12647-7 verification (`measure`). |
| `crates/exprim-prepress/` | PDF colour inventory, preflight, soft proofing, native plates, and separation orchestration. |
| `crates/exprim-ffi/` | Audited C11 ABI (`include/exprim.h`) over `exprim` (`--features full`). |
| `tests/` | Facade & core integration suites (`unified_facade.rs`, `<module>_<suite>.rs`); fixtures under `tests/fixtures/<module>/`. |
| `cli/` | `exprim-cli`: unified prepress CLI `exprim`, dev driver `pdfr`, and `exprim-demo` (`--features demo`). |
| `apps/exprim-review/` | Standalone desktop review app (own workspace; links `liminalkit` when present). |
| `chaos-tests/` | Never-panic mutation gate. |
| `agent/` | `exprim-agent`: the `exprim` agent CLI and MCP server. **Own workspace**: it links `lege-ocr` from `../../Lege-ecosystem`. |
| `fuzz/`, `tools/pdfium-diff`, `tools/pdfium-text-diff` | Own workspaces (cargo-fuzz with 10 targets; PDFium differential oracle). |
| `codecs/` | `jp2lam`, `jbig2enc-rust`, `djvulibrust`: separately published codecs, excluded from the workspace. |
| `corpus/`, `docs/` | Test PDFs; architecture and publication plan. |
| `tools/render-probe` | Measurement probe (`bench`, `census`, `diff`, `synth`), A/B hash gate and attribution scripts; own workspace. |
| `.akr/`, `docs/generated/` | Project ledger (decisions, observations, plans) and its generated views. |
| `dev-notes/`, `docs/benchmarks/` | Working notes, sweep history and benchmark results. **Local only, git-ignored**: they describe private documents. |

The wgpu image backend and GPU postprocess executor are **not** here: they
need `lege-gpu` and live in Lege as `lege-render-wgpu`. exprim must never
depend on a Lege crate (the agent's OCR edge is the one exception, and the
agent is unpublished).

## Build and test

```sh
cargo build                                        # library + cli + chaos tests
cargo test --workspace --features print,full       # full workspace suite
cargo clippy --workspace --all-targets --features print,full
./scripts/check-unified.ps1                        # unified prepress, CMM audit & C11 FFI gate
cargo build --profile debug-fast -p exprim-cli --bin pdfr
(cd agent && cargo build --profile debug-fast --bin exprim)
```

Prefer `--profile debug-fast` over `--release` when iterating: release uses fat
LTO. Keep `panic = "unwind"` in every profile; the per-page `catch_unwind`
guards depend on it.

## Publishing

Published crates are dual-licensed `MIT OR Apache-2.0`. Check each crate with
`cargo package -p <crate> --list --allow-dirty` before release. Publish in
dependency order:
1. `codecs/jp2lam` (`0.4.2`) and `codecs/jbig2enc-rust` (`0.6.4`)
2. `exprim-core`, `exprim-color`
3. `exprim-ink`, `exprim-prepress`
4. `exprim`
5. `exprim-ffi` (optional C ABI crate)

See `docs/CRATES-IO-PLAN.md` for background.

## Rules

- Library code denies `unwrap`, `expect` and `panic` (workspace clippy lints).
- Flat control flow: more than three levels of control-flow nesting, or a
  cognitive complexity above 25, is a defect. `tools/check-control-flow.py`
  is the gate (plain `cargo clippy` is one level lenient for free functions).
  A justified exception is a function-level
  `#[allow(clippy::excessive_nesting, reason = "...")]` naming the kernel or
  specification clause; never a crate- or module-wide one.
- No global state: every page renders against an immutable snapshot with
  worker-owned scratch.
- Performance changes must keep page hashes identical; the history is in
  `dev-notes/render-refinement/performance-history/` (local only); findings
  that should be public go into the ledger.
- Never name a private local document in a tracked file: no path, file name,
  title or library directory. Cite an `akr secret` instead (ledger policy
  `exprim.privacy.private-document-references`).
