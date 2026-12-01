# Installing exprim as a Claude Code MCP server (Linux)

One-time setup to register `exprim` as a global (user-scope) MCP server
alongside `akr`, `codegraph`, and `fff`. The steps are the same on Windows,
with `exprim.exe` for the binary and no system packages to install.

## 1. System dependencies

A C toolchain for the crates that build native code:

```sh
sudo apt-get update
sudo apt-get install -y build-essential pkg-config
```

OCR is the embedded PP-OCR backend of `lege-ocr` (the `paddle-ocr` feature),
which is pure Rust: Tesseract and Leptonica are **not** needed, neither to
build nor at run time.

## 2. Build

```sh
cd <your checkouts>/exprim/agent   # Lege-ecosystem must sit beside exprim (lege-ocr)
cargo build --profile debug-fast --bin exprim
```

`debug-fast` = release optimizations, LTO off — the project's standard
day-to-day build profile (see root `CLAUDE.md`); don't use plain `--release`
for this, it drags in full LTO and takes far longer for a dev/CLI binary.

## 3. Install the binary

```sh
mkdir -p ~/.local/bin
cp target/debug-fast/exprim ~/.local/bin/exprim
```

### Vision models (optional)

`pdf_layout`, `pdf_text layout=regions` and dewarping load three model files
at run time from a `models/` directory beside the binary (or from the
directory named by `EXPRIM_MODELS_DIR`). Without them those tools say which
file is missing and the rest work as usual. They need a GPU with a Vulkan
driver (an integrated one will do).

```sh
mkdir -p ~/.local/bin/models
cp <your checkouts>/Lege-ecosystem/lege-process/models/{layout-rfdetr-s.onnx,lege-dewarp-576x384.fp16.onnx,lege-dewarp-384x576.fp16.onnx} ~/.local/bin/models/
```

## 4. Register with Claude Code (user/global scope)

```sh
claude mcp add --scope user exprim -- ~/.local/bin/exprim mcp
```

`--scope user` is required — plain `claude mcp add` defaults to **local**
scope (tied to whatever project you're in), which is *not* what the other
three global tools use.

## 5. Verify

```sh
claude mcp list
```

Expect all four connected:

```
codegraph: ... - ✔ Connected
akr:       ... - ✔ Connected
fff:       ... - ✔ Connected
exprim:  ~/.local/bin/exprim mcp - ✔ Connected
```

If `exprim` fails to connect, run the handshake by hand and read what comes
back:

```sh
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}' | ~/.local/bin/exprim mcp
```

It should print one line of JSON listing eleven tools, `pdf_inspect` first.
