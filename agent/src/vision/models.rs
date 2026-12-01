//! Where the vision models are found.
//!
//! The models are files read at run time, never compiled into the binary:
//! together they are about 80 MB (the RF-DETR-S layout model alone is 58 MB),
//! the long-running MCP server should not carry them in its image, and the
//! Lege checkout they come from already keeps them as files. A missing model
//! is a clear error from the tool that needs it, never a failed server.
//!
//! The directories searched, in order:
//!
//! 1. `EXPRIM_MODELS_DIR`, when set: that directory and nothing else, so an
//!    explicit choice is never silently replaced by another copy.
//! 2. `models/` beside the executable: where `install-mcp.ps1` (and the Linux
//!    install notes) put them.
//! 3. The Lege checkout this binary was built against
//!    (`Lege-ecosystem/lege-process/models`, beside exprim): a build run from
//!    `target/` works without copying anything.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};

/// Environment variable naming the one directory to load models from.
pub const MODELS_DIR_VAR: &str = "EXPRIM_MODELS_DIR";

/// Lege's book layout model: RF-DETR-S with a head that maps its classes onto
/// PP-DocLayout's 23 class ids (`layout-rfdetr-s.md` in the same directory).
pub const LAYOUT_MODEL: &[&str] = &["layout-rfdetr-s.onnx"];
/// The Lege-Dewarp flattener for views taller than wide (a page).
pub const DEWARP_PORTRAIT: &[&str] = &["lege-dewarp-576x384.fp16.onnx", "lege-dewarp-576x384.onnx"];
/// The same weights for views wider than tall (a spread).
pub const DEWARP_LANDSCAPE: &[&str] =
    &["lege-dewarp-384x576.fp16.onnx", "lege-dewarp-384x576.onnx"];

/// The model directory of the Lege checkout this crate was built against.
fn lege_checkout_models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Lege-ecosystem/lege-process/models")
}

/// The directories searched for models, in order, each with what it is.
pub fn search_dirs() -> Vec<(PathBuf, &'static str)> {
    if let Some(dir) = std::env::var_os(MODELS_DIR_VAR).filter(|dir| !dir.is_empty()) {
        return vec![(PathBuf::from(dir), MODELS_DIR_VAR)];
    }
    let mut dirs = Vec::with_capacity(2);
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        dirs.push((exe_dir.join("models"), "beside the executable"));
    }
    dirs.push((
        lege_checkout_models(),
        "the Lege checkout it was built from",
    ));
    dirs
}

/// The first of `names` found in the search directories.
pub fn find(names: &[&str]) -> Result<PathBuf> {
    let dirs = search_dirs();
    for (dir, _) in &dirs {
        for name in names {
            let path = dir.join(name);
            if path.is_file() {
                return Ok(path);
            }
        }
    }
    let looked = dirs
        .iter()
        .map(|(dir, what)| format!("{} ({what})", dir.display()))
        .collect::<Vec<_>>()
        .join("; ");
    bail!(
        "model file {} not found; looked in {looked}. Copy it from Lege-ecosystem/lege-process/models into a models directory beside the exprim executable, or set {MODELS_DIR_VAR} to a directory that holds it",
        names.first().copied().unwrap_or_default()
    )
}
