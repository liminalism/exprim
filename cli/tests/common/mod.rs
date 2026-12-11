use std::path::{Path, PathBuf};

/// Locate the optional external reference-data directory (ICC press profiles,
/// Fogra MediaWedge CGATS files, and Ghent PDF Output Suite fixtures).
///
/// Checks `EXPRIM_REFERENCE_DATA` first, then falls back to the sibling
/// `color-print-project/reference-data` checkout when present.
#[allow(dead_code)]
pub fn reference_data_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("EXPRIM_REFERENCE_DATA") {
        let path = PathBuf::from(env_dir);
        if path.is_dir() {
            return Some(path);
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    [
        manifest.join("../../color-print-project/reference-data"),
        manifest.join("../reference-data"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_dir())
}
