use std::path::{Path, PathBuf};

/// Locate the optional external reference-data directory (ICC press profiles
/// and Ghent PDF Output Suite fixtures).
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
        manifest.join("../../../color-print-project/reference-data"),
        manifest.join("../../color-print-project/reference-data"),
        manifest.join("../../reference-data"),
        manifest.join("../reference-data"),
    ]
    .into_iter()
    .find(|candidate| candidate.is_dir())
}

/// Resolve a file or subdirectory inside the external reference-data directory.
#[allow(dead_code)]
pub fn reference_path(rel: &str) -> Option<PathBuf> {
    let path = reference_data_dir()?.join(rel);
    path.exists().then_some(path)
}

/// Load bytes of a file inside the external reference-data directory, returning
/// `None` if the optional external corpus is absent.
#[allow(dead_code)]
pub fn load_reference_file(rel: &str) -> Option<Vec<u8>> {
    let path = reference_path(rel)?;
    std::fs::read(path).ok()
}

/// Load `PSOcoated_v3.icc` once per test process, returning `None` if the
/// optional external reference-data corpus is absent.
#[allow(dead_code)]
pub fn press_icc_bytes() -> Option<&'static [u8]> {
    static CACHE: std::sync::OnceLock<Option<Vec<u8>>> = std::sync::OnceLock::new();
    CACHE
        .get_or_init(|| load_reference_file("PSOcoated_v3.icc"))
        .as_deref()
}
