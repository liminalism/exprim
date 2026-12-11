//! Pure-Rust, zero-`unsafe` CIE colorimetry, bounded zero-copy ICC v2/v4
//! profile parsing, and native stage-compiled color management.
//!
//! - [`cie`]: White-point-typed XYZ, Lab, LCh, xyY coordinates, Bradford
//!   chromatic adaptation, sRGB transfer functions, CIEDE2000/ΔE76/ΔE94/CMC
//!   metrics, and raster difference statistics.
//! - [`icc`]: Bounded, zero-copy ICC v2/v4 profile parser, tag directory,
//!   LUT/TRC (`mft1`, `mft2`, `mAB `, `mBA `, `curv`, `para`) decoders,
//!   `ncl2` named color tables, and `clrt` colorant tables.
//! - [`cmm`]: Pure-Rust stage-compiled [`cmm::Native`] color management module,
//!   built-in ICC v4 profiles (`"srgb"`, `"p3"`, `"lab"`), [`cmm::CmykDeviceLink`],
//!   and optional differential test oracles (`oracle-mox`, `oracle-lcms`).

#![forbid(unsafe_code)]

pub mod cie;
pub mod cmm;
pub mod icc;
