//! # exprim-core
//!
//! Core PDF parsing, text extraction, rendering, and office printing engine
//! re-exported by the top-level `exprim` facade crate.
//!
//! Most users should depend on `exprim` rather than `exprim-core` directly.

#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

// Engine layers; `docs/ARCHITECTURE.md` lists them leaf first. Nothing below
// `page_ir` imports render types.
#[doc(hidden)]
pub mod color;
#[doc(hidden)]
pub mod content;
#[doc(hidden)]
pub mod doctor;
#[doc(hidden)]
pub mod document;
#[doc(hidden)]
pub mod font;
#[doc(hidden)]
pub mod function;
#[doc(hidden)]
pub mod geom;
#[doc(hidden)]
pub mod image;
#[doc(hidden)]
pub mod object;
#[doc(hidden)]
pub mod page_ir;
#[doc(hidden)]
pub mod postprocess;
#[doc(hidden)]
pub mod profiling;
#[doc(hidden)]
pub mod render_api;
#[doc(hidden)]
pub mod render_cpu;
#[doc(hidden)]
pub mod render_scheduler;
#[doc(hidden)]
pub mod security;
#[doc(hidden)]
pub mod source;
#[doc(hidden)]
pub mod structure;
#[doc(hidden)]
pub mod syntax;
#[doc(hidden)]
pub mod text;

#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support;

mod reader;
pub use reader::*;

pub mod inspect;
#[cfg(feature = "print")]
#[cfg_attr(docsrs, doc(cfg(feature = "print")))]
pub mod print;
pub mod print_ir;
