//! Stable read-only PDF inspection facade.
//!
//! This module promotes the read-only AST, resource, geometry, codec, and
//! diagnostics types used by downstream prepress and inspection tooling (such
//! as `print-pdf` and `print-sdk`) out of the crate's `#[doc(hidden)]` internal
//! engine layers into a documented public surface.
//!
//! Pair this module with [`crate::print_ir`] for authored print color,
//! overprint, output-intent, and monochrome strip coverage extraction.

/// Read-only document snapshot, page index, limits, and parse context types.
pub mod document {
    pub use crate::document::{
        DocumentError, DocumentLimits, DocumentSnapshot, PageIndex, PageRef, ParseContext,
    };
}

/// Read-only PDF byte-source adapters for in-memory and file-backed documents.
pub mod source {
    pub use crate::source::{FileReadAtSource, OwnedBytesSource, PdfSource};
}

/// Read-only PDF object model, dictionary, indirect reference, and name IDs.
pub mod object {
    pub use crate::object::{Dictionary, NameId, ObjectId, PdfObject};
}

/// Two-dimensional PDF geometry primitives (`Matrix`, `Point`, `Rect`).
pub mod geom {
    pub use crate::geom::{Matrix, Point, Rect};
}

/// Semantic page representation emitted by the content stream interpreter.
pub mod content {
    pub use crate::content::semantic::{
        FontId, ImageId, PathId, SemColor, SemFont, SemImage, SemShading, SemTiling, SemanticOp,
        SemanticPage, ShadingId, TextRun, TextRunId, TilingId,
    };
}

/// Backend-neutral page IR types shared with print and coverage consumers.
pub mod page_ir {
    pub use crate::page_ir::{
        BlendMode, DeviceRect, DeviceSize, FillRule, ImageCodecKind, LineCap, LineJoin, PageBounds,
        PaintOrigin, PathData, PathVerb, StrokeStyle,
    };
}

/// PDF color space descriptors and family tags.
pub mod color {
    pub use crate::color::{ColorSpaceDesc, ColorSpaceFamily};
}

/// Pure-Rust image codec traits, descriptors, limits, and built-in codecs.
pub mod image {
    pub use crate::image::{
        CcittCodec, DecodeLimits, DecodeParameters, DecodedFormat, DecodedImage, ImageCodec,
        ImageDescriptor, ImageError, Jbig2Codec, JpegCodec, JpxCodec, StreamFilter,
    };
}

/// Structural PDF health diagnostics on an already-opened snapshot.
pub mod doctor {
    pub use crate::doctor::{
        DocumentIdentity, DocumentReport, EncryptionInfo, FontRecord, HeaderInfo, ImageRecord,
        OpenOutcome, PageMetrics, examine_snapshot,
    };
}

/// Pure PDF function evaluator (Types 0, 2, 3, and 4).
pub mod function {
    pub use crate::function::Function;
}
