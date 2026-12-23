use std::sync::Arc;

use super::session::{
    CancellationToken, CompiledDocumentPage, RasterPlane, RasterProduct, ReadError, RenderSession,
};
use crate::document::ContentDrops;
use crate::render_cpu::RenderStats;

/// Most notes a [`RenderReport`] keeps; its counters stay exact.
const MAX_NOTES: usize = 32;

/// What a render left out.
///
/// Rendering is tolerant: an image that cannot be decoded or an operator that
/// cannot be honoured is skipped, and the rest of the page still renders.
/// This says what was skipped.
///
/// The compiled page's own losses are always included, so a report on a
/// cropped render can name content outside the crop.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RenderReport {
    /// Images, and masks of images, that could not be decoded. An image
    /// inside a repeated pattern cell counts once per cell painted.
    pub dropped_images: u32,
    /// Content operators, glyphs, patterns, annotations and content streams
    /// that were skipped.
    pub dropped_operations: u32,
    /// Something was dropped because it reached a resource limit, not because
    /// the file is damaged. Rendering smaller, or a smaller region, may bring
    /// it back.
    pub limit_reached: bool,
    /// Content was dropped and nothing was painted: the raster is empty where
    /// the page is not.
    pub blank: bool,
    /// What was dropped or approximated, and why. At most 32 entries.
    pub notes: Vec<String>,
}

impl RenderReport {
    /// The report for a page compiled with `compiled` left out and rendered
    /// with `rendered`. For tools that drive the engine without a session.
    #[doc(hidden)]
    #[must_use]
    pub fn new(compiled: &ContentDrops, rendered: &RenderStats) -> Self {
        let mut report = Self {
            dropped_images: rendered.dropped_images,
            dropped_operations: compiled.operations,
            ..Self::default()
        };
        let lost = report.has_dropped_content();
        report.limit_reached = lost && (compiled.limit_reached || rendered.limit_reached);
        report.blank = lost && rendered.covered_pixels == 0;
        report.add_notes(&compiled.notes);
        report.add_notes(&rendered.recovery_notes);
        report
    }

    /// Whether anything on the page is missing from the raster.
    #[must_use]
    pub fn has_dropped_content(&self) -> bool {
        self.dropped_images > 0 || self.dropped_operations > 0
    }

    /// Fold in the report of another render that goes onto the same sheet.
    /// The sheet counts as blank when any page placed on it came out blank.
    #[cfg(feature = "print")]
    pub(crate) fn absorb(&mut self, other: &Self) {
        self.dropped_images = self.dropped_images.saturating_add(other.dropped_images);
        self.dropped_operations = self
            .dropped_operations
            .saturating_add(other.dropped_operations);
        self.limit_reached |= other.limit_reached;
        self.blank |= other.blank;
        self.add_notes(&other.notes);
    }

    fn add_notes(&mut self, notes: &[String]) {
        let room = MAX_NOTES.saturating_sub(self.notes.len());
        self.notes.extend(notes.iter().take(room).cloned());
    }
}

/// A raster and what is missing from it, from
/// [`RenderSession::render_with_report`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RenderedPage {
    /// The rendered pixels, exactly as [`RenderSession::render`] returns them.
    pub plane: RasterPlane,
    /// What was left out of them.
    pub report: RenderReport,
}

impl RenderSession {
    /// [`render`](Self::render), and a report of what could not be drawn.
    ///
    /// [`render`](Self::render) succeeds on a page whose only image cannot be
    /// decoded and returns white. Use this wherever nobody looks at the pixels
    /// before they are kept, printed or processed.
    ///
    /// # Errors
    ///
    /// As [`render`](Self::render). Dropped content is not an error.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # extern crate exprim_core as exprim;
    /// use exprim::{RasterProduct, RenderSession};
    /// # let bytes: std::sync::Arc<[u8]> = std::fs::read("document.pdf")?.into();
    ///
    /// let session = RenderSession::open(bytes, None)?;
    /// let page = session.compile(0)?;
    /// let rendered = session.render_with_report(&page, &RasterProduct::rgb8(1240, 1754), None)?;
    /// if rendered.report.blank {
    ///     eprintln!("nothing could be drawn: {:?}", rendered.report.notes);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn render_with_report(
        &self,
        page: &Arc<CompiledDocumentPage>,
        product: &RasterProduct,
        cancellation: Option<&CancellationToken>,
    ) -> Result<RenderedPage, ReadError> {
        self.render_reported(page, product, cancellation, false)
    }

    /// [`render_in_place`](Self::render_in_place), with a report of what could
    /// not be drawn.
    pub fn render_in_place_with_report(
        &self,
        page: &Arc<CompiledDocumentPage>,
        product: &RasterProduct,
        cancellation: Option<&CancellationToken>,
    ) -> Result<RenderedPage, ReadError> {
        self.render_reported(page, product, cancellation, true)
    }

    /// [`Self::render_with_report`], choosing between
    /// [`render`](Self::render) and [`render_in_place`](Self::render_in_place).
    pub(crate) fn render_reported(
        &self,
        page: &Arc<CompiledDocumentPage>,
        product: &RasterProduct,
        cancellation: Option<&CancellationToken>,
        in_place: bool,
    ) -> Result<RenderedPage, ReadError> {
        let (plane, stats) = self.render_inner(page, product, cancellation, in_place)?;
        let report = RenderReport::new(&page.semantic.drops, &stats);
        Ok(RenderedPage { plane, report })
    }
}
