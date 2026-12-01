//! Document-level text analysis the page-at-a-time tools cannot do alone:
//! which lines are running furniture, and what an outline without bookmarks
//! would be.
//!
//! Both need a view across pages, so they are computed once per document and
//! kept beside the cached snapshot (`SnapshotCache` owns a [`Derived`] per
//! entry). A file that changes on disk, or an entry that is evicted, takes
//! its derived analysis with it; nothing here can outlive the bytes it was
//! computed from. The heuristics live in the agent crate rather than the
//! `exprim` library because they are policies about what an agent should
//! read (thresholds, caps, a time budget), not facts about the file format.

pub mod furniture;
pub mod lines;
pub mod outline;

use std::sync::{Arc, OnceLock};

use anyhow::Result;
use exprim::document::{DocumentSnapshot, PageIndex};
use exprim::text::{TextPage, TextPageOptions};

use crate::bounds::Bounds;
use crate::commands::parse_context;
use crate::commands::text::PageState;
use crate::pages::PageZero;

pub use furniture::{FurnitureIndex, FurnitureLine, Position, Role};
pub use lines::PageLines;
pub use outline::{InferredItem, InferredOutline};

/// Pages read for a title suggestion.
const TITLE_PAGES: u32 = 3;

/// What has been derived from one cached document.
#[derive(Debug, Default)]
pub struct Derived {
    furniture: OnceLock<Arc<FurnitureIndex>>,
    outline: OnceLock<Arc<InferredOutline>>,
    title: OnceLock<Option<String>>,
}

impl Derived {
    /// The furniture statistics, computed on first use. A sample the time
    /// budget cut short is returned but not kept, so the next call retries.
    pub fn furniture(&self, snapshot: &DocumentSnapshot, bounds: &Bounds) -> Arc<FurnitureIndex> {
        if let Some(index) = self.furniture.get() {
            return Arc::clone(index);
        }
        let index = Arc::new(furniture::build_index(snapshot, bounds));
        if index.complete {
            let _ = self.furniture.set(Arc::clone(&index));
        }
        index
    }

    /// The inferred outline, computed on first use (and not kept when the
    /// time budget cut the scan short).
    pub fn outline(&self, snapshot: &DocumentSnapshot, bounds: &Bounds) -> Arc<InferredOutline> {
        if let Some(outline) = self.outline.get() {
            return Arc::clone(outline);
        }
        let furniture = self.furniture(snapshot, bounds);
        let total = snapshot.page_count() as usize;
        let scanned = total.min(outline::MAX_SCAN_PAGES);
        let pages: Vec<PageZero> = (0..scanned as u32).map(PageZero).collect();
        let (mut summaries, complete) = outline::scan(snapshot, &pages, &furniture, bounds);
        summaries.sort_by_key(|summary| summary.index);
        let result = Arc::new(InferredOutline {
            items: outline::build_outline(&summaries, total),
            scanned_pages: summaries.len(),
            complete: complete && scanned == total,
        });
        if complete {
            let _ = self.outline.set(Arc::clone(&result));
        }
        result
    }

    /// A title read off the first pages, for a document whose metadata has
    /// none.
    pub fn suggested_title(&self, snapshot: &DocumentSnapshot, bounds: &Bounds) -> Option<String> {
        if let Some(title) = self.title.get() {
            return title.clone();
        }
        let pages: Vec<PageZero> = (0..snapshot.page_count().min(TITLE_PAGES))
            .map(PageZero)
            .collect();
        let furniture = FurnitureIndex::default();
        let (mut summaries, complete) = outline::scan(snapshot, &pages, &furniture, bounds);
        summaries.sort_by_key(|summary| summary.index);
        let title = outline::suggest_title(&summaries);
        if complete {
            let _ = self.title.set(title.clone());
        }
        title
    }
}

/// Compile and read one page into styled lines.
pub(crate) fn read_page(
    snapshot: &DocumentSnapshot,
    state: &mut PageState,
    page: PageZero,
) -> Result<PageLines> {
    let mut ctx = parse_context();
    let semantic = state
        .compiler
        .compile_semantic(snapshot, PageIndex(page.0), &mut ctx)?;
    let text_page =
        TextPage::build_with_cache(&semantic, &TextPageOptions::default(), &mut state.glyphs);
    Ok(lines::page_lines(&semantic, &text_page))
}
