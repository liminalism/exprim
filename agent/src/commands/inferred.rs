//! The inferred outline and suggested title in a `pdf_inspect` result.
//!
//! `analysis::outline` guesses headings from how pages are set. Its answer is
//! kept apart from the document's own bookmarks in every way a reader can
//! see: separate fields, and a note that says "inferred".

use exprim::document::DocumentSnapshot;

use crate::analysis::Derived;
use crate::bounds::Bounds;
use crate::views::report::{InspectData, OutlineItemView};

/// Fill in `inferred_outline` and `suggested_title`.
///
/// `mode` is `auto` (infer only when there are no bookmarks), `inferred`
/// (infer even when there are) or `bookmarks` (never infer). `limit` caps the
/// entries listed, as `outline_limit` does for bookmarks; 0 lists all.
pub fn add_to_inspect(
    data: &mut InspectData,
    derived: &Derived,
    snapshot: &DocumentSnapshot,
    mode: &str,
    limit: usize,
    bounds: &Bounds,
) {
    let has_bookmarks = data.outline_item_count > 0;
    let wanted = match mode {
        "inferred" => true,
        "bookmarks" => false,
        _ => !has_bookmarks,
    };
    let titled = data
        .metadata
        .title
        .as_deref()
        .is_some_and(|title| !title.trim().is_empty());
    if mode != "bookmarks" && !titled {
        data.suggested_title = derived.suggested_title(snapshot, bounds);
    }
    if !wanted {
        return;
    }
    let outline = derived.outline(snapshot, bounds);
    let total = data.page_count;
    let shown = match limit {
        0 => outline.items.len(),
        limit => outline.items.len().min(limit),
    };
    data.inferred_outline = outline.items[..shown]
        .iter()
        .map(|item| OutlineItemView {
            title: item.title.clone(),
            page: Some(item.page),
            depth: item.depth,
        })
        .collect();
    data.inferred_outline_note = Some(note(
        has_bookmarks,
        outline.items.len(),
        shown,
        outline.scanned_pages,
        total,
        outline.complete,
    ));
}

fn note(
    has_bookmarks: bool,
    found: usize,
    shown: usize,
    scanned: usize,
    total: u32,
    complete: bool,
) -> String {
    let basis = if has_bookmarks {
        "the document has bookmarks (outline above); this is a separate guess"
    } else {
        "the document has no bookmarks"
    };
    if found == 0 {
        return format!(
            "{basis}; no headings could be inferred reliably from type size and numbering"
        );
    }
    let mut text = format!(
        "{basis}; these {found} headings are INFERRED from type size, weight and numbering, not read from the file"
    );
    if shown < found {
        text.push_str(&format!(" ({shown} listed; outline_limit=0 lists all)"));
    }
    if !complete {
        text.push_str(&format!(
            "; only the first {scanned} of {total} pages were read"
        ));
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_note_says_inferred_and_what_it_covered() {
        let text = note(false, 12, 12, 40, 40, true);
        assert!(text.contains("no bookmarks"), "{text}");
        assert!(text.contains("INFERRED"), "{text}");
        assert!(!text.contains("only the first"), "{text}");
        let partial = note(true, 300, 200, 800, 2000, false);
        assert!(partial.contains("separate guess"), "{partial}");
        assert!(partial.contains("200 listed"), "{partial}");
        assert!(
            partial.contains("only the first 800 of 2000 pages"),
            "{partial}"
        );
        assert!(note(false, 0, 0, 10, 10, true).contains("no headings could be inferred"));
    }
}
