//! A download cut off mid-body has page objects but no `/Pages` node, catalog,
//! xref or trailer (archive.org scans, `/Parent 1 0 R` pointing at a node that
//! was never written). Opening must recover the pages from the scanned
//! `/Type /Page` objects instead of failing with `NoCatalog`.
#![allow(clippy::expect_used)]

use std::sync::Arc;

use exprim::document::{DocumentLimits, DocumentSnapshot, PageIndex};
use exprim::object::ObjectId;
use exprim::source::{OwnedBytesSource, PdfSource};
use exprim::structure::RecoveryEvent;

fn open(bytes: Vec<u8>) -> Result<DocumentSnapshot, exprim::document::DocumentError> {
    let source: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(bytes));
    DocumentSnapshot::open(source, DocumentLimits::default())
}

/// The scanner's per-page layout: image, content, resources, page.
fn page_group(first: u32, jpeg_len: usize) -> Vec<u8> {
    let (img, content, res, page) = (first, first + 1, first + 2, first + 3);
    let mut out = Vec::new();
    out.extend_from_slice(
        format!(
            "{img} 0 obj\n<< /Type /XObject /Subtype /Image /Width 1 /Height 1 \
/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /DCTDecode /Length {jpeg_len} >>\nstream\n"
        )
        .as_bytes(),
    );
    out.extend(std::iter::repeat_n(0x55u8, jpeg_len));
    out.extend_from_slice(b"\nendstream\nendobj\n");
    let body = b"q 100 0 0 100 0 0 cm /I1 Do Q";
    out.extend_from_slice(
        format!("{content} 0 obj\n<< /Length {} >>\nstream\n", body.len()).as_bytes(),
    );
    out.extend_from_slice(body);
    out.extend_from_slice(b"\nendstream\nendobj\n");
    out.extend_from_slice(
        format!(
            "{res} 0 obj\n<< /ProcSet [/PDF /ImageB] /XObject << /I1 {img} 0 R >> >>\nendobj\n"
        )
        .as_bytes(),
    );
    out.extend_from_slice(
        format!(
            "{page} 0 obj\n<< /Type /Page /Parent 1 0 R /MediaBox [0 0 {w} 3697] \
/Contents {content} 0 R /Resources {res} 0 R >>\nendobj\n",
            w = 2757 + first
        )
        .as_bytes(),
    );
    out
}

fn truncated_pdf(pages: u32) -> Vec<u8> {
    let mut pdf = b"%PDF-1.5\n".to_vec();
    for n in 0..pages {
        pdf.extend(page_group(3 + n * 4, 64));
    }
    pdf
}

#[test]
fn pages_are_recovered_when_the_catalog_and_trailer_were_never_written() {
    let snap = open(truncated_pdf(3)).expect("a catalog-less file with pages must open");
    assert_eq!(snap.page_count(), 3);
    for i in 0..3u32 {
        let page = snap.page(PageIndex(i)).expect("page");
        assert_eq!(page.object, Some(ObjectId::new(6 + i * 4, 0)));
        assert_eq!(
            page.media_box,
            [0.0, 0.0, 2757.0 + (3 + i * 4) as f64, 3697.0]
        );
        assert!(page.resources.is_some(), "page {i} keeps its /Resources");
        assert!(page.contents.is_some(), "page {i} keeps its /Contents");
    }
    assert!(
        snap.recovery_events()
            .iter()
            .any(|e| matches!(e, RecoveryEvent::CatalogRecovered { pages: 3 })),
        "the recovery must be observable: {:?}",
        snap.recovery_events()
    );
}

#[test]
fn a_cut_in_the_last_pages_image_keeps_the_earlier_pages() {
    let mut pdf = truncated_pdf(2);
    // Start a third page and cut it off in the middle of its image stream.
    let partial = page_group(11, 400);
    let cut = partial
        .windows(6)
        .position(|w| w == b"stream")
        .expect("stream keyword")
        + 6
        + 100;
    pdf.extend_from_slice(&partial[..cut]);

    let snap = open(pdf).expect("a cut image must not fail the open");
    assert_eq!(
        snap.page_count(),
        2,
        "the unfinished page has no page object"
    );
    assert!(snap.page(PageIndex(1)).is_ok());
}

#[test]
fn a_page_whose_resources_were_cut_off_opens_but_has_no_resources() {
    let mut pdf = truncated_pdf(1);
    // Page object written, but the resources it names never arrived.
    pdf.extend_from_slice(
        b"15 0 obj\n<< /Type /Page /Parent 1 0 R /MediaBox [0 0 10 20] \
/Contents 13 0 R /Resources 14 0 R >>\nendobj\n",
    );
    let snap = open(pdf).expect("open");
    assert_eq!(snap.page_count(), 2);
    assert_eq!(
        snap.page(PageIndex(1)).expect("page").media_box,
        [0.0, 0.0, 10.0, 20.0]
    );
}

#[test]
fn a_file_with_no_page_objects_still_fails() {
    let mut pdf = b"%PDF-1.5\n".to_vec();
    pdf.extend_from_slice(b"3 0 obj\n<< /Length 4 >>\nstream\nabcd\nendstream\nendobj\n");
    assert!(open(pdf).is_err());
}
