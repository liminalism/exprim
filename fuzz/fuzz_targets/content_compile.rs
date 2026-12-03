//! Fuzz the full open + page-0 compile path: `DocumentSnapshot::open`
//! followed by `PageCompiler::compile` under small `DocumentLimits`.
//! Every input must produce a `CompiledPage` or a typed error.

#![no_main]

use std::sync::Arc;

use exprim::content::PageCompiler;
use exprim::document::{DocumentLimits, DocumentSnapshot, PageIndex, ParseContext};
use exprim::print_ir::{PrintRetentionLimits, inspect_page_print};
use exprim::source::{OwnedBytesSource, PdfSource};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let source: Arc<dyn PdfSource> = Arc::new(OwnedBytesSource::new(data.to_vec()));
    let limits = DocumentLimits {
        max_reference_chain: 64,
        max_decoded_bytes_per_context: 1 << 22, // 4 MiB
        max_pages: 64,
        max_revisions: 32,
        max_objects: 1 << 16,
        ..DocumentLimits::default()
    };
    let Ok(snapshot) = DocumentSnapshot::open(source, limits) else {
        return;
    };
    if snapshot.page_count() == 0 {
        return;
    }
    let mut ctx = ParseContext::new();
    let _ = PageCompiler::new().compile(&snapshot, PageIndex(0), &mut ctx);
    let limits = PrintRetentionLimits {
        max_draws: 4096,
        max_states: 1024,
        max_paints: 4096,
        max_icc_bytes: 1 << 20,
        ..PrintRetentionLimits::default()
    };
    let _ = inspect_page_print(&snapshot, PageIndex(0), &mut ParseContext::new(), &limits);
});
