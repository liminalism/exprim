//! Raw-byte font program, Type 1, bare CFF wrapper, CID-to-GID, CMap, and ToUnicode fuzzer.

#![no_main]

use std::sync::Arc;

use exprim::font::type1::Type1Font;
use exprim::font::{
    FontProgram, cid_to_gid_from_cff, parse_embedded_cmap, parse_to_unicode, wrap_bare_cff,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 256 * 1024 {
        return;
    }

    let shared: Arc<[u8]> = Arc::from(data);
    if let Some(prog) = FontProgram::parse(Arc::clone(&shared)) {
        let _ = prog.units_per_em();
        let _ = prog.gid_for_char('A');
        let _ = prog.retained_bytes();
        let count = u32::from(prog.num_glyphs().min(16));
        for gid in 0..count {
            let _ = prog.outline(gid);
        }
    }
    let _ = FontProgram::parse_indexed(shared, 1);

    if let Some(t1) = Type1Font::parse(data) {
        let _ = t1.gid_for_code(65);
        let _ = t1.gid_for_name(b"A");
        let _ = t1.gid_for_char('A');
        let count = u32::from(t1.num_glyphs().min(16));
        for gid in 0..count {
            let _ = t1.outline(gid);
        }
    }

    let _ = wrap_bare_cff(data);
    let _ = cid_to_gid_from_cff(data);
    let _ = parse_embedded_cmap(data);
    let _ = parse_to_unicode(data);
});
