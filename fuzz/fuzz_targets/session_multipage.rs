//! Raw-byte multi-page `RenderSession` fuzzer with equivalence & report oracles.

#![no_main]

use exprim_fuzz::oracles::{OracleHints, check_render_session_invariants};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 2 * 1024 * 1024 {
        return;
    }
    check_render_session_invariants(data, None, OracleHints::default());
    if data.windows(8).any(|w| w == b"/Encrypt") {
        check_render_session_invariants(data, Some("secret"), OracleHints::default());
    }
});
