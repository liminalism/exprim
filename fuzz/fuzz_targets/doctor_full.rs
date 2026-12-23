//! Raw-byte `exprim::doctor` (quick + full image decode), outline, metadata, and text fuzzer.

#![no_main]

use exprim_fuzz::oracles::check_doctor_and_text_invariants;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 2 * 1024 * 1024 {
        return;
    }
    check_doctor_and_text_invariants(data, None, false);
    if data.windows(8).any(|w| w == b"/Encrypt") {
        check_doctor_and_text_invariants(data, Some("secret"), false);
    }
});
