//! Structure-aware full-surface PDF fuzzer with semantic and equivalence oracles.

#![no_main]

use exprim_fuzz::oracles::{
    OracleHints, check_doctor_and_text_invariants, check_prepress_and_plates_invariants,
    check_print_compose_invariants, check_render_session_invariants,
};
use exprim_fuzz::pdf_gen::PdfDocSpec;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|spec: PdfDocSpec| {
    let generated = spec.serialize();
    let hints = OracleHints {
        expect_valid: generated.expect_valid,
        repeat_image_draws: generated.repeat_image_draws,
        shared_jbig2_globals: generated.shared_jbig2_globals,
    };
    let pw = generated.password.as_deref();
    check_render_session_invariants(&generated.bytes, pw, hints);
    check_print_compose_invariants(&generated.bytes, pw);
    check_prepress_and_plates_invariants(&generated.bytes, hints);
    check_doctor_and_text_invariants(&generated.bytes, pw, hints.expect_valid);
});
