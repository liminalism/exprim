//! Raw-byte print imposition, banded composition, prepress, proofing, and plates fuzzer.

#![no_main]

use exprim_fuzz::oracles::{
    OracleHints, check_prepress_and_plates_invariants, check_print_compose_invariants,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 2 * 1024 * 1024 {
        return;
    }
    check_print_compose_invariants(data, None);
    check_prepress_and_plates_invariants(data, OracleHints::default());
});
