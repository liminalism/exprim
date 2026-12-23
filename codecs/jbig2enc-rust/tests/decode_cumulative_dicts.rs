//! Chained symbol dictionaries that each re-export everything they import.
//!
//! Acrobat Capture writes `/JBIG2Globals` this way. Re-exported symbols share
//! their bitmap, so the retained-bytes limit must charge each bitmap once;
//! charging it per export is quadratic in the chain length and used to blank
//! every page of such a document.

mod common;

use common::writer::{TestBitmap, cumulative_dict_globals, cumulative_dict_page};
use jbig2enc_rust::decode::{DecodeError, DecodeOptions, decode_embedded, decode_globals};

const CHAIN: usize = 60;
const SIDE: u32 = 32;
/// 32 rows of one 32-bit word.
const SYMBOL_BYTES: usize = 128;
/// Exports summed over the chain: 1 + 2 + ... + CHAIN.
const TOTAL_EXPORTS: usize = CHAIN * (CHAIN + 1) / 2;

/// A glyph unique to `seed`: its left column spells the seed in binary.
fn glyph(seed: usize) -> TestBitmap {
    let mut bm = TestBitmap::new(SIDE, SIDE);
    for y in 0..SIDE {
        bm.set(0, y, seed >> (y % 8) & 1 == 1);
        bm.set(SIDE - 1, y, true);
    }
    bm
}

fn symbols() -> Vec<TestBitmap> {
    (0..CHAIN).map(glyph).collect()
}

fn options(max_retained_bytes: usize) -> DecodeOptions {
    let mut options = DecodeOptions::default();
    options.limits.max_retained_bytes = max_retained_bytes;
    options
}

fn expected_charge() -> usize {
    CHAIN * SYMBOL_BYTES + (TOTAL_EXPORTS - CHAIN) * size_of::<usize>()
}

#[test]
fn shared_symbols_are_charged_once() {
    let globals = decode_globals(
        &cumulative_dict_globals(&symbols()),
        &DecodeOptions::default(),
    )
    .expect("decode chain");
    assert_eq!(globals.retained_bytes(), expected_charge());
    let last = globals.symbol_dictionaries().last().expect("dictionaries");
    assert_eq!(last.symbols().len(), CHAIN);
}

#[test]
fn chain_decodes_under_a_limit_its_summed_exports_exceed() {
    let symbols = symbols();
    let limit = expected_charge();
    assert!(TOTAL_EXPORTS * SYMBOL_BYTES > 4 * limit, "test is vacuous");

    // First, middle and last links of the chain.
    let placements = [(0usize, 0i32), (CHAIN / 2, 40), (CHAIN - 1, 80)];
    let (w, h) = (120, SIDE);
    let globals = cumulative_dict_globals(&symbols);
    let page = cumulative_dict_page(w, h, &symbols, &placements);
    let got = decode_embedded(Some(&globals), &page, &options(limit)).expect("page decodes");

    let mut expected = TestBitmap::new(w, h);
    for &(symbol, s) in &placements {
        expected.or_glyph(&symbols[symbol], s, 0);
    }
    for y in 0..h {
        for x in 0..w {
            assert_eq!(got.get(x, y), expected.get(x, y), "pixel ({x},{y})");
        }
    }
}

/// The re-export handles themselves stay bounded: they are what still grows
/// quadratically for a hostile chain.
#[test]
fn limit_still_covers_bitmaps_and_reexport_handles() {
    let result = decode_globals(
        &cumulative_dict_globals(&symbols()),
        &options(expected_charge() - 1),
    );
    assert!(matches!(result.err(), Some(DecodeError::Limit(_))));
}
