//! The integer table: the committed C header is the text the table generates, every integer dtype of the vocabulary has
//! exactly one row, a malformed table is refused when the contract is built, and the narrowest-type rules. Oracle for the
//! rules: the stated ranges of two's complement 32 and 64 bit integers.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
#[path = "../build.rs"]
#[allow(dead_code)] // the build script's `main` is never called here: its table reader is
mod build_script;
use rcore::integers;
use std::path::Path;

/// The names the manifest states under `name`.
fn names(name: &str) -> Vec<&'static str> {
    rcore::CONSTS
        .iter()
        .find(|(k, _)| *k == name)
        .unwrap_or_else(|| panic!("no list {name}"))
        .1
        .to_vec()
}

/// A manifest document with the given integer block and the two vocabularies the table is checked against.
fn document(block: &str) -> codec::json::J {
    let text = format!(
        r#"{{"consts": {{"ir.DTYPES": ["f64", "i32", "i64", "int32"],
            "UPDATE_BIT_DTYPES": ["i32", "i64", "int32"]}}, "integers": {block}}}"#
    );
    codec::json::parse(&text).unwrap()
}

/// The block of the three integer rows with `bits` for the first one and `extra` rows appended.
fn block(bits: u32, extra: &str) -> String {
    format!(
        r#"{{"dtypes": [{{"dtype": "i32", "bits": {bits}, "signed": true, "arithmetic": "index"}},
        {{"dtype": "i64", "bits": 64, "signed": true, "arithmetic": "index"}},
        {{"dtype": "int32", "bits": 32, "signed": true, "arithmetic": "plane"}}{extra}],
        "address": {{"bits": 32, "signed": false, "wide_bits": 64}}}}"#
    )
}

#[test]
fn the_committed_integer_header_is_the_text_the_table_generates() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("include/raptor_integers.h");
    let committed = std::fs::read_to_string(path).expect("the committed header is missing");
    assert_eq!(committed, integers::c_header());
}

#[test]
fn every_integer_dtype_of_the_vocabulary_has_exactly_one_row() {
    let vocabulary = rcore::facts::DTYPES;
    for dtype in names("UPDATE_BIT_DTYPES") {
        let rows = integers::INTEGERS
            .iter()
            .filter(|r| r.dtype == dtype)
            .count();
        assert_eq!(rows, 1, "{dtype} has {rows} rows");
    }
    for row in integers::INTEGERS {
        assert!(
            vocabulary.contains(&row.dtype),
            "{} is not a dtype",
            row.dtype
        );
    }
    assert!(integers::of("f64").is_none() && integers::of("bool").is_none());
}

#[test]
fn a_table_row_with_48_bits_is_refused_when_the_contract_is_built() {
    assert!(build_script::read_integers(&document(&block(32, ""))).is_ok());
    let refusal = build_script::read_integers(&document(&block(48, ""))).unwrap_err();
    assert!(
        refusal.contains("48") && refusal.contains("i32"),
        "{refusal}"
    );
}

#[test]
fn a_table_that_misses_a_dtype_or_repeats_one_is_refused_when_the_contract_is_built() {
    let missing = block(32, "").replace(
        r#"{"dtype": "int32", "bits": 32, "signed": true, "arithmetic": "plane"}"#,
        "",
    );
    let missing = missing.replace(", ]", "]");
    let refusal = build_script::read_integers(&document(&missing)).unwrap_err();
    assert!(refusal.contains("int32"), "{refusal}");
    let twice = block(
        32,
        r#", {"dtype": "i32", "bits": 32, "signed": true, "arithmetic": "index"}"#,
    );
    let refusal = build_script::read_integers(&document(&twice)).unwrap_err();
    assert!(
        refusal.contains("i32") && refusal.contains("twice"),
        "{refusal}"
    );
    let alien = block(
        32,
        r#", {"dtype": "u8", "bits": 32, "signed": false, "arithmetic": "plane"}"#,
    );
    let refusal = build_script::read_integers(&document(&alien)).unwrap_err();
    assert!(refusal.contains("u8"), "{refusal}");
}

#[test]
fn the_narrowest_index_dtype_holding_2147483648_is_i64() {
    assert_eq!(integers::index_dtype_for(0, 2_147_483_647), "i32");
    assert_eq!(integers::index_dtype_for(-2_147_483_648, 0), "i32");
    assert_eq!(integers::index_dtype_for(0, 2_147_483_648), "i64");
    assert_eq!(integers::index_dtype_for(-2_147_483_649, 0), "i64");
}

#[test]
fn a_count_of_4294967296_elements_needs_the_64_bit_address() {
    assert_eq!(integers::address_bits_for(4_294_967_295), 32);
    assert_eq!(integers::address_bits_for(4_294_967_296), 64);
}

/// Oracle: the table's rows: the unsigned plane row of the same bits as each index row; no other width is stated.
#[test]
fn a_stated_index_width_holds_sample_numbers_in_the_unsigned_plane_of_its_bits_and_no_other_width_is_stated(
) {
    let narrow = integers::IndexWidth::of_bits(32).unwrap();
    let wide = integers::IndexWidth::of_bits(64).unwrap();
    assert_eq!((narrow.bits(), narrow.sample_plane_dtype()), (32, "uint32"));
    assert_eq!((wide.bits(), wide.sample_plane_dtype()), (64, "uint64"));
    for bits in [0, 8, 16, 48, 128, -32, i64::MAX] {
        let refusal = integers::IndexWidth::of_bits(bits).unwrap_err();
        assert!(
            refusal.contains(&format!("index width {bits}")),
            "{refusal}"
        );
        assert!(refusal.contains("32, 64"), "{refusal}");
    }
}

#[test]
fn a_dtype_range_follows_its_bits_and_sign() {
    assert_eq!(integers::range("i32"), Some((-(1 << 31), (1 << 31) - 1)));
    assert_eq!(integers::range("uint32"), Some((0, (1 << 32) - 1)));
    assert_eq!(
        integers::range("i64"),
        Some((i128::from(i64::MIN), i128::from(i64::MAX)))
    );
    assert_eq!(integers::range("f32"), None);
}

#[test]
fn the_table_states_uint64_as_a_64_bit_unsigned_plane_row() {
    let row = integers::of("uint64").expect("uint64 has a row");
    assert_eq!(
        (row.bits, row.signed, row.arithmetic),
        (64, false, integers::Arithmetic::Plane)
    );
    assert_eq!(integers::range("uint64"), Some((0, i128::from(u64::MAX))));
    assert!(names("INT_PLANE_DTYPES").contains(&"uint64"));
    assert!(!names("INTEGER_SIGNED").contains(&"uint64"));
    let header = integers::c_header();
    assert!(
        header.contains("#define RAPTOR_UINT64_BITS 64\n")
            && header.contains("typedef uint64_t raptor_uint64;\n"),
        "{header}"
    );
}

#[test]
fn a_table_row_that_does_not_state_its_sign_is_refused_when_the_contract_is_built() {
    let unstated = block(32, "").replace(
        r#"{"dtype": "int32", "bits": 32, "signed": true, "arithmetic": "plane"}"#,
        r#"{"dtype": "int32", "bits": 32, "arithmetic": "plane"}"#,
    );
    assert_ne!(unstated, block(32, ""));
    let refusal = build_script::read_integers(&document(&unstated)).unwrap_err();
    assert!(
        refusal.contains("row int32") && refusal.contains("signed"),
        "{refusal}"
    );
}

#[test]
fn the_pair_lists_the_binding_serves_follow_the_rows() {
    let bits = names("INTEGER_BITS");
    assert_eq!(
        bits,
        ["i32", "32", "i64", "64", "int32", "32", "uint32", "32", "uint64", "64"]
    );
    assert_eq!(names("INTEGER_SIGNED"), ["i32", "i64", "int32"]);
}

#[test]
fn the_integer_plane_list_is_the_plane_rows_and_no_list_states_it_by_hand() {
    let planes: Vec<&str> = integers::INTEGERS
        .iter()
        .filter(|r| r.arithmetic == integers::Arithmetic::Plane)
        .map(|r| r.dtype)
        .collect();
    assert_eq!(names("INT_PLANE_DTYPES"), planes);
    let manifest =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("data/core.json"))
            .unwrap();
    assert!(
        !manifest.contains("INT_PLANE_DTYPES"),
        "the list is derived from the rows"
    );
}
