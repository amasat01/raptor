//! The committed declarations are what the generator writes from the headers today: a header changed without the
//! declarations written again, or a declaration edited by hand, is red here.
use std::path::Path;

/// The six headers, read from the workspace, as (file name, text).
fn headers() -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    raptor_door_gen::HEADERS
        .iter()
        .map(|header| {
            let name = header.rsplit('/').next().unwrap_or(header).to_string();
            let text = std::fs::read_to_string(root.join(header))
                .unwrap_or_else(|e| panic!("{header}: {e}"));
            (name, text)
        })
        .collect()
}

#[test]
fn the_declarations_equal_the_header() {
    let texts = headers();
    let pairs: Vec<(&str, &str)> = texts
        .iter()
        .map(|(n, t)| (n.as_str(), t.as_str()))
        .collect();
    let written = raptor_door_gen::declarations(&pairs)
        .unwrap_or_else(|e| panic!("the headers are refused: {e}"));
    let committed = include_str!("../src/decl.rs");
    let first = written
        .lines()
        .zip(committed.lines())
        .position(|(a, b)| a != b);
    assert!(
        written == committed,
        "src/decl.rs differs from the headers (run `cargo run -p raptor_door_gen`); first differing line: {:?}",
        first.map(|i| (i + 1, written.lines().nth(i), committed.lines().nth(i)))
    );
}
