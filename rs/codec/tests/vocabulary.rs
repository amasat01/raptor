//! The codec holds utilities only: none of its public names is a word of the IR contract (a kind, a key, a constant or
//! any other text of the core manifest), and none is a name of the C door.
use codec::json::{self, J};
use std::collections::BTreeSet;

/// Every key and every text value of a JSON value, recursively.
fn texts(value: &J, into: &mut BTreeSet<String>) {
    match value {
        J::Str(text) => {
            into.insert(text.to_string());
        }
        J::Arr(items) => items.iter().for_each(|item| texts(item, into)),
        J::Obj(members) => {
            for (key, item) in members.iter() {
                into.insert(key.to_string());
                texts(item, into);
            }
        }
        J::Null | J::Bool(_) | J::Num(_) => {}
    }
}

/// The names the codec's sources declare public: items, and the variants of its public enums.
fn public_names() -> Vec<String> {
    let mut names = vec![];
    for source in [
        include_str!("../src/lib.rs"),
        include_str!("../src/json.rs"),
        include_str!("../src/sha256.rs"),
    ] {
        let mut in_enum = false;
        for line in source.lines().map(str::trim) {
            let words: Vec<&str> = line
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|w| !w.is_empty())
                .collect();
            if let ["pub", "fn" | "enum" | "struct" | "mod" | "const" | "type" | "trait", name, ..] =
                words.as_slice()
            {
                names.push((*name).to_string());
                in_enum = words[1] == "enum";
            } else if in_enum && line == "}" {
                in_enum = false;
            } else if in_enum && !line.starts_with("//") && !line.starts_with('#') {
                if let Some(variant) = words.first() {
                    names.push((*variant).to_string());
                }
            }
        }
    }
    names
}

#[test]
fn no_public_name_of_the_codec_is_a_word_of_the_ir_contract() {
    let manifest =
        json::parse(include_str!("../../core/data/core.json")).expect("core.json is JSON");
    let mut vocabulary = BTreeSet::new();
    texts(&manifest, &mut vocabulary);
    assert!(
        vocabulary.len() > 100,
        "the core manifest yields its vocabulary: {}",
        vocabulary.len()
    );
    let names = public_names();
    assert!(
        names.len() > 10,
        "the codec's public names are found: {names:?}"
    );
    let clashes: Vec<&String> = names
        .iter()
        .filter(|name| {
            vocabulary.contains(name.as_str()) || name.starts_with("rx_") || name.starts_with("rw_")
        })
        .collect();
    assert!(
        clashes.is_empty(),
        "public names of the codec that are words of the IR contract: {clashes:?}"
    );
}
