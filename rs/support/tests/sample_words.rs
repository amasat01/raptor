//! The word `lane` names an execution slot or a group, never one of the N independent inputs, which are samples.
//!
//! Four rules over every file of the tree outside `docs/` and the change log: every identifier that holds the word is on
//! `slot_names.txt`; no phrase that can only mean a sample says lane; a bare `lane` or `lanes` in code stands only in a file of
//! `slot_files.txt`; no quoted `"lane"` or `order::lane` is left except in the one file that states the entry group of the
//! slicing slot code. A row of either list that names nothing in the tree is stale and is red too.
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Directories and files that are not read: generated output, the pages awaiting their own review, the history and the lists.
const SKIPPED: [&str; 8] = [
    ".git",
    "target",
    "docs",
    "CHANGELOG.md",
    "slot_names.txt",
    "slot_files.txt",
    "sample_words.rs",
    "Cargo.lock",
];

/// Phrases that can only mean a sample; none may keep the word lane.
const SAMPLE_PHRASES: [&str; 17] = [
    "lane axis",
    "lane axes",
    "lane space",
    "lane set",
    "lane order",
    "lane index",
    "lane indices",
    "lane label",
    "lane extent",
    "flat lane",
    "winning lane",
    "lowest lane",
    "lane trips",
    "lane chunks",
    "per-lane input",
    "per-lane output",
    "per-lane read",
];

/// The quoted spellings of the retired word; the file that stays on purpose is `ALLOWED_QUOTED`.
const QUOTED: [&str; 5] = [
    "\"lane\"",
    "'lane'",
    "\\\"lane\\\"",
    "order::lane",
    "order::Lane",
];

/// The files where a quoted `lane` stays: the entry group of the slicing slot code.
const ALLOWED_QUOTED: [&str; 1] = ["rs/wings/manifests/simt.json"];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every readable text file of the tree as (path relative to the root, text).
fn tree() -> Vec<(String, String)> {
    fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, String)>) {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        for path in entries {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if SKIPPED.contains(&name.as_str()) {
                continue;
            }
            if path.is_dir() {
                walk(&path, base, out);
            } else if let Ok(text) = fs::read_to_string(&path) {
                let rel = path
                    .strip_prefix(base)
                    .unwrap()
                    .to_string_lossy()
                    .into_owned();
                out.push((rel, text));
            }
        }
    }
    let base = root().canonicalize().unwrap();
    let mut out = vec![];
    walk(&base, &base, &mut out);
    out
}

/// The first column of each line of a list file.
fn rows(file: &str) -> Vec<(String, String)> {
    let text = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join(file),
    )
    .unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let mut parts = l.splitn(2, '\t');
            let first = parts.next().unwrap().to_string();
            let rest = parts
                .next()
                .unwrap_or_else(|| panic!("{file}: a row needs a class and a meaning: {l:?}"));
            (first, rest.to_string())
        })
        .collect()
}

/// Whether `s` holds `lane` at byte `at` as a word part and not inside `plane`.
fn lane_at(lower: &str, at: usize) -> bool {
    lower[at..].starts_with("lane") && !(at > 0 && lower.as_bytes()[at - 1] == b'p')
}

/// The identifiers of a text, as (token, line number), each token a run of letters, digits and underscores.
fn tokens(text: &str) -> Vec<(String, usize)> {
    let mut out = vec![];
    for (n, line) in text.lines().enumerate() {
        let mut cur = String::new();
        for ch in line.chars().chain(std::iter::once(' ')) {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                cur.push(ch);
            } else if !cur.is_empty() {
                out.push((std::mem::take(&mut cur), n + 1));
            }
        }
    }
    out
}

/// Whether the token holds the word lane (not as the tail of `plane`).
fn holds_lane(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    (0..lower.len()).any(|at| lane_at(&lower, at))
}

/// The code of a Rust or C source: comments and the insides of string and character literals blanked.
fn code_only(text: &str) -> String {
    let b: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let next = b.get(i + 1).copied().unwrap_or(' ');
        if c == '/' && next == '/' {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && next == '*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == '*' && b[i + 1] == '/') {
                if b[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i += 2;
        } else if c == 'r'
            && (next == '"' || next == '#')
            && !out.ends_with(|p: char| p.is_alphanumeric() || p == '_')
        {
            let mut j = i + 1;
            let mut hashes = 0;
            while j < b.len() && b[j] == '#' {
                hashes += 1;
                j += 1;
            }
            if j < b.len() && b[j] == '"' {
                j += 1;
                let close: String = std::iter::once('"')
                    .chain(std::iter::repeat_n('#', hashes))
                    .collect();
                while j < b.len() && !b[j..].iter().collect::<String>().starts_with(&close) {
                    if b[j] == '\n' {
                        out.push('\n');
                    }
                    j += 1;
                }
                i = j + close.len();
            } else {
                out.push(c);
                i += 1;
            }
        } else if c == '"' {
            i += 1;
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' {
                    i += 1;
                }
                if i < b.len() && b[i] == '\n' {
                    out.push('\n');
                }
                i += 1;
            }
            i += 1;
        } else if c == '\''
            && (b.get(i + 2) == Some(&'\'') || (next == '\\' && b.get(i + 3) == Some(&'\'')))
        {
            i += if next == '\\' { 4 } else { 3 };
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

#[test]
fn every_identifier_with_the_word_lane_is_on_the_list_of_slot_names() {
    let listed: BTreeSet<String> = rows("slot_names.txt")
        .into_iter()
        .map(|(name, _)| name)
        .collect();
    let mut unlisted = vec![];
    let mut seen = BTreeSet::new();
    for (path, text) in tree() {
        for (token, line) in tokens(&text) {
            if !holds_lane(&token) {
                continue;
            }
            let bare = matches!(token.to_ascii_lowercase().as_str(), "lane" | "lanes");
            if !bare && !listed.contains(&token) {
                unlisted.push(format!("{path}:{line}: {token}"));
            }
            seen.insert(token);
        }
    }
    assert!(
        unlisted.is_empty(),
        "identifiers that say lane and are not on slot_names.txt:\n{}",
        unlisted.join("\n")
    );
    let stale: Vec<_> = listed.difference(&seen).collect();
    assert!(
        stale.is_empty(),
        "rows of slot_names.txt that name nothing in the tree: {stale:?}"
    );
}

#[test]
fn no_phrase_that_only_means_a_sample_says_lane() {
    let mut found = vec![];
    for (path, text) in tree() {
        for (n, line) in text.lines().enumerate() {
            let lower = line.to_ascii_lowercase();
            for phrase in SAMPLE_PHRASES {
                if lower
                    .match_indices(phrase)
                    .any(|(at, _)| lane_at(&lower, at))
                {
                    found.push(format!("{path}:{}: {phrase}", n + 1));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "phrases that name a sample as a lane:\n{}",
        found.join("\n")
    );
}

#[test]
fn a_bare_lane_in_code_stands_only_in_a_file_of_the_list_of_slot_files() {
    let listed: BTreeSet<String> = rows("slot_files.txt")
        .into_iter()
        .map(|(file, _)| file)
        .collect();
    let mut used = BTreeSet::new();
    let mut found = vec![];
    for (path, text) in tree() {
        if !(path.ends_with(".rs") || path.ends_with(".h")) {
            continue;
        }
        for (token, line) in tokens(&code_only(&text)) {
            if matches!(token.to_ascii_lowercase().as_str(), "lane" | "lanes") {
                if listed.contains(&path) {
                    used.insert(path.clone());
                } else {
                    found.push(format!("{path}:{line}: {token}"));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "bare lane in code outside slot_files.txt:\n{}",
        found.join("\n")
    );
    let stale: Vec<_> = listed.difference(&used).collect();
    assert!(
        stale.is_empty(),
        "rows of slot_files.txt whose file has no bare lane in code: {stale:?}"
    );
}

#[test]
fn no_quoted_lane_or_order_tag_lane_is_left_but_the_one_slot_group() {
    let mut found = vec![];
    for (path, text) in tree() {
        if ALLOWED_QUOTED.contains(&path.as_str()) {
            continue;
        }
        for (n, line) in text.lines().enumerate() {
            for word in QUOTED {
                if line.contains(word) {
                    found.push(format!("{path}:{}: {word}", n + 1));
                }
            }
        }
    }
    assert!(
        found.is_empty(),
        "the retired quoted word:\n{}",
        found.join("\n")
    );
    let kept = tree()
        .into_iter()
        .find(|(p, _)| p == ALLOWED_QUOTED[0])
        .unwrap()
        .1;
    assert!(
        kept.contains("\"lane\""),
        "the allowed file no longer holds the quoted word: drop its row"
    );
}
