//! The Rust text of the declarations: one section per header, its types and constants in header order, then its
//! prototypes in one `extern "C"` block.
use crate::parse::Item;
use std::fmt::Write as _;

/// The doc lines of an item: the header's comment, or the item's name and header when it has none.
fn doc(out: &mut String, indent: &str, text: &str, name: &str, header: &str) {
    if text.is_empty() {
        let _ = writeln!(out, "{indent}/// `{name}` of {header}.");
    } else {
        let _ = writeln!(out, "{indent}/// {text}");
    }
}

/// The declarations of one header.
fn section(out: &mut String, header: &str, items: &[Item]) {
    let _ = writeln!(out, "\n// {header}\n");
    for item in items {
        match item {
            Item::Opaque { name, doc: text } => {
                doc(out, "", text, name, header);
                let _ = writeln!(out, "#[repr(C)]\npub struct {name} {{");
                let _ = writeln!(out, "    /// Keeps the type from being made in Rust: it is only reached through a pointer.");
                let _ = writeln!(out, "    _opaque: [u8; 0],\n}}");
            }
            Item::Alias {
                name,
                ty,
                doc: text,
            } => {
                doc(out, "", text, name, header);
                let _ = writeln!(out, "pub type {name} = {ty};");
            }
            Item::Const {
                name,
                ty,
                value,
                doc: text,
            } => {
                doc(out, "", text, name, header);
                let _ = writeln!(out, "pub const {name}: {ty} = {value};");
            }
            Item::Struct {
                name,
                members,
                doc: text,
            } => {
                doc(out, "", text, name, header);
                let _ = writeln!(
                    out,
                    "#[repr(C)]\n#[derive(Clone, Copy, Debug)]\npub struct {name} {{"
                );
                for (member, ty) in members {
                    let _ = writeln!(
                        out,
                        "    /// The member `{member}` of `{name}`.\n    pub {member}: {ty},"
                    );
                }
                let _ = writeln!(out, "}}");
            }
            Item::Function { .. } => {}
        }
    }
    let functions: Vec<&Item> = items
        .iter()
        .filter(|i| matches!(i, Item::Function { .. }))
        .collect();
    if functions.is_empty() {
        return;
    }
    let _ = writeln!(out, "extern \"C\" {{");
    for item in functions {
        let Item::Function {
            name,
            params,
            ret,
            doc: text,
        } = item
        else {
            continue;
        };
        doc(out, "    ", text, name, header);
        let params: Vec<String> = params.iter().map(|(p, ty)| format!("{p}: {ty}")).collect();
        let ret = ret
            .as_ref()
            .map_or_else(String::new, |r| format!(" -> {r}"));
        let _ = writeln!(out, "    pub fn {name}({}){ret};", params.join(", "));
    }
    let _ = writeln!(out, "}}");
}

/// The whole module text.
pub fn module(sections: &[(&str, Vec<Item>)]) -> String {
    let mut body = String::new();
    for (header, items) in sections {
        section(&mut body, header, items);
    }
    let used: Vec<&str> = ["c_char", "c_int", "c_void"]
        .into_iter()
        .filter(|t| body.contains(t))
        .collect();
    let mut out = String::new();
    let names: Vec<&str> = sections.iter().map(|(h, _)| *h).collect();
    let _ = writeln!(
        out,
        "//! The C door of raptor as Rust declarations, written by raptor_door_gen from {}.",
        names.join(", ")
    );
    let _ = writeln!(out, "//! Never edited by hand: the test `the_declarations_equal_the_header` writes them again and compares.");
    let _ = writeln!(out, "//! The names are the headers' own, so each item is found in its header under the same name.");
    let _ = writeln!(
        out,
        "#![allow(non_camel_case_types)] // the C type names of the headers"
    );
    let _ = writeln!(
        out,
        "#![allow(clippy::doc_markdown)] // the docs are the headers' comments, word for word"
    );
    if !used.is_empty() {
        let _ = writeln!(out, "\nuse std::ffi::{{{}}};", used.join(", "));
    }
    out.push_str(&body);
    out
}
