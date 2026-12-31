//! Writes the Rust declarations of raptor's C door from its headers. A header may hold opaque struct typedefs, typedefs
//! of fixed-width integers, structs of such members and arrays of them, anonymous enums of integer constants, integer
//! `#define`s, pointers and prototypes; any other form is refused by name, never skipped. Two preprocessor forms are not
//! declarations and are passed over: the include guard and the `__cplusplus` linkage block. A configuration section (a
//! `#ifndef X` that gives `X` a default, an `#if` chain, a define that reads such an `X`) depends on how a C unit is
//! compiled, so it has no Rust declaration.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
#![warn(clippy::pedantic)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
mod lex;
mod parse;
mod write;

/// The headers of the door, relative to the workspace root, in the order their declarations are written.
pub const HEADERS: [&str; 6] = [
    "rs/ir/include/raptor_ir.h",
    "rs/ir/include/raptor_ir_front.h",
    "rs/ir/include/raptor_ir_query.h",
    "rs/wings/include/raptor_wings.h",
    "rs/wings/include/raptor_wings_front.h",
    "rs/core/include/raptor_integers.h",
];

/// The file the declarations are written to, relative to the workspace root.
pub const DECLARATIONS: &str = "rs/door/src/decl.rs";

/// The text of the declarations module for the headers, each given as (file name, text), in order.
///
/// # Errors
/// The header and the form of the first statement or directive that is not one of the forms above, by name.
pub fn declarations(headers: &[(&str, &str)]) -> Result<String, String> {
    let mut known = parse::Known::default();
    let mut sections = vec![];
    for (name, text) in headers {
        let tokens = lex::tokens(text).map_err(|e| format!("{name}: {e}"))?;
        let items = parse::items(&tokens, &mut known).map_err(|e| format!("{name}: {e}"))?;
        sections.push((*name, items));
    }
    Ok(write::module(&sections))
}
