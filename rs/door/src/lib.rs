//! raptor's C door as Rust sees it: the declarations of its headers (`decl`, generated) and the safe forms a Rust caller
//! uses (`safe`). The crate implements nothing and exports no symbol: its functions resolve when the final binary is
//! linked against the libraries that implement them (`raptor_ir`, `raptor_wings`).
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
#![warn(clippy::pedantic)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#[rustfmt::skip]
pub mod decl;
pub mod records;
pub mod safe;
