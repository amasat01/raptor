//! Utilities with no fact of the IR or of a unit: a JSON reader and the SHA-256 hash. Reaching them reaches no contract, so
//! every piece that reads JSON text or hashes bytes depends on this crate alone.
#![warn(missing_docs)]
#![warn(clippy::missing_docs_in_private_items)]
#![warn(clippy::pedantic)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
pub mod json;
pub mod sha256;
