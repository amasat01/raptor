//! Writes rs/door/src/decl.rs from the door's headers: `cargo run -p raptor_door_gen` from anywhere in the workspace.
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    let mut texts = vec![];
    for header in raptor_door_gen::HEADERS {
        match std::fs::read_to_string(root.join(header)) {
            Ok(text) => texts.push((header.rsplit('/').next().unwrap_or(header), text)),
            Err(e) => {
                eprintln!("raptor_door_gen: {header}: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    let headers: Vec<(&str, &str)> = texts
        .iter()
        .map(|(name, text)| (*name, text.as_str()))
        .collect();
    let written = raptor_door_gen::declarations(&headers).and_then(|text| {
        std::fs::write(root.join(raptor_door_gen::DECLARATIONS), text).map_err(|e| e.to_string())
    });
    match written {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("raptor_door_gen: {e}");
            ExitCode::FAILURE
        }
    }
}
