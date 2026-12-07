//! Helpers the manifest tests share: a parsed document as the validator's value, and the vocabulary the device wing states.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)] // each test file uses a part of this
use rcore::pjson::Json;

/// A parsed document as the validator's value: numbers that are whole are integers, as a manifest writes them.
pub fn value(j: &rcore::json::J) -> Json {
    use rcore::json::J;
    match j {
        J::Null => Json::Null,
        J::Bool(b) => Json::Bool(*b),
        #[allow(clippy::cast_possible_truncation, clippy::float_cmp)]
        J::Num(n) if n.fract() == 0.0 => Json::Int(*n as i128),
        J::Num(n) => Json::Float(*n),
        J::Str(s) => Json::Str(s.clone()),
        J::Arr(items) => Json::Arr(items.iter().map(value).collect()),
        J::Obj(members) => Json::Obj(members.iter().map(|(k, v)| (k.clone(), value(v))).collect()),
    }
}

/// The vocabulary the device wing's manifest states, which the validator checks a document against.
pub fn vocabulary() -> rcore::manifest::Vocab {
    let wing = rcore::json::parse(include_str!("../../../wings/manifests/simt.json")).unwrap();
    rcore::manifest::Vocab::from_json(&value(wing.get("vocabulary").unwrap())).unwrap()
}
