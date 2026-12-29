//! The unit description schema (docs/schemas/description-v2.schema.json) against a description the lowering emits for a unit that
//! holds planes. Oracle: `tests/data/held_unit_description.json`, the host description of a kernel whose 33 x 33 product is
//! stored and read again (two held planes), recorded from the lowering as it wrote it.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use codec::json::{parse, J};

const SCHEMA: &str = include_str!("../../../docs/schemas/description-v2.schema.json");
const EMITTED: &str = include_str!("data/held_unit_description.json");

/// The schema states every member a description of a unit with held planes has (it allows no other at the top), and
/// `held_slots` as emitted: a non-empty list of distinct slot names that `slots` does not list.
#[test]
fn the_schema_states_every_member_of_a_description_with_held_planes() {
    let (schema, emitted) = (parse(SCHEMA).unwrap(), parse(EMITTED).unwrap());
    assert!(matches!(
        schema.get("additionalProperties"),
        Some(J::Bool(false))
    ));
    let properties = schema.get("properties").unwrap();
    let unstated: Vec<&str> = emitted
        .obj()
        .iter()
        .map(|(member, _)| &**member)
        .filter(|member| properties.get(member).is_none())
        .collect();
    assert_eq!(
        unstated,
        Vec::<&str>::new(),
        "members the schema does not state"
    );
    let rule = properties.get("held_slots").unwrap();
    assert_eq!(rule.get("type").and_then(J::str), Some("array"));
    assert_eq!(
        rule.get("items")
            .and_then(|i| i.get("type"))
            .and_then(J::str),
        Some("string")
    );
    let held = emitted.get("held_slots").unwrap().strs();
    let slots = emitted.get("slots").unwrap().strs();
    assert_eq!(held, ["hd0", "hd1"]);
    assert!(
        held.iter().all(|name| !slots.contains(name)),
        "{held:?} {slots:?}"
    );
}

/// Oracle: the members a host unit's text states, as the lowering writes them: `host_scratch_bytes`, an integer of at least
/// 0, and `local_arrays`, an object of exactly `values` (at least 1) and `bytes` (at least 0), both integers.
#[test]
fn the_schema_states_the_host_scratch_and_the_local_arrays_of_a_host_unit() {
    let schema = parse(SCHEMA).unwrap();
    let properties = schema.get("properties").unwrap();
    let integer_from = |rule: &J, least: i64| {
        assert_eq!(rule.get("type").and_then(J::str), Some("integer"));
        assert_eq!(rule.get("minimum").map(J::int), Some(least));
    };
    integer_from(properties.get("host_scratch_bytes").unwrap(), 0);
    let local = properties.get("local_arrays").unwrap();
    assert_eq!(local.get("type").and_then(J::str), Some("object"));
    assert!(matches!(
        local.get("additionalProperties"),
        Some(J::Bool(false))
    ));
    assert_eq!(local.get("required").unwrap().strs(), ["values", "bytes"]);
    let members = local.get("properties").unwrap();
    integer_from(members.get("values").unwrap(), 1);
    integer_from(members.get("bytes").unwrap(), 0);
}
