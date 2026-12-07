//! What a loader says of a manifest's schema version and execution axis. Oracle: the texts written out below, which a caller
//! (and a user reading a refusal) matches on; the supported version is 3 and the two ABI tags are `aether-abi/1` and `aether-abi/2`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{value, vocabulary};
use rcore::manifest::{check_execution_axis, check_schema_version};
use rcore::pjson::Json;

/// An object of the given string and integer members, in the order written.
fn doc(members: &[(&str, Json)]) -> Json {
    Json::Obj(
        members
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect(),
    )
}

/// A string value.
fn text(s: &str) -> Json {
    Json::Str(s.into())
}

#[test]
fn a_manifest_above_the_supported_version_is_refused_by_version_asking_for_an_upgrade() {
    let newer = doc(&[("schema_version", Json::Int(4))]);
    assert_eq!(
        check_schema_version(&newer, "manifest.json", false).unwrap_err(),
        "ValueError: manifest.json was built for plugin schema v4, but this loader supports v3; upgrade eagle to load it"
    );
}

#[test]
fn the_supported_version_loads_and_a_manifest_without_a_version_is_version_one() {
    let current = doc(&[("schema_version", Json::Int(3))]);
    assert_eq!(check_schema_version(&current, "m", false), Ok(3));
    assert_eq!(check_schema_version(&doc(&[]), "m", false), Ok(1));
}

#[test]
fn the_older_version_key_is_read_only_when_the_legacy_reading_is_asked() {
    let old = doc(&[("version", Json::Int(2))]);
    assert_eq!(check_schema_version(&old, "m", true), Ok(2));
    assert_eq!(check_schema_version(&old, "m", false), Ok(1));
}

#[test]
fn a_version_one_manifest_with_the_version_two_tag_is_refused_naming_the_tag_it_requires() {
    let tagged = doc(&[("aether_abi", text("aether-abi/2"))]);
    assert_eq!(
        check_execution_axis(&tagged, 1, "manifest.json").unwrap_err(),
        "ValueError: manifest.json: schema v1 requires aether_abi='aether-abi/1' when present; got 'aether-abi/2'"
    );
}

#[test]
fn a_version_one_manifest_with_its_own_tag_is_refused_for_carrying_execution_keys() {
    let downgraded = doc(&[
        ("aether_abi", text("aether-abi/1")),
        ("exec_targets", Json::Arr(vec![text("host")])),
        ("exec_access", text("sample_local")),
    ]);
    let refused = check_execution_axis(&downgraded, 1, "manifest.json").unwrap_err();
    assert!(
        refused.contains("schema v1 must not carry execution key(s)")
            && refused.contains("exec_access")
            && refused.contains("exec_targets"),
        "{refused}"
    );
}

#[test]
fn a_version_one_manifest_with_no_tag_and_no_execution_key_passes_the_axis() {
    assert_eq!(check_execution_axis(&doc(&[]), 1, "m"), Ok(()));
}

#[test]
fn a_version_two_manifest_without_its_execution_keys_is_refused_naming_them() {
    let bare = doc(&[("aether_abi", text("aether-abi/2"))]);
    let refused = check_execution_axis(&bare, 2, "manifest.json").unwrap_err();
    assert!(
        refused.contains("schema v2 requires execution key(s)")
            && refused.contains("exec_targets")
            && refused.contains("exec_access"),
        "{refused}"
    );
}

/// The manifest a host build of one kernel publishes, as the front end writes it.
const WRITTEN: &str = include_str!("data/hawk_host_manifest.json");

#[test]
fn the_manifest_a_front_end_writes_passes_the_shape_validator() {
    let document = value(&rcore::json::parse(WRITTEN).unwrap());
    assert_eq!(rcore::manifest::validate(&document, &vocabulary()), Ok(()));
}

#[test]
fn the_same_manifest_with_its_top_level_keys_in_another_order_is_refused() {
    let Json::Obj(mut members) = value(&rcore::json::parse(WRITTEN).unwrap()) else {
        panic!("the manifest is an object");
    };
    members.reverse();
    let refused = rcore::manifest::validate(&Json::Obj(members), &vocabulary()).unwrap_err();
    assert!(refused.contains("order"), "{refused}");
}

// ---- the version-2 execution axis, through the validator a producer and a consumer both call -----------------------------------
// Enumeration, not sampling: one valid manifest per access class and targets combination, every reduction op on its own, and one
// refusal per rule the axis states.

/// The verdict of the validator on a manifest written as text.
fn verdict(text: &str) -> Result<(), String> {
    let document = value(&rcore::json::parse(text).unwrap());
    rcore::manifest::validate(&document, &rcore::manifest::Vocab::default())
}

/// A version-2 manifest with the given execution members after the ABI tag (`exec_targets` and `exec_access` unless replaced).
fn v2(targets: &str, access: &str, extra: &str) -> String {
    format!(
        r#"{{"schema_version": 2, "aether_abi": "aether-abi/2", "exec_targets": {targets}, "exec_access": "{access}"{extra}}}"#
    )
}

/// The refusal text of a manifest, which must be refused.
fn refusal(text: &str) -> String {
    verdict(text).unwrap_err()
}

#[test]
fn every_access_class_with_every_targets_combination_passes_as_version_two() {
    for access in [
        "cross_sample_read",
        "cross_sample_write",
        "mapreduce",
        "sample_local",
    ] {
        for targets in [r#"["device"]"#, r#"["host"]"#, r#"["device", "host"]"#] {
            let extra = if access == "mapreduce" {
                r#", "exec_op": "sum""#
            } else {
                ""
            };
            assert_eq!(
                verdict(&v2(targets, access, extra)),
                Ok(()),
                "{access} {targets}"
            );
        }
    }
}

#[test]
fn every_reduction_op_is_valid_on_its_own() {
    for op in ["land", "max", "sum", "times"] {
        let extra = format!(r#", "exec_op": "{op}""#);
        assert_eq!(
            verdict(&v2(r#"["device"]"#, "mapreduce", &extra)),
            Ok(()),
            "{op}"
        );
    }
}

#[test]
fn a_version_two_manifest_with_plugins_in_the_version_two_key_order_passes() {
    let ordered = r#"{"schema_version": 2, "pattern": "vector", "aether_abi": "aether-abi/2", "exec_targets": ["device"],
        "exec_access": "sample_local", "plugins": []}"#;
    assert_eq!(verdict(ordered), Ok(()));
}

#[test]
fn a_version_two_manifest_with_plugins_before_the_execution_keys_is_refused_for_its_key_order() {
    let misordered = r#"{"schema_version": 2, "pattern": "vector", "aether_abi": "aether-abi/2", "plugins": [],
        "exec_targets": ["device"], "exec_access": "sample_local"}"#;
    assert!(refusal(misordered).contains("key order"));
}

#[test]
fn a_version_one_manifest_with_plugins_and_a_manifest_without_a_version_still_load() {
    let v1 = r#"{"schema_version": 1, "pattern": "vector", "aether_abi": "aether-abi/1", "plugins": []}"#;
    assert_eq!(verdict(v1), Ok(()));
    assert_eq!(verdict(r#"{"pattern": "pure"}"#), Ok(()));
}

#[test]
fn a_version_two_manifest_without_targets_or_without_an_access_class_is_refused_naming_the_key() {
    let no_targets =
        r#"{"schema_version": 2, "aether_abi": "aether-abi/2", "exec_access": "sample_local"}"#;
    assert!(refusal(no_targets).contains("exec_targets"));
    let no_access =
        r#"{"schema_version": 2, "aether_abi": "aether-abi/2", "exec_targets": ["device"]}"#;
    assert!(refusal(no_access).contains("exec_access"));
}

#[test]
fn an_unknown_a_duplicate_and_an_empty_target_list_are_each_refused() {
    for targets in [r#"["device", "cloud"]"#, r#"["device", "device"]"#, "[]"] {
        assert!(
            refusal(&v2(targets, "sample_local", "")).contains("exec_targets"),
            "{targets}"
        );
    }
}

#[test]
fn an_unknown_access_class_is_refused_naming_the_key() {
    assert!(refusal(&v2(r#"["device"]"#, "bogus", "")).contains("exec_access"));
}

#[test]
fn a_map_reduce_without_an_op_and_an_op_without_a_map_reduce_are_each_refused() {
    assert!(refusal(&v2(r#"["device"]"#, "mapreduce", "")).contains("exec_op"));
    assert!(refusal(&v2(
        r#"["device"]"#,
        "sample_local",
        r#", "exec_op": "sum""#
    ))
    .contains("exec_op"));
}

#[test]
fn an_unknown_reduction_op_is_refused_naming_the_key() {
    assert!(
        refusal(&v2(r#"["device"]"#, "mapreduce", r#", "exec_op": "bogus""#)).contains("exec_op")
    );
}

#[test]
fn a_version_two_manifest_with_the_version_one_tag_is_refused_naming_the_tag() {
    let tagged = r#"{"schema_version": 2, "aether_abi": "aether-abi/1", "exec_targets": ["device"], "exec_access": "sample_local"}"#;
    assert!(refusal(tagged).contains("aether_abi"));
}

#[test]
fn a_version_one_manifest_with_an_execution_key_or_the_version_two_tag_is_refused() {
    let key = r#"{"schema_version": 1, "aether_abi": "aether-abi/1", "exec_targets": ["device"]}"#;
    assert!(refusal(key).contains("exec_targets"));
    let tag = r#"{"schema_version": 1, "aether_abi": "aether-abi/2"}"#;
    assert!(refusal(tag).contains("aether_abi"));
}

#[test]
fn a_schema_version_past_the_supported_ceiling_is_refused_naming_it() {
    assert!(refusal(r#"{"schema_version": 4}"#).contains("v4"));
}
