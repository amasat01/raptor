//! The goldens and the sidecar fields: every file under `goldens/` passes the manifest validator, the sidecars a front end writes
//! for each launch and team feature are valid, and each malformed field is refused by name. Oracle: the example sidecars of
//! `goldens/` (a front end's real output) and, for each refusal, the word the message must name.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
mod common;
use common::{value, vocabulary};
use rcore::pjson::Json;
use std::path::{Path, PathBuf};

/// The root of the goldens.
fn goldens() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../goldens")
}

/// Every `.json` file under `dir`, sorted.
fn json_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = vec![];
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            out.extend(json_files(&path));
        } else if path.extension().is_some_and(|e| e == "json") {
            out.push(path);
        }
    }
    out.sort();
    out
}

/// A golden by its file name under `goldens/`, as the validator's value.
fn load(path: &Path) -> Json {
    value(&rcore::json::parse(&std::fs::read_to_string(path).unwrap()).unwrap())
}

/// The sidecar a front end writes for one feature: `goldens/hawk_<name>.sidecar.json`.
fn sidecar(name: &str) -> Json {
    load(&goldens().join(format!("hawk_{name}.sidecar.json")))
}

fn verdict(doc: &Json) -> Result<(), String> {
    rcore::manifest::validate(doc, &vocabulary())
}

/// What to do at the end of a path.
enum Edit {
    Set(Json),
    Drop,
}

/// Applies `edit` at `path` (object keys, or list positions written as numbers, joined by dots).
fn edit(node: &mut Json, path: &str, how: Edit) {
    let (head, rest) = path.split_once('.').map_or((path, ""), |(h, r)| (h, r));
    if rest.is_empty() {
        match (node, how) {
            (Json::Obj(members), Edit::Set(v)) => match members.iter_mut().find(|(k, _)| k == head)
            {
                Some(slot) => slot.1 = v,
                None => members.push((head.to_string(), v)),
            },
            (Json::Obj(members), Edit::Drop) => members.retain(|(k, _)| k != head),
            _ => panic!("edit path {path} ends inside a list"),
        }
        return;
    }
    let child = match node {
        Json::Obj(members) => &mut members.iter_mut().find(|(k, _)| k == head).unwrap().1,
        Json::Arr(items) => &mut items[head.parse::<usize>().unwrap()],
        _ => panic!("edit path {path} enters a scalar"),
    };
    edit(child, rest, how);
}

fn int(n: i128) -> Json {
    Json::Int(n)
}

fn text(s: &str) -> Json {
    Json::Str(s.into())
}

#[test]
fn at_least_three_goldens_exist() {
    assert!(json_files(&goldens()).len() >= 3);
}

#[test]
fn every_golden_passes_the_manifest_validator() {
    for path in json_files(&goldens()) {
        assert_eq!(verdict(&load(&path)), Ok(()), "{}", path.display());
    }
}

#[test]
fn the_sidecar_of_each_launch_and_team_feature_is_among_the_goldens_and_valid() {
    for name in [
        "flat",
        "grid",
        "box",
        "team_lu",
        "team_gram",
        "scatter_ordered",
        "index_prefix",
        "index_map64",
    ] {
        assert_eq!(verdict(&sidecar(name)), Ok(()), "{name}");
    }
}

#[test]
fn the_goldens_carry_the_fields_they_exist_to_show() {
    let get = |doc: &Json, path: &str| {
        path.split('.')
            .try_fold(doc, |n, k| match n {
                Json::Arr(items) => items.get(k.parse::<usize>().ok()?),
                other => other.get(k),
            })
            .cloned()
    };
    // The words a source may take are a backend's; the declaration only promises a word is stated.
    assert!(
        matches!(get(&sidecar("team_lu"), "launch.local_source"), Some(Json::Str(s)) if !s.is_empty())
    );
    assert_eq!(
        get(&sidecar("team_gram"), "stages.1.team.grid"),
        Some(text("keys"))
    );
    assert_eq!(
        get(&sidecar("scatter_ordered"), "team_planes.tms_acc_m.once"),
        Some(Json::Bool(true))
    );
    assert_eq!(
        get(&sidecar("index_prefix"), "launch.index_set.prefix"),
        Some(Json::Bool(true))
    );
    assert_eq!(
        get(&sidecar("index_map64"), "launch.index_set.width"),
        Some(int(64))
    );
}

#[test]
fn each_malformed_field_is_refused_naming_the_word_that_locates_it() {
    let keyed = |g: &str| {
        Json::Obj(vec![(
            g.to_string(),
            Json::Obj(vec![
                ("width".into(), int(4)),
                ("axes".into(), Json::Arr(vec![Json::Arr(vec![text("a")])])),
            ]),
        )])
    };
    let cases: Vec<(&str, &str, Edit, &str)> = vec![
        ("box", "launch.box.stride", Edit::Drop, "box"),
        ("box", "launch.box.T", Edit::Set(int(1)), "box"),
        ("box", "launch.box.axis", Edit::Set(int(-1)), "box"),
        ("box", "launch.box.stride", Edit::Set(int(0)), "box"),
        ("box", "launch.box.T", Edit::Set(text("8")), "box"),
        ("box", "launch.box.block", Edit::Set(int(4)), "box"),
        (
            "index_map64",
            "launch.index_set.width",
            Edit::Set(int(16)),
            "index_set",
        ),
        (
            "index_map64",
            "launch.index_set.stride",
            Edit::Set(int(1)),
            "index_set",
        ),
        (
            "index_prefix",
            "launch.index_set.prefix",
            Edit::Set(int(1)),
            "index_set",
        ),
        (
            "index_prefix",
            "launch.index_set.count",
            Edit::Drop,
            "index_set",
        ),
        (
            "index_prefix",
            "launch.index_set.width",
            Edit::Set(int(64)),
            "index_set",
        ),
        (
            "index_map64",
            "launch.index_set.count",
            Edit::Set(text("n")),
            "index_set",
        ),
        (
            "team_lu",
            "launch.local_bytes",
            Edit::Set(int(-1)),
            "local_bytes",
        ),
        (
            "team_lu",
            "launch.local_bytes",
            Edit::Set(text("0")),
            "local_bytes",
        ),
        (
            "team_lu",
            "launch.local_source",
            Edit::Set(text("nvcc")),
            "local_source",
        ),
        (
            "team_lu",
            "launch.local_limit",
            Edit::Set(int(0)),
            "local_limit",
        ),
        ("team_lu", "launch.local_limit", Edit::Drop, "local_bytes"),
        (
            "team_lu",
            "stages.1.team.threads",
            Edit::Set(int(0)),
            "threads",
        ),
        (
            "team_lu",
            "stages.1.team.threads",
            Edit::Drop,
            "stages[1].team",
        ),
        (
            "team_lu",
            "stages.1.team.width",
            Edit::Set(int(4)),
            "stages[1].team",
        ),
        (
            "team_gram",
            "stages.1.team.grid",
            Edit::Set(text("rows")),
            "grid",
        ),
        ("team_gram", "stages.1.team.keyed", Edit::Drop, "keyed"),
        (
            "team_gram",
            "stages.1.team.keyed.payload",
            Edit::Set(Json::Arr(vec![int(0)])),
            "payload",
        ),
        (
            "team_gram",
            "stages.1.team.keyed.rank",
            Edit::Set(int(2)),
            "keyed",
        ),
        (
            "scatter_ordered",
            "stages.2.team.status",
            Edit::Drop,
            "status",
        ),
        (
            "scatter_ordered",
            "stages.1.team.status",
            Edit::Set(text("m")),
            "stages[1].team",
        ),
        (
            "team_lu",
            "stages.1.team.of",
            Edit::Set(text("acc")),
            "stages[1].team",
        ),
        (
            "team_lu",
            "team_planes.tm0_a.dtype",
            Edit::Set(text("float")),
            "dtype",
        ),
        (
            "team_lu",
            "team_planes.tm0_a.per_lane",
            Edit::Set(int(0)),
            "per_lane",
        ),
        (
            "team_lu",
            "team_planes.tm0_a.unit",
            Edit::Set(text("lane")),
            "tm0_a",
        ),
        (
            "scatter_ordered",
            "team_planes.tms_acc_k.fill",
            Edit::Set(Json::Float(0.5)),
            "fill",
        ),
        (
            "scatter_ordered",
            "team_planes.tms_acc_m.once",
            Edit::Set(Json::Bool(false)),
            "once",
        ),
        (
            "scatter_ordered",
            "team_planes.tms_acc_m.per_target",
            Edit::Set(text("acc")),
            "tms_acc_m",
        ),
        (
            "scatter_ordered",
            "team_planes.tms_acc_p.keys",
            Edit::Set(Json::Obj(vec![
                ("width".into(), int(0)),
                ("axes".into(), Json::Arr(vec![])),
            ])),
            "tms_acc_p",
        ),
        ("team_gram", "keyed", Edit::Set(keyed("g")), "keyed"),
        (
            "box",
            "index_planes",
            Edit::Set(Json::Arr(vec![])),
            "index_planes",
        ),
        (
            "box",
            "index_planes",
            Edit::Set(Json::Arr(vec![text("x"), text("x")])),
            "index_planes",
        ),
    ];
    for (golden, path, how, word) in cases {
        let mut doc = sidecar(golden);
        edit(&mut doc, path, how);
        let refused = verdict(&doc).expect_err(&format!("{golden} {path} was accepted"));
        assert!(refused.contains(word), "{golden} {path}: {refused}");
    }
}

#[test]
fn a_keys_sized_plane_and_a_keyed_block_are_valid_and_an_older_keyed_entry_has_no_payload() {
    let mut doc = sidecar("team_gram");
    let keyed = Json::Obj(vec![
        ("width".into(), int(576)),
        (
            "axes".into(),
            Json::Arr(vec![Json::Arr(vec![text("key"), Json::Null])]),
        ),
        ("payload".into(), Json::Arr(vec![int(24), int(24)])),
    ]);
    edit(
        &mut doc,
        "team_planes.tmb0_u.keys",
        Edit::Set(keyed.clone()),
    );
    let older = Json::Obj(vec![
        ("width".into(), int(3)),
        ("axes".into(), Json::Arr(vec![])),
    ]);
    edit(
        &mut doc,
        "keyed",
        Edit::Set(Json::Obj(vec![
            ("tmb0_g".into(), keyed),
            ("old".into(), older),
        ])),
    );
    assert_eq!(verdict(&doc), Ok(()));
}

#[test]
fn the_index_planes_name_declared_planes_and_an_undeclared_one_is_refused() {
    let mut doc = sidecar("box");
    let Some(Json::Arr(spec)) = doc.get("arg_spec").cloned() else {
        panic!("a sidecar lists its arguments")
    };
    let Json::Arr(first) = &spec[0] else {
        panic!("an argument is a pair")
    };
    edit(
        &mut doc,
        "index_planes",
        Edit::Set(Json::Arr(vec![first[1].clone()])),
    );
    assert_eq!(verdict(&doc), Ok(()));
    edit(
        &mut doc,
        "index_planes",
        Edit::Set(Json::Arr(vec![text("not_a_plane")])),
    );
    assert!(verdict(&doc).unwrap_err().contains("index_planes names"));
}

#[test]
fn the_version_three_sidecar_refuses_each_execution_axis_fault() {
    for (path, how) in [
        ("schema_version", Edit::Set(int(4))),
        ("aether_abi", Edit::Set(text("aether-abi/1"))),
        ("exec_access", Edit::Set(text("mapreduce"))),
        ("exec_op", Edit::Set(text("sum"))),
        ("exec_targets", Edit::Set(Json::Arr(vec![]))),
        (
            "exec_targets",
            Edit::Set(Json::Arr(vec![text("host"), text("host")])),
        ),
    ] {
        let mut doc = sidecar("flat");
        edit(&mut doc, path, how);
        assert!(verdict(&doc).is_err(), "{path}");
    }
}

#[test]
fn a_version_one_sidecar_must_not_carry_the_execution_axis() {
    let mut doc = load(&goldens().join("vector/gravity.json"));
    edit(&mut doc, "exec_access", Edit::Set(text("sample_local")));
    assert!(verdict(&doc).is_err());
}

#[test]
fn a_lane_space_is_valid_in_its_forms_and_each_malformed_one_is_refused_naming_it() {
    let axis = |label: Json, extent: Json| {
        Json::Obj(vec![("label".into(), label), ("extent".into(), extent)])
    };
    let space = |axes: Vec<Json>, group: i128| {
        Json::Obj(vec![
            ("axes".into(), Json::Arr(axes)),
            ("group".into(), int(group)),
        ])
    };
    let with = |s: Json| {
        let mut d = load(&goldens().join("vector/gravity.json"));
        edit(
            &mut d,
            "launch",
            Edit::Set(Json::Obj(vec![("lane_space".into(), s)])),
        );
        d
    };
    let valid = [
        space(
            vec![
                axis(Json::Null, Json::Null),
                axis(text("channel"), int(64)),
                axis(text("sample"), int(32)),
            ],
            32,
        ),
        space(vec![axis(text("x"), int(8))], 1),
        space(vec![axis(Json::Null, int(8)), axis(Json::Null, int(2))], 2),
    ];
    for s in valid {
        assert_eq!(verdict(&with(s.clone())), Ok(()), "{s:?}");
    }
    let base = || {
        vec![
            axis(Json::Null, Json::Null),
            axis(text("channel"), int(64)),
            axis(text("sample"), int(32)),
        ]
    };
    let mut extra_key = space(base(), 32);
    edit(&mut extra_key, "stride", Edit::Set(int(1)));
    let mut extra_axis_key = space(vec![axis(text("a"), int(4))], 1);
    edit(&mut extra_axis_key, "axes.0.role", Edit::Set(text("x")));
    let bad = [
        ("extra key", extra_key),
        ("extra axis key", extra_axis_key),
        ("group zero", space(base(), 0)),
        (
            "null extent not first",
            space(
                vec![axis(text("a"), int(4)), axis(text("b"), Json::Null)],
                1,
            ),
        ),
        (
            "duplicate label",
            space(vec![axis(text("a"), int(4)), axis(text("a"), int(2))], 1),
        ),
        (
            "axes not a list",
            Json::Obj(vec![
                ("axes".into(), axis(text("a"), int(4))),
                ("group".into(), int(1)),
            ]),
        ),
    ];
    for (what, s) in bad {
        let refused = verdict(&with(s)).expect_err(what);
        assert!(refused.contains("launch.lane_space"), "{what}: {refused}");
    }
}
