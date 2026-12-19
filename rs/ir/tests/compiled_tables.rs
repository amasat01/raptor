//! The tables a context reads are compiled into the library from the manifest; each one equals what reading core.json gives.
//! Reference: the manifest text itself, parsed here by the codec's reader.
use codec::json::{self, J};

/// The manifest as the codec reads it.
fn manifest() -> J {
    json::parse(rcore::MANIFEST).expect("core.json parses")
}

/// The compiled rule tables are the manifest's `rules` section, member for member and in the written order.
#[test]
fn the_compiled_rule_tables_are_the_rules_section_of_the_manifest() {
    let written = manifest();
    let rules = written.get("rules").expect("core.json has a rules section");
    assert!(!rules.obj().is_empty(), "the rules section has tables");
    assert_eq!(&rcore::RULE_TABLES, rules);
    assert!(std::ptr::eq(
        raptor_ir::Ctx::new().unwrap().tables.rules,
        &rcore::RULE_TABLES
    ));
}

/// The compiled named checks are the manifest's `checks`, in its order, each with its parameters and one statement per step.
#[test]
fn the_compiled_checks_are_the_checks_of_the_manifest() {
    let written = manifest();
    let checks = written.get("checks").expect("core.json has checks").obj();
    assert_eq!(rcore::checks::CHECKS.len(), checks.len());
    for ((name, prog), (key, row)) in rcore::checks::CHECKS.iter().zip(checks) {
        assert_eq!(*name, &**key);
        let params = row.get("params").map(J::strs).unwrap_or_default();
        assert_eq!(
            prog.pnames,
            params.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert_eq!(
            prog.steps.len(),
            row.get("steps").map_or(0, |s| s.arr().len())
        );
    }
    assert_eq!(
        rcore::checks::CHECKS[rcore::checks::NODE_BASE].0,
        "node_base"
    );
}

/// Every kind with a constructor has its compiled program, found by its class name: the slots it assigns after the type and the
/// operands, one output and one statement per written one, and one source per `from` entry.
#[test]
fn every_constructor_of_the_manifest_has_its_compiled_program() {
    let written = manifest();
    let kinds = written.get("kinds").expect("core.json has kinds").arr();
    let mut with_ctor = 0;
    for kind in kinds {
        let Some(ctor) = kind.get("ctor") else {
            continue;
        };
        with_ctor += 1;
        let class = kind
            .get("class")
            .and_then(J::str)
            .expect("a kind has a class");
        let prog =
            rcore::checks::ctor_of(class).unwrap_or_else(|| panic!("no program for {class}"));
        let mut slots = vec!["ttype".to_string(), "operands".to_string()];
        slots.extend(kind.get("assigns").map(J::strs).unwrap_or_default());
        assert_eq!(
            prog.slots,
            slots.iter().map(String::as_str).collect::<Vec<_>>(),
            "{class}"
        );
        assert_eq!(
            prog.out.len(),
            ctor.get("out").map_or(0, |o| o.arr().len()),
            "{class}"
        );
        assert_eq!(
            prog.steps.len(),
            ctor.get("steps").map_or(0, |s| s.arr().len()),
            "{class}"
        );
        assert_eq!(
            prog.from.len(),
            kind.get("from").map_or(0, |f| f.arr().len()),
            "{class}"
        );
    }
    assert_eq!(rcore::checks::CTORS.len(), with_ctor);
    assert!(rcore::checks::ctor_of("NoSuchClass").is_none());
}
