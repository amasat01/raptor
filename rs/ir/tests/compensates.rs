//! Which updates commit through a companion plane (`compensates`): an add under the compensated summation and no other node.
//! Reference: the update declaration of the core manifest, whose fields `op`, `summation` and `order` the table below spells out,
//! with the accumulation contract each row stands for in the first column.
use raptor_ir::record::Ctx;

/// A context holding a real leaf (handle 0) and an integer leaf (handle 1), for the updates to commit.
fn context() -> Ctx {
    let mut c = Ctx::new().unwrap();
    for (dtype, name, wire) in [("f64", "x", 0), ("i64", "w", 1)] {
        let fields = format!(
            "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {wire}), ('sorted', False))"
        );
        c.make("Leaf", dtype, &[], None, &[], &fields).unwrap();
    }
    c
}

/// The `Update` over the leaf `leaf` with the given `op`, `summation` and `order`, or the refusal text.
fn update(
    c: &mut Ctx,
    leaf: u32,
    (op, summation, order): (&str, &str, &str),
) -> Result<u32, String> {
    let dtype = if leaf == 0 { "f64" } else { "i64" };
    let fields = format!(
        "(('name', 'o'), ('op', '{op}'), ('summation', '{summation}'), ('order', '{order}'), ('reduced', None))"
    );
    c.make("Update", dtype, &[], None, &[leaf], &fields)
        .map_err(|f| format!("{f:?}"))
}

/// (contract, leaf, (op, summation, order), whether the update commits through a companion plane)
type Row = (
    &'static str,
    u32,
    (&'static str, &'static str, &'static str),
    bool,
);
const TABLE: [Row; 8] = [
    ("auto", 0, ("add", "auto", "any"), false),
    ("plain", 0, ("add", "plain", "any"), false),
    ("compensated", 0, ("add", "compensated", "any"), true),
    (
        "keyed and compensated",
        0,
        ("add", "compensated", "any"),
        true,
    ),
    ("ordered", 0, ("add", "auto", "sample"), false),
    (
        "compensated in sample order",
        0,
        ("add", "compensated", "sample"),
        true,
    ),
    ("bit-or", 1, ("or", "auto", "any"), false),
    ("a store", 0, ("store", "auto", "any"), false),
];

#[test]
fn only_an_add_under_the_compensated_summation_compensates() {
    let mut c = context();
    for (contract, leaf, fields, want) in TABLE {
        let node = update(&mut c, leaf, fields).unwrap();
        assert_eq!(c.compensates(node).unwrap(), want, "{contract}");
    }
}

#[test]
fn a_node_that_is_not_an_update_never_compensates() {
    let mut c = context();
    let assign = c
        .new_node("Assign", "(('name', 'y'), ('value', #0))", &[0])
        .unwrap();
    for node in [0, assign] {
        assert!(!c.compensates(node).unwrap(), "node {node}");
    }
}

#[test]
fn a_summation_the_declaration_does_not_list_or_that_is_not_an_add_is_refused_before_the_question()
{
    let mut c = context();
    let unknown = update(&mut c, 0, ("add", "kahan", "any")).unwrap_err();
    assert!(
        unknown.contains("summation 'kahan' is not one of"),
        "{unknown}"
    );
    let not_an_add = update(&mut c, 0, ("store", "compensated", "any")).unwrap_err();
    assert!(
        not_an_add.contains("a summation applies to an add"),
        "{not_an_add}"
    );
}
