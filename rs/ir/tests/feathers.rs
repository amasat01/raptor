//! The feather question `has_feather`: which declared feathers a node's kind states, itself or through the kind it refines.
//! Reference: the closed feather list `KIND_FEATHERS` of the core manifest and the kind rows that state them, written out below
//! as a truth table (one row per node, one column per feather).
use raptor_ir::record::Ctx;

/// Every declared feather, in the order of the truth table's columns.
const FEATHERS: [&str; 9] = [
    "elementwise_sink",
    "reads_by_element",
    "fresh_read",
    "static_index",
    "commits_value",
    "reduces_samples",
    "evaluates_all_branches",
    "splits_by_branch",
    "counts_branch_mix",
];

/// One node of the table: what it is, and the feathers its kind has (every other feather in `FEATHERS` must answer false).
struct Row {
    node: u32,
    what: &'static str,
    has: &'static [&'static str],
}

/// The class name a declared kind `demo.<name>` gets: the wing and the name in capitals, joined.
fn class_of(kind: &str) -> String {
    kind.split(['.', '_'])
        .map(|w| w[..1].to_uppercase() + &w[1..])
        .collect()
}

/// A manifest of the wing `demo` with one kind per feather that states exactly that feather, a kind that states none, a kind
/// that refines the first one without stating anything, and a sink kind that refines the assign and states `commits_value`.
fn manifest() -> String {
    let mut kinds: Vec<String> = FEATHERS
        .iter()
        .map(|f| {
            format!(
                r#"{{"name":"demo.{f}","family":"expr","operands":{{"min":1,"max":1}},"result":["same_as",0],"feathers":["{f}"]}}"#
            )
        })
        .collect();
    let plain = r#"{"name":"demo.plain","family":"expr","operands":{"min":1,"max":1},"result":["same_as",0]}"#;
    let child = r#"{"name":"demo.child","family":"expr","refines":"demo.fresh_read"}"#;
    let sink = r#"{"name":"demo.promoted","family":"sink","refines":"assign","operands":{"min":1,"max":1},"result":["carried"],"feathers":["commits_value"]}"#;
    kinds.extend([plain.into(), child.into(), sink.into()]);
    format!(
        r#"{{"name":"demo","contract":2,"kinds":[{}]}}"#,
        kinds.join(",")
    )
}

/// A context holding the demo kinds and one node of every class the table names.
fn build() -> (Ctx, Vec<Row>) {
    let mut c = Ctx::new().unwrap();
    c.declare_dialect(&manifest(), "()").unwrap();
    let leaf_fields = "(('kind', 'uniform'), ('role', 'uniform'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let x = c.make("Leaf", "f64", &[], None, &[], leaf_fields).unwrap();
    let k = c
        .make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
        .unwrap();
    let op = c
        .make_op("neg", &[x], &raptor_ir::value::Val::None)
        .unwrap();
    let assign = c
        .new_node("Assign", "(('name', 'y'), ('value', #0))", &[op])
        .unwrap();
    let reduce = c
        .new_node("ReduceSamples", "(('op', 'sum'), ('value', #0))", &[op])
        .unwrap();
    let sample_sum = c
        .new_node(
            "SampleSum",
            "(('name', 's'), ('op', 'sum'), ('cell', 's'), ('columns', 1), ('value', #0))",
            &[op],
        )
        .unwrap();
    let mut rows = vec![
        Row {
            node: x,
            what: "Leaf",
            has: &[],
        },
        Row {
            node: k,
            what: "Const",
            has: &[],
        },
        Row {
            node: op,
            what: "Op",
            has: &[],
        },
        Row {
            node: assign,
            what: "Assign",
            has: &[],
        },
        // the core kinds that state a feather themselves
        Row {
            node: reduce,
            what: "ReduceSamples",
            has: &["reduces_samples"],
        },
        Row {
            node: sample_sum,
            what: "SampleSum",
            has: &["reduces_samples"],
        },
    ];
    let mut declared = |name: &str, base: u32, has: &'static [&'static str], what: &'static str| {
        let node = c
            .make(&class_of(name), "f64", &[], None, &[base], "()")
            .unwrap();
        rows.push(Row { node, what, has });
    };
    declared(
        "demo.elementwise_sink",
        op,
        &["elementwise_sink"],
        "demo.elementwise_sink",
    );
    declared(
        "demo.reads_by_element",
        op,
        &["reads_by_element"],
        "demo.reads_by_element",
    );
    declared("demo.fresh_read", op, &["fresh_read"], "demo.fresh_read");
    declared(
        "demo.static_index",
        op,
        &["static_index"],
        "demo.static_index",
    );
    declared(
        "demo.commits_value",
        op,
        &["commits_value"],
        "demo.commits_value",
    );
    declared(
        "demo.reduces_samples",
        op,
        &["reduces_samples"],
        "demo.reduces_samples",
    );
    declared(
        "demo.evaluates_all_branches",
        op,
        &["evaluates_all_branches"],
        "demo.evaluates_all_branches",
    );
    declared(
        "demo.splits_by_branch",
        op,
        &["splits_by_branch"],
        "demo.splits_by_branch",
    );
    declared(
        "demo.counts_branch_mix",
        op,
        &["counts_branch_mix"],
        "demo.counts_branch_mix",
    );
    declared("demo.plain", op, &[], "demo.plain (states none)");
    // a refining kind has the feathers of the kind it refines
    declared(
        "demo.child",
        op,
        &["fresh_read"],
        "demo.child (refines demo.fresh_read)",
    );
    let promoted = c
        .make("DemoPromoted", "f64", &[], None, &[op], "(('name', 'z'),)")
        .unwrap();
    rows.push(Row {
        node: promoted,
        what: "demo.promoted (refines Assign)",
        has: &["commits_value"],
    });
    (c, rows)
}

#[test]
fn every_node_answers_true_for_exactly_the_feathers_of_its_row() {
    let (c, rows) = build();
    for row in &rows {
        for feather in FEATHERS {
            assert_eq!(
                c.has_feather(row.node, feather).unwrap(),
                row.has.contains(&feather),
                "{} / {feather}",
                row.what
            );
        }
    }
}

#[test]
fn the_table_names_every_feather_the_manifest_declares_and_every_core_kind_that_states_one() {
    let declared: Vec<&str> = rcore::CONSTS
        .iter()
        .find(|c| c.0 == "KIND_FEATHERS")
        .unwrap()
        .1
        .iter()
        .map(|line| line.split(':').next().unwrap())
        .collect();
    assert_eq!(
        declared, FEATHERS,
        "a feather added to the manifest needs a column"
    );
    let stating: Vec<&str> = rcore::CLASSES
        .iter()
        .filter(|class| !class.feathers.is_empty())
        .map(|class| class.name)
        .collect();
    assert_eq!(
        stating,
        ["ReduceSamples", "SampleSum"],
        "a core kind that states a feather needs a row"
    );
}

#[test]
fn a_feather_the_manifest_does_not_declare_is_refused_by_name() {
    let (c, rows) = build();
    let why = c.has_feather(rows[0].node, "nope").unwrap_err();
    assert_eq!(format!("{why:?}"), "Refused(\"unknown feather 'nope'\")");
}
