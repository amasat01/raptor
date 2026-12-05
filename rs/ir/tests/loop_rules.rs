//! Loop classification and the nesting refusal: `add_terms`, `is_accumulator`, `loop_addends` and `refuse_nesting`.
//! Reference: the doc comments of `looprules.rs`, applied by hand in the tables. An accumulator has, for every carry, a next
//! value that is an `add` chain holding that carry exactly once as a bare term, read nowhere else; every other loop is a
//! recurrence. A nested loop that leaves early, commits a sink or runs a recorded trip count cannot be differentiated.
use raptor_ir::build::LoopParts;
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// A plane leaf of dtype `f64` (or `i32`) named `name`.
fn leaf(c: &mut Ctx, dtype: &str, name: &str) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", dtype, &[], None, &[], &fields).unwrap()
}

/// The operation `kind` over `ops`.
fn op(c: &mut Ctx, kind: &str, ops: &[u32]) -> u32 {
    c.make_op(kind, ops, &Val::None).unwrap()
}

/// The index of a loop at nesting depth `depth`, named `name`.
fn index(c: &mut Ctx, depth: i64, name: &str) -> u32 {
    let fields = format!("(('depth', {depth}), ('name', '{name}'), ('bounds', None))");
    c.make("LoopIndex", "i32", &[], None, &[], &fields).unwrap()
}

/// A carried placeholder at nesting depth `depth`, in slot `slot`.
fn carry(c: &mut Ctx, depth: i64, slot: i64) -> u32 {
    let fields = format!("(('depth', {depth}), ('slot', {slot}), ('name', 'c{slot}'))");
    c.make("LoopCarry", "f64", &[], None, &[], &fields).unwrap()
}

/// What a loop has besides its carries: a break, a recorded trip count, sinks committed each trip.
#[derive(Default)]
struct Extras {
    exit: Option<(u32, u32)>,
    count: Option<u32>,
    sinks: Vec<u32>,
}

/// The loop over `index` with the carries `carries`, each starting at `init`, taking the next values `nexts`.
fn make_loop(
    c: &mut Ctx,
    index: u32,
    carries: &[u32],
    nexts: &[u32],
    init: u32,
    extras: &Extras,
) -> u32 {
    let inits = vec![init; carries.len()];
    let values: Vec<u32> = extras.exit.map(|(_, v)| v).into_iter().collect();
    let parts = LoopParts {
        index,
        carries,
        inits: &inits,
        nexts,
        range: (0, 4, 1),
        body_sinks: &extras.sinks,
        exit_cond: extras.exit.map(|(cond, _)| cond),
        exit_values: &values,
        count: extras.count,
        count_tail: false,
        dynamic: None,
    };
    c.build_loop(&parts).unwrap()
}

/// A one-carry loop `c = next(c)` over a free value `x`, where `next` builds the next value from the carry and `x`.
fn one_carry(c: &mut Ctx, x: u32, next: impl FnOnce(&mut Ctx, u32, u32) -> u32) -> u32 {
    let (i, carry) = (index(c, 0, "i"), carry(c, 0, 0));
    let n = next(c, carry, x);
    make_loop(c, i, &[carry], &[n], x, &Extras::default())
}

#[test]
fn the_terms_of_an_add_chain_are_its_leaves_left_to_right_and_nothing_else_is_split() {
    let mut c = Ctx::new().unwrap();
    let (a, b, d) = (
        leaf(&mut c, "f64", "a"),
        leaf(&mut c, "f64", "b"),
        leaf(&mut c, "f64", "d"),
    );
    let ab = op(&mut c, "add", &[a, b]);
    let ab_d = op(&mut c, "add", &[ab, d]);
    let bd = op(&mut c, "add", &[b, d]);
    let a_bd = op(&mut c, "add", &[a, bd]);
    let a_minus_b = op(&mut c, "sub", &[a, b]);
    let sub_then_add = op(&mut c, "add", &[a_minus_b, d]);
    let product = op(&mut c, "mul", &[a, b]);
    let table = [
        ("a node that is not a sum", a, vec![a]),
        ("a sum of two", ab, vec![a, b]),
        ("a sum chained to the left", ab_d, vec![a, b, d]),
        ("a sum chained to the right", a_bd, vec![a, b, d]),
        ("a difference is not split", a_minus_b, vec![a_minus_b]),
        (
            "a difference inside a sum stays one term",
            sub_then_add,
            vec![a_minus_b, d],
        ),
        ("a product is one term", product, vec![product]),
    ];
    for (what, node, want) in table {
        assert_eq!(c.add_terms(node).unwrap(), want, "{what}");
    }
}

#[test]
fn a_loop_is_an_accumulator_when_each_carry_is_added_once_and_read_nowhere_else() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let cases: Vec<(&str, u32, bool)> = vec![
        (
            "c + x",
            one_carry(&mut c, x, |c, k, x| op(c, "add", &[k, x])),
            true,
        ),
        (
            "x + c",
            one_carry(&mut c, x, |c, k, x| op(c, "add", &[x, k])),
            true,
        ),
        (
            "(c + x) + y",
            one_carry(&mut c, x, |c, k, x| {
                let y = leaf(c, "f64", "y2");
                let kx = op(c, "add", &[k, x]);
                op(c, "add", &[kx, y])
            }),
            true,
        ),
        (
            "c * x",
            one_carry(&mut c, x, |c, k, x| op(c, "mul", &[k, x])),
            false,
        ),
        (
            "c - x",
            one_carry(&mut c, x, |c, k, x| op(c, "sub", &[k, x])),
            false,
        ),
        (
            "c + c",
            one_carry(&mut c, x, |c, k, _| op(c, "add", &[k, k])),
            false,
        ),
        (
            "c + c * x",
            one_carry(&mut c, x, |c, k, x| {
                let kx = op(c, "mul", &[k, x]);
                op(c, "add", &[k, kx])
            }),
            false,
        ),
        (
            "x + x, no carry",
            one_carry(&mut c, x, |c, _, x| op(c, "add", &[x, x])),
            false,
        ),
        ("c alone", one_carry(&mut c, x, |_, k, _| k), false),
    ];
    for (what, lp, want) in cases {
        assert_eq!(c.is_accumulator(lp).unwrap(), want, "{what}");
    }
}

#[test]
fn two_carries_are_an_accumulator_only_when_neither_reads_the_other() {
    let mut c = Ctx::new().unwrap();
    let (x, y) = (leaf(&mut c, "f64", "x"), leaf(&mut c, "f64", "y"));
    let i = index(&mut c, 0, "i");
    let (c0, c1) = (carry(&mut c, 0, 0), carry(&mut c, 0, 1));
    let (n0, n1) = (op(&mut c, "add", &[c0, x]), op(&mut c, "add", &[c1, y]));
    let independent = make_loop(&mut c, i, &[c0, c1], &[n0, n1], x, &Extras::default());
    assert!(c.is_accumulator(independent).unwrap());
    let j = index(&mut c, 0, "j");
    let (d0, d1) = (carry(&mut c, 0, 0), carry(&mut c, 0, 1));
    let (m0, m1) = (op(&mut c, "add", &[d0, x]), op(&mut c, "add", &[d1, d0]));
    let chained = make_loop(&mut c, j, &[d0, d1], &[m0, m1], x, &Extras::default());
    assert!(!c.is_accumulator(chained).unwrap());
}

#[test]
fn a_carry_read_by_the_break_condition_makes_the_loop_a_recurrence() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let (i, k) = (index(&mut c, 0, "i"), carry(&mut c, 0, 0));
    let next = op(&mut c, "add", &[k, x]);
    let cond = op(&mut c, "gt", &[k, x]);
    let extras = Extras {
        exit: Some((cond, next)),
        ..Extras::default()
    };
    let lp = make_loop(&mut c, i, &[k], &[next], x, &extras);
    assert!(!c.is_accumulator(lp).unwrap());
}

#[test]
fn the_addends_of_an_accumulator_are_the_other_terms_summed_in_order() {
    let mut c = Ctx::new().unwrap();
    let (x, y, z) = (
        leaf(&mut c, "f64", "x"),
        leaf(&mut c, "f64", "y"),
        leaf(&mut c, "f64", "z"),
    );
    let (i, k) = (index(&mut c, 0, "i"), carry(&mut c, 0, 0));
    let xk = op(&mut c, "add", &[x, k]);
    let next = {
        let xk_y = op(&mut c, "add", &[xk, y]);
        op(&mut c, "add", &[xk_y, z])
    };
    let lp = make_loop(&mut c, i, &[k], &[next], x, &Extras::default());
    let sum = c.loop_addends(lp).unwrap();
    assert_eq!(sum.len(), 1);
    // x + y + z, grouped from the left: add(add(x, y), z)
    let outer = c.node(sum[0]).unwrap().ops.clone();
    assert_eq!(c.add_terms(sum[0]).unwrap(), [x, y, z]);
    assert_eq!(c.node(outer[0]).unwrap().ops, [x, y]);
    assert_eq!(outer[1], z);
    let one = one_carry(&mut c, x, |c, k, x| op(c, "add", &[k, x]));
    assert_eq!(c.loop_addends(one).unwrap(), [x]);
}

#[test]
fn a_recurrence_has_no_addends_and_says_so_by_the_name_of_its_index() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let lp = one_carry(&mut c, x, |c, k, x| op(c, "mul", &[k, x]));
    let why = c.loop_addends(lp).unwrap_err();
    assert_eq!(
        format!("{why:?}"),
        "Refused(\"loop over 'i' is a recurrence: it has no addends\")"
    );
}

/// An outer loop `c = c + loop_value(inner)` whose body holds an inner loop over `j` with the given `extras`. The inner loop starts at
/// the outer carry, so that it belongs to the outer body.
fn nested(c: &mut Ctx, extras: impl FnOnce(&mut Ctx, u32, u32) -> Extras) -> u32 {
    let x = leaf(c, "f64", "x");
    let (i, outer) = (index(c, 0, "i"), carry(c, 0, 0));
    let (j, inner) = (index(c, 1, "j"), carry(c, 1, 0));
    let step = op(c, "add", &[inner, x]);
    let extras = extras(c, inner, step);
    let inner_loop = make_loop(c, j, &[inner], &[step], outer, &extras);
    let value = c
        .make(
            "LoopValue",
            "f64",
            &[],
            None,
            &[inner_loop],
            "(('literal', 0),)",
        )
        .unwrap();
    let next = op(c, "add", &[outer, value]);
    make_loop(c, i, &[outer], &[next], x, &Extras::default())
}

#[test]
fn a_nested_loop_that_leaves_early_is_refused_naming_both_indices() {
    let mut c = Ctx::new().unwrap();
    let lp = nested(&mut c, |c, k, next| {
        let bound = leaf(c, "f64", "bound");
        let cond = op(c, "gt", &[k, bound]);
        Extras {
            exit: Some((cond, next)),
            ..Extras::default()
        }
    });
    let why = format!("{:?}", c.refuse_nesting(lp).unwrap_err());
    assert!(
        why.contains("loop over 'i' cannot be differentiated: its body contains a nested `for` over 'j' with a `break`"),
        "{why}"
    );
    assert_eq!(
        format!("{:?}", c.is_accumulator(lp).unwrap_err()),
        why,
        "the classification refuses the same way"
    );
}

#[test]
fn a_nested_loop_with_a_recorded_trip_count_or_a_sink_is_refused_as_a_derived_loop() {
    let mut c = Ctx::new().unwrap();
    let counted = nested(&mut c, |c, _, _| Extras {
        count: Some(leaf(c, "i32", "n")),
        ..Extras::default()
    });
    let sunk = nested(&mut c, |c, k, _| {
        let sink = c
            .new_node(
                "Update",
                "(('name', 'g'), ('value', #0), ('op', 'add'))",
                &[k],
            )
            .unwrap();
        Extras {
            sinks: vec![sink],
            ..Extras::default()
        }
    });
    for (what, lp) in [("a trip count", counted), ("a sink", sunk)] {
        let why = format!("{:?}", c.refuse_nesting(lp).unwrap_err());
        assert!(
            why.contains("loop over 'i' cannot be differentiated: its body contains a nested loop over 'j' that commits a sink or runs a recorded trip count"),
            "{what}: {why}"
        );
    }
}

#[test]
fn a_plain_nested_loop_is_not_refused() {
    let mut c = Ctx::new().unwrap();
    let lp = nested(&mut c, |_, _, _| Extras::default());
    c.refuse_nesting(lp).unwrap();
}

#[test]
fn a_loop_that_commits_a_sink_each_trip_is_refused_by_the_sink_name_and_role() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let (i, k) = (index(&mut c, 0, "i"), carry(&mut c, 0, 0));
    let sink = c
        .new_node(
            "Update",
            "(('name', 'g'), ('value', #0), ('op', 'add'))",
            &[x],
        )
        .unwrap();
    let extras = Extras {
        sinks: vec![sink],
        ..Extras::default()
    };
    let lp = make_loop(&mut c, i, &[k], &[k], x, &extras);
    let why = format!("{:?}", c.is_accumulator(lp).unwrap_err());
    assert!(
        why.contains("loop over 'i' cannot be differentiated: its body commits the sink 'g' (role 'plane_out') once per iteration"),
        "{why}"
    );
}
