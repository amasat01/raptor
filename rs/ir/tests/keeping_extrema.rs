//! The derivative rules of `maximum` and `minimum`, the elementwise extrema that keep a missing value (NaN): the derivative
//! flows to the operand the operation returned, as for `max` and `min`, and where either operand is missing the result is
//! missing and so is every derivative that flows. Oracle: the values worked by hand on scalar pairs, by evaluating the nodes
//! each rule yields.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use std::collections::HashMap;

/// The fields of a leaf node of the given name.
fn leaf_fields(name: &str) -> String {
    format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))")
}

/// A real scalar leaf named `name`.
fn leaf(ctx: &mut Ctx, name: &str) -> u32 {
    ctx.make("Leaf", "f64", &[], None, &[], &leaf_fields(name))
        .unwrap()
}

/// The value of the scalar node `h`, its leaves read from `at`: the classes and kinds the rules here yield.
fn value(ctx: &Ctx, h: u32, at: &HashMap<String, f64>) -> f64 {
    let node = ctx.node(h).unwrap();
    let ops: Vec<f64> = node.ops.iter().map(|&o| value(ctx, o, at)).collect();
    let truth = |b: bool| if b { 1.0 } else { 0.0 };
    match ctx.table.classes[node.class].name.as_str() {
        "Leaf" => at[&ctx.str_field(h, "name").unwrap()],
        "Const" => match ctx.field(h, "literal").unwrap() {
            Val::Float(x) => x,
            Val::Int(x) => x as f64,
            Val::Bool(b) => truth(b),
            other => panic!("a constant of {other:?}"),
        },
        "Select" => {
            if ops[0] != 0.0 {
                ops[1]
            } else {
                ops[2]
            }
        }
        "Op" => match ctx.str_field(h, "kind").unwrap().as_str() {
            "le" => truth(ops[0] <= ops[1]),
            "eq" => truth(ops[0] == ops[1]),
            "mul" => ops[0] * ops[1],
            "div" => ops[0] / ops[1],
            "add" => ops[0] + ops[1],
            other => panic!("an op of kind {other}"),
        },
        other => panic!("a node of class {other}"),
    }
}

/// What the rule of `table` gives `kind(a, b)` at the pair: the cotangent of each operand for a seed of 1 (`bin_vjp`), or
/// the tangent of the result for operand tangents of 1 and 10 (`bin_jvp`).
fn derivative(table: &str, kind: &str, (a, b): (f64, f64)) -> Vec<f64> {
    let mut ctx = Ctx::new().unwrap();
    let (x, y) = (leaf(&mut ctx, "a"), leaf(&mut ctx, "b"));
    let n = ctx.make_op(kind, &[x, y], &Val::None).unwrap();
    let mut bound = vec![("n".to_string(), n), ("a".into(), x), ("b".into(), y)];
    let seeds = ["g", "ta", "tb"].map(|name| (name.to_string(), leaf(&mut ctx, name)));
    if table == "bin_vjp" {
        bound.push(seeds[0].clone());
    } else {
        bound.extend(seeds[1..].iter().cloned());
    }
    let roots = ctx.rule_factor(table, kind, &bound, &[]).unwrap();
    let at: HashMap<String, f64> = [("a", a), ("b", b), ("g", 1.0), ("ta", 1.0), ("tb", 10.0)]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let parts: Vec<f64> = roots.iter().map(|&r| value(&ctx, r, &at)).collect();
    if table == "bin_vjp" {
        // the rule yields each operand, then the cotangent that flows to it
        parts.iter().skip(1).step_by(2).copied().collect()
    } else {
        vec![parts.iter().sum()]
    }
}

/// Whether two derivatives agree, a missing value agreeing with a missing value.
fn same(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g.is_nan() && w.is_nan()) || g == w)
}

/// Oracle: on a finite pair the derivative flows to the operand returned, as `max` and `min` give it: `maximum(2, 3)` gives
/// b's (0, 1) and a tangent of 10, `maximum(3, 2)` a's (1, 0) and 1; `minimum` the other way round.
#[test]
fn on_a_finite_pair_the_derivative_flows_to_the_operand_returned() {
    for (kind, plain) in [("maximum", "max"), ("minimum", "min")] {
        for pair in [(2.0, 3.0), (3.0, 2.0)] {
            let high_first = pair.0 > pair.1;
            let to_a = high_first == (kind == "maximum");
            let want_vjp = if to_a { [1.0, 0.0] } else { [0.0, 1.0] };
            let want_jvp = if to_a { 1.0 } else { 10.0 };
            let got = derivative("bin_vjp", kind, pair);
            assert!(same(&got, &want_vjp), "{kind}{pair:?} vjp {got:?}");
            let got = derivative("bin_jvp", kind, pair);
            assert!(same(&got, &[want_jvp]), "{kind}{pair:?} jvp {got:?}");
            assert_eq!(derivative("bin_vjp", plain, pair), want_vjp.to_vec());
        }
    }
}

/// Oracle: where either operand is missing the result is missing, and so is the derivative to each operand and the tangent;
/// `max` and `min` ignore the missing operand and give the other one's derivative.
#[test]
fn on_a_pair_with_a_missing_value_every_derivative_is_missing() {
    for kind in ["maximum", "minimum"] {
        for pair in [(f64::NAN, 3.0), (2.0, f64::NAN), (f64::NAN, f64::NAN)] {
            let got = derivative("bin_vjp", kind, pair);
            assert!(
                same(&got, &[f64::NAN, f64::NAN]),
                "{kind}{pair:?} vjp {got:?}"
            );
            let got = derivative("bin_jvp", kind, pair);
            assert!(same(&got, &[f64::NAN]), "{kind}{pair:?} jvp {got:?}");
        }
    }
    assert_eq!(
        derivative("bin_vjp", "max", (f64::NAN, 3.0)),
        vec![0.0, 1.0]
    );
}

/// Oracle: an infinite operand is not missing: `maximum(inf, 2)` gives a's (1, 0), `minimum(-inf, 2)` the same.
#[test]
fn an_infinite_operand_is_returned_with_its_derivative() {
    for (kind, pair) in [
        ("maximum", (f64::INFINITY, 2.0)),
        ("minimum", (f64::NEG_INFINITY, 2.0)),
    ] {
        assert_eq!(derivative("bin_vjp", kind, pair), vec![1.0, 0.0], "{kind}");
    }
}

/// Oracle: an integer plane value has no missing value, so `maximum` and `minimum` of two int32 plane values are typed as
/// `max` and `min` are: allowed, of the operands' dtype and shape.
#[test]
fn on_integer_plane_values_the_keeping_extrema_are_typed_as_max_and_min() {
    for (kind, plain) in [("maximum", "max"), ("minimum", "min")] {
        let mut ctx = Ctx::new().unwrap();
        let fields = |name: &str| leaf_fields(name);
        let a = ctx
            .make("Leaf", "int32", &[], None, &[], &fields("a"))
            .unwrap();
        let b = ctx
            .make("Leaf", "int32", &[], None, &[], &fields("b"))
            .unwrap();
        let want = ctx.make_op(plain, &[a, b], &Val::None).unwrap();
        let got = ctx.make_op(kind, &[a, b], &Val::None);
        let got = got.unwrap_or_else(|e| panic!("{kind}: {e:?}"));
        let typed = |h: u32| {
            (
                ctx.node(h).unwrap().dtype.clone(),
                ctx.node(h).unwrap().shape.clone(),
            )
        };
        assert_eq!(typed(got), typed(want), "{kind}");
    }
}
