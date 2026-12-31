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

/// The entries of node `h` in row-major order, its leaves read from `at` (each the value of the nodes' shape), checked to be
/// as many as the node's declared shape holds: a node whose type says fewer entries than it selects is refused here.
fn entries(ctx: &Ctx, h: u32, at: &HashMap<String, Vec<f64>>) -> Vec<f64> {
    let node = ctx.node(h).unwrap();
    let ops: Vec<Vec<f64>> = node.ops.iter().map(|&o| entries(ctx, o, at)).collect();
    let size: usize = node.shape.iter().map(|&d| d as usize).product();
    let wide = ops.iter().map(Vec::len).max().unwrap_or(1);
    let at_k = |x: &Vec<f64>, k: usize| if x.len() == 1 { x[0] } else { x[k] };
    let each = |f: &dyn Fn(&[f64]) -> f64| -> Vec<f64> {
        (0..wide)
            .map(|k| f(&ops.iter().map(|x| at_k(x, k)).collect::<Vec<_>>()))
            .collect()
    };
    let truth = |b: bool| if b { 1.0 } else { 0.0 };
    let out = match ctx.table.classes[node.class].name.as_str() {
        "Leaf" => at[&ctx.str_field(h, "name").unwrap()].clone(),
        "Const" => match ctx.field(h, "literal").unwrap() {
            Val::Float(x) => vec![x],
            other => panic!("a constant of {other:?}"),
        },
        "Select" => each(&|v| if v[0] != 0.0 { v[1] } else { v[2] }),
        "Op" => match ctx.str_field(h, "kind").unwrap().as_str() {
            "splat" => vec![ops[0][0]; size],
            "vec" => ops.iter().map(|x| x[0]).collect(),
            "component" => {
                let shape = &ctx.node(node.ops[0]).unwrap().shape;
                let flat = match ctx.field(h, "literal").unwrap() {
                    Val::Int(k) => k as usize,
                    Val::Tuple(ix) => ix.iter().zip(shape).fold(0, |acc, (i, &d)| match i {
                        Val::Int(i) => acc * d as usize + *i as usize,
                        other => panic!("an index of {other:?}"),
                    }),
                    other => panic!("a component at {other:?}"),
                };
                vec![ops[0][flat]]
            }
            "le" => each(&|v| truth(v[0] <= v[1])),
            "eq" => each(&|v| truth(v[0] == v[1])),
            "mul" => each(&|v| v[0] * v[1]),
            "div" => each(&|v| v[0] / v[1]),
            "add" => each(&|v| v[0] + v[1]),
            other => panic!("an op of kind {other}"),
        },
        other => panic!("a node of class {other}"),
    };
    assert_eq!(
        out.len(),
        size.max(1),
        "node {h} of shape {:?} holds {} entries",
        node.shape,
        out.len()
    );
    out
}

/// What the rule of `table` gives `kind(a, b)` over a 2 x 2 `a` and a `b` of 4 entries (2 x 2) or of one (a scalar): each
/// operand's cotangent for a seed of ones, or the result's tangent for operand tangents of ones and tens.
fn matrix_derivative(table: &str, kind: &str, a: [f64; 4], b: &[f64]) -> Vec<Vec<f64>> {
    let mut ctx = Ctx::new().unwrap();
    let b_shape: &[i64] = if b.len() == 4 { &[2, 2] } else { &[] };
    let of_shape = |ctx: &mut Ctx, name: &str, shape: &[i64]| {
        ctx.make("Leaf", "f64", shape, None, &[], &leaf_fields(name))
            .unwrap()
    };
    let square = |ctx: &mut Ctx, name: &str| of_shape(ctx, name, &[2, 2]);
    let (x, y) = (square(&mut ctx, "a"), of_shape(&mut ctx, "b", b_shape));
    let n = ctx.make_op(kind, &[x, y], &Val::None).unwrap();
    let mut bound = vec![("n".to_string(), n), ("a".into(), x), ("b".into(), y)];
    if table == "bin_vjp" {
        bound.push(("g".into(), square(&mut ctx, "g")));
    } else {
        bound.push(("ta".into(), square(&mut ctx, "ta")));
        bound.push(("tb".into(), of_shape(&mut ctx, "tb", b_shape)));
    }
    let roots = ctx.rule_factor(table, kind, &bound, &[]).unwrap();
    let at: HashMap<String, Vec<f64>> = [
        ("a", a.to_vec()),
        ("b", b.to_vec()),
        ("g", vec![1.0; 4]),
        ("ta", vec![1.0; 4]),
        ("tb", vec![10.0; b.len()]),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let parts: Vec<Vec<f64>> = roots.iter().map(|&r| entries(&ctx, r, &at)).collect();
    if table == "bin_vjp" {
        return parts.iter().skip(1).step_by(2).cloned().collect();
    }
    let at_k = |p: &Vec<f64>, k: usize| if p.len() == 1 { p[0] } else { p[k] };
    vec![(0..4)
        .map(|k| parts.iter().map(|p| at_k(p, k)).sum())
        .collect()]
}

/// Oracle, by hand, entry by entry over `a = [1, NaN, inf, 4]`, `b = [2, 3, 5, -inf]`: an ordinary pair sends the derivative
/// to the operand returned, a missing entry makes every derivative of that entry missing, an infinite entry is returned
/// with its derivative; and every node the rule yields holds as many entries as its type says.
#[test]
fn over_matrices_each_entry_has_its_derivative_and_every_node_its_shape() {
    let nan = f64::NAN;
    let (a, b) = (
        [1.0, nan, f64::INFINITY, 4.0],
        [2.0, 3.0, 5.0, f64::NEG_INFINITY],
    );
    let cases = [
        (
            "maximum",
            [vec![0.0, nan, 1.0, 1.0], vec![1.0, nan, 0.0, 0.0]],
            vec![10.0, nan, 1.0, 1.0],
        ),
        (
            "minimum",
            [vec![1.0, nan, 0.0, 0.0], vec![0.0, nan, 1.0, 1.0]],
            vec![1.0, nan, 10.0, 10.0],
        ),
    ];
    for (kind, vjp, jvp) in cases {
        let got = matrix_derivative("bin_vjp", kind, a, &b);
        assert!(
            same(&got[0], &vjp[0]) && same(&got[1], &vjp[1]),
            "{kind} vjp {got:?}"
        );
        let got = matrix_derivative("bin_jvp", kind, a, &b);
        assert!(same(&got[0], &jvp), "{kind} jvp {got:?}");
    }
    // the max and min rules, which writers spell today, yield nodes that hold their shapes too
    for table in ["bin_vjp", "bin_jvp"] {
        for plain in ["max", "min"] {
            matrix_derivative(table, plain, a, &b);
        }
    }
}

/// Oracle: at a tie the whole derivative goes to the first operand, the side the value takes: `maximum` and `minimum` of
/// (2, 2), (inf, inf), (-inf, -inf), (0, -0) and (-0, 0) give the cotangents (1, 0) and the tangent of `a` (1, not 10).
#[test]
fn at_a_tie_the_whole_derivative_goes_to_the_first_operand() {
    let ties = [
        (2.0, 2.0),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NEG_INFINITY),
        (0.0, -0.0),
        (-0.0, 0.0),
    ];
    for kind in ["maximum", "minimum"] {
        for pair in ties {
            assert_eq!(
                derivative("bin_vjp", kind, pair),
                vec![1.0, 0.0],
                "{kind}{pair:?}"
            );
            assert_eq!(
                derivative("bin_jvp", kind, pair),
                vec![1.0],
                "{kind}{pair:?}"
            );
        }
    }
}

/// Oracle, by hand, entry by entry: a 2 x 2 `a = [1, NaN, inf, 2]` against the scalar `b = 2`, tangents of ones for `a` and
/// 10 for `b`: `maximum` takes b, nothing (missing), a, a (the tie) and gives (10, NaN, 1, 1); `minimum` takes a, nothing, b, a
/// and gives (1, NaN, 10, 1); every node holds as many entries as its type says.
#[test]
fn a_matrix_against_a_scalar_has_the_forward_derivative_of_each_entry() {
    let a = [1.0, f64::NAN, f64::INFINITY, 2.0];
    let cases = [
        ("maximum", [10.0, f64::NAN, 1.0, 1.0]),
        ("minimum", [1.0, f64::NAN, 10.0, 1.0]),
    ];
    for (kind, want) in cases {
        let got = matrix_derivative("bin_jvp", kind, a, &[2.0]);
        assert!(same(&got[0], &want), "{kind} {got:?}");
    }
}
