//! The affine form of an integer index expression in an index variable (`index_form`): the answer `form <coefficient>
//! <offset> <literal-scaled> <symbol> <labels...>` or `none`, for hand-built index expressions.
//! Reference: the rules in the doc comments of `indexform.rs`, applied by hand in the table: forms add, a compile-time
//! factor scales, the sample count scales by a symbol, a quotient needs the `quotients` switch and a non-negative exact form.
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// The nodes the table is built from.
struct Nodes {
    /// The sample index, the loop index, a free integer leaf, the sample count.
    s: u32,
    i: u32,
    free: u32,
    count: u32,
}

/// The integer constant `v`, typed `i32`.
fn int(c: &mut Ctx, v: i64) -> u32 {
    c.make(
        "Const",
        "i32",
        &[],
        None,
        &[],
        &format!("(('literal', {v}),)"),
    )
    .unwrap()
}

/// A role constant of value `v` and the label `label`, typed `i32`.
fn labelled(c: &mut Ctx, v: i64, label: &str) -> u32 {
    let params = format!(
        "(('value', {v}), ('label', '{label}'), ('ttype', TensorType(shape=(), dtype='i32', tag=None)))"
    );
    c.new_node("RoleConst", &params, &[]).unwrap()
}

/// The operation `kind` over `a` and `b`.
fn op(c: &mut Ctx, kind: &str, a: u32, b: u32) -> u32 {
    c.make_op(kind, &[a, b], &Val::None).unwrap()
}

fn nodes(c: &mut Ctx) -> Nodes {
    let s = c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap();
    let bounds = "(('depth', 0), ('name', '_'), ('bounds', (0, 8)))";
    let i = c.make("LoopIndex", "i32", &[], None, &[], bounds).unwrap();
    let leaf = |name: &str, kind: &str, role: &str| {
        format!(
            "(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
        )
    };
    let free = c
        .make(
            "Leaf",
            "i32",
            &[],
            None,
            &[],
            &leaf("n", "uniform", "uniform"),
        )
        .unwrap();
    let count = c
        .make(
            "Leaf",
            "i32",
            &[],
            None,
            &[],
            &leaf("ns", "nsamples", "nsamples"),
        )
        .unwrap();
    Nodes { s, i, free, count }
}

/// The answer for `node` read against `var` as one line.
fn answer(c: &Ctx, node: u32, var: Option<u32>, quotients: bool) -> String {
    c.index_form(node, var, quotients).unwrap().join(" ")
}

#[test]
fn each_form_the_function_answers_is_the_one_the_rules_give_by_hand() {
    let mut c = Ctx::new().unwrap();
    let n = nodes(&mut c);
    let (c2, c3, c4, c0) = (
        int(&mut c, 2),
        int(&mut c, 3),
        int(&mut c, 4),
        int(&mut c, 0),
    );
    let stride = labelled(&mut c, 4, "stride");
    let (s, i) = (n.s, n.i);
    let s_plus_3 = op(&mut c, "add", s, c3);
    let s_minus_3 = op(&mut c, "sub", s, c3);
    let three_minus_s = op(&mut c, "sub", c3, s);
    let s_times_2 = op(&mut c, "mul", s, c2);
    let s_times_0 = op(&mut c, "mul", c0, s);
    let stride_times_s = op(&mut c, "mul", stride, s);
    let s_times_count = op(&mut c, "mul", s, n.count);
    let four_s_plus_2 = {
        let four_s = op(&mut c, "mul", s, c4);
        op(&mut c, "add", four_s, c2)
    };
    let i_plus_s = op(&mut c, "add", i, s);
    let i_plus_free = op(&mut c, "add", i, n.free);
    // each row: what it is, the expression, the variable it is read against, the answer
    let table: Vec<(&str, u32, Option<u32>, &str)> = vec![
        ("the variable itself", s, None, "form 1/1 0/1 0 -"),
        ("a compile-time constant", c3, None, "form 0/1 3/1 0 -"),
        ("a free run-time value", n.free, None, "form 0/1 - 0 -"),
        (
            "variable plus a constant",
            s_plus_3,
            None,
            "form 1/1 3/1 0 -",
        ),
        (
            "variable minus a constant",
            s_minus_3,
            None,
            "form 1/1 -3/1 0 -",
        ),
        (
            "a constant minus the variable",
            three_minus_s,
            None,
            "form -1/1 3/1 0 -",
        ),
        (
            "variable times a bare literal",
            s_times_2,
            None,
            "form 2/1 0/1 1 -",
        ),
        (
            "a bare zero times the variable",
            s_times_0,
            None,
            "form 0/1 0/1 1 -",
        ),
        (
            "a labelled constant times the variable",
            stride_times_s,
            None,
            "form 4/1 0/1 0 - stride",
        ),
        (
            "variable times the sample count",
            s_times_count,
            None,
            "form 1/1 - 0 n_samples",
        ),
        (
            "literal-scaled variable plus a constant",
            four_s_plus_2,
            None,
            "form 4/1 2/1 1 -",
        ),
        (
            "the loop index against the loop index",
            i_plus_free,
            Some(i),
            "form 1/1 - 0 -",
        ),
        (
            "the sample index is free against a loop index",
            i_plus_s,
            Some(i),
            "form 1/1 - 0 -",
        ),
    ];
    for (what, node, var, want) in table {
        assert_eq!(answer(&c, node, var, false), want, "{what}");
    }
}

#[test]
fn a_quotient_has_a_form_only_when_quotients_count_and_the_numerator_is_non_negative_and_exact() {
    let mut c = Ctx::new().unwrap();
    let n = nodes(&mut c);
    let (c1, c2, c4, minus1, zero) = (
        int(&mut c, 1),
        int(&mut c, 2),
        int(&mut c, 4),
        int(&mut c, -1),
        int(&mut c, 0),
    );
    let s = n.s;
    let s_over_4 = op(&mut c, "div", s, c4);
    let s_times_4 = op(&mut c, "mul", s, c4);
    let four_s_over_2 = op(&mut c, "div", s_times_4, c2);
    let s_times_2 = op(&mut c, "mul", s, c2);
    let two_s_plus_1 = op(&mut c, "add", s_times_2, c1);
    let half_s_plus_quarter = op(&mut c, "div", two_s_plus_1, c4);
    let negative_numerator = {
        let shifted = op(&mut c, "add", s, minus1);
        op(&mut c, "div", shifted, c2)
    };
    let by_zero = op(&mut c, "div", s, zero);
    let shifted_quotient = op(&mut c, "add", c1, s_over_4);
    let quotient_taken_from_variable = op(&mut c, "sub", s, s_over_4);
    let table = [
        (
            "variable over a constant",
            s_over_4,
            true,
            "form 1/4 0/1 1 -",
        ),
        ("the same with quotients off", s_over_4, false, "none"),
        (
            "an exact quotient is an integer form",
            four_s_over_2,
            true,
            "form 2/1 0/1 1 -",
        ),
        (
            "a fractional offset is kept",
            half_s_plus_quarter,
            true,
            "form 1/2 1/4 1 -",
        ),
        (
            "a negative numerator offset",
            negative_numerator,
            true,
            "none",
        ),
        ("a division by zero", by_zero, true, "none"),
        (
            "a quotient shifted by a free term keeps its own form",
            shifted_quotient,
            true,
            "form 1/4 0/1 1 -",
        ),
        (
            "the variable minus its own quotient",
            quotient_taken_from_variable,
            true,
            "none",
        ),
    ];
    for (what, node, quotients, want) in table {
        assert_eq!(answer(&c, node, None, quotients), want, "{what}");
    }
}

#[test]
fn an_expression_the_rules_do_not_recognise_answers_none() {
    let mut c = Ctx::new().unwrap();
    let n = nodes(&mut c);
    let s = n.s;
    let c2 = int(&mut c, 2);
    let square = op(&mut c, "mul", s, s);
    let negated = c.make_op("neg", &[s], &Val::None).unwrap();
    let remainder = op(&mut c, "mod", s, c2);
    let by_free = op(&mut c, "mul", s, n.free);
    let table = [
        ("variable times variable", square),
        ("an operation outside add, sub, mul and div", negated),
        ("a remainder", remainder),
        ("variable times a free run-time value", by_free),
    ];
    for (what, node) in table {
        assert_eq!(answer(&c, node, None, true), "none", "{what}");
    }
}
