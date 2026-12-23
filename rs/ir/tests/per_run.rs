//! The per-key question `is_per_key` and its case `is_per_run`: which values are one value per run, or per key of a plain keyed sum. Reference: the rule written out by hand, one row per
//! node below (a constant, a run-wide leaf and a whole-run reduction are per-run; a per-sample leaf, a keyed reduction and
//! anything that reads one are not).
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// A leaf of the kind and role, typed as a scalar `f64`.
fn leaf(c: &mut Ctx, kind: &str, role: &str) -> u32 {
    let fields = format!(
        "(('kind', '{kind}'), ('role', '{role}'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", &[], None, &[], &fields).unwrap()
}

#[test]
fn a_value_is_per_run_exactly_when_every_leaf_below_it_is_run_wide() {
    let mut c = Ctx::new().unwrap();
    let (per_sample, uniform, count) = (
        leaf(&mut c, "vocab_read", "plane_in"),
        leaf(&mut c, "uniform", "uniform"),
        leaf(&mut c, "nsamples", "nsamples"),
    );
    let one = c
        .make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
        .unwrap();
    let total = c
        .new_node(
            "ReduceSamples",
            "(('op', 'sum'), ('value', #0))",
            &[per_sample],
        )
        .unwrap();
    let key = c
        .make("Const", "i32", &[], None, &[], "(('literal', 0),)")
        .unwrap();
    let keyed = c
        .new_node(
            "ReduceSamples",
            "(('op', 'sum'), ('value', #0), ('key', #1), ('count', #1))",
            &[per_sample, key],
        )
        .unwrap();
    let none = Val::None;
    let wrapped = c.make_op("add", &[total, one], &none).unwrap();
    let with_uniform = c.make_op("mul", &[uniform, wrapped], &none).unwrap();
    let with_count = c.make_op("div", &[total, count], &none).unwrap();
    let two_sums = c.make_op("div", &[total, total], &none).unwrap();
    let centred = c.make_op("sub", &[per_sample, with_count], &none).unwrap();
    let wrapped_keyed = c.make_op("add", &[keyed, one], &none).unwrap();
    let above = c.make_op("gt", &[total, one], &none).unwrap();
    let chosen = c
        .make("Select", "f64", &[], None, &[above, total, one], "()")
        .unwrap();
    let mixed_choice = c
        .make("Select", "f64", &[], None, &[above, per_sample, one], "()")
        .unwrap();
    let rows = [
        (
            one,
            false,
            "a constant: the same in every sample, no result of a run",
        ),
        (uniform, false, "a uniform leaf"),
        (count, false, "the sample count"),
        (per_sample, false, "a per-sample leaf"),
        (total, true, "a whole-run reduction"),
        (keyed, false, "a keyed reduction"),
        (wrapped, true, "a reduction plus a constant"),
        (with_uniform, true, "a uniform times a wrapped reduction"),
        (
            with_count,
            true,
            "a reduction over the sample count (a mean)",
        ),
        (two_sums, true, "an operation of two reductions"),
        (centred, false, "a per-sample leaf minus a mean"),
        (wrapped_keyed, false, "a keyed reduction plus a constant"),
        (chosen, true, "a selection among per-run values"),
        (mixed_choice, false, "a selection with a per-sample branch"),
    ];
    for (node, want, what) in rows {
        assert_eq!(c.is_per_run(node).unwrap(), want, "{what}");
    }
}

/// A keyed plain sum of `value` keeping the axes `kept` (a text of pairs), under the given contract.
fn keyed(c: &mut Ctx, value: u32, kept: &str, contract: &str) -> u32 {
    let key = c
        .make("Const", "i32", &[], None, &[], "(('literal', 0),)")
        .unwrap();
    let fields = format!(
        "(('op', 'sum'), ('value', #0), ('key', #1), ('count', #1), ('contract', '{contract}'), ('kept', {kept}))"
    );
    c.new_node("ReduceSamples", &fields, &[value, key]).unwrap()
}

/// Reference: the rule written out by hand. A value is per key over the axes K when it reads keyed plain sums keeping K and
/// otherwise constants and run-wide leaves; whole-run reductions join with any keys, other axes, a per-sample leaf and a reduction
/// that is not a plain sum make it per sample, and a value with no reduction in it is no result of a run.
#[test]
fn a_value_is_per_key_over_the_axes_of_the_plain_sums_it_reads() {
    let mut c = Ctx::new().unwrap();
    let (per_sample, uniform) = (
        leaf(&mut c, "vocab_read", "plane_in"),
        leaf(&mut c, "uniform", "uniform"),
    );
    let one = c
        .make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
        .unwrap();
    let a = "(('a', 3),)";
    let by_a = keyed(&mut c, per_sample, a, "auto");
    let by_a_again = keyed(&mut c, uniform, a, "auto");
    let by_b = keyed(&mut c, per_sample, "(('b', 2),)", "auto");
    let by_ab = keyed(&mut c, per_sample, "(('a', 3), ('b', 2))", "auto");
    let ordered = keyed(&mut c, per_sample, a, "ordered");
    let total = c
        .new_node(
            "ReduceSamples",
            "(('op', 'sum'), ('value', #0))",
            &[per_sample],
        )
        .unwrap();
    let none = Val::None;
    let shifted = c.make_op("add", &[by_a, one], &none).unwrap();
    let ratio = c.make_op("div", &[by_a, by_a_again], &none).unwrap();
    let over_run = c.make_op("div", &[by_a, total], &none).unwrap();
    let scaled = c.make_op("mul", &[uniform, by_a], &none).unwrap();
    let two_axes = c.make_op("add", &[by_a, by_b], &none).unwrap();
    let with_sample = c.make_op("add", &[by_a, per_sample], &none).unwrap();
    let above = c.make_op("gt", &[by_a, one], &none).unwrap();
    let chosen = c
        .make("Select", "f64", &[], None, &[above, by_a, one], "()")
        .unwrap();
    let run = Some(vec![]);
    let key_a = Some(vec![(Some("a".to_string()), Some(3))]);
    let rows = [
        (by_a, key_a.clone(), "a keyed plain sum"),
        (shifted, key_a.clone(), "a keyed sum plus a constant"),
        (
            ratio,
            key_a.clone(),
            "a ratio of two keyed sums over the same axes",
        ),
        (over_run, key_a.clone(), "a keyed sum over a whole-run sum"),
        (scaled, key_a.clone(), "a uniform times a keyed sum"),
        (chosen, key_a, "a selection among values per key"),
        (total, run.clone(), "a whole-run reduction keeps no axis"),
        (
            by_b,
            Some(vec![(Some("b".to_string()), Some(2))]),
            "a keyed sum over another axis",
        ),
        (
            by_ab,
            Some(vec![
                (Some("a".to_string()), Some(3)),
                (Some("b".to_string()), Some(2)),
            ]),
            "two kept axes, in order",
        ),
        (two_axes, None, "keyed sums over different axes"),
        (with_sample, None, "a keyed sum plus a per-sample leaf"),
        (ordered, None, "a keyed sum of the ordered contract"),
        (one, None, "a constant reads no reduction"),
    ];
    for (node, want, what) in rows {
        assert_eq!(c.is_per_key(node).unwrap(), want, "{what}");
        assert_eq!(
            c.is_per_run(node).unwrap(),
            want == run,
            "{what}, as a per-run value"
        );
    }
}
