//! The per-run question `is_per_run`: which values are one value per run. Reference: the rule written out by hand, one row per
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
