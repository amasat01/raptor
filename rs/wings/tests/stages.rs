//! The cut of a kernel at its reductions over samples and the plain form of its block sums, each on a small hand-made kernel.
use raptor_door::decl::{rx_ctx_free, rx_ctx_new, rx_last_error, rx_make};
use raptor_ir::record::Ctx;
use raptor_wings::blocks::{plain_blocks, BlockLimits, LinalgForm};
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::stages::{stages, Space, StageFacts, Stages};
use raptor_wings::team::{TeamLimits, WarpEntry};
use std::ffi::{CStr, CString};

/// A context with the wings' kinds declared.
/// The facts of a build whose team limits do not matter to the kernels of these tests.
fn facts() -> StageFacts {
    let team = TeamLimits {
        form: LinalgForm::Auto,
        max_dim: 32,
        team_max_dim: 4096,
        copy_threads: 256,
        team_threads: 128,
        team_threads_large: 256,
        forced: 0,
        warp_threads: None,
        warp_eigh: vec![],
    };
    StageFacts {
        routed: false,
        serial: false,
        team,
        in_place: true,
        active_set: false,
        scatter: (256, 32),
        winners: vec![],
        companions: vec![],
        index_width: rcore::integers::IndexWidth::of_bits(32).unwrap(),
    }
}

fn fresh() -> *mut Ctx {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    assert_eq!(unsafe { rw_declare_kinds(c) }, 0);
    c
}

/// A node of the class, its fields given as key text.
fn make(c: *mut Ctx, class: &str, dtype: &str, shape: &[i64], ops: &[u32], fields: &str) -> u32 {
    let (class, dtype, f) = (
        CString::new(class).unwrap(),
        CString::new(dtype).unwrap(),
        CString::new(fields).unwrap(),
    );
    let mut out = 0;
    let status = unsafe {
        rx_make(
            c.cast(),
            class.as_ptr(),
            dtype.as_ptr(),
            shape.as_ptr(),
            shape.len(),
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            f.as_ptr(),
            f.as_bytes().len(),
            &mut out,
        )
    };
    assert_eq!(status, 0, "{}", unsafe {
        CStr::from_ptr(rx_last_error(c.cast_const().cast())).to_string_lossy()
    });
    out
}

/// A per-sample read of the plane `name`.
fn read(c: *mut Ctx, name: &str) -> u32 {
    let fields = format!(
        "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
    );
    make(c, "Leaf", "f64", &[], &[], &fields)
}

/// `out = x / sum(x)`: the sum is read after the samples have all been summed.
#[test]
fn a_value_read_after_its_sum_is_cut_into_two_stages() {
    let c = fresh();
    let x = read(c, "x");
    let sum = make(
        c,
        "ReduceSamples",
        "f64",
        &[],
        &[x],
        "((\"op\", \"sum\"), (\"key\", None), (\"count\", None), (\"contract\", \"auto\"), (\"kept\", ()))",
    );
    let div = make(
        c,
        "Op",
        "f64",
        &[],
        &[x, sum],
        "((\"kind\", \"div\"), (\"literal\", None))",
    );
    let out = make(
        c,
        "Assign",
        "f64",
        &[],
        &[div],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"out\"))",
    );
    let found = stages(unsafe { &mut *c }, &[out], &facts()).unwrap();
    let Stages::Cut(cut) = found else {
        panic!("not cut: {found:?}")
    };
    assert_eq!(cut.stages.len(), 2);
    assert_eq!(cut.stages[0].cells_out, ["cut0"]);
    assert_eq!(cut.stages[1].cells_in, ["cut0"]);
    assert_eq!(cut.stages[1].recomputed, Vec::<String>::new());
    assert!(cut.cells[0].internal);
    let plain = make(
        c,
        "Assign",
        "f64",
        &[],
        &[x],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"y\"))",
    );
    assert_eq!(
        stages(unsafe { &mut *c }, &[plain], &facts()).unwrap(),
        Stages::Whole
    );
    unsafe { rx_ctx_free(c.cast()) };
}

/// The sum over all samples of `x`, and `sum(x) + 1`.
fn sum_and_shifted(c: *mut Ctx, x: u32) -> (u32, u32) {
    let sum = make(
        c,
        "ReduceSamples",
        "f64",
        &[],
        &[x],
        "((\"op\", \"sum\"), (\"key\", None), (\"count\", None), (\"contract\", \"auto\"), (\"kept\", ()))",
    );
    let one = make(c, "Const", "f64", &[], &[], "((\"literal\", 1.0),)");
    let shifted = make(
        c,
        "Op",
        "f64",
        &[],
        &[sum, one],
        "((\"kind\", \"add\"), (\"literal\", None))",
    );
    (sum, shifted)
}

/// A plain store of `value` into cell 0 of the plane `name`.
fn store_at_zero(c: *mut Ctx, name: &str, value: u32) -> u32 {
    let zero = make(c, "Const", "i32", &[], &[], "((\"literal\", 0),)");
    let fields = format!(
        "((\"kind\", \"update\"), (\"name\", \"{name}\"), (\"role\", \"plane_out\"), (\"op\", \"store\"), (\"edge\", \"unchecked\"))"
    );
    make(c, "Update", "f64", &[], &[value, zero], &fields)
}

/// A per-run value stored alone is the cell's stage, then one stage that runs once and reads the cell.
#[test]
fn a_per_run_store_alone_is_a_stage_that_runs_once_after_the_cell() {
    let c = fresh();
    let x = read(c, "x");
    let (_, shifted) = sum_and_shifted(c, x);
    let flag = store_at_zero(c, "f", shifted);
    let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[flag], &facts()).unwrap() else {
        panic!("not cut")
    };
    let once: Vec<bool> = cut.stages.iter().map(|s| s.space == Space::Run).collect();
    assert_eq!(once, [false, true]);
    assert_eq!(cut.stages[0].cells_out, ["cut0"]);
    assert_eq!(cut.stages[1].cells_in, ["cut0"]);
    assert_eq!(cut.stages[1].sinks.len(), 1);
    assert!(cut.stages[1].recomputed.is_empty() && cut.stages[1].team.is_none());
    unsafe { rx_ctx_free(c.cast()) };
}

/// Beside a sample sink that reads the same sum, the once stage comes first and holds only the per-run store.
#[test]
fn a_per_run_store_beside_a_sample_sink_is_its_own_stage_before_it() {
    let c = fresh();
    let x = read(c, "x");
    let (sum, shifted) = sum_and_shifted(c, x);
    let scaled = make(
        c,
        "Op",
        "f64",
        &[],
        &[x, sum],
        "((\"kind\", \"div\"), (\"literal\", None))",
    );
    let out = make(
        c,
        "Assign",
        "f64",
        &[],
        &[scaled],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"out\"))",
    );
    let flag = store_at_zero(c, "f", shifted);
    let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[out, flag], &facts()).unwrap() else {
        panic!("not cut")
    };
    let once: Vec<bool> = cut.stages.iter().map(|s| s.space == Space::Run).collect();
    assert_eq!(once, [false, true, false]);
    assert_eq!(cut.stages[1].sinks.len(), 1);
    assert_eq!(cut.stages[2].sinks.len(), 1);
    unsafe { rx_ctx_free(c.cast()) };
}

/// A store of a value that also reads a sample is per sample, so it is no once stage.
#[test]
fn a_store_that_reads_a_per_sample_value_is_not_a_once_stage() {
    let c = fresh();
    let x = read(c, "x");
    let (_, shifted) = sum_and_shifted(c, x);
    let mixed = make(
        c,
        "Op",
        "f64",
        &[],
        &[x, shifted],
        "((\"kind\", \"mul\"), (\"literal\", None))",
    );
    let flag = store_at_zero(c, "f", mixed);
    let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[flag], &facts()).unwrap() else {
        panic!("not cut")
    };
    assert!(cut.stages.iter().all(|s| s.space == Space::Samples));
    unsafe { rx_ctx_free(c.cast()) };
}

/// A block sum the thread form does not keep is written as the keyed accumulates of its plain sum.
#[test]
fn a_block_sum_is_written_per_entry_under_the_thread_form() {
    let c = fresh();
    let (u, r) = (read(c, "u"), read(c, "r"));
    let payload = make(
        c,
        "Op",
        "f64",
        &[],
        &[u, r],
        "((\"kind\", \"mul\"), (\"literal\", None))",
    );
    let key = make(c, "Const", "i32", &[], &[], "((\"literal\", 0),)");
    let count = make(c, "Const", "i32", &[], &[], "((\"literal\", 1),)");
    let block = make(
        c,
        "BlockSum",
        "f64",
        &[],
        &[payload, key, count],
        "((\"contract\", \"auto\"), (\"kept\", ((\"key\", None),)))",
    );
    let write = make(
        c,
        "BlockSumWrite",
        "f64",
        &[],
        &[block],
        "((\"name\", \"out\"),)",
    );
    let limits = BlockLimits {
        rolled_fold_min: 16,
        team_max_dim: 4096,
    };
    let thread = plain_blocks(unsafe { &mut *c }, &[write], LinalgForm::Thread, &limits).unwrap();
    assert_eq!(thread.map(|sinks| sinks.len()), Some(1));
    let team = plain_blocks(unsafe { &mut *c }, &[write], LinalgForm::Team, &limits).unwrap();
    assert_eq!(team, None);
    unsafe { rx_ctx_free(c.cast()) };
}

/// A team-form solve in the body of a loop is a launch of its own, so the split refuses it by name (it once indexed the depths
/// with a sink that is not in the flat order).
#[test]
fn a_team_op_inside_a_loop_is_refused_by_name() {
    let c = fresh();
    let leaf = |role: &str, name: &str, shape: &[i64]| {
        let fields = format!(
            "((\"kind\", \"vocab_read\"), (\"role\", \"{role}\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
        );
        make(c, "Leaf", "f64", shape, &[], &fields)
    };
    let (a, b) = (
        leaf("plane_in", "A", &[40, 40]),
        leaf("plane_in", "b", &[40]),
    );
    let index = make(
        c,
        "LoopIndex",
        "int32",
        &[],
        &[],
        "((\"depth\", 0), (\"name\", \"_\"), (\"bounds\", (0, 3)))",
    );
    let carry = make(
        c,
        "LoopCarry",
        "f64",
        &[40],
        &[],
        "((\"depth\", 0), (\"slot\", 0), (\"name\", \"s\"))",
    );
    let factor = make(
        c,
        "Op",
        "f64",
        &[40, 40],
        &[a],
        "((\"kind\", \"chol\"), (\"literal\", None))",
    );
    let next = make(
        c,
        "Op",
        "f64",
        &[40],
        &[factor, carry],
        "((\"kind\", \"cho_solve\"), (\"literal\", None))",
    );
    let store = make(
        c,
        "Assign",
        "f64",
        &[40],
        &[next],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"y\"))",
    );
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[b],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[store],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let looped = unsafe { &mut *c }.build_loop(&parts).unwrap();
    let found = stages(unsafe { &mut *c }, &[looped], &facts()).unwrap();
    let Stages::Refused(why) = found else {
        panic!("not refused: {found:?}")
    };
    assert!(
        why.contains("op \"cho_solve\" at n=40 is worked by a team of threads")
            && why.contains("cannot sit inside a loop of the body"),
        "{why}"
    );
    unsafe { rx_ctx_free(c.cast()) };
}

/// The warp row of the device card for the values of an order-32 `eigh`.
fn warp_row() -> WarpEntry {
    WarpEntry {
        kind: "eigh".into(),
        n: 32,
        scalar: "float32".into(),
        outputs: vec![],
    }
}

/// The facts of a build with the given linear-algebra form and warp rows.
fn warp_facts(form: LinalgForm, rows: Vec<WarpEntry>) -> StageFacts {
    let mut facts = facts();
    facts.team.form = form;
    facts.team.warp_eigh = rows;
    facts.team.warp_threads = Some(32);
    facts
}

/// The sinks of `y = eigenvalues of the order-n matrix A` (and `v = its vectors` when `vectors`), with the factor read inside an
/// arm of a dispatch when `arm` is set, and the `(threads, op)` of every team step of the stages the split cuts them into.
fn eigh_steps(n: i64, vectors: bool, arm: bool, facts: &StageFacts) -> Vec<(i64, String)> {
    let c = fresh();
    let leaf = |role: &str, name: &str, dtype: &str, shape: &[i64]| {
        let fields = format!(
            "((\"kind\", \"vocab_read\"), (\"role\", \"{role}\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
        );
        make(c, "Leaf", dtype, shape, &[], &fields)
    };
    let op = |kind: &str, shape: &[i64], ops: &[u32]| {
        let fields = format!("((\"kind\", \"{kind}\"), (\"literal\", None))");
        make(c, "Op", "f64", shape, ops, &fields)
    };
    let store = |name: &str, shape: &[i64], value: u32| {
        let fields =
            format!("((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"{name}\"))");
        make(c, "Assign", "f64", shape, &[value], &fields)
    };
    let matrix = leaf("plane_in", "A", "f64", &[n, n]);
    let factor = op("eigh", &[n, n], &[matrix]);
    let values = op("eigh_w", &[n], &[factor]);
    let mut sinks = vec![];
    if arm {
        // the factor is read only by the arms of a dispatch on the plane `k`
        let key = leaf("plane_in", "k", "i32", &[]);
        let other = op("exp", &[n], &[values]);
        let dispatch = make(c, "Dispatch", "f64", &[n], &[key, values, other], "()");
        sinks.push(store("y", &[n], dispatch));
    } else {
        sinks.push(store("y", &[n], values));
    }
    if vectors {
        let v = op("eigh_v", &[n, n], &[factor]);
        sinks.push(store("v", &[n, n], v));
    }
    let found = stages(unsafe { &mut *c }, &sinks, facts).unwrap();
    let steps = match found {
        Stages::Cut(cut) => cut
            .stages
            .iter()
            .filter_map(|stage| stage.team.as_ref())
            .flat_map(|team| team.steps.iter().map(|s| (team.threads, s.op.to_string())))
            .collect(),
        _ => vec![],
    };
    unsafe { rx_ctx_free(c.cast()) };
    steps
}

/// Oracle: the old rule of the warp form (the removed hawk test of the same names): the values of an order-32 `eigh` under the auto
/// form, on a build that has the warp row, are one `eigh_warp` stage of 32 threads.
#[test]
fn the_values_of_an_order_32_eigh_are_one_warp_stage() {
    let facts = warp_facts(LinalgForm::Auto, vec![warp_row()]);
    assert_eq!(
        eigh_steps(32, false, false, &facts),
        [(32, "eigh_warp".to_string())]
    );
}

/// Oracle: the same removed test's neighbours: every other build keeps the form it had (no stage in the per-sample form, an `eigh` team
/// stage when the build asks for teams or the order is above the sample's limit).
#[test]
fn every_other_build_keeps_the_form_it_had() {
    let row = || vec![warp_row()];
    let none = || warp_facts(LinalgForm::Auto, vec![]);
    let team_of =
        |steps: Vec<(i64, String)>| steps.iter().all(|(_, op)| op == "eigh") && !steps.is_empty();
    // no warp row (a host target, a double build on a slow device, another scalar type)
    assert_eq!(eigh_steps(32, false, false, &none()), []);
    // thread form: no team stage at all; team form: a team stage that is not the warp one
    assert_eq!(
        eigh_steps(32, false, false, &warp_facts(LinalgForm::Thread, row())),
        []
    );
    assert!(team_of(eigh_steps(
        32,
        false,
        false,
        &warp_facts(LinalgForm::Team, row())
    )));
    // the vectors are read: the row is for the values only, so the per-sample form stays
    assert_eq!(
        eigh_steps(32, true, false, &warp_facts(LinalgForm::Auto, row())),
        []
    );
    // order 31 has no row and stays per sample; order 33 is above the sample's limit and is a team stage
    assert_eq!(
        eigh_steps(31, false, false, &warp_facts(LinalgForm::Auto, row())),
        []
    );
    assert!(team_of(eigh_steps(
        33,
        false,
        false,
        &warp_facts(LinalgForm::Auto, row())
    )));
    // a factor only an arm of a dispatch reads has no stage of its own to be a warp one
    assert_eq!(
        eigh_steps(32, false, true, &warp_facts(LinalgForm::Auto, row())),
        []
    );
}

/// An order-32 `eigh` whose values a loop stores each iteration is in the loop body, which a launch of its own cannot be: the
/// warp row does not apply and the per-sample form stays.
#[test]
fn an_eigh_in_a_loop_body_keeps_the_per_sample_form() {
    let c = fresh();
    let leaf = |name: &str| {
        let fields = format!(
            "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
        );
        make(c, "Leaf", "f64", &[32, 32], &[], &fields)
    };
    let op = |kind: &str, shape: &[i64], ops: &[u32]| {
        let fields = format!("((\"kind\", \"{kind}\"), (\"literal\", None))");
        make(c, "Op", "f64", shape, ops, &fields)
    };
    let a = leaf("A");
    let index = make(
        c,
        "LoopIndex",
        "int32",
        &[],
        &[],
        "((\"depth\", 0), (\"name\", \"_\"), (\"bounds\", (0, 3)))",
    );
    let carry = make(
        c,
        "LoopCarry",
        "f64",
        &[32, 32],
        &[],
        "((\"depth\", 0), (\"slot\", 0), (\"name\", \"s\"))",
    );
    // the matrix read by the factorisation changes with the carry, so the factorisation is part of the body
    let sum = op("add", &[32, 32], &[carry, a]);
    let values = op("eigh_w", &[32], &[op("eigh", &[32, 32], &[sum])]);
    let store = make(
        c,
        "Assign",
        "f64",
        &[32],
        &[values],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"y\"))",
    );
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[a],
        nexts: &[sum],
        range: (0, 3, 1),
        body_sinks: &[store],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let looped = unsafe { &mut *c }.build_loop(&parts).unwrap();
    let facts = warp_facts(LinalgForm::Auto, vec![warp_row()]);
    assert_eq!(
        stages(unsafe { &mut *c }, &[looped], &facts).unwrap(),
        Stages::Whole
    );
    unsafe { rx_ctx_free(c.cast()) };
}

/// Oracle: the design written by hand: a minimum in sample order into a plane that states a winner plane is one launch that folds
/// and a second that records the winners; the same minimum under any order, or without a stated winner plane, is one launch.
#[test]
fn a_minimum_in_sample_order_with_a_winner_plane_is_followed_by_a_launch_that_records_its_winners()
{
    let c = fresh();
    let x = read(c, "x");
    let key = make(
        c,
        "Leaf",
        "i32",
        &[],
        &[],
        "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"key\"), (\"quantity\", None), (\"wire_index\", 1), (\"sorted\", False))",
    );
    let fold = |order: &str| {
        let fields = format!(
            "((\"kind\", \"update\"), (\"name\", \"best\"), (\"role\", \"plane_out\"), (\"op\", \"min\"), (\"order\", \"{order}\"), (\"reduced\", None), (\"axes\", ((\"bin\", 4),)))"
        );
        make(c, "Update", "f64", &[], &[x, key], &fields)
    };
    let (in_sample_order, in_any_order) = (fold("sample"), fold("any"));
    let mut ranked = facts();
    ranked.winners = vec![("best_winner".into(), "best".into())];
    let found = stages(unsafe { &mut *c }, &[in_sample_order], &ranked).unwrap();
    let Stages::Cut(cut) = found else {
        panic!("not cut: {found:?}")
    };
    assert_eq!(cut.stages.len(), 2);
    assert_eq!(cut.stages[0].sinks.len(), 1);
    let record = cut.stages[1].sinks[0];
    let (name, op) = unsafe {
        let ctx = &*c;
        (
            ctx.str_field(record, "name").unwrap(),
            ctx.str_field(record, "op").unwrap(),
        )
    };
    assert_eq!((name.as_str(), op.as_str()), ("best_winner", "min"));
    let found = stages(unsafe { &mut *c }, &[in_any_order], &ranked).unwrap();
    assert_eq!(found, Stages::Whole);
    let found = stages(unsafe { &mut *c }, &[in_sample_order], &facts()).unwrap();
    assert_eq!(found, Stages::Whole);
    unsafe { rx_ctx_free(c.cast()) };
}

/// Oracle: the core manifest's `UPDATE_ORDERS`, read from the manifest: every order reaches its own arm of the winner record:
/// a minimum in the sample order into a plane that states a winner plane gets the launch that records its winners, in any
/// order it does not.
#[test]
fn every_update_order_of_the_manifest_reaches_its_arm_of_the_winner_record() {
    let orders = raptor_ir::consts::names("UPDATE_ORDERS").unwrap();
    assert!(orders.len() >= 2, "{orders:?}");
    for order in orders {
        let records = match order {
            "sample" => true,
            "any" => false,
            other => panic!("an update order this row has no arm for: {other}"),
        };
        let c = fresh();
        let x = read(c, "x");
        let key = make(
            c,
            "Leaf",
            "i32",
            &[],
            &[],
            "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"key\"), (\"quantity\", None), (\"wire_index\", 1), (\"sorted\", False))",
        );
        let fields = format!(
            "((\"kind\", \"update\"), (\"name\", \"best\"), (\"role\", \"plane_out\"), (\"op\", \"min\"), (\"order\", \"{order}\"), (\"reduced\", None), (\"axes\", ((\"bin\", 4),)))"
        );
        let fold = make(c, "Update", "f64", &[], &[x, key], &fields);
        let mut ranked = facts();
        ranked.winners = vec![("best_winner".into(), "best".into())];
        let found = stages(unsafe { &mut *c }, &[fold], &ranked).unwrap();
        let recorded = matches!(&found, Stages::Cut(cut) if cut.stages.len() == 2);
        assert_eq!(recorded, records, "order {order}: {found:?}");
        unsafe { rx_ctx_free(c.cast()) };
    }
}

/// Oracle: the integer table's rows: the launch that records the winners writes sample numbers of the unsigned plane of the stated
/// index width's bits, cast from the sample.
#[test]
fn the_winners_are_recorded_in_the_unsigned_plane_of_the_stated_index_width() {
    for (bits, samples) in [(32, "uint32"), (64, "uint64")] {
        let c = fresh();
        let x = read(c, "x");
        let key = make(
            c,
            "Leaf",
            "i32",
            &[],
            &[],
            "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"key\"), (\"quantity\", None), (\"wire_index\", 1), (\"sorted\", False))",
        );
        let fold = make(
            c,
            "Update",
            "f64",
            &[],
            &[x, key],
            "((\"kind\", \"update\"), (\"name\", \"best\"), (\"role\", \"plane_out\"), (\"op\", \"min\"), (\"order\", \"sample\"), (\"reduced\", None), (\"axes\", ((\"bin\", 4),)))",
        );
        let mut ranked = facts();
        ranked.winners = vec![("best_winner".into(), "best".into())];
        ranked.index_width = rcore::integers::IndexWidth::of_bits(bits).unwrap();
        let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[fold], &ranked).unwrap() else {
            panic!("{bits}: not cut")
        };
        let ctx = unsafe { &*c };
        let record = &ctx.nodes[cut.stages[1].sinks[0] as usize];
        let sample = &ctx.nodes[record.ops[0] as usize];
        assert_eq!(record.dtype, samples, "{bits}: the winner plane's dtype");
        assert_eq!(sample.dtype, samples, "{bits}: the sample number's dtype");
        unsafe { rx_ctx_free(c.cast()) };
    }
}

/// Oracle: the design written by hand: a kernel that stores into a plane, records the winners of that plane's elements itself and
/// reads them is four launches: the store of the values with the reset of the winners, the fold of the sample numbers, and the read.
#[test]
fn a_winner_plane_a_kernel_writes_and_reads_is_written_in_the_launches_before_its_readers() {
    let c = fresh();
    let leaf = |kind: &str, role: &str, name: &str, dtype: &str| {
        let fields = format!(
            "((\"kind\", \"{kind}\"), (\"role\", \"{role}\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
        );
        make(c, "Leaf", dtype, &[], &[], &fields)
    };
    let x = leaf("vocab_read", "plane_in", "x", "f64");
    let key = leaf("vocab_read", "plane_in", "key", "i32");
    let at = |plane: &str, dtype: &str| {
        let table = leaf("table_read", "lookup", plane, dtype);
        make(
            c,
            "At",
            dtype,
            &[],
            &[table, key],
            "((\"edge\", \"unchecked\"),)",
        )
    };
    let write = |name: &str, op: &str, value: u32, dtype: &str| {
        let fields = format!(
            "((\"kind\", \"update\"), (\"name\", \"{name}\"), (\"role\", \"plane_out\"), (\"op\", \"{op}\"), (\"order\", \"any\"), (\"reduced\", None), (\"axes\", ((\"bin\", 4),)))"
        );
        make(c, "Update", dtype, &[], &[value, key], &fields)
    };
    let winner = at("held_winner", "i32");
    let value = write("held", "store", x, "f64");
    let reset = write("held_winner", "store", key, "i32");
    let record = write("held_winner", "min", at("held", "f64"), "f64");
    let seed = make(
        c,
        "Assign",
        "i32",
        &[],
        &[winner],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"out\"))",
    );
    let sinks = [seed, record, reset, value];
    let mut ranked = facts();
    ranked.winners = vec![("held_winner".into(), "held".into())];
    let found = stages(unsafe { &mut *c }, &sinks, &ranked).unwrap();
    let Stages::Cut(cut) = found else {
        panic!("not cut: {found:?}")
    };
    let launches: Vec<Vec<u32>> = cut.stages.iter().map(|s| s.sinks.clone()).collect();
    assert_eq!(launches, [vec![reset, value], vec![record], vec![seed]]);
    assert_eq!(
        stages(unsafe { &mut *c }, &sinks, &facts()).unwrap(),
        Stages::Whole
    );
    unsafe { rx_ctx_free(c.cast()) };
}

/// Oracle: the ordered keyed add `acc[key] += x` written by hand. A target that runs its samples in sample order keeps it as one kernel;
/// any other target cuts it into the stages of the ordered scatter.
#[test]
fn an_ordered_keyed_add_is_one_kernel_where_the_samples_run_in_sample_order() {
    let c = fresh();
    let x = read(c, "x");
    let key = make(
        c,
        "Leaf",
        "i32",
        &[],
        &[],
        "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"key\"), (\"quantity\", None), (\"wire_index\", 1), (\"sorted\", False))",
    );
    let fields = "((\"kind\", \"update\"), (\"name\", \"acc\"), (\"role\", \"plane_out\"), (\"op\", \"add\"), (\"summation\", \"plain\"), (\"order\", \"sample\"), (\"reduced\", None), (\"axes\", ((\"bin\", 9),)))";
    let add = make(c, "Update", "f64", &[], &[x, key], fields);
    let serial = StageFacts {
        serial: true,
        ..facts()
    };
    assert_eq!(
        stages(unsafe { &mut *c }, &[add], &serial).unwrap(),
        Stages::Whole
    );
    assert!(matches!(
        stages(unsafe { &mut *c }, &[add], &facts()).unwrap(),
        Stages::Cut(_)
    ));
    unsafe { rx_ctx_free(c.cast()) };
}

/// A sum of `x` over the samples of a key that keeps the axes `kept` (a text of pairs), the key being the sample index.
fn keyed_sum(c: *mut Ctx, x: u32, kept: &str) -> u32 {
    let sample = make(c, "SampleIndex", "i32", &[], &[], "()");
    let count = make(c, "Const", "i32", &[], &[], "((\"literal\", 6),)");
    let fields = format!(
        "((\"op\", \"sum\"), (\"value\", #0), (\"key\", #1), (\"count\", #2), (\"contract\", \"auto\"), (\"kept\", {kept}), (\"grid\", {kept}))"
    );
    unsafe { &mut *c }
        .new_node("ReduceSamples", &fields, &[x, sample, count])
        .unwrap()
}

/// The store of `value` into the plane `v` with the kept axes `axes` (a text of pairs) at the sample index.
fn store_by_key(c: *mut Ctx, value: u32, axes: &str, coordinates: &[u32]) -> u32 {
    let fields = format!(
        "((\"kind\", \"update\"), (\"name\", \"v\"), (\"role\", \"plane_out\"), (\"op\", \"store\"), (\"edge\", \"unchecked\"), (\"axes\", {axes}))"
    );
    let mut operands = vec![value];
    operands.extend(coordinates);
    make(c, "Update", "f64", &[], &operands, &fields)
}

/// A store of a value around a keyed sum, at the kept coordinate of the plane, is a stage over the keys after the stage that folds
/// the sum; its sinks read the keyed plane at the stage's own index and no sample.
#[test]
fn a_per_key_store_is_a_stage_over_the_keys_after_the_keyed_fold() {
    let c = fresh();
    let x = read(c, "x");
    let kept = "((\"a\", 3),)";
    let sum = keyed_sum(c, x, kept);
    let one = make(c, "Const", "f64", &[], &[], "((\"literal\", 1.0),)");
    let shifted = make(
        c,
        "Op",
        "f64",
        &[],
        &[sum, one],
        "((\"kind\", \"add\"), (\"literal\", None))",
    );
    let sample = make(c, "SampleIndex", "i32", &[], &[], "()");
    let store = store_by_key(c, shifted, kept, &[sample]);
    let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[store], &facts()).unwrap() else {
        panic!("not cut")
    };
    let spaces: Vec<Space> = cut.stages.iter().map(|s| s.space.clone()).collect();
    assert_eq!(
        spaces,
        [
            Space::Samples,
            Space::Keys(vec![(Some("a".into()), Some(3))])
        ]
    );
    assert_eq!(cut.keyed.len(), 1);
    assert_eq!(cut.keyed[0].kept, [(Some("a".into()), Some(3))]);
    assert!(cut.stages[1].team.is_none());
    unsafe { rx_ctx_free(c.cast()) };
}

/// A store of a value that reads a keyed sum and a per-sample leaf is per sample, and so is one whose plane keeps other axes than the
/// sum: no stage over the keys.
#[test]
fn a_store_that_is_not_per_key_over_the_planes_axes_is_no_keys_stage() {
    let c = fresh();
    let x = read(c, "x");
    let sum = keyed_sum(c, x, "((\"a\", 3),)");
    let sample = make(c, "SampleIndex", "i32", &[], &[], "()");
    let mixed = make(
        c,
        "Op",
        "f64",
        &[],
        &[sum, x],
        "((\"kind\", \"mul\"), (\"literal\", None))",
    );
    let size = store_by_key(c, mixed, "((\"a\", 3),)", &[sample]);
    let other_axes = store_by_key(c, sum, "((\"b\", 3),)", &[sample]);
    for sink in [size, other_axes] {
        let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[sink], &facts()).unwrap() else {
            panic!("not cut")
        };
        assert!(cut.stages.iter().all(|s| s.space == Space::Samples));
    }
    unsafe { rx_ctx_free(c.cast()) };
}

/// The value of an integer expression of a stage's text, each slot bound as the target binds it in a stage over keys: the sample
/// index is the key, the sample count is the count of keys, and a plane's extent is its own length.
fn index_at(c: &Ctx, node: u32, (key, keys, length): (i64, i64, i64)) -> i64 {
    let record = &c.nodes[node as usize];
    let class = c.table.classes[record.class].name.as_str();
    let operand = |k: usize| index_at(c, record.ops[k], (key, keys, length));
    match (class, c.str_field(node, "kind").ok().as_deref()) {
        ("SampleIndex", _) => key,
        ("AxisExtent", _) => length,
        ("Leaf", _) if c.str_field(node, "role").is_ok_and(|r| r == "nsamples") => keys,
        ("Const", _) => match c.field(node, "literal").unwrap() {
            raptor_ir::value::Val::Int(n) => n as i64,
            other => panic!("an index constant of {other:?}"),
        },
        (_, Some("cast")) => operand(0),
        (_, Some("add")) => operand(0) + operand(1),
        (_, Some("sub")) => operand(0) - operand(1),
        (_, Some("mul")) => operand(0) * operand(1),
        (_, Some("div")) => operand(0) / operand(1),
        other => panic!("no index rule for {other:?}"),
    }
}

/// The reads of keyed cells under the node: the index each `At` reads its plane at.
fn cell_reads(c: &Ctx, root: u32) -> Vec<u32> {
    let (mut stack, mut seen, mut found) = (vec![root], std::collections::HashSet::new(), vec![]);
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let record = &c.nodes[node as usize];
        if c.table.classes[record.class].name == "At" {
            found.push(record.ops[1]);
        }
        stack.extend(record.ops.iter().copied());
    }
    found
}

/// Oracle: the layout the keyed fold writes, by hand: component `k` of key `j` at `j + k * keys`, the keys counted over the run's
/// samples (8 rows of 64 columns). A stage over the keys, whose sample count is the count of keys, reads component `k` of key `j`
/// at that same place, so the stride is the plane's count of keys and not a quotient of the stage's own sample count.
#[test]
fn a_stage_over_the_keys_reads_each_component_of_a_keyed_vector_where_the_fold_wrote_it() {
    let c = fresh();
    let fields = "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"v\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))";
    let v = make(c, "Leaf", "f64", &[3], &[], fields);
    let samples = make(
        c,
        "Leaf",
        "i32",
        &[],
        &[],
        "((\"kind\", \"nsamples\"), (\"role\", \"nsamples\"), (\"name\", \"n_samples\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))",
    );
    let columns = make(c, "Const", "i32", &[], &[], "((\"literal\", 64),)");
    let div = "((\"kind\", \"div\"), (\"literal\", None))";
    let count = make(c, "Op", "i32", &[], &[samples, columns], div);
    let sample = make(c, "SampleIndex", "i32", &[], &[], "()");
    let key = make(c, "Op", "i32", &[], &[sample, columns], div);
    let kept = "((\"row\", None),)";
    let grid = "((\"row\", None), (\"col\", 64))";
    let reduce = format!(
        "((\"op\", \"sum\"), (\"value\", #0), (\"key\", #1), (\"count\", #2), (\"contract\", \"auto\"), (\"kept\", {kept}), (\"grid\", {grid}))"
    );
    let sum = unsafe { &mut *c }
        .new_node("ReduceSamples", &reduce, &[v, key, count])
        .unwrap();
    let dot = "((\"kind\", \"dot\"), (\"literal\", None))";
    let value = make(c, "Op", "f64", &[], &[sum, sum], dot);
    let store = store_by_key(c, value, kept, &[key]);
    let Stages::Cut(cut) = stages(unsafe { &mut *c }, &[store], &facts()).unwrap() else {
        panic!("not cut")
    };
    let over_keys = cut
        .stages
        .iter()
        .find(|s| matches!(s.space, Space::Keys(_)))
        .expect("a stage over the keys");
    let (keys, width) = (8, 3);
    let reads = cell_reads(unsafe { &*c }, over_keys.sinks[0]);
    assert_eq!(reads.len(), width as usize, "one read per component");
    for j in 0..keys {
        let mut at: Vec<i64> = reads
            .iter()
            .map(|&r| index_at(unsafe { &*c }, r, (j, keys, width * keys)))
            .collect();
        at.sort_unstable();
        assert_eq!(at, [j, j + keys, j + 2 * keys], "key {j}");
    }
    unsafe { rx_ctx_free(c.cast()) };
}
