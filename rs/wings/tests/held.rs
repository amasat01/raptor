//! The held plan: where a value above the fold threshold lives, the planes held values take by liveness, and the stack figure
//! that no longer counts them. Oracle: the rules of the plan written by hand (classes, closed intervals, one class per plane).
use raptor_door::decl::{
    rw_held_stage, rx_ctx_free, rx_ctx_new, RW_HELD_CLASS_FRAME, RW_HELD_CLASS_IN_MEMORY,
};
use raptor_ir::record::Ctx;
use raptor_ir::value::{ttype_val, Val};
use raptor_wings::blocks::LinalgForm;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{
    held_plan, HeldDtype, HeldLayout, HeldPlane, HeldStage, HeldStores, HeldUnit,
};
use raptor_wings::stages::{stages, StageFacts, Stages};
use raptor_wings::team::TeamLimits;
use raptor_wings::working_set::working_set_bytes;

/// The build's loop-rolling threshold on every backend, which the working-set figure reads for rolled sites.
const ROLLED_FOLD_MIN: i64 = 16;

/// A fresh context with the kinds declared.
fn fresh() -> &'static mut Ctx {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    assert_eq!(unsafe { rw_declare_kinds(c) }, 0);
    unsafe { &mut *c }
}

/// A per-sample input plane of `n x n` reals.
fn input(c: &mut Ctx, name: &str, n: i64) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", &[n, n], None, &[], &fields).unwrap()
}

/// The op `kind` over two `n x n` operands.
fn op(c: &mut Ctx, kind: &str, a: u32, b: u32) -> u32 {
    let n = c.nodes[a as usize].shape[0];
    let fields = format!("(('kind', '{kind}'), ('literal', None))");
    c.make("Op", "f64", &[n, n], None, &[a, b], &fields)
        .unwrap()
}

/// A store of the whole value into the mutable `name`.
fn assign(c: &mut Ctx, name: &str, value: u32) -> u32 {
    let shape = c.nodes[value as usize].shape.clone();
    let fields = format!("(('kind', 'assign'), ('name', '{name}'), ('role', 'mutable'))");
    c.make("Assign", "f64", &shape, None, &[value], &fields)
        .unwrap()
}

/// The planes of the sinks' held plan.
fn planes(c: &mut Ctx, sinks: &[u32]) -> Vec<HeldPlane> {
    held_plan(c, sinks, HeldUnit::Sample, &[]).unwrap().1
}

/// Whether the walk under the sinks binds a held plane by a lookup leaf.
fn binds_a_held_plane(c: &Ctx, sinks: &[u32]) -> bool {
    let mut stack = sinks.to_vec();
    let mut seen = std::collections::HashSet::new();
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let lookup = c.str_field(node, "kind").is_ok_and(|k| k == "table_read")
            && c.str_field(node, "role").is_ok_and(|r| r == "lookup");
        if lookup {
            return true;
        }
        stack.extend(c.nodes[node as usize].ops.iter().copied());
    }
    false
}

/// Oracle: the classes of section 3 (probe P1's eight walks): at n = 4 nothing is above the threshold; at n = 33 an elementwise
/// value with one store is written straight, and so is one of values in memory stored twice (each store computes it at its own
/// index); a product stored into a plane that is not scratch is held.
#[test]
fn the_eight_walks_of_the_placement_probe_hold_what_the_classes_say() {
    for (n, kind, readers, held) in [
        (4, "add", 1, 0),
        (4, "add", 2, 0),
        (4, "mm", 1, 0),
        (4, "mm", 2, 0),
        (33, "add", 1, 0),
        (33, "add", 2, 0),
        (33, "mm", 1, 1),
        (33, "mm", 2, 1),
    ] {
        let c = fresh();
        let (a, b) = (input(c, "a", n), input(c, "b", n));
        let value = op(c, kind, a, b);
        let sinks: Vec<u32> = (0..readers)
            .map(|k| assign(c, &format!("y{k}"), value))
            .collect();
        let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
        assert_eq!(
            found.len(),
            held,
            "n={n} {kind} read {readers} times: {found:?}"
        );
        assert_eq!(
            binds_a_held_plane(c, &made),
            held > 0,
            "n={n} {kind} read {readers} times"
        );
        assert_eq!(
            made == sinks,
            held == 0,
            "n={n} {kind} read {readers} times"
        );
        unsafe { rx_ctx_free((c as *mut Ctx).cast()) };
    }
}

/// Oracle: the ruling of 64 elements, by hand: a product read whole by two sums (held whenever the plan decides it) of 8 x 8 = 64 elements
/// stays in the thread, of 9 x 9 = 81 is held in one plane of 81, and so is a rank-three value of 2 x 4 x 8 = 64 against one of
/// 2 x 5 x 9 = 90.
#[test]
fn a_matrix_of_at_most_64_elements_stays_in_the_thread_and_a_larger_one_is_held() {
    for (shape, held) in [
        (vec![8, 8], vec![]),
        (vec![9, 9], vec![81]),
        (vec![2, 4, 8], vec![]),
        (vec![2, 5, 9], vec![90]),
    ] {
        let c = fresh();
        let fields = |name: &str| {
            format!(
                "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
            )
        };
        let a = c
            .make("Leaf", "f64", &shape, None, &[], &fields("a"))
            .unwrap();
        let b = c
            .make("Leaf", "f64", &shape, None, &[], &fields("b"))
            .unwrap();
        let value = c
            .make(
                "Op",
                "f64",
                &shape,
                None,
                &[a, b],
                "(('kind', 'mul'), ('literal', None))",
            )
            .unwrap();
        let sinks: Vec<u32> = (0..2)
            .map(|k| {
                let sum = c.make_op("sum", &[value], &Val::None).unwrap();
                assign(c, &format!("y{k}"), sum)
            })
            .collect();
        let found = planes(c, &sinks);
        assert_eq!(
            found.iter().map(|p| p.size).collect::<Vec<_>>(),
            held,
            "{shape:?}: {found:?}"
        );
        unsafe { rx_ctx_free((c as *mut Ctx).cast()) };
    }
}

/// Oracle: R2 by hand on the tangent stage of eigh(w, V) at n = 33, five matrices each read by the next: two live at once, so two
/// planes of 1089 elements hold the five.
#[test]
fn five_chained_matrices_of_order_33_take_two_planes_of_1089() {
    let c = fresh();
    let (v, d) = (input(c, "v", 33), input(c, "d", 33));
    let mut value = op(c, "mm", v, d);
    for _ in 0..4 {
        value = op(c, "mm", value, d);
    }
    let sink = assign(c, "out", value);
    let found = planes(c, &[sink]);
    assert_eq!(
        found.iter().map(|p| p.size).collect::<Vec<_>>(),
        [1089, 1089],
        "{found:?}"
    );
    assert!(
        found.iter().all(|p| p.unit == HeldUnit::Sample),
        "{found:?}"
    );
}

/// Oracle: R2 by hand: the intervals are closed, so `out = l * r` is live where `l` and `r` are read last and takes neither's plane.
#[test]
fn a_result_never_takes_the_plane_of_an_operand() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let (l, r) = (op(c, "mm", a, b), op(c, "mm", b, a));
    let out = op(c, "mm", l, r);
    let sinks = [
        assign(c, "l", l),
        assign(c, "r", r),
        assign(c, "o1", out),
        assign(c, "o2", out),
    ];
    assert_eq!(planes(c, &sinks).len(), 3);
}

/// The cells a stage cut from a unit reads: a vector of 33 reads of parameter cells, each at its role constant.
fn cell_vector(c: &mut Ctx) -> u32 {
    let label = raptor_ir::consts::constant("PARAM_CELL").unwrap();
    let label = label.trim_matches('"').to_string();
    let class = |c: &Ctx, name: &str| c.table.find(name).unwrap();
    let mut reads = vec![];
    for k in 0..33 {
        let scalar = ttype_val("f64", &[], None);
        let leaf = vec![
            ("kind".to_string(), Val::Str("table_read".into())),
            ("role".to_string(), Val::Str("lookup".into())),
            ("name".to_string(), Val::Str(format!("cell_{k}"))),
            ("ttype".to_string(), scalar.clone()),
        ];
        let leaf = c.new_from(class(c, "Leaf"), &leaf).unwrap();
        let zero = vec![
            ("value".to_string(), Val::Int(0)),
            ("label".to_string(), Val::Str(label.clone())),
            ("ttype".to_string(), ttype_val("i32", &[], None)),
        ];
        let zero = c.new_from(class(c, "RoleConst"), &zero).unwrap();
        let at = vec![
            ("plane".to_string(), Val::Node(leaf)),
            ("indices".to_string(), Val::Tuple(vec![Val::Node(zero)])),
            ("edge".to_string(), Val::Str("unchecked".into())),
            ("ttype".to_string(), scalar),
        ];
        reads.push(c.new_from(class(c, "At"), &at).unwrap());
    }
    c.make_op("vec", &reads, &Val::None).unwrap()
}

/// A store, with no key, of the matrix `outer(v, v)` of the vector `v` and its rows scaled by `w`.
fn stored_outer(c: &mut Ctx, v: u32, w: u32) -> u32 {
    let product = c.make_op("outer", &[v, w], &Val::None).unwrap();
    let fields = "(('kind', 'update'), ('name', 'o'), ('role', 'plane_out'), ('op', 'store'), ('order', 'any'), ('reduced', None))";
    let value = op(c, "mm", product, product);
    c.make("Update", "f64", &[33, 33], None, &[value], fields)
        .unwrap()
}

/// Oracle: R3 by hand: every plane of a call has the unit of the stage it is called for. A stage that runs once, its matrix
/// computed from the cells the stages before it folded, holds it ONCE (the graph alone reads it as a sample's: a cell read at the
/// stage's unit index is no reduction); a stage over keys holds it per KEY; a stage over the samples per SAMPLE, a value mixing a
/// cell and a per-sample input included.
#[test]
fn every_plane_has_the_unit_of_the_stage_it_is_planned_for() {
    for unit in [HeldUnit::Once, HeldUnit::Key, HeldUnit::Sample] {
        let c = fresh();
        let cells = cell_vector(c);
        let sink = stored_outer(c, cells, cells);
        let found = held_plan(c, &[sink], unit, &[]).unwrap().1;
        assert!(
            !found.is_empty() && found.iter().all(|p| p.unit == unit),
            "{unit:?}: {found:?}"
        );
    }
    let c = fresh();
    let cells = cell_vector(c);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let per_sample = c.make("Leaf", "f64", &[33], None, &[], fields).unwrap();
    let sink = stored_outer(c, cells, per_sample);
    let found = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap().1;
    assert!(
        !found.is_empty() && found.iter().all(|p| p.unit == HeldUnit::Sample),
        "{found:?}"
    );
}

/// A stage the door does not name (a unit or a layout code) is refused by name by the plan
/// and by the class alike, and nothing is made: the two calls take the one stage tuple.
#[test]
fn a_stage_the_door_does_not_name_is_refused_by_name_by_both_calls() {
    for (unit, layout, words) in [
        (
            7,
            0,
            "unit 7 is none of RW_HELD_SAMPLE (0), RW_HELD_ONCE (1) and RW_HELD_KEY (2)",
        ),
        (
            0,
            2,
            "layout 2 is none of RW_HELD_CONTIGUOUS (0) and RW_HELD_ELEMENT_MAJOR (1)",
        ),
    ] {
        let c = fresh();
        let cells = cell_vector(c);
        let sink = stored_outer(c, cells, cells);
        let before = c.nodes.len();
        let stage = rw_held_stage {
            unit,
            layout,
            frame_bytes: 0,
            stores: raptor_door::decl::RW_HELD_STORES_SLICED,
        };
        let (mut made, mut count, mut npl) = ([0u32; 1], 0usize, 0usize);
        let mut planes = [unsafe { std::mem::zeroed::<raptor_door::decl::rw_held_plane>() }; 4];
        let status = unsafe {
            raptor_wings::held::rw_held_plan(
                c,
                &sink,
                1,
                &stage,
                c"".as_ptr(),
                made.as_mut_ptr(),
                1,
                &mut count,
                planes.as_mut_ptr(),
                4,
                &mut npl,
                std::ptr::null_mut(),
            )
        };
        let why = c.err.to_string_lossy().to_string();
        assert_eq!(status, 1, "{why}");
        assert!(why.contains(words), "{why}");
        assert_eq!(c.nodes.len(), before);
        let mut class = -1;
        let status =
            unsafe { raptor_wings::held::rw_held_class(c, &sink, 1, &stage, sink, &mut class) };
        let why = c.err.to_string_lossy().to_string();
        assert_eq!((status, class), (1, -1), "{why}");
        assert!(why.contains(words), "{why}");
    }
}

/// Oracle: section 3.1 by hand: a carried matrix of a loop takes two planes, the carry and its next value.
#[test]
fn a_carried_matrix_takes_two_planes() {
    let c = fresh();
    let x = input(c, "x", 33);
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let carry = c
        .make(
            "LoopCarry",
            "f64",
            &[33, 33],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'c'))",
        )
        .unwrap();
    let next = op(c, "mm", carry, x);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[x],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    let (made, found, _) = held_plan(c, &[lp], HeldUnit::Sample, &[]).unwrap();
    assert_eq!(
        found.iter().map(|p| p.size).collect::<Vec<_>>(),
        [1089, 1089],
        "{found:?}"
    );
    assert_ne!(made, [lp]);
}

/// Oracle: section 3.1 by hand on the adjoint stage of chol(L) at n = 33 (a product of team results, then an elementwise value
/// stored whole): nothing of it is on the stack.
#[test]
fn the_cholesky_adjoint_stage_of_order_33_holds_nothing_on_its_stack() {
    let c = fresh();
    let (l, g) = (input(c, "l", 33), input(c, "g", 33));
    let product = op(c, "mm", l, g);
    let scaled = op(c, "mul", product, l);
    let sink = assign(c, "out", scaled);
    let order = [l, g, product, scaled, sink];
    assert_eq!(
        working_set_bytes(c, &order, Some(ROLLED_FOLD_MIN), "auto").unwrap(),
        0
    );
}

/// Oracle: section 3.3: a real of another width than the unit's is counted; f32 and f64 values never share a plane, and a kernel
/// of one real width holds no plane of another.
#[test]
fn reals_of_two_widths_never_share_a_plane_and_one_width_holds_no_other() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let wide = op(c, "mm", a, b);
    let first = assign(c, "w", wide);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'n'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let narrow_in = c.make("Leaf", "f32", &[33, 33], None, &[], fields).unwrap();
    let narrow = c
        .make(
            "Op",
            "f32",
            &[33, 33],
            None,
            &[narrow_in, narrow_in],
            "(('kind', 'mm'), ('literal', None))",
        )
        .unwrap();
    let second = c
        .make(
            "Assign",
            "f32",
            &[33, 33],
            None,
            &[narrow],
            "(('kind', 'assign'), ('name', 'f'), ('role', 'mutable'))",
        )
        .unwrap();
    let found = planes(c, &[first, second]);
    let elements: Vec<&str> = found.iter().map(|p| p.element.as_str()).collect();
    assert_eq!(elements, ["f64", "f32"], "{found:?}");
    let other_width = planes(c, &[first])
        .iter()
        .filter(|p| p.element != "f64")
        .count();
    assert_eq!(other_width, 0);
}

/// A per-sample input of `n` reals, or a scalar when `n` is 0.
fn vector(c: &mut Ctx, name: &str, n: i64) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    let shape: &[i64] = if n == 0 { &[] } else { &[n] };
    c.make("Leaf", "f64", shape, None, &[], &fields).unwrap()
}

/// The op `kind` over the operands, of the type of the first.
fn op_of(c: &mut Ctx, kind: &str, operands: &[u32]) -> u32 {
    let shape = c.nodes[operands[0] as usize].shape.clone();
    let fields = format!("(('kind', '{kind}'), ('literal', None))");
    c.make("Op", "f64", &shape, None, operands, &fields)
        .unwrap()
}

/// `value` placed in the scratch window `hwd0` as placement places it: a `resident` op over the value and the window's leaf.
fn in_window(c: &mut Ctx, value: u32) -> u32 {
    let window = "(('kind', 'vocab_read'), ('name', 'hwd0'), ('quantity', None), ('role', 'wide_in'), ('sorted', False), ('wire_index', 0), ('axes', ()))";
    let leaf = c.make("Leaf", "f64", &[], None, &[], window).unwrap();
    let shape = c.nodes[value as usize].shape.clone();
    c.make(
        "Op",
        "f64",
        &shape,
        None,
        &[value, leaf],
        "(('kind', 'resident'), ('literal', 'hwd0'))",
    )
    .unwrap()
}

/// Oracle: section 4 (what placement leaves is held) on the ordered block sum at 4100 elements: the product placement put in its
/// window is written there, so nothing is held and the sinks come back as given.
#[test]
fn a_product_placement_put_in_a_window_is_written_there_and_never_held() {
    let c = fresh();
    let (j, r) = (vector(c, "j", 4100), vector(c, "r", 0));
    let product = op_of(c, "mul", &[j, r]);
    let placed = in_window(c, product);
    let first = c
        .make(
            "Op",
            "f64",
            &[],
            None,
            &[placed],
            "(('kind', 'component'), ('literal', 0))",
        )
        .unwrap();
    let sink = assign(c, "out", first);
    let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &["hwd0".into()]).unwrap();
    assert_eq!(found, [], "the product is the window's");
    assert_eq!(made, [sink]);
}

/// Oracle: section 4 on the masked fill at 512 elements: a vector built by `set_component_at` in a loop whose slot placement put
/// in a window (its initial value placed there), then scaled, shifted and stored through the window: the slot, its next value,
/// the loop's value and every value placed are the window's, so nothing is held.
#[test]
fn a_carried_vector_placement_put_in_a_window_and_its_values_are_never_held() {
    let c = fresh();
    let (a, b, s) = (vector(c, "a", 512), vector(c, "b", 512), vector(c, "s", 0));
    let init = op_of(c, "mul", &[a, b]);
    let placed_init = in_window(c, init);
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 512)))",
        )
        .unwrap();
    let carry = c
        .make(
            "LoopCarry",
            "f64",
            &[512],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'c'))",
        )
        .unwrap();
    let next = op_of(c, "set_component_at", &[carry, index, s]);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[placed_init],
        nexts: &[next],
        range: (0, 512, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    let built = c
        .make(
            "LoopValue",
            "f64",
            &[512],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    let scaled = op_of(c, "mul", &[built, a]);
    let placed_scaled = in_window(c, scaled);
    let shifted = op_of(c, "add", &[placed_scaled, s]);
    let placed_shifted = in_window(c, shifted);
    let sink = assign(c, "bf", placed_shifted);
    let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &["hwd0".into()]).unwrap();
    assert_eq!(found, [], "the vector and its values are the window's");
    assert_eq!(made, [sink]);
}

/// Oracle: the thread form keeps a factorisation no loop reads as its work struct (section 4): the values-only eigen solve of
/// order 32 holds no plane for the `eigh` node, and its parts above the threshold follow the ordinary rules: `w`, a vector, is
/// placement's and takes no plane; `V`, read by two stores, takes one plane of 1024.
#[test]
fn a_factorisation_no_loop_reads_is_never_held_and_its_parts_follow_the_ordinary_rules() {
    for (part, stores, sizes) in [("eigh_w", 1, vec![]), ("eigh_v", 2, vec![1024])] {
        let c = fresh();
        let a = input(c, "A", 32);
        let factor = c
            .make(
                "Op",
                "f64",
                &[32, 32],
                None,
                &[a],
                "(('kind', 'eigh'), ('literal', None))",
            )
            .unwrap();
        let shape: &[i64] = if part == "eigh_w" { &[32] } else { &[32, 32] };
        let fields = format!("(('kind', '{part}'), ('literal', None))");
        let value = c
            .make("Op", "f64", shape, None, &[factor], &fields)
            .unwrap();
        let info = c
            .make(
                "Op",
                "int32",
                &[],
                None,
                &[factor],
                "(('kind', 'eigh_info'), ('literal', None))",
            )
            .unwrap();
        let mut sinks: Vec<u32> = (0..stores)
            .map(|k| assign(c, &format!("y{k}"), value))
            .collect();
        sinks.push(
            c.make(
                "Assign",
                "int32",
                &[],
                None,
                &[info],
                "(('kind', 'assign'), ('name', 'info'), ('role', 'mutable'))",
            )
            .unwrap(),
        );
        let found = planes(c, &sinks);
        let held: Vec<i64> = found.iter().map(|p| p.size).collect();
        assert_eq!(held, sizes, "{part} read {stores} times: {found:?}");
    }
}

/// A loop over 512 trips carrying `slots` matrices of 33 x 33 reals, each initialised from the inputs, whose next values `step` gives
/// from the carries, the loop index and the scalar input `s`; the first slot's value after the loop is stored whole. The planes
/// of its plan.
fn carried_matrices(
    slots: usize,
    step: fn(&mut Ctx, &[u32], u32, u32) -> Vec<u32>,
) -> Vec<HeldPlane> {
    let c = fresh();
    let (a, b, s) = (input(c, "a", 33), input(c, "b", 33), vector(c, "s", 0));
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 512)))",
        )
        .unwrap();
    let carries: Vec<u32> = (0..slots)
        .map(|slot| {
            let fields = format!("(('depth', 0), ('slot', {slot}), ('name', 'c{slot}'))");
            c.make("LoopCarry", "f64", &[33, 33], None, &[], &fields)
                .unwrap()
        })
        .collect();
    let inits: Vec<u32> = (0..slots).map(|_| op_of(c, "mul", &[a, b])).collect();
    let nexts = step(c, &carries, index, s);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &carries,
        inits: &inits,
        nexts: &nexts,
        range: (0, 512, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    let value = c
        .make(
            "LoopValue",
            "f64",
            &[33, 33],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    let sink = assign(c, "bf", value);
    planes(c, &[sink])
}

/// Oracle: R2 by hand: a carry the trip also reads whole (the second carry adds it) cannot be overwritten before that read, so
/// its next value keeps a plane of its own: the two initial values, the two slots and their two next values are live at the
/// loop at once, six planes, the value after the loop reusing the first.
#[test]
fn a_carry_read_whole_in_its_trip_keeps_a_plane_for_its_next_value() {
    let found = carried_matrices(2, |c, carries, index, s| {
        vec![
            op_of(c, "set_component_at", &[carries[0], index, s]),
            op_of(c, "add", &[carries[1], carries[0]]),
        ]
    });
    assert_eq!(found.len(), 6, "{found:?}");
}

/// Oracle: section 3, IN MEMORY, on the stepping body of the filled mask, its plane a matrix of 33 x 33: a loop of 8 trips counts in its first
/// slot and passes the mutable plane `bf`, read where it lies, unchanged through its second. That slot is the plane it reads, so
/// nothing is held and the plane's leaf is never placed.
#[test]
fn a_slot_that_passes_a_plane_read_unchanged_is_that_plane_and_never_held() {
    let c = fresh();
    let fields = "(('kind', 'vocab_read'), ('role', 'mutable'), ('name', 'bf'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let bf = c.make("Leaf", "f64", &[33, 33], None, &[], fields).unwrap();
    let (zero, one) = (
        c.make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
            .unwrap(),
        c.make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
            .unwrap(),
    );
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 8)))",
        )
        .unwrap();
    let count = c
        .make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'n'))",
        )
        .unwrap();
    let passed = c
        .make(
            "LoopCarry",
            "f64",
            &[33, 33],
            None,
            &[],
            "(('depth', 0), ('slot', 1), ('name', 'p'))",
        )
        .unwrap();
    let counted = op_of(c, "add", &[count, one]);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[count, passed],
        inits: &[zero, bf],
        nexts: &[counted, passed],
        range: (0, 8, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    let value = c
        .make(
            "LoopValue",
            "f64",
            &[],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    let sink = c
        .make(
            "Assign",
            "f64",
            &[],
            None,
            &[value],
            "(('kind', 'assign'), ('name', 'c'), ('role', 'mutable'))",
        )
        .unwrap();
    let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
    assert_eq!(found, [], "the slot is the plane bf");
    assert_eq!(made, [sink]);
}

/// Oracle: the plan holds matrices only: a vector is placement's, and one placement left in the thread stays there. A vector
/// of 512 computed entries read twice holds no plane, where a matrix of 33 x 33 read twice holds one.
#[test]
fn a_vector_placement_left_in_the_thread_is_never_held_and_a_matrix_is() {
    for (shape, held) in [(vec![512], 0), (vec![33, 33], 1)] {
        let c = fresh();
        let (x, y) = (vector(c, "x", 0), vector(c, "y", 0));
        let entry = op_of(c, "mul", &[x, y]);
        let entries = vec![entry; shape.iter().product::<i64>() as usize];
        let fields = "(('kind', 'vec'), ('literal', None))";
        let value = c.make("Op", "f64", &shape, None, &entries, fields).unwrap();
        let sinks = [assign(c, "o1", value), assign(c, "o2", value)];
        assert_eq!(planes(c, &sinks).len(), held, "{shape:?}");
    }
}

/// `value` stored into the sample's slice of the team plane `tm0_x1`.
fn team_store(c: &mut Ctx, value: u32) -> u32 {
    let index = c.make("SampleIndex", "i64", &[], None, &[], "()").unwrap();
    let fields = "(('kind', 'update'), ('role', 'plane_out'), ('name', 'tm0_x1'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))";
    c.make("TeamStore", "f64", &[], None, &[value, index], fields)
        .unwrap()
}

/// Oracle: section 3.4 on the reverse stages of lu(det) and chol(L) at 33: a team store writes its slice, so a library result (a
/// product, a solve, a field read) is written straight there, and so is a value the store writes element by element at its own
/// index: the masked product of chol(L) (an elementwise `mul`) and the transpose of chol(L)'s fifth stage. The mask of lu(det)
/// (a `vec` of selects, an assembled matrix) is held, one plane.
#[test]
fn a_library_result_and_a_value_written_by_element_go_straight_into_a_team_plane() {
    let mask = |c: &mut Ctx| {
        let (on, one, zero) = (
            c.make("Const", "bool", &[], None, &[], "(('literal', True),)")
                .unwrap(),
            c.make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
                .unwrap(),
            c.make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
                .unwrap(),
        );
        let entry = c
            .make("Select", "f64", &[], None, &[on, one, zero], "()")
            .unwrap();
        let fields = "(('kind', 'vec'), ('literal', None))";
        c.make("Op", "f64", &[33, 33], None, &vec![entry; 1089], fields)
            .unwrap()
    };
    for (kind, held) in [("mm", 0), ("mul", 0), ("transpose", 0), ("vec", 1)] {
        let c = fresh();
        let (a, b) = (input(c, "a", 33), input(c, "b", 33));
        let value = if kind == "vec" {
            mask(c)
        } else {
            op(c, kind, a, b)
        };
        let sink = team_store(c, value);
        assert_eq!(planes(c, &[sink]).len(), held, "{kind}");
    }
}

/// Oracle: R2 by hand with reads where they are evaluated, on the shape of eigh(w, V)'s tangent stage at 33: the held product
/// `S` is read by the elementwise `F * S`, which has no home of its own and is evaluated inside `F * S + G`, written straight
/// by its store. `S` is therefore read at that store, after the held product `G` is made, so the two never share a plane.
#[test]
fn a_held_value_read_through_a_value_with_no_home_lives_until_that_value_is_evaluated() {
    let c = fresh();
    let (a, b, f, x, y) = (
        input(c, "a", 33),
        input(c, "b", 33),
        input(c, "f", 33),
        input(c, "x", 33),
        input(c, "y", 33),
    );
    let s = op(c, "mm", a, b);
    let scaled = op(c, "mul", f, s);
    let g = op(c, "mm", x, y);
    let sum = op(c, "add", scaled, g);
    let sink = assign(c, "out", sum);
    let found = planes(c, &[sink]);
    assert_eq!(found.len(), 2, "S and G are live at once: {found:?}");
}

/// The nodes of kind `kind` under the sinks.
fn count_of_kind(c: &Ctx, sinks: &[u32], kind: &str) -> usize {
    let (mut stack, mut seen) = (sinks.to_vec(), std::collections::HashSet::new());
    let mut found = 0;
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        found += usize::from(c.str_field(node, "kind").is_ok_and(|k| k == kind));
        stack.extend(c.nodes[node as usize].ops.iter().copied());
    }
    found
}

/// Oracle: one value per structural key, the key the IR gives the walk the text is written from: two equal held values (two
/// `transpose(x)`, two `splat(0.0)` of separate zero constants) read at two points, with a held product made between them,
/// are one value in one plane, alive from the first birth to the last read, and the sinks come back reading it once.
#[test]
fn equal_held_values_are_one_value_in_one_plane() {
    for kind in ["transpose", "splat"] {
        let c = fresh();
        let (x, a, b) = (input(c, "x", 33), input(c, "a", 33), input(c, "b", 33));
        let twin = |c: &mut Ctx| {
            if kind == "transpose" {
                let fields = "(('kind', 'transpose'), ('literal', None))";
                c.make("Op", "f64", &[33, 33], None, &[x], fields).unwrap()
            } else {
                let zero = c
                    .make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
                    .unwrap();
                let fields = "(('kind', 'splat'), ('literal', (33, 33)))";
                c.make("Op", "f64", &[33, 33], None, &[zero], fields)
                    .unwrap()
            }
        };
        let first = twin(c);
        let first_product = op(c, "mm", first, a);
        let made_between = op(c, "mm", b, b);
        let second = twin(c);
        let second_product = op(c, "mm", second, made_between);
        let sinks = [
            assign(c, "o1", first_product),
            assign(c, "o2", second_product),
        ];
        let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
        assert_eq!(
            count_of_kind(c, &made, kind),
            1,
            "{kind}: one value, read once: {found:?}"
        );
        let names: std::collections::HashSet<&str> =
            found.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names.len(), found.len(), "{kind}: each plane listed once");
    }
}

/// Oracle: one value per structural key, by hand: the loop starts from a product that reads the second of two equal transposes, so
/// folding the transposes makes the loop again, and its value is read through two equal loop values. The sinks come back with one
/// loop, read through one value, and the planes are the ones counted before anything was made.
#[test]
fn a_loop_made_again_over_a_folded_value_stays_one_loop_under_equal_loop_values() {
    let c = fresh();
    let (x, a, b) = (input(c, "x", 33), input(c, "a", 33), input(c, "b", 33));
    let transposed = |c: &mut Ctx| op_of(c, "transpose", &[x]);
    let (first, second) = (transposed(c), transposed(c));
    let ahead = op(c, "mm", first, a);
    let init = op(c, "mm", second, b);
    let lp = steps(c, init, |c, carry| op(c, "mm", carry, carry));
    let value = |c: &mut Ctx| {
        let fields = "(('kind', 'loop_value'), ('literal', 0))";
        c.make("LoopValue", "f64", &[33, 33], None, &[lp], fields)
            .unwrap()
    };
    let (one, other) = (value(c), value(c));
    let (left, right) = (op(c, "mm", one, a), op(c, "mm", other, b));
    let sinks = [
        assign(c, "y0", ahead),
        assign(c, "y1", left),
        assign(c, "y2", right),
    ];
    let (made, _, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let loop_of = |sink: usize| down(c, made[sink], &[0, 0, 0, 0]);
    assert_eq!(
        c.nodes[loop_of(1) as usize].class,
        c.nodes[lp as usize].class
    );
    assert_eq!(loop_of(1), loop_of(2), "both sinks read the one loop");
}

/// The values of two loops of three steps started from `inits`, whose bodies hold the same nodes, as the derivative of a loop
/// stands beside the loop it was made from: the next value is `h * h`, where `h` is the square of the carry.
fn loops_of_one_body(c: &mut Ctx, inits: [u32; 2]) -> [u32; 2] {
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let carry = c
        .make(
            "LoopCarry",
            "f64",
            &[33, 33],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'x'))",
        )
        .unwrap();
    let square = op(c, "mm", carry, carry);
    let next = op(c, "mm", square, square);
    inits.map(|init| {
        let parts = raptor_ir::build::LoopParts {
            index,
            carries: &[carry],
            inits: &[init],
            nexts: &[next],
            range: (0, 3, 1),
            body_sinks: &[],
            exit_cond: None,
            exit_values: &[],
            count: None,
            count_tail: false,
            dynamic: None,
        };
        let lp = c.build_loop(&parts).unwrap();
        let fields = "(('kind', 'loop_value'), ('literal', 0))";
        c.make("LoopValue", "f64", &[33, 33], None, &[lp], fields)
            .unwrap()
    })
}

/// Oracle: the plan counted for the sinks is the plan placed, by hand: the second of two loops of one body starts from a product
/// that reads the second of two equal transposes, so folding the transposes changes what that loop starts from and nothing in
/// either body. What is made holds one transpose, the one the first product reads, and the second loop starts from it.
#[test]
fn two_loops_of_one_body_are_planned_as_they_are_placed_when_one_starts_from_a_folded_value() {
    let c = fresh();
    let (x, a, b) = (input(c, "x", 33), input(c, "a", 33), input(c, "b", 33));
    let transposed = |c: &mut Ctx| op_of(c, "transpose", &[x]);
    let (first, second) = (transposed(c), transposed(c));
    let ahead = op(c, "mm", first, a);
    let init = op(c, "mm", second, b);
    let [one, other] = loops_of_one_body(c, [a, init]);
    let sinks = [
        assign(c, "y0", ahead),
        assign(c, "y1", one),
        assign(c, "y2", other),
    ];
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let all = nodes_of_kind(c, &made, "transpose");
    assert_eq!(all.len(), 1, "one transpose in what is made: {found:?}");
    assert_eq!(
        nodes_of_kind(c, &made[..1], "transpose"),
        all,
        "the first product reads it"
    );
    assert_eq!(
        nodes_of_kind(c, &made[2..], "transpose"),
        all,
        "the second loop starts from it"
    );
}

/// The nodes of the op kind `kind` under the roots.
fn nodes_of_kind(c: &Ctx, roots: &[u32], kind: &str) -> Vec<u32> {
    let (mut stack, mut seen, mut found) =
        (roots.to_vec(), std::collections::HashSet::new(), vec![]);
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if c.str_field(node, "kind").is_ok_and(|k| k == kind) {
            found.push(node);
        }
        stack.extend(c.nodes[node as usize].ops.iter().copied());
    }
    found
}

/// Oracle: R2 by hand: a value made after the first of two loops of one body and read after the second is alive at the second
/// loop's point, where that body writes its own held values again, so it lies in no plane the body writes; nor does the second
/// loop's carry, alive while its body runs.
#[test]
fn a_value_alive_across_a_loop_takes_no_plane_the_loop_s_body_writes_when_an_earlier_loop_has_that_body(
) {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let [one, other] = loops_of_one_body(c, [a, b]);
    let after = op(c, "mm", one, a);
    let across = [
        op(c, "mm", after, a),
        op(c, "mm", after, b),
        op(c, "mm", after, after),
    ];
    let mut sinks: Vec<u32> = across
        .iter()
        .enumerate()
        .map(|(k, &v)| assign(c, &format!("y{k}"), v))
        .collect();
    let last = across.iter().fold(other, |v, &q| op(c, "mm", v, q));
    sinks.push(assign(c, "z", last));
    let (made, _, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let alive: Vec<String> = made[..3]
        .iter()
        .map(|&sink| plane_of(c, down(c, sink, &[0])).unwrap())
        .collect();
    // the sink, then a placed value and its product three times, then the loop value, read in place, and the loop
    let second = down(c, made[3], &[0; 8]);
    let loops = c.nodes[c.nodes[one as usize].ops[0] as usize].class;
    assert_eq!(c.nodes[second as usize].class, loops);
    let body = c.body_nodes(second).unwrap();
    let written: Vec<String> = body.into_iter().filter_map(|n| plane_of(c, n)).collect();
    assert!(!written.is_empty(), "the body holds its values");
    assert!(
        alive.iter().all(|plane| !written.contains(plane)),
        "alive across the second loop: {alive:?}; written by its body: {written:?}"
    );
    let carry = plane_of(c, c.nodes[second as usize].ops[0]).expect("the carry is held");
    assert!(
        !written.contains(&carry),
        "the second loop's carry in {carry:?}; written by its body: {written:?}"
    );
}

/// Oracle: R2 and the two colours of a carried slot, by hand: two loops of one body share its held values, its next value
/// among them, and each loop writes them in its own trips while its own carry is alive, so no plane the body writes is either
/// loop's carry plane. Values made after the first loop and read after the second keep the first loop's planes busy, so the
/// second loop's carry takes a plane the first loop's body has left.
#[test]
fn a_body_two_loops_share_writes_no_plane_of_either_loop_s_carry() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let [one, other] = loops_of_one_body(c, [a, b]);
    let after = op(c, "mm", one, a);
    let across = [op(c, "mm", after, a), op(c, "mm", after, b)];
    let mut sinks: Vec<u32> = across
        .iter()
        .enumerate()
        .map(|(k, &v)| assign(c, &format!("y{k}"), v))
        .collect();
    let last = across.iter().fold(other, |v, &q| op(c, "mm", v, q));
    sinks.push(assign(c, "z", last));
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let loops = c.nodes[c.nodes[one as usize].ops[0] as usize].class;
    let (mut stack, mut seen, mut placed) =
        (made.to_vec(), std::collections::HashSet::new(), vec![]);
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if c.nodes[node as usize].class == loops {
            placed.push(node);
        }
        stack.extend(c.nodes[node as usize].ops.iter().copied());
    }
    assert_eq!(placed.len(), 2, "two loops: {found:?}");
    let carry_planes: Vec<Option<String>> = placed
        .iter()
        .map(|&lp| plane_of(c, c.nodes[lp as usize].ops[0]))
        .collect();
    for &lp in &placed {
        let next = plane_of(c, c.body_roots(lp).unwrap()[0]);
        assert!(next.is_some(), "the next value is held: {found:?}");
        let body = c.body_nodes(lp).unwrap();
        let written: Vec<Option<String>> = body.into_iter().map(|n| plane_of(c, n)).collect();
        let clash: Vec<&Option<String>> = written
            .iter()
            .filter(|plane| plane.is_some() && carry_planes.contains(plane))
            .collect();
        assert!(
            clash.is_empty(),
            "the body writes {written:?}, the carries lie in {carry_planes:?}"
        );
    }
}

/// The held plane the node is placed in: the name of the plane a `resident` op binds it to, else none.
fn plane_of(c: &Ctx, node: u32) -> Option<String> {
    if !c.str_field(node, "kind").is_ok_and(|k| k == "resident") {
        return None;
    }
    c.str_field(c.nodes[node as usize].ops[1], "name").ok()
}

/// The node `k` operands down the path `path` from `node`.
fn down(c: &Ctx, node: u32, path: &[usize]) -> u32 {
    path.iter().fold(node, |n, &k| c.nodes[n as usize].ops[k])
}

/// A loop of 512 trips carrying two matrices of 33 x 33 from `inits`, each next value the product of the two carries, and its
/// two values after the loop.
fn two_carried_products(c: &mut Ctx, inits: [u32; 2]) -> [u32; 2] {
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 512)))",
        )
        .unwrap();
    let carries: Vec<u32> = (0..2)
        .map(|slot| {
            let fields = format!("(('depth', 0), ('slot', {slot}), ('name', 'c{slot}'))");
            c.make("LoopCarry", "f64", &[33, 33], None, &[], &fields)
                .unwrap()
        })
        .collect();
    let nexts = [
        op(c, "mm", carries[0], carries[1]),
        op(c, "mm", carries[1], carries[0]),
    ];
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &carries,
        inits: &inits,
        nexts: &nexts,
        range: (0, 512, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    [0, 1].map(|slot| {
        let fields = format!("(('kind', 'loop_value'), ('literal', {slot}))");
        c.make("LoopValue", "f64", &[33, 33], None, &[lp], &fields)
            .unwrap()
    })
}

/// The plane the rewritten loop under the loop value `value` gives carry `slot`: the plane its initial value is placed in.
fn slot_plane(c: &Ctx, value: u32, slot: usize) -> Option<String> {
    let lp = c.nodes[value as usize].ops[0];
    plane_of(c, c.nodes[lp as usize].ops[slot])
}

/// Oracle: the writer reads a loop's value of a held carry in the carry's slice, so the carry's plane lives until that value
/// is read last: `Q`, made after the loop while the second loop value is still to be stored, never takes the second carry's plane.
#[test]
fn a_held_carry_lives_until_its_loop_value_is_read_last() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let [first, second] = two_carried_products(c, [a, b]);
    let h = op(c, "mm", first, a);
    let g = op(c, "mm", h, h);
    let q = op(c, "mm", g, h);
    let sinks = [assign(c, "y0", q), assign(c, "y1", second)];
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let carry = slot_plane(c, down(c, made[1], &[0]), 1);
    let q_plane = plane_of(c, down(c, made[0], &[0]));
    assert!(carry.is_some() && q_plane.is_some(), "{found:?}");
    assert_ne!(carry, q_plane, "{found:?}");
}

/// Oracle: the writer writes a carry's initial value into the carry's plane where that value is made, before the loop, and reads
/// a held initial value's carry through the value's own plane: `Z`, made after the first initial value, never takes the first
/// carry's plane, and `R`, made after the loop while the second carry is still to be stored, never takes the plane of `Q`.
#[test]
fn a_held_carry_lives_from_its_initial_value_and_through_that_value_s_plane() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let z = op(c, "mm", a, b);
    let q = op(c, "mm", z, z);
    let [first, second] = two_carried_products(c, [a, q]);
    let r = op(c, "mm", first, first);
    let sinks = [assign(c, "r", r), assign(c, "y1", second)];
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let value = down(c, made[1], &[0]);
    let carry = slot_plane(c, value, 0);
    let lp = c.nodes[value as usize].ops[0];
    let q_placed = down(c, lp, &[1, 0]);
    let z_plane = plane_of(c, down(c, q_placed, &[0, 0]));
    let (q_plane, r_plane) = (plane_of(c, q_placed), plane_of(c, down(c, made[0], &[0])));
    assert!(carry.is_some() && z_plane.is_some(), "{found:?}");
    assert_ne!(carry, z_plane, "Z and the first carry: {found:?}");
    assert!(q_plane.is_some() && r_plane.is_some(), "{found:?}");
    assert_ne!(q_plane, r_plane, "Q and R: {found:?}");
}

/// The class the door names for `node` under the sinks on a stage over the samples whose body gives the frame `frame_bytes`.
fn class_with_frame(c: &mut Ctx, sinks: &[u32], frame_bytes: i64, node: u32) -> i32 {
    let stage = rw_held_stage {
        unit: HeldUnit::Sample as i32,
        layout: 0,
        frame_bytes,
        stores: 0,
    };
    let mut class = -1;
    let status = unsafe {
        raptor_wings::held::rw_held_class(c, sinks.as_ptr(), sinks.len(), &stage, node, &mut class)
    };
    assert_eq!(status, 0, "{}", c.err.to_string_lossy());
    class
}

/// The stage over the samples whose body gives the frame `frame_bytes`.
fn sample_stage(frame_bytes: i64) -> HeldStage {
    HeldStage {
        unit: HeldUnit::Sample,
        layout: HeldLayout::Contiguous,
        frame_bytes,
        stores: HeldStores::Sliced,
    }
}

/// The `resident` ops under the sinks that place a value a loop leaves: each would be a copy of a slot into a plane of its own.
fn placed_loop_values(c: &Ctx, sinks: &[u32]) -> usize {
    let (mut stack, mut seen, mut found) = (sinks.to_vec(), std::collections::HashSet::new(), 0);
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let ops = &c.nodes[node as usize].ops;
        let placed = ops
            .first()
            .is_some_and(|&v| c.table.classes[c.nodes[v as usize].class].name == "LoopValue");
        if plane_of(c, node).is_some() && placed {
            found += 1;
        }
        stack.extend(ops.iter().copied());
    }
    found
}

/// Oracle: the writer reads a value a loop leaves in a held slot where the slot lies, its plane, so the value is IN MEMORY when
/// the plan is counted and on the placed sinks alike, and takes no plane and no copy. On a host stage (frame bytes 131072,
/// ample for 33 x 33 reals) the first loop value, read by a product two others read, is IN MEMORY before and after placing,
/// and the placed product, in the frame, reads the loop value itself, which no resident places.
#[test]
fn a_value_a_loop_leaves_in_a_held_slot_is_read_where_the_slot_lies_before_and_after_placing() {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let [first, second] = two_carried_products(c, [a, b]);
    let p = op(c, "mm", first, a);
    let (y, z) = (op(c, "mm", p, a), op(c, "mm", p, b));
    let sinks = [assign(c, "y", y), assign(c, "z", z), assign(c, "w", second)];
    let frame = 131_072;
    assert_eq!(
        class_with_frame(c, &sinks, frame, first),
        RW_HELD_CLASS_IN_MEMORY
    );
    let (made, found, _) = held_plan(c, &sinks, sample_stage(frame), &[]).unwrap();
    let product = down(c, made[0], &[0, 0]);
    assert_eq!(
        class_with_frame(c, &made, frame, product),
        RW_HELD_CLASS_FRAME
    );
    let read = down(c, product, &[0]);
    assert_eq!(
        c.table.classes[c.nodes[read as usize].class].name, "LoopValue",
        "{found:?}"
    );
    assert_eq!(
        class_with_frame(c, &made, frame, read),
        RW_HELD_CLASS_IN_MEMORY
    );
    assert_eq!(placed_loop_values(c, &made), 0, "{found:?}");
}

/// Oracle: R2 and the slot's interval by hand, on a stage with no frame: the first loop value is read twice after the loop, by
/// `H = V A` and, after `G = H H` is made, by `K = V G`. It is IN MEMORY before and after placing and no resident copies it.
/// The slot's plane stays reserved until `K`, its last reader: neither `H` nor `G`, both made while `K` is still to read the
/// slot, takes it, nor does `K`, which reads it.
#[test]
fn a_value_a_loop_leaves_in_a_held_slot_read_twice_takes_no_plane_and_keeps_the_slot_s_plane_until_its_last_read(
) {
    let c = fresh();
    let (a, b) = (input(c, "a", 33), input(c, "b", 33));
    let [first, second] = two_carried_products(c, [a, b]);
    let h = op(c, "mm", first, a);
    let g = op(c, "mm", h, h);
    let k = op(c, "mm", first, g);
    let sinks = [assign(c, "y", k), assign(c, "w", second)];
    assert_eq!(
        class_with_frame(c, &sinks, 0, first),
        RW_HELD_CLASS_IN_MEMORY
    );
    let (made, found, _) = held_plan(c, &sinks, sample_stage(0), &[]).unwrap();
    assert_eq!(placed_loop_values(c, &made), 0, "{found:?}");
    let k_placed = down(c, made[0], &[0]);
    let value = down(c, k_placed, &[0, 0]);
    assert_eq!(
        class_with_frame(c, &made, 0, value),
        RW_HELD_CLASS_IN_MEMORY
    );
    let g_placed = down(c, k_placed, &[0, 1]);
    let h_placed = down(c, g_placed, &[0, 0]);
    let slot = slot_plane(c, value, 0);
    assert!(slot.is_some(), "{found:?}");
    for placed in [h_placed, g_placed, k_placed] {
        let plane = plane_of(c, placed);
        assert!(plane.is_some(), "{found:?}");
        assert_ne!(plane, slot, "{found:?}");
    }
}

/// A per-sample selector.
fn selector(c: &mut Ctx) -> u32 {
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    c.make("Leaf", "i32", &[], None, &[], fields).unwrap()
}

/// The dispatch of `key` over the two matrices `arms`.
fn dispatch(c: &mut Ctx, key: u32, arms: [u32; 2]) -> u32 {
    let shape = c.nodes[arms[0] as usize].shape.clone();
    c.make(
        "Dispatch",
        "f64",
        &shape,
        None,
        &[key, arms[0], arms[1]],
        "()",
    )
    .unwrap()
}

/// Oracle: the writer writes dispatches of one selector in one switch at the first one's point: `D2`, made at `D1`'s point,
/// never takes `D1`'s plane.
#[test]
fn dispatches_of_one_selector_are_live_from_the_first_one_s_point() {
    let c = fresh();
    let (a, b, key) = (input(c, "a", 33), input(c, "b", 33), selector(c));
    let (d1, d2) = (dispatch(c, key, [a, b]), dispatch(c, key, [b, a]));
    let (z, y) = (op(c, "mm", d1, d1), op(c, "mm", d2, d2));
    let sinks = [assign(c, "z", z), assign(c, "y", y)];
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let first = plane_of(c, down(c, made[0], &[0, 0, 0]));
    let second = plane_of(c, down(c, made[1], &[0, 0, 0]));
    assert!(first.is_some() && second.is_some(), "{found:?}");
    assert_ne!(first, second, "{found:?}");
}

/// Oracle: the writer computes an arm of a dispatch inside its case, at the dispatch's point: `X`, which the arm `H` reads,
/// lives until the dispatch, so `W`, made before it, never takes `X`'s plane.
#[test]
fn a_value_an_arm_reads_lives_until_the_dispatch_computes_the_arm() {
    let c = fresh();
    let (a, b, key) = (input(c, "a", 33), input(c, "b", 33), selector(c));
    let x = op(c, "mm", a, b);
    let h = op(c, "mm", x, a);
    let w = op(c, "mm", b, a);
    let d = dispatch(c, key, [h, w]);
    let sinks = [assign(c, "x", x), assign(c, "d", d), assign(c, "w", w)];
    let (made, found, _) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
    let (x_plane, w_plane) = (
        plane_of(c, down(c, made[0], &[0])),
        plane_of(c, down(c, made[2], &[0])),
    );
    assert!(x_plane.is_some() && w_plane.is_some(), "{found:?}");
    assert_ne!(x_plane, w_plane, "{found:?}");
}

/// The elements of the largest matrix that stays in the thread, as the core states it.
const THREAD_ELEMENTS_MAX: i64 = rcore::facts::THREAD_ELEMENTS_MAX;

/// The factorisation `kind` of the square matrix `operand`, typed as the IR types it.
fn factor(c: &mut Ctx, kind: &str, operand: u32) -> u32 {
    let n = c.nodes[operand as usize].shape[0];
    let tag = match kind {
        "lu" => "lu_factor",
        "eigh" => "eigh_factor",
        "qr" => "qr_factor",
        _ => "chol_factor",
    };
    let fields = format!("(('kind', '{kind}'), ('literal', None))");
    c.make("Op", "f64", &[n, n], Some(tag), &[operand], &fields)
        .unwrap()
}

/// The parts of a loop of three steps carrying the matrix `x`, whose next value is `step` of the carry; built by the core's
/// constructor, which makes every value of the step that no carry changes a boundary value, made ahead of the loop.
fn steps(c: &mut Ctx, x: u32, step: impl Fn(&mut Ctx, u32) -> u32) -> u32 {
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let shape = c.nodes[x as usize].shape.clone();
    let carry = c
        .make(
            "LoopCarry",
            "f64",
            &shape,
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'x'))",
        )
        .unwrap();
    let next = step(c, carry);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[x],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    c.build_loop(&parts).unwrap()
}

/// The store of the loop's value of its carry.
fn stored(c: &mut Ctx, lp: u32) -> u32 {
    let shape = c.nodes[c.nodes[lp as usize].ops[0] as usize].shape.clone();
    let value = c
        .make(
            "LoopValue",
            "f64",
            &shape,
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    assign(c, "y", value)
}

/// The store after a loop of three steps whose next value is `consumer` over the factor `f`, made ahead of the loop, and the
/// carried matrix `x` (plus `g` when given, a matrix the loop reads made after `f`).
fn stepped(c: &mut Ctx, f: u32, consumer: &str, x: u32, g: Option<u32>) -> u32 {
    let lp = steps(c, x, |c, carry| {
        let solved = op_of(c, consumer, &[f, carry]);
        g.map_or(solved, |g| op(c, "add", solved, g))
    });
    stored(c, lp)
}

/// The loop `lp` made again with the boundary values `free`, as the core's constructor would leave them had it not taken a
/// projection of a factor ahead of the loop (a factor's projections never change in a step).
fn with_boundary(c: &mut Ctx, lp: u32, free: &[u32]) -> u32 {
    let mut given = vec![];
    for name in [
        "index",
        "carries",
        "inits",
        "nexts",
        "start",
        "stop",
        "step",
        "free",
        "body_sinks",
        "exit_cond",
        "exit_values",
        "count",
        "count_tail",
        "dynamic",
    ] {
        let value = if name == "free" {
            Val::Tuple(free.iter().map(|&n| Val::Node(n)).collect())
        } else {
            c.field(lp, name).unwrap()
        };
        given.push((name.to_string(), value));
    }
    let class = c.table.find("Loop").unwrap();
    c.new_from(class, &given).unwrap()
}

/// The planes the `resident` op over the factorisation `kind` under the sinks binds, in its leaves' order, the held planes
/// found as the plan lists them; empty when no such op places one.
fn factor_planes(c: &Ctx, sinks: &[u32], found: &[HeldPlane], kind: &str) -> Vec<HeldPlane> {
    let (mut stack, mut seen) = (sinks.to_vec(), std::collections::HashSet::new());
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let operands = &c.nodes[node as usize].ops;
        let resident = c.str_field(node, "kind").is_ok_and(|k| k == "resident");
        if resident && c.str_field(operands[0], "kind").is_ok_and(|k| k == kind) {
            // the plane leaves are the lookup leaves after the value; the sample index follows them
            return operands[1..]
                .iter()
                .filter(|&&o| c.str_field(o, "role").is_ok_and(|r| r == "lookup"))
                .map(|&leaf| {
                    let name = c.str_field(leaf, "name").unwrap();
                    found.iter().find(|p| p.name == name).unwrap().clone()
                })
                .collect();
        }
        stack.extend(operands.iter().copied());
    }
    vec![]
}

/// The plane of the value `value` under the sinks: the plane a `resident` op over it binds.
fn plane_under(c: &Ctx, sinks: &[u32], value: u32) -> Option<String> {
    let (mut stack, mut seen) = (sinks.to_vec(), std::collections::HashSet::new());
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if c.nodes[node as usize].ops.first() == Some(&value) && plane_of(c, node).is_some() {
            return plane_of(c, node);
        }
        stack.extend(c.nodes[node as usize].ops.iter().copied());
    }
    None
}

/// The (dtype, size) of each plane.
fn dtypes_and_sizes(planes: &[HeldPlane]) -> Vec<(HeldDtype, i64)> {
    planes.iter().map(|p| (p.dtype, p.size)).collect()
}

/// Oracle: section 11's table, by hand: `lu(a @ a)` made ahead of a loop whose steps solve with it is held in place, its matrix
/// in a REAL plane of n^2 and its pivots then status word in an INT32 plane of n + 1, at each order above the thread's.
#[test]
fn a_factorisation_a_loop_reads_is_held_in_a_real_plane_and_an_int32_plane() {
    for n in [9, 16, 32] {
        let c = fresh();
        let (a, x) = (input(c, "a", n), input(c, "x", n));
        let m = op(c, "mm", a, a);
        let f = factor(c, "lu", m);
        let sink = stepped(c, f, "lu_solve", x, None);
        let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(
            dtypes_and_sizes(&factor_planes(c, &made, &found, "lu")),
            [(HeldDtype::Real, n * n), (HeldDtype::Int32, n + 1)],
            "n={n}: {found:?}"
        );
    }
}

/// Oracle: the writer factors in the head and reads the factor in every step, so its planes live from the factorisation across
/// the loop: `g`, made after `lu(a)` and read by the loop, never takes the factor's REAL plane, while nothing else is live
/// when `g` is made.
#[test]
fn a_held_factorisation_lives_across_the_loop_that_reads_it() {
    let c = fresh();
    let (a, b, x) = (input(c, "a", 16), input(c, "b", 16), input(c, "x", 16));
    let f = factor(c, "lu", a);
    let g = op(c, "mm", b, b);
    let sink = stepped(c, f, "lu_solve", x, Some(g));
    let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
    let parts = factor_planes(c, &made, &found, "lu");
    let g_plane = plane_under(c, &made, g);
    assert!(!parts.is_empty() && g_plane.is_some(), "{found:?}");
    assert_ne!(Some(&parts[0].name), g_plane.as_ref(), "{found:?}");
}

/// Oracle: section 11's table, by hand, for the Cholesky factors: the factor in a REAL plane of n^2, its status word in an
/// INT32 plane of 1.
#[test]
fn a_cholesky_factor_a_loop_reads_is_held_by_the_table() {
    for kind in ["chol", "chol_from"] {
        for n in [9, 32] {
            let c = fresh();
            let (a, x) = (input(c, "a", n), input(c, "x", n));
            let m = op(c, "mm", a, a);
            let f = factor(c, kind, m);
            let sink = stepped(c, f, "cho_solve", x, None);
            let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
            assert_eq!(
                dtypes_and_sizes(&factor_planes(c, &made, &found, kind)),
                [(HeldDtype::Real, n * n), (HeldDtype::Int32, 1)],
                "{kind} n={n}: {found:?}"
            );
        }
    }
}

/// Oracle: section 11's table, by hand, for the eigen solve a loop reads: read by its vectors, `V` then `w` in a REAL plane of
/// n^2 + n; read by its values only, `w` in a REAL plane of n; the status word in an INT32 plane of 1; and the working copy `s`
/// in a REAL plane of n^2 that lives only where the head factors, so `g`, made after the factorisation and read by the loop,
/// takes that plane.
#[test]
fn an_eigen_solve_a_loop_reads_is_held_by_the_table_its_working_copy_in_the_head() {
    for (part, real) in [("eigh_v", 16 * 16 + 16), ("eigh_w", 16)] {
        let c = fresh();
        let (a, b, x) = (input(c, "a", 16), input(c, "b", 16), input(c, "x", 16));
        let f = factor(c, "eigh", a);
        let g = op(c, "mm", b, b);
        let lp = steps(c, x, |c, carry| {
            let shape: &[i64] = if part == "eigh_v" { &[16, 16] } else { &[16] };
            let fields = format!("(('kind', '{part}'), ('literal', None))");
            let read = c.make("Op", "f64", shape, None, &[f], &fields).unwrap();
            let turned = op_of(c, "mul", &[carry, read]);
            op(c, "add", turned, g)
        });
        let lp = with_boundary(c, lp, &[f, g]);
        let sink = stored(c, lp);
        let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        let parts = factor_planes(c, &made, &found, "eigh");
        assert_eq!(
            dtypes_and_sizes(&parts),
            [
                (HeldDtype::Real, real),
                (HeldDtype::Int32, 1),
                (HeldDtype::Real, 16 * 16)
            ],
            "{part}: {found:?}"
        );
        assert_eq!(
            plane_under(c, &made, g).as_ref(),
            Some(&parts[2].name),
            "{part}: {found:?}"
        );
    }
}

/// Oracle: section 11 and the ruling of 64 elements, what stays: a factorisation of at most 64 elements (order 8), and one of an
/// operand that is the same for every sample, stay in the thread although a loop reads them: no plane holds the factor.
#[test]
fn a_small_factorisation_and_one_of_a_sample_free_operand_stay_in_the_thread() {
    let uniform = |c: &mut Ctx, n: i64| {
        let fields = "(('kind', 'vocab_read'), ('role', 'uniform'), ('name', 'u'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
        c.make("Leaf", "f64", &[n, n], None, &[], fields).unwrap()
    };
    let cases = (2..)
        .take_while(|n| n * n <= THREAD_ELEMENTS_MAX)
        .map(|n| (n, false))
        .chain([(16, true), (32, true)]);
    for (n, sample_free) in cases {
        let c = fresh();
        let a = if sample_free {
            uniform(c, n)
        } else {
            input(c, "a", n)
        };
        let x = input(c, "x", n);
        let m = op(c, "mm", a, a);
        let f = factor(c, "lu", m);
        let sink = stepped(c, f, "lu_solve", x, None);
        let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(
            factor_planes(c, &made, &found, "lu"),
            [],
            "n={n} sample-free={sample_free}"
        );
    }
}

/// Oracle: section 11, what stays refused by name: a loop reading a factor above the thread form's order (lu at n = 33), or a QR
/// factor at any order, is refused by the cut, as a team works them in a launch of its own; the held plan holds no QR factor.
#[test]
fn a_loop_reading_a_factor_of_order_33_or_a_qr_factor_is_refused_by_name() {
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
    let facts = StageFacts {
        routed: false,
        serial: false,
        team,
        in_place: true,
        active_set: false,
        scatter: (256, 32),
        winners: vec![],
        companions: vec![],
        index_width: rcore::integers::IndexWidth::of_bits(32).unwrap(),
    };
    for (kind, consumer, n) in [
        ("lu", "lu_solve", 33),
        ("qr", "qr_solve", 5),
        ("qr", "qr_solve", 16),
    ] {
        let c = fresh();
        let (a, x) = (input(c, "a", n), input(c, "x", n));
        let f = factor(c, kind, a);
        let sink = stepped(c, f, consumer, x, None);
        let (made, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        if kind == "qr" {
            assert_eq!(factor_planes(c, &made, &found, kind), [], "n={n}");
        }
        let Stages::Refused(why) = stages(c, &[sink], &facts).unwrap() else {
            panic!("{kind} n={n}: not refused")
        };
        assert!(
            why.contains(&format!("op \"{consumer}\" at n={n}"))
                && why.contains("cannot sit inside a loop of the body"),
            "{why}"
        );
    }
}
