//! The class the held plan gives each value, as the door answers it on the sinks a writer writes: a value the plan leaves
//! without a plane is AT_READER or VIEW by name, so a writer never reads a class from the absence of a plane. Oracle: the
//! classes of the plan, worked by hand on chol(x)'s reverse stage and a product of a transpose at n = 33.
use raptor_door::decl::{
    rw_held_guard, rw_held_stage, rx_ctx_new, RW_HELD_CLASS_AT_READER, RW_HELD_CLASS_HELD,
    RW_HELD_CLASS_IN_MEMORY, RW_HELD_CLASS_SELECT_STORE, RW_HELD_CLASS_STRAIGHT,
    RW_HELD_CLASS_UNPLANNED, RW_HELD_CLASS_VIEW, RW_HELD_CONTIGUOUS, RW_HELD_SAMPLE,
    RW_HELD_STORES_PLAIN, RW_HELD_STORES_SLICED,
};
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{
    held_plan, rw_held_class, rw_held_guard_of, HeldLayout, HeldStage, HeldStores, HeldUnit,
};

const N: i64 = 33;

fn fresh() -> &'static mut Ctx {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    assert_eq!(unsafe { rw_declare_kinds(c) }, 0);
    unsafe { &mut *c }
}

fn input(c: &mut Ctx, name: &str, shape: &[i64]) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", shape, None, &[], &fields).unwrap()
}

fn op(c: &mut Ctx, kind: &str, operands: &[u32]) -> u32 {
    c.make_op(kind, operands, &Val::None).unwrap()
}

fn assign(c: &mut Ctx, name: &str, value: u32) -> u32 {
    let shape = c.nodes[value as usize].shape.clone();
    let fields = format!("(('kind', 'assign'), ('name', '{name}'), ('role', 'mutable'))");
    c.make("Assign", "f64", &shape, None, &[value], &fields)
        .unwrap()
}

/// The class the door answers for `node` under the sinks, on the default stage (stores sliced).
fn class(c: &mut Ctx, sinks: &[u32], node: u32) -> i32 {
    class_on(c, sinks, node, RW_HELD_STORES_SLICED)
}

/// The sample stage whose writer spells its whole stores as `stores` says.
fn stage_of(stores: i32) -> rw_held_stage {
    rw_held_stage {
        unit: RW_HELD_SAMPLE,
        layout: RW_HELD_CONTIGUOUS,
        frame_bytes: 0,
        stores,
    }
}

/// The class the door answers for `node` under the sinks, on a stage whose stores are as `stores` says.
fn class_on(c: &mut Ctx, sinks: &[u32], node: u32, stores: i32) -> i32 {
    let mut found = -1;
    let stage = stage_of(stores);
    let status = unsafe { rw_held_class(c, sinks.as_ptr(), sinks.len(), &stage, node, &mut found) };
    assert_eq!(status, 0, "{}", c.err.to_string_lossy());
    found
}

/// Oracle: chol(x)'s reverse stage `-(t5 + t5^T) * 0.5` stored whole: the outer product, its transpose and the sum are each
/// computed at their readers (AT_READER), the last scaling is written straight by its store (STRAIGHT), the vectors are kept
/// by the thread (the plan does not decide them) and the inputs lie in memory.
#[test]
fn every_value_of_the_cholesky_reverse_stage_has_its_class_by_name() {
    let c = fresh();
    let (la0, la1) = (input(c, "la0", &[N]), input(c, "la1", &[N]));
    let b = input(c, "b", &[N, N]);
    let t5 = op(c, "outer", &[la0, la1]);
    let t = op(c, "transpose", &[t5]);
    let sum = op(c, "add", &[t5, t]);
    let scaled = op(c, "mul", &[sum, b]);
    let sink = assign(c, "bar_A", scaled);
    let (made, planes, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
    assert!(planes.is_empty(), "{planes:?}");
    for (node, want) in [
        (t5, RW_HELD_CLASS_AT_READER),
        (t, RW_HELD_CLASS_AT_READER),
        (sum, RW_HELD_CLASS_AT_READER),
        (scaled, RW_HELD_CLASS_STRAIGHT),
        (la0, RW_HELD_CLASS_UNPLANNED),
        (b, RW_HELD_CLASS_IN_MEMORY),
    ] {
        assert_eq!(class(c, &made, node), want, "node {node}");
    }
}

/// Oracle: a transpose a product reads is VIEW; the product is HELD on the sinks before placement, the class a writer would
/// refuse (a value of a plane the sinks do not place), and once placed it is written straight into its plane.
#[test]
fn a_view_is_named_and_a_value_the_sinks_do_not_place_answers_held() {
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let t = op(c, "transpose", &[a]);
    let product = op(c, "mm", &[b, t]);
    let sink = assign(c, "y", product);
    assert_eq!(class(c, &[sink], t), RW_HELD_CLASS_VIEW);
    assert_eq!(class(c, &[sink], product), RW_HELD_CLASS_HELD);
    let (made, planes, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
    assert_eq!(planes.len(), 1);
    assert_eq!(class(c, &made, product), RW_HELD_CLASS_STRAIGHT);
}

/// The order of the factorised matrices of the step rows: 81 elements, above the thread's 64.
const STEP_N: i64 = 9;

/// The real constant `value`.
fn real(c: &mut Ctx, value: f64) -> u32 {
    c.make(
        "Const",
        "f64",
        &[],
        None,
        &[],
        &format!("(('literal', {value:?}),)"),
    )
    .unwrap()
}

/// What the factorisation `kind` gives a solve of the vector `x` by it.
fn solved(c: &mut Ctx, kind: &str, f: u32, x: u32) -> u32 {
    match kind {
        "lu" => op(c, "lu_solve", &[f, x]),
        "chol" => op(c, "cho_solve", &[f, x]),
        _ => {
            let vectors = op(c, "eigh_v", &[f]);
            op(c, "mv", &[vectors, x])
        }
    }
}

/// `m = a * (1 + 0.001 t)`, the matrix of the step's time `t`.
fn of_time(c: &mut Ctx, a: u32, t: u32) -> u32 {
    let (one, rate) = (real(c, 1.0), real(c, 0.001));
    let scaled = op(c, "mul", &[rate, t]);
    let factor = op(c, "add", &[one, scaled]);
    op(c, "mul", &[a, factor])
}

/// A loop of 3 steps carrying the vector `x` and the time `t`, whose next values `body` makes from the two carries; the
/// sink stores the vector it leaves.
fn stepped(c: &mut Ctx, body: impl FnOnce(&mut Ctx, u32, u32) -> u32) -> u32 {
    stepped_storing(c, |c, x, t| (body(c, x, t), vec![]))
}

/// `stepped` whose body also gives the stores it makes in every trip.
fn stepped_storing(c: &mut Ctx, body: impl FnOnce(&mut Ctx, u32, u32) -> (u32, Vec<u32>)) -> u32 {
    let x0 = input(c, "x0", &[STEP_N]);
    let zero = real(c, 0.0);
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
    let x = c
        .make(
            "LoopCarry",
            "f64",
            &[STEP_N],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'x'))",
        )
        .unwrap();
    let t = c
        .make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 1), ('name', 't'))",
        )
        .unwrap();
    let (next_x, body_sinks) = body(c, x, t);
    let one = real(c, 1.0);
    let next_t = op(c, "add", &[t, one]);
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[x, t],
        inits: &[x0, zero],
        nexts: &[next_x, next_t],
        range: (0, 3, 1),
        body_sinks: &body_sinks,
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
            &[STEP_N],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    assign(c, "y", value)
}

/// Oracle: the class is the plan's for every node under the sinks, a loop's body included: the matrix a step computes and
/// factorises is answered, not refused.
#[test]
fn a_value_a_step_computes_has_its_class() {
    let c = fresh();
    let a = input(c, "a", &[STEP_N, STEP_N]);
    let mut m = 0;
    let sink = stepped(c, |c, x, t| {
        m = of_time(c, a, t);
        let f = op(c, "lu", &[m]);
        solved(c, "lu", f, x)
    });
    assert_eq!(class(c, &[sink], m), RW_HELD_CLASS_STRAIGHT);
}

/// Oracle: lu and chol factor their operand in place in their own storage (the core's `LINALG_IN_PLACE`), so a matrix one of
/// them alone reads is written straight into that storage (STRAIGHT, no plane of its own): at n = 9 in a step and outside
/// one the plan holds nothing; a factorisation held by its parts (made ahead of a loop that reads it) takes only its parts'
/// real plane. Before: one plane more in every case, the matrix itself.
#[test]
fn a_matrix_a_factorisation_alone_reads_is_written_into_the_factor() {
    for (kind, vectors) in [("lu", 0), ("chol", 0)] {
        let c = fresh();
        let (a, t) = (input(c, "a", &[STEP_N, STEP_N]), input(c, "t", &[]));
        let m = of_time(c, a, t);
        let f = op(c, kind, &[m]);
        let x = input(c, "x", &[STEP_N]);
        let s = solved(c, kind, f, x);
        let sink = assign(c, "y", s);
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(found.len(), vectors, "{kind} outside a step: {found:?}");
        assert_eq!(
            class(c, &[sink], m),
            RW_HELD_CLASS_STRAIGHT,
            "{kind} outside a step"
        );
        let c = fresh();
        let a = input(c, "a", &[STEP_N, STEP_N]);
        let mut m = 0;
        let sink = stepped(c, |c, x, t| {
            m = of_time(c, a, t);
            let f = op(c, kind, &[m]);
            solved(c, kind, f, x)
        });
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(found.len(), vectors, "{kind} in a step: {found:?}");
        assert_eq!(
            class(c, &[sink], m),
            RW_HELD_CLASS_STRAIGHT,
            "{kind} in a step"
        );
        let c = fresh();
        let (a, t) = (input(c, "a", &[STEP_N, STEP_N]), input(c, "t", &[]));
        let m = of_time(c, a, t);
        let f = op(c, kind, &[m]);
        let sink = stepped(c, |c, x, _| solved(c, kind, f, x));
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        let reals = found.iter().filter(|p| p.element == "f64").count();
        assert_eq!(reals, 1, "{kind} held by its parts: {found:?}");
        assert_eq!(
            class(c, &[sink], m),
            RW_HELD_CLASS_STRAIGHT,
            "{kind} held by its parts"
        );
    }
}

/// Oracle: eigh copies its operand into a work part and chol_from has no in-place form, so the matrix either reads is HELD
/// as before: at n = 9, outside a step, in a step and held by its parts, the planes the plan gave before a factorisation took
/// its operand in place (eigh 81 / 81 + 81 / 81; chol_from 81 / 81 / 81 + 81 and a status word).
#[test]
fn a_matrix_eigh_or_chol_from_reads_is_held_as_before() {
    for (kind, solve, counts) in [
        ("eigh", "eigh", [1, 2, 1]),
        ("chol_from", "chol", [1, 1, 3]),
    ] {
        let c = fresh();
        let (a, t) = (input(c, "a", &[STEP_N, STEP_N]), input(c, "t", &[]));
        let m = of_time(c, a, t);
        let f = op(c, kind, &[m]);
        let x = input(c, "x", &[STEP_N]);
        let s = solved(c, solve, f, x);
        let sink = assign(c, "y", s);
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(found.len(), counts[0], "{kind} outside a step: {found:?}");
        assert_eq!(
            class(c, &[sink], m),
            RW_HELD_CLASS_HELD,
            "{kind} outside a step"
        );
        let c = fresh();
        let a = input(c, "a", &[STEP_N, STEP_N]);
        let mut m = 0;
        let sink = stepped(c, |c, x, t| {
            m = of_time(c, a, t);
            let f = op(c, kind, &[m]);
            solved(c, solve, f, x)
        });
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(found.len(), counts[1], "{kind} in a step: {found:?}");
        assert_eq!(class(c, &[sink], m), RW_HELD_CLASS_HELD, "{kind} in a step");
        let c = fresh();
        let (a, t) = (input(c, "a", &[STEP_N, STEP_N]), input(c, "t", &[]));
        let m = of_time(c, a, t);
        let f = op(c, kind, &[m]);
        let sink = stepped(c, |c, x, _| solved(c, solve, f, x));
        let (_, found, _) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
        assert_eq!(
            found.len(),
            counts[2],
            "{kind} held by its parts: {found:?}"
        );
        assert_eq!(
            class(c, &[sink], m),
            RW_HELD_CLASS_HELD,
            "{kind} held by its parts"
        );
    }
}

/// Oracle: a store in a loop's body is made again in every trip, after the trip's reads, and the next trip reads the plane
/// again: `m = k + t` stored in the body while the body reads the prior `m` through `exp(m)`, held as it has two readers, is
/// held too, though `exp(m)` lies ahead of the store in the trip.
#[test]
fn a_store_in_a_loop_body_whose_plane_the_body_reads_is_held() {
    let c = fresh();
    let k = input(c, "k", &[STEP_N, STEP_N]);
    let fields = "(('kind', 'table_read'), ('role', 'mutable'), ('name', 'm'))";
    let m = c
        .make("Leaf", "f64", &[STEP_N, STEP_N], None, &[], fields)
        .unwrap();
    let (mut grown, mut next) = (0, 0);
    let sink = stepped_storing(c, |c, x, t| {
        grown = op(c, "exp", &[m]);
        let less = op(c, "sub", &[grown, k]);
        let (once, twice) = (op(c, "mv", &[grown, x]), op(c, "mv", &[less, x]));
        next = op(c, "add", &[k, t]);
        (op(c, "add", &[once, twice]), vec![assign(c, "m", next)])
    });
    assert_eq!(class(c, &[sink], grown), RW_HELD_CLASS_HELD, "exp(m)");
    assert_eq!(class(c, &[sink], next), RW_HELD_CLASS_HELD, "m = k + t");
}

/// Oracle: the back edge of a loop. A value made ahead of a loop and read in its body would be computed again in every trip,
/// and a store into its operand's plane later in the body reaches the next trip's reader: it is HELD, read in place in every
/// trip: the loop takes it as a boundary operand, which no reader reads at an index. A value of the trip and its reader see one
/// trip's walk, values crossing trips only through carries, which are other nodes: computed at its reader (AT_READER).
#[test]
fn a_value_read_in_a_loop_it_is_made_ahead_of_is_held_and_one_made_in_the_trip_is_not() {
    let c = fresh();
    let (a, b) = (
        input(c, "a", &[STEP_N, STEP_N]),
        input(c, "b", &[STEP_N, STEP_N]),
    );
    let ahead = op(c, "add", &[a, b]);
    let mut inside = 0;
    let sink = stepped(c, |c, x, t| {
        let row = op(c, "mul", &[ahead, t]);
        inside = op(c, "mul", &[b, t]);
        let both = op(c, "add", &[row, inside]);
        op(c, "mv", &[both, x])
    });
    assert_eq!(class(c, &[sink], ahead), RW_HELD_CLASS_HELD);
    assert_eq!(class(c, &[sink], inside), RW_HELD_CLASS_AT_READER);
}

/// Oracle: R1 of section 3.1: a value is written in place only when nothing reads the plane afterwards in its old meaning. A
/// leaf of a mutable plane reads its value when the launch starts, and a whole-value store is committed at its own point, so
/// writing the value in place by element would show the new value to every other read of that plane: a value stored into
/// `y` while another sink reads `y` is HELD, and so is one whose own expression reads `y`; one stored in a kernel with a loop
/// and no other read of its plane is STRAIGHT.
#[test]
fn a_value_stored_into_a_plane_the_unit_also_reads_is_held() {
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let fields = "(('kind', 'table_read'), ('role', 'mutable'), ('name', 'y'))";
    let y = c.make("Leaf", "f64", &[N, N], None, &[], fields).unwrap();
    let v = op(c, "add", &[a, b]);
    let other = op(c, "mul", &[y, b]);
    let sinks = [assign(c, "z", other), assign(c, "y", v)];
    assert_eq!(
        class(c, &sinks, v),
        RW_HELD_CLASS_HELD,
        "another sink reads y"
    );
    let reads = op(c, "add", &[y, b]);
    let sinks = [assign(c, "y", reads)];
    assert_eq!(
        class(c, &sinks, reads),
        RW_HELD_CLASS_HELD,
        "its expression reads y"
    );
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let v = op(c, "add", &[a, b]);
    let stored = assign(c, "w", v);
    let small = input(c, "s", &[STEP_N, STEP_N]);
    let looped = stepped(c, |c, x, _| op(c, "mv", &[small, x]));
    assert_eq!(
        class(c, &[stored, looped], v),
        RW_HELD_CLASS_STRAIGHT,
        "a kernel with a loop"
    );
}

/// The index `k` the kernel is given, a 32-bit integer.
fn index_input(c: &mut Ctx) -> u32 {
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    c.make("Leaf", "i32", &[], None, &[], fields).unwrap()
}

/// A mutable plane `name` of the given shape, read at its prior value.
fn mutable(c: &mut Ctx, name: &str, shape: &[i64]) -> u32 {
    let fields = format!("(('kind', 'table_read'), ('role', 'mutable'), ('name', '{name}'))");
    c.make("Leaf", "f64", shape, None, &[], &fields).unwrap()
}

/// Oracle: the class the door names for a vector: `y = m[k]; m = m * 2` and `m = m * 2; y = m[k]` over a vector of 128
/// elements, in either order of the sinks: no value is a matrix, so the plan decides none of them (UNPLANNED, no plane) and
/// the store's form, and its order against the read, are the writer's own rules.
#[test]
fn a_store_into_a_vector_the_kernel_reads_is_the_writer_s_to_order() {
    for after in [false, true] {
        for first in [true, false] {
            let c = fresh();
            let (m, k) = (mutable(c, "m", &[128]), index_input(c));
            let two = real(c, 2.0);
            let doubled = op(c, "mul", &[m, two]);
            let read = op(c, "component_at", &[if after { doubled } else { m }, k]);
            let (sy, sm) = (assign(c, "y", read), assign(c, "m", doubled));
            let sinks = if first { [sy, sm] } else { [sm, sy] };
            assert!(held_plan(c, &sinks, HeldUnit::Sample, &[])
                .unwrap()
                .1
                .is_empty());
            for node in [doubled, read] {
                assert_eq!(
                    class(c, &sinks, node),
                    RW_HELD_CLASS_UNPLANNED,
                    "after {after}, first {first}"
                );
            }
        }
    }
}

/// Oracle: R1 for a matrix, by every kind of read of its prior value: `m = 2 m` over a 33 x 33 matrix while another sink
/// reads the prior `m` by an element read `m[k, k]`, through a transpose a product views, by an elementwise op, or in a
/// loop's body: none of those reads is a value the plan holds ahead of the store, so the store is HELD, in either order of
/// the sinks. And `m = 2 m; y = m[k, k]`: the doubled value read by the store and by the element read is held, one plane.
#[test]
fn a_store_into_a_matrix_the_unit_reads_by_any_kind_of_read_is_held() {
    type Reader = fn(&mut Ctx, u32, u32) -> u32;
    let readers: [(&str, Reader); 4] = [
        ("an element read", |c, m, k| {
            let read = op(c, "component_at", &[m, k, k]);
            assign(c, "y", read)
        }),
        ("a product's view", |c, m, _| {
            let (t, b) = (op(c, "transpose", &[m]), input(c, "b", &[N, N]));
            let p = op(c, "mm", &[t, b]);
            assign(c, "y", p)
        }),
        ("an elementwise op", |c, m, _| {
            let b = input(c, "b", &[N, N]);
            let sum = op(c, "add", &[m, b]);
            assign(c, "y", sum)
        }),
        ("a loop's body", |c, _, _| {
            let fields = "(('kind', 'table_read'), ('role', 'mutable'), ('name', 'm'))";
            let rows = c
                .make("Leaf", "f64", &[STEP_N, STEP_N], None, &[], fields)
                .unwrap();
            stepped(c, |c, x, _| op(c, "mv", &[rows, x]))
        }),
    ];
    for (what, reader) in readers {
        for store_last in [true, false] {
            let c = fresh();
            let (m, k) = (mutable(c, "m", &[N, N]), index_input(c));
            let two = real(c, 2.0);
            let doubled = op(c, "mul", &[m, two]);
            let (other, store) = (reader(c, m, k), assign(c, "m", doubled));
            let sinks = if store_last {
                [other, store]
            } else {
                [store, other]
            };
            assert_eq!(
                class(c, &sinks, doubled),
                RW_HELD_CLASS_HELD,
                "{what}, store last: {store_last}"
            );
        }
    }
    let c = fresh();
    let (m, k) = (mutable(c, "m", &[N, N]), index_input(c));
    let two = real(c, 2.0);
    let doubled = op(c, "mul", &[m, two]);
    let read = op(c, "component_at", &[doubled, k, k]);
    let sinks = [assign(c, "m", doubled), assign(c, "y", read)];
    assert_eq!(
        class(c, &sinks, doubled),
        RW_HELD_CLASS_HELD,
        "m = 2 m; y = m[k, k]"
    );
    assert_eq!(
        held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap().1.len(),
        1
    );
}

/// A per-sample condition: the scalar input `s` above zero.
fn per_sample(c: &mut Ctx) -> u32 {
    let s = input(c, "s", &[]);
    let zero = real(c, 0.0);
    op(c, "gt", &[s, zero])
}

/// The constant `value` spread over an `N` x `N` matrix.
fn spread(c: &mut Ctx, value: f64) -> u32 {
    let k = real(c, value);
    c.make_op("splat", &[k], &Val::Tuple(vec![Val::Int(i128::from(N)); 2]))
        .unwrap()
}

/// The sample stage with plain stores, as the Rust plan takes it.
const PLAIN: HeldStage = HeldStage {
    unit: HeldUnit::Sample,
    layout: HeldLayout::Contiguous,
    frame_bytes: 0,
    stores: HeldStores::Plain,
};

/// The guard the door answers for `node` under the sinks on a stage with plain stores, or the refusal's text.
fn guard_on(c: &mut Ctx, sinks: &[u32], node: u32) -> Result<(u32, u32, i32), String> {
    let mut found = rw_held_guard {
        select: u32::MAX,
        store: u32::MAX,
        arm: -1,
    };
    let stage = stage_of(RW_HELD_STORES_PLAIN);
    let status =
        unsafe { rw_held_guard_of(c, sinks.as_ptr(), sinks.len(), &stage, node, &mut found) };
    match status {
        0 => Ok((found.select, found.store, found.arm)),
        _ => Err(c.err.to_string_lossy().to_string()),
    }
}

/// `y = ok ? a @ b : 0` (or `ok ? 0 : a @ b`) at n = 33 with one condition per sample: the product, the select and the
/// store.
fn guarded(c: &mut Ctx, product_first: bool) -> (u32, u32, u32) {
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let ok = per_sample(c);
    let product = op(c, "mm", &[a, b]);
    let zero = spread(c, 0.0);
    let arms = if product_first {
        [product, zero]
    } else {
        [zero, product]
    };
    let chosen = op(c, "select", &[ok, arms[0], arms[1]]);
    (product, chosen, assign(c, "y", chosen))
}

/// Oracle: the shape of the Cholesky factor's forward-derivative stage, `y = ok ? a @ b : 0` with one condition per sample,
/// by hand: the product's one reader is an arm of the select, the other arm a spread constant, and the select's one reader
/// the whole store of `y`, which the product does not read. On a stage with plain stores the product and the select are
/// SELECT_STORE, the guard names the select, the store and the product's arm (1 as the true arm, 2 as the false one), the
/// plan makes no plane and counts one guarded product. On the default stage (stores sliced) the same product is HELD in a
/// plane, as before.
#[test]
fn a_product_a_per_sample_select_against_a_constant_stores_whole_is_select_store_on_plain_stores() {
    for (product_first, arm) in [(true, 1), (false, 2)] {
        let c = fresh();
        let (product, chosen, store) = guarded(c, product_first);
        let sinks = [store];
        for node in [product, chosen] {
            assert_eq!(
                class_on(c, &sinks, node, RW_HELD_STORES_PLAIN),
                RW_HELD_CLASS_SELECT_STORE,
                "arm {arm}"
            );
            assert_eq!(guard_on(c, &sinks, node), Ok((chosen, store, arm)));
        }
        let (made, planes, frame) = held_plan(c, &sinks, PLAIN, &[]).unwrap();
        assert!(planes.is_empty(), "{planes:?}");
        assert_eq!((made, frame.guarded), (sinks.to_vec(), 1));
        assert_eq!(class(c, &sinks, product), RW_HELD_CLASS_HELD, "arm {arm}");
        let (_, planes, frame) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
        assert_eq!((planes.len(), frame.guarded), (1, 0), "arm {arm}");
        let outside = op(c, "add", &[product, product]);
        let why = guard_on(c, &sinks, outside).unwrap_err();
        assert!(why.contains("not under the sinks"), "{why}");
    }
}

/// Oracle: the guard of a node of another class is refused by name: the product's operand, and the product on a stage
/// whose stores are sliced.
#[test]
fn the_guard_of_a_node_of_another_class_is_refused_by_name() {
    let c = fresh();
    let (product, _, store) = guarded(c, true);
    let operand = c.nodes[product as usize].ops[0];
    let why = guard_on(c, &[store], operand).unwrap_err();
    assert!(
        why.contains("not of class RW_HELD_CLASS_SELECT_STORE"),
        "{why}"
    );
    let mut found = rw_held_guard {
        select: 0,
        store: 0,
        arm: 0,
    };
    let stage = stage_of(RW_HELD_STORES_SLICED);
    let status = unsafe { rw_held_guard_of(c, [store].as_ptr(), 1, &stage, product, &mut found) };
    assert_ne!(status, 0);
    let stage = stage_of(7);
    let status = unsafe { rw_held_guard_of(c, [store].as_ptr(), 1, &stage, product, &mut found) };
    let why = c.err.to_string_lossy().to_string();
    assert!(status != 0 && why.contains("stores 7 is none of"), "{why}");
}

/// Oracle: each way out of the select rule, by hand, on a stage with plain stores, keeps the product HELD in a plane: a
/// second reader of the product, an other arm that varies, a condition per element, a select read by anything but one
/// whole store, a store into a plane the product reads, and a team store or team copy of the select (whose slice is the
/// team's plane, not the sample's).
#[test]
fn a_product_a_select_does_not_take_whole_into_an_output_store_is_held() {
    type Case = fn(&mut Ctx, u32, u32) -> (u32, Vec<u32>);
    let cases: [(&str, Case); 8] = [
        ("a second reader", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (
                product,
                vec![assign(c, "y", chosen), assign(c, "z", product)],
            )
        }),
        ("an other arm that varies", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let ok = per_sample(c);
            let chosen = op(c, "select", &[ok, product, a]);
            (product, vec![assign(c, "y", chosen)])
        }),
        ("a condition per element", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (op(c, "gt", &[a, b]), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (product, vec![assign(c, "y", chosen)])
        }),
        ("a select read by an op", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            let doubled = op(c, "add", &[chosen, chosen]);
            (product, vec![assign(c, "y", doubled)])
        }),
        ("a select stored twice", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (
                product,
                vec![assign(c, "y", chosen), assign(c, "z", chosen)],
            )
        }),
        ("a store into a plane the product reads", |c, _, b| {
            let m = mutable(c, "m", &[N, N]);
            let product = op(c, "mm", &[m, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (product, vec![assign(c, "m", chosen)])
        }),
        ("a team store", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (product, vec![team_sink(c, "TeamStore", chosen)])
        }),
        ("a team copy", |c, a, b| {
            let product = op(c, "mm", &[a, b]);
            let (ok, zero) = (per_sample(c), spread(c, 0.0));
            let chosen = op(c, "select", &[ok, product, zero]);
            (product, vec![team_sink(c, "TeamCopy", chosen)])
        }),
    ];
    for (name, case) in cases {
        let c = fresh();
        let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
        let (product, sinks) = case(c, a, b);
        assert_eq!(
            class_on(c, &sinks, product, RW_HELD_STORES_PLAIN),
            RW_HELD_CLASS_HELD,
            "{name}"
        );
    }
}

/// Oracle: the plan cannot see how a writer spells its stores (a compensated sum, a group's pointer outputs, a warp stage):
/// its caller states it, and a stage whose stores are sliced keeps the product of the guarded shape HELD, the guard
/// refused and no product counted, under both arms.
#[test]
fn a_stage_whose_stores_are_sliced_keeps_the_guarded_shape_held() {
    for product_first in [true, false] {
        let c = fresh();
        let (product, chosen, store) = guarded(c, product_first);
        let sinks = [store];
        assert_eq!(
            class_on(c, &sinks, product, RW_HELD_STORES_SLICED),
            RW_HELD_CLASS_HELD
        );
        assert_ne!(
            class_on(c, &sinks, chosen, RW_HELD_STORES_SLICED),
            RW_HELD_CLASS_SELECT_STORE
        );
        let (_, planes, frame) = held_plan(c, &sinks, HeldUnit::Sample, &[]).unwrap();
        assert_eq!((planes.len(), frame.guarded), (1, 0));
    }
}

/// `value` stored whole into the sample's slice of the team plane `tm0_y` by a sink of class `class` (a team store or copy).
fn team_sink(c: &mut Ctx, class: &str, value: u32) -> u32 {
    let index = c.make("SampleIndex", "i64", &[], None, &[], "()").unwrap();
    let fields = "(('kind', 'update'), ('role', 'plane_out'), ('name', 'tm0_y'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))";
    c.make(class, "f64", &[], None, &[value, index], fields)
        .unwrap()
}
