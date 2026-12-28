//! The element-major copy of a value products walk down its columns: on a stage whose held planes are
//! element-major, a matrix lying in a plane laid out by sample is copied once for the products that read its columns, and
//! every other reader reads it where it lies. Oracle: the library's product loops by hand, `C[i][j] += A[i][k] * B[k][j]`
//! with `k` innermost: the left operand is walked along a row, the right operand (and a transposed left operand) down a
//! column.
use raptor_door::decl::{
    rw_held_stage, rx_ctx_new, RW_HELD_CLASS_HELD, RW_HELD_CLASS_IN_MEMORY, RW_HELD_CONTIGUOUS,
    RW_HELD_ELEMENT_MAJOR, RW_HELD_SAMPLE,
};
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{held_plan, rw_held_class, HeldLayout, HeldPlane, HeldStage, HeldUnit};

const N: i64 = 33;

/// The stage over the samples whose held planes are element-major.
const ELEMENT_MAJOR: HeldStage = HeldStage {
    unit: HeldUnit::Sample,
    layout: HeldLayout::ElementMajor,
    frame_bytes: 0,
    stores: raptor_wings::held::HeldStores::Sliced,
};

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

/// The read of the sample's slice of the team plane `name`, an `N x N` team result.
fn team_read(c: &mut Ctx, name: &str) -> u32 {
    team_read_of(c, name, N)
}

/// The read of the sample's slice of the team plane `name`, an `n x n` team result.
fn team_read_of(c: &mut Ctx, name: &str, n: i64) -> u32 {
    let fields = format!("(('kind', 'table_read'), ('role', 'lookup'), ('name', '{name}'))");
    let leaf = c.make("Leaf", "f64", &[], None, &[], &fields).unwrap();
    let index = c.make("SampleIndex", "i64", &[], None, &[], "()").unwrap();
    c.make(
        "TeamRead",
        "f64",
        &[n, n],
        None,
        &[leaf, index],
        "(('edge', 'unchecked'),)",
    )
    .unwrap()
}

/// A held matrix computed from the input `name`: a product reads it where it is held, never through a copy.
fn computed(c: &mut Ctx, name: &str, n: i64) -> u32 {
    let leaf = input(c, name, &[n, n]);
    op(c, "exp", &[leaf])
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

/// The sinks storing each value into a plane `y<k>` of its own.
fn stored(c: &mut Ctx, values: &[u32]) -> Vec<u32> {
    values
        .iter()
        .enumerate()
        .map(|(k, &v)| assign(c, &format!("y{k}"), v))
        .collect()
}

/// The planes the plan makes for the sinks on the stage, and the sinks it made.
fn planned(c: &mut Ctx, sinks: &[u32], stage: HeldStage) -> (Vec<u32>, Vec<HeldPlane>) {
    let (made, planes, _) = held_plan(c, sinks, stage, &[]).unwrap();
    (made, planes)
}

/// The class the door answers for `node` under the sinks on the stage of `layout`.
fn class(c: &mut Ctx, sinks: &[u32], layout: i32, node: u32) -> i32 {
    let (stage, mut found) = (
        rw_held_stage {
            unit: RW_HELD_SAMPLE,
            layout,
            frame_bytes: 0,
            stores: raptor_door::decl::RW_HELD_STORES_SLICED,
        },
        -1,
    );
    let status = unsafe { rw_held_class(c, sinks.as_ptr(), sinks.len(), &stage, node, &mut found) };
    assert_eq!(status, 0, "{}", c.err.to_string_lossy());
    found
}

/// Every node under the sinks, a loop's body included.
fn under(c: &Ctx, sinks: &[u32]) -> Vec<u32> {
    let (mut stack, mut seen, mut all) = (sinks.to_vec(), std::collections::HashSet::new(), vec![]);
    while let Some(n) = stack.pop() {
        if !seen.insert(n) {
            continue;
        }
        all.push(n);
        stack.extend(c.nodes[n as usize].ops.iter().copied());
        if c.table.is_a(c.nodes[n as usize].class, "Loop") {
            stack.extend(c.body_nodes(n).unwrap());
        }
    }
    all
}

fn kind(c: &Ctx, n: u32) -> String {
    c.str_field(n, "kind").unwrap_or_default()
}

/// The `resident` ops over `x` under the sinks: the copies the plan made of it.
fn copies_of(c: &Ctx, sinks: &[u32], x: u32) -> Vec<u32> {
    under(c, sinks)
        .into_iter()
        .filter(|&n| kind(c, n) == "resident" && c.nodes[n as usize].ops[0] == x)
        .collect()
}

/// The operand `k` of every product under the sinks, through a transpose when it is one.
fn product_reads(c: &Ctx, sinks: &[u32], k: usize) -> Vec<u32> {
    under(c, sinks)
        .into_iter()
        .filter(|&n| matches!(kind(c, n).as_str(), "mm" | "mv"))
        .map(|p| {
            let read = c.nodes[p as usize].ops[k];
            if kind(c, read) == "transpose" {
                c.nodes[read as usize].ops[0]
            } else {
                read
            }
        })
        .collect()
}

/// Oracle: the two measured shapes, `mm(transpose(X), B)` and `mm(A, X)` with `X` a team result, each also read by an
/// elementwise `X + B`: on the element-major stage the plan adds ONE plane of `X`'s `N * N` elements, the product reads the
/// copy, the sum reads `X` where it lies and `X` stays IN MEMORY; on the contiguous stage the plan is the one it was before
/// the stage had a layout (no copy, the same planes). With `X` an input, which the device lays element-major already, the
/// element-major stage makes no copy either.
#[test]
fn a_matrix_a_product_walks_down_its_columns_is_copied_once_on_an_element_major_stage() {
    for team in [true, false] {
        for left in [true, false] {
            let c = fresh();
            let x = if team {
                team_read(c, "tm0")
            } else {
                input(c, "x", &[N, N])
            };
            let b = computed(c, "b", N);
            let p = if left {
                let t = op(c, "transpose", &[x]);
                op(c, "mm", &[t, b])
            } else {
                op(c, "mm", &[b, x])
            };
            let sum = op(c, "add", &[x, b]);
            let sinks = stored(c, &[p, sum]);
            let before = planned(c, &sinks, HeldUnit::Sample.into()).1;
            let contiguous = HeldStage {
                unit: HeldUnit::Sample,
                layout: HeldLayout::Contiguous,
                frame_bytes: 0,
                stores: raptor_wings::held::HeldStores::Sliced,
            };
            let (none, same) = planned(c, &sinks, contiguous);
            assert_eq!(same, before, "team {team}, left {left}");
            assert!(copies_of(c, &none, x).is_empty());
            let (made, found) = planned(c, &sinks, ELEMENT_MAJOR);
            if !team {
                assert_eq!(found, before, "an input, left {left}");
                assert!(copies_of(c, &made, x).is_empty(), "an input, left {left}");
                continue;
            }
            assert_eq!(
                found.len(),
                before.len() + 1,
                "team {team}, left {left}: {found:?}"
            );
            assert!(found.iter().any(|p| p.size == N * N));
            let copies = copies_of(c, &made, x);
            assert_eq!(copies.len(), 1, "team {team}, left {left}");
            // the copy is a held resident: the value, then its plane's leaf
            assert_eq!(c.nodes[copies[0] as usize].ops.len(), 2, "value, plane");
            assert_eq!(product_reads(c, &made, usize::from(!left)), copies);
            let sum_reads: Vec<u32> = under(c, &made)
                .into_iter()
                .filter(|&n| kind(c, n) == "add")
                .map(|n| c.nodes[n as usize].ops[0])
                .collect();
            assert_eq!(sum_reads, [x], "the sum reads X where it lies");
            assert_eq!(
                class(c, &made, RW_HELD_ELEMENT_MAJOR, x),
                RW_HELD_CLASS_IN_MEMORY
            );
            assert_eq!(
                class(c, &made, RW_HELD_ELEMENT_MAJOR, copies[0]),
                RW_HELD_CLASS_IN_MEMORY
            );
        }
    }
}

/// Oracle: one copy per value: `X` read transposed as the left operand of one product and as the plain right operand of
/// another is copied once, one plane, and both products read that copy.
#[test]
fn a_matrix_two_products_walk_down_its_columns_is_copied_once() {
    let c = fresh();
    let (x, a) = (team_read(c, "tm0"), computed(c, "a", N));
    let t = op(c, "transpose", &[x]);
    let first = op(c, "mm", &[t, a]);
    let second = op(c, "mm", &[a, x]);
    let sinks = stored(c, &[first, second]);
    let before = planned(c, &sinks, HeldUnit::Sample.into()).1;
    let (made, found) = planned(c, &sinks, ELEMENT_MAJOR);
    assert_eq!(found.len(), before.len() + 1, "{found:?}");
    let copies = copies_of(c, &made, x);
    assert_eq!(copies.len(), 1);
    let mut reads = product_reads(c, &made, 0);
    reads.extend(product_reads(c, &made, 1));
    assert_eq!(
        reads.iter().filter(|&&r| r == copies[0]).count(),
        2,
        "{reads:?}"
    );
}

/// Oracle: what a product walks along its rows, and what does not lie in a plane laid out by sample, is read in place: a plain
/// left operand, a transposed right operand, a vector, a constant table, a held value and a matrix of at most the thread's
/// elements take no copy on the element-major stage; the plan is the contiguous stage's.
#[test]
fn a_matrix_read_along_its_rows_or_not_laid_out_by_sample_is_not_copied() {
    type Shape = fn(&mut Ctx) -> (u32, Vec<u32>);
    let shapes: [(&str, Shape); 8] = [
        ("plain left", |c| {
            let (x, b) = (input(c, "x", &[N, N]), computed(c, "b", N));
            (x, vec![op(c, "mm", &[x, b])])
        }),
        ("transposed right", |c| {
            let (x, b) = (input(c, "x", &[N, N]), input(c, "b", &[N, N]));
            let t = op(c, "transpose", &[x]);
            (x, vec![op(c, "mm", &[b, t])])
        }),
        ("a vector", |c| {
            let (a, v) = (input(c, "a", &[N, N]), input(c, "v", &[N]));
            (v, vec![op(c, "mv", &[a, v])])
        }),
        ("a constant table", |c| {
            let b = input(c, "b", &[9, 9]);
            let entries: Vec<u32> = (0..81)
                .map(|k| {
                    c.make(
                        "Const",
                        "f64",
                        &[],
                        None,
                        &[],
                        &format!("(('literal', {k}.0),)"),
                    )
                    .unwrap()
                })
                .collect();
            let table = c
                .make("Op", "f64", &[9, 9], None, &entries, "(('kind', 'vec'),)")
                .unwrap();
            (table, vec![op(c, "mm", &[b, table])])
        }),
        ("a held value", |c| {
            let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
            let h = op(c, "exp", &[a]);
            let first = op(c, "mm", &[b, h]);
            (h, vec![first, op(c, "sub", &[h, b])])
        }),
        ("an input", |c| {
            let (x, b) = (input(c, "x", &[N, N]), computed(c, "b", N));
            (x, vec![op(c, "mm", &[b, x])])
        }),
        ("a state", |c| {
            let fields = "(('kind', 'table_read'), ('role', 'mutable'), ('name', 'm'))";
            let m = c.make("Leaf", "f64", &[N, N], None, &[], fields).unwrap();
            let b = computed(c, "b", N);
            let t = op(c, "transpose", &[m]);
            (m, vec![op(c, "mm", &[t, b])])
        }),
        ("at most the thread's elements", |c| {
            let (x, b) = (input(c, "x", &[8, 8]), input(c, "b", &[8, 8]));
            (x, vec![op(c, "mm", &[b, x])])
        }),
    ];
    for (what, shape) in shapes {
        let c = fresh();
        let (x, values) = shape(c);
        let sinks = stored(c, &values);
        let (unmade, before) = planned(c, &sinks, HeldUnit::Sample.into());
        let (made, found) = planned(c, &sinks, ELEMENT_MAJOR);
        assert_eq!(found, before, "{what}");
        // a held value's own resident is its plane, on both stages
        let (held, copied) = (copies_of(c, &unmade, x), copies_of(c, &made, x));
        assert_eq!(copied.len(), held.len(), "{what}");
    }
}

/// Oracle: the walk's order by hand: a copy is only ever of a team read, whose plane no store of the stage writes, so a store
/// into a plane a product reads is decided by the prior-read rule alone: `y = mm(m^T, a)` with `m = k + k` before or after
/// it reads `m` in place at the product, a read the plan does not hold, so the store is held on both stages.
#[test]
fn a_store_into_a_plane_a_product_walks_down_its_columns_is_held_on_both_stages() {
    for store_first in [false, true] {
        let c = fresh();
        let fields = "(('kind', 'table_read'), ('role', 'mutable'), ('name', 'm'))";
        let m = c.make("Leaf", "f64", &[N, N], None, &[], fields).unwrap();
        let (a, k) = (computed(c, "a", N), input(c, "k", &[N, N]));
        let t = op(c, "transpose", &[m]);
        let p = op(c, "mm", &[t, a]);
        let v = op(c, "add", &[k, k]);
        let (product, store) = (assign(c, "y", p), assign(c, "m", v));
        let sinks = if store_first {
            [store, product]
        } else {
            [product, store]
        };
        assert_eq!(
            class(c, &sinks, RW_HELD_CONTIGUOUS, v),
            RW_HELD_CLASS_HELD,
            "store first: {store_first}"
        );
        assert_eq!(
            class(c, &sinks, RW_HELD_ELEMENT_MAJOR, v),
            RW_HELD_CLASS_HELD,
            "store first: {store_first}"
        );
    }
}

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

/// A loop of 3 steps carrying the vector `x` and the time `t`, whose next values `body` makes from the two carries; the
/// sink stores the vector it leaves.
fn stepped(c: &mut Ctx, body: impl FnOnce(&mut Ctx, u32, u32) -> u32) -> u32 {
    stepped_storing(c, |c, x, t| (body(c, x, t), vec![]))
}

/// `stepped` whose body also gives the stores it makes in every trip.
fn stepped_storing(c: &mut Ctx, body: impl FnOnce(&mut Ctx, u32, u32) -> (u32, Vec<u32>)) -> u32 {
    let x0 = input(c, "x0", &[9]);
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
            &[9],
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
            &[9],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    assign(c, "y", value)
}

/// Oracle: a copy is made once, at the top of the walk, never in a loop's body: a step whose two products `(t B) X` and
/// `(B - t) X` read `X` in each of its trips reads one copy of `X` (81 elements, one plane) made ahead of the loop, both
/// products reading that one copy.
#[test]
fn a_matrix_a_step_walks_down_its_columns_is_copied_once_ahead_of_the_loop() {
    let c = fresh();
    let (x, b) = (team_read_of(c, "tm0", 9), input(c, "b", &[9, 9]));
    let sink = stepped(c, |c, v, t| {
        let scaled = op(c, "mul", &[b, t]);
        let less = op(c, "sub", &[b, t]);
        let (p, q) = (op(c, "mm", &[scaled, x]), op(c, "mm", &[less, x]));
        let both = op(c, "add", &[p, q]);
        op(c, "mv", &[both, v])
    });
    let before = planned(c, &[sink], HeldUnit::Sample.into()).1;
    let (made, found) = planned(c, &[sink], ELEMENT_MAJOR);
    assert_eq!(found.len(), before.len() + 1, "{found:?}");
    assert!(found.iter().any(|p| p.size == 81));
    let copies = copies_of(c, &made, x);
    assert_eq!(copies.len(), 1);
    let loops: Vec<u32> = under(c, &made)
        .into_iter()
        .filter(|&n| c.table.is_a(c.nodes[n as usize].class, "Loop"))
        .collect();
    assert_eq!(loops.len(), 1);
    let body = c.body_nodes(loops[0]).unwrap();
    assert!(
        !body.contains(&copies[0]),
        "the copy is made ahead of the loop"
    );
    let reads: Vec<u32> = product_reads(c, &made, 1)
        .into_iter()
        .filter(|r| copies.contains(r))
        .collect();
    assert_eq!(
        reads,
        [copies[0], copies[0]],
        "both products in the step read the copy"
    );
}

/// Oracle: a value made inside a loop's body differs from trip to trip, so a copy of it would be made in every trip, which is
/// not the measured trade: the slice of a team plane a step reads at its own time `t`, walked down its columns by the step's
/// product, takes no copy, and the product reads it where it lies.
#[test]
fn a_matrix_a_step_makes_and_walks_down_its_columns_is_not_copied() {
    let c = fresh();
    let b = input(c, "b", &[9, 9]);
    let mut read = 0;
    let sink = stepped(c, |c, v, t| {
        let fields = "(('kind', 'table_read'), ('role', 'lookup'), ('name', 'tm0'))";
        let leaf = c.make("Leaf", "f64", &[], None, &[], fields).unwrap();
        read = c
            .make(
                "TeamRead",
                "f64",
                &[9, 9],
                None,
                &[leaf, t],
                "(('edge', 'unchecked'),)",
            )
            .unwrap();
        let p = op(c, "mm", &[b, read]);
        op(c, "mv", &[p, v])
    });
    let (unmade, before) = planned(c, &[sink], HeldUnit::Sample.into());
    let (made, found) = planned(c, &[sink], ELEMENT_MAJOR);
    assert_eq!(found, before, "{found:?}");
    assert!(copies_of(c, &made, read).is_empty());
    assert_eq!(product_reads(c, &made, 1), product_reads(c, &unmade, 1));
}
