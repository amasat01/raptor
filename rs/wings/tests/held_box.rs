//! The held plan of a unit the thread box copies: every held `resident` names the sample whose slice it writes, a lane's copy
//! names its lane, a value the same in every lane is written once in lane 0's slice, and the planes of the lanes' values keep
//! the colours of the unboxed unit. Oracle: the rules of the boxed plan, written by hand on a kernel whose
//! samples run in rows of 8 (`row = sample / 8`, `column = sample - row * 8`), boxed along the rows: 4 lanes, 8 samples apart.
use raptor_door::decl::{
    rw_held_stage, rx_ctx_free, rx_ctx_new, RW_HELD_CLASS_AT_READER, RW_HELD_CLASS_HELD,
    RW_HELD_CONTIGUOUS, RW_HELD_SAMPLE,
};
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::boxing::{choose_box, rw_box_boxed_sinks};
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{held_plan, rw_held_class, HeldLayout, HeldPlane, HeldStage, HeldUnit};
use std::collections::{HashMap, HashSet};

/// The axis of the rows, the box's.
const ROWS: usize = 0;
/// The lanes of the box.
const LANES: usize = 4;
/// The flat samples between two lanes: one row.
const STRIDE: i64 = 8;
/// The order of the matrices, above the elements the thread keeps.
const N: i64 = 9;

/// A context with the wings' kinds declared, the sample's row and column, and the context's end.
struct Kernel {
    c: &'static mut Ctx,
    row: u32,
    column: u32,
}

impl Kernel {
    fn new() -> Kernel {
        let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
        assert_eq!(unsafe { rw_declare_kinds(c) }, 0);
        let c = unsafe { &mut *c };
        let sample = c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap();
        let eight = c
            .make("Const", "i32", &[], None, &[], "(('literal', 8),)")
            .unwrap();
        let row = Self::int_op(c, "div", sample, eight);
        let whole = Self::int_op(c, "mul", row, eight);
        let column = Self::int_op(c, "sub", sample, whole);
        Kernel { c, row, column }
    }

    fn int_op(c: &mut Ctx, kind: &str, a: u32, b: u32) -> u32 {
        let fields = format!("(('kind', '{kind}'), ('literal', None))");
        c.make("Op", "i32", &[], None, &[a, b], &fields).unwrap()
    }

    /// The `N x N` matrix of every entry `index` as a real.
    fn filled(&mut self, index: u32) -> u32 {
        let real = self
            .c
            .make(
                "Op",
                "f64",
                &[],
                None,
                &[index],
                "(('kind', 'cast'), ('literal', 'f64'))",
            )
            .unwrap();
        self.c
            .make(
                "Op",
                "f64",
                &[N, N],
                None,
                &[real],
                "(('kind', 'splat'), ('literal', None))",
            )
            .unwrap()
    }

    /// The product of two `N x N` matrices.
    fn product(&mut self, a: u32, b: u32) -> u32 {
        self.c
            .make(
                "Op",
                "f64",
                &[N, N],
                None,
                &[a, b],
                "(('kind', 'mm'), ('literal', None))",
            )
            .unwrap()
    }

    /// The store of the sum of a matrix into the scalar `name`.
    fn stored_sum(&mut self, name: &str, value: u32) -> u32 {
        let sum = self
            .c
            .make(
                "Op",
                "f64",
                &[],
                None,
                &[value],
                "(('kind', 'sum'), ('literal', None))",
            )
            .unwrap();
        let fields = format!("(('kind', 'assign'), ('name', '{name}'), ('role', 'mutable'))");
        self.c
            .make("Assign", "f64", &[], None, &[sum], &fields)
            .unwrap()
    }

    /// The sinks copied for the box's lanes.
    fn boxed(&mut self, sinks: &[u32]) -> Vec<u32> {
        let mut made = vec![0u32; sinks.len() * LANES];
        let mut count = 0;
        let status = unsafe {
            rw_box_boxed_sinks(
                self.c,
                sinks.as_ptr(),
                sinks.len(),
                ROWS,
                LANES,
                STRIDE,
                made.as_mut_ptr(),
                made.len(),
                &mut count,
            )
        };
        assert_eq!(status, 0, "{}", self.c.err.to_string_lossy());
        made.truncate(count);
        made
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { rx_ctx_free((self.c as *mut Ctx).cast()) };
    }
}

/// Every held `resident` op under the sinks: those whose first plane operand is a lookup leaf.
fn held_residents(c: &Ctx, sinks: &[u32]) -> Vec<u32> {
    let (mut stack, mut seen, mut found) = (sinks.to_vec(), HashSet::new(), vec![]);
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        let operands = &c.nodes[node as usize].ops;
        let resident = c.str_field(node, "kind").is_ok_and(|k| k == "resident");
        let lookup = |o: &u32| c.str_field(*o, "role").is_ok_and(|r| r == "lookup");
        if resident && operands.get(1).is_some_and(lookup) {
            found.push(node);
        }
        stack.extend(operands.iter().copied());
    }
    found.sort_unstable();
    found
}

/// The plane a held resident writes: its first plane leaf's name.
fn plane(c: &Ctx, resident: u32) -> String {
    c.str_field(c.nodes[resident as usize].ops[1], "name")
        .unwrap()
}

/// The samples past the thread's own that the sample index of a held resident names: 0 for the `SampleIndex` itself, `k` for
/// `SampleIndex + k`; none when its last operand is no sample index.
fn lane_offset(c: &Ctx, resident: u32) -> Option<i64> {
    let index = *c.nodes[resident as usize].ops.last().unwrap();
    let class = |n: u32| c.table.classes[c.nodes[n as usize].class].name.clone();
    if class(index) == "SampleIndex" {
        return Some(0);
    }
    let added = c.str_field(index, "kind").is_ok_and(|k| k == "add");
    let operands = &c.nodes[index as usize].ops;
    if !added || class(operands[0]) != "SampleIndex" {
        return None;
    }
    match c.field(operands[1], "literal").ok()? {
        raptor_ir::value::Val::Int(k) => Some(k as i64),
        _ => None,
    }
}

/// The planes the plan of the sinks takes, unboxed or along the box.
fn plan(k: &mut Kernel, sinks: &[u32], boxed: Option<usize>) -> (Vec<u32>, Vec<HeldPlane>) {
    let stage = HeldStage {
        unit: HeldUnit::Sample,
        layout: HeldLayout::Contiguous,
        boxed,
    };
    held_plan(k.c, sinks, stage, &[]).unwrap()
}

/// The resident over `value` under the sinks, if one places it.
fn resident_of(c: &Ctx, sinks: &[u32], value: u32) -> Option<u32> {
    held_residents(c, sinks)
        .into_iter()
        .find(|&r| c.nodes[r as usize].ops[0] == value)
}

/// The resident under the sinks over the product of the values the residents `l` and `r` place.
fn product_resident(c: &Ctx, sinks: &[u32], l: u32, r: u32) -> Option<u32> {
    held_residents(c, sinks)
        .into_iter()
        .find(|&res| c.nodes[c.nodes[res as usize].ops[0] as usize].ops[..] == [l, r])
}

/// The residents under the sinks whose value is an op of `kind`.
fn residents_over(c: &Ctx, sinks: &[u32], kind: &str) -> Vec<u32> {
    held_residents(c, sinks)
        .into_iter()
        .filter(|&r| {
            c.str_field(c.nodes[r as usize].ops[0], "kind")
                .is_ok_and(|k| k == kind)
        })
        .collect()
}

/// The lane offsets the residents name, sorted.
fn offsets(c: &Ctx, residents: &[u32]) -> Vec<Option<i64>> {
    let mut at: Vec<Option<i64>> = residents.iter().map(|&r| lane_offset(c, r)).collect();
    at.sort_unstable();
    at
}

/// Oracle: the lane's index: every held resident ends with the index of the sample whose slice it writes, the thread's own sample
/// (the row's matrix, read twice, and the product, read twice, are held).
#[test]
fn a_held_value_is_placed_at_the_index_of_its_sample() {
    let mut k = Kernel::new();
    let b = k.filled(k.row);
    let p = k.product(b, b);
    let sinks = [k.stored_sum("y0", p), k.stored_sum("y1", p)];
    let (made, found) = plan(&mut k, &sinks, None);
    let residents = held_residents(k.c, &made);
    assert_eq!(offsets(k.c, &residents), [Some(0), Some(0)], "{found:?}");
}

/// Oracle: the lane's index on the 4-lane box. Five values are held: the row's matrix `R`, the column's `C`, `R R`, `C C` and
/// `(R R)(C C)`. The three of the row differ between lanes: one resident per lane each, lane `k` naming `sample + 8k`. The two
/// of the column are the same in every lane: one resident each, at the thread's own sample, which every lane reads.
#[test]
fn a_lane_s_value_is_written_at_its_lane_s_sample_and_a_value_every_lane_shares_once() {
    let mut k = Kernel::new();
    let (by_row, by_column) = (k.filled(k.row), k.filled(k.column));
    let lane_value = k.product(by_row, by_row);
    let shared = k.product(by_column, by_column);
    let both = k.product(lane_value, shared);
    let sinks = [
        k.stored_sum("y0", lane_value),
        k.stored_sum("y1", both),
        k.stored_sum("y2", shared),
    ];
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    let boxed = k.boxed(&made);
    let residents = held_residents(k.c, &boxed);
    let mut want = vec![Some(0); 2];
    for lane in 0..LANES as i64 {
        want.extend([Some(lane * STRIDE); 3]);
    }
    want.sort_unstable();
    assert_eq!(offsets(k.c, &residents), want, "{found:?}");
    let column = resident_of(k.c, &boxed, by_column).unwrap();
    let once = product_resident(k.c, &boxed, column, column).unwrap();
    assert_eq!(lane_offset(k.c, once), Some(0));
}

/// Oracle: the colours under the box by hand on the walk `C, A = C C, R, P = R R, Q = R C` (`C` of the column, `R` of the row; each
/// product read once, `C` and `R` until `Q`). Unboxed, three planes: `C`; `A` then `R`; `P` then `Q`. Boxed along the rows,
/// `C` and `A`, the same in every lane, live in lane 0's slice until every lane has read them, so each takes a plane of its
/// own; `R`, `P` and `Q`, a lane's values, keep their unboxed overlaps, so `P` and `Q` still share: four planes, within the
/// bound of the unboxed three plus one per shared value.
#[test]
fn a_boxed_unit_keeps_the_unboxed_colours_of_its_lanes_values_and_gives_a_shared_value_its_own_plane(
) {
    let mut k = Kernel::new();
    let by_column = k.filled(k.column);
    let a = k.product(by_column, by_column);
    let y0 = k.stored_sum("y0", a);
    let by_row = k.filled(k.row);
    let p = k.product(by_row, by_row);
    let y1 = k.stored_sum("y1", p);
    let q = k.product(by_row, by_column);
    let sinks = [y0, y1, k.stored_sum("y2", q)];
    let (_, unboxed) = plan(&mut k, &sinks, None);
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    assert_eq!(
        (unboxed.len(), found.len()),
        (3, 4),
        "{unboxed:?} {found:?}"
    );
    let (c_at, r_at) = (
        resident_of(k.c, &made, by_column).unwrap(),
        resident_of(k.c, &made, by_row).unwrap(),
    );
    let at = |l: u32, r: u32| product_resident(k.c, &made, l, r).unwrap();
    let (a_at, p_at, q_at) = (at(c_at, c_at), at(r_at, r_at), at(r_at, c_at));
    let of = |resident: u32| plane(k.c, resident);
    assert_eq!(of(p_at), of(q_at), "P and Q share: {found:?}");
    let shared_planes = [of(c_at), of(a_at)];
    for lane_value in [r_at, p_at, q_at] {
        assert!(!shared_planes.contains(&of(lane_value)), "{found:?}");
    }
    assert_ne!(shared_planes[0], shared_planes[1]);
}

/// Oracle: the lane's index and the held factorisation's form: a factorisation of a lane's matrix that a loop reads is held in its
/// two planes by one resident per lane, whose last operand names the lane's sample after its two plane leaves.
#[test]
fn a_held_factorisation_of_a_lane_s_matrix_is_written_at_its_lane_s_sample() {
    let mut k = Kernel::new();
    let by_row = k.filled(k.row);
    let fields = "(('kind', 'lu'), ('literal', None))";
    let f =
        k.c.make("Op", "f64", &[N, N], Some("lu_factor"), &[by_row], fields)
            .unwrap();
    let index =
        k.c.make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let carry =
        k.c.make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 's'))",
        )
        .unwrap();
    let rhs =
        k.c.make(
            "Op",
            "f64",
            &[N],
            None,
            &[carry],
            "(('kind', 'splat'), ('literal', None))",
        )
        .unwrap();
    let solved =
        k.c.make(
            "Op",
            "f64",
            &[N],
            None,
            &[f, rhs],
            "(('kind', 'lu_solve'), ('literal', None))",
        )
        .unwrap();
    let next =
        k.c.make(
            "Op",
            "f64",
            &[],
            None,
            &[solved],
            "(('kind', 'sum'), ('literal', None))",
        )
        .unwrap();
    let zero =
        k.c.make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
            .unwrap();
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[zero],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = k.c.build_loop(&parts).unwrap();
    let value =
        k.c.make(
            "LoopValue",
            "f64",
            &[],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    let fields = "(('kind', 'assign'), ('name', 'y'), ('role', 'mutable'))";
    let sink =
        k.c.make("Assign", "f64", &[], None, &[value], fields)
            .unwrap();
    let (made, found) = plan(&mut k, &[sink], Some(ROWS));
    let factors = residents_over(k.c, &made, "lu");
    assert_eq!(factors.len(), 1, "{found:?}");
    let operands = &k.c.nodes[factors[0] as usize].ops;
    assert_eq!(
        operands.len(),
        4,
        "the factor, its REAL and INT32 leaves, its sample"
    );
    assert_eq!(lane_offset(k.c, factors[0]), Some(0));
    let boxed = k.boxed(&made);
    let per_lane: Vec<Option<i64>> = (0..LANES as i64).map(|l| Some(l * STRIDE)).collect();
    assert_eq!(
        offsets(k.c, &residents_over(k.c, &boxed, "lu")),
        per_lane,
        "{found:?}"
    );
}

/// Every node under the sinks.
fn every_node(c: &Ctx, sinks: &[u32]) -> Vec<u32> {
    let (mut stack, mut seen) = (sinks.to_vec(), HashSet::new());
    while let Some(node) = stack.pop() {
        if seen.insert(node) {
            stack.extend(c.nodes[node as usize].ops.iter().copied());
        }
    }
    let mut found: Vec<u32> = seen.into_iter().collect();
    found.sort_unstable();
    found
}

/// The class the door names for `node` under the sinks on the stage over the samples, boxed along `box_axis` (-1: unboxed).
fn class_of(c: &mut Ctx, sinks: &[u32], box_axis: i64, node: u32) -> i32 {
    let stage = rw_held_stage {
        unit: RW_HELD_SAMPLE,
        layout: RW_HELD_CONTIGUOUS,
        box_axis,
    };
    let mut class = -1;
    let status = unsafe { rw_held_class(c, sinks.as_ptr(), sinks.len(), &stage, node, &mut class) };
    assert_eq!(status, 0, "{}", c.err.to_string_lossy());
    class
}

/// The nodes under the boxed sinks the door's class names HELD: values no resident places, which a writer refuses. The boxed
/// sinks are the lanes' copies, so they are asked about unboxed.
fn unplaced(c: &mut Ctx, sinks: &[u32]) -> Vec<u32> {
    let mut found = vec![];
    for node in every_node(c, sinks) {
        if class_of(c, sinks, -1, node) == RW_HELD_CLASS_HELD {
            found.push(node);
        }
    }
    found
}

/// Oracle: a transpose a product reads is its view of the operand, and the operand of the column, the same in every lane, is
/// held once at lane 0's sample: every lane's product reads the one transpose of that one resident, so no lane reads a slice
/// nothing wrote, and the boxed sinks leave nothing unplaced.
#[test]
fn every_lane_views_the_one_resident_of_a_value_all_lanes_share() {
    let mut k = Kernel::new();
    let (by_row, by_column) = (k.filled(k.row), k.filled(k.column));
    let shared = k.product(by_column, by_column);
    let t =
        k.c.make_op("transpose", &[shared], &raptor_ir::value::Val::None)
            .unwrap();
    let viewed = k.product(by_row, t);
    let sinks = [k.stored_sum("y", viewed)];
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    let boxed = k.boxed(&made);
    let mut transposes = HashSet::new();
    for node in every_node(k.c, &boxed) {
        if k.c.str_field(node, "kind").is_ok_and(|kind| kind == "mm") {
            let operand = k.c.nodes[node as usize].ops[1];
            if k.c
                .str_field(operand, "kind")
                .is_ok_and(|kind| kind == "transpose")
            {
                transposes.insert(operand);
            }
        }
    }
    assert_eq!(transposes.len(), 1, "{found:?}");
    let t = *transposes.iter().next().unwrap();
    let resident = k.c.nodes[t as usize].ops[0];
    assert_eq!(lane_offset(k.c, resident), Some(0), "{found:?}");
    assert_eq!(unplaced(k.c, &boxed), Vec::<u32>::new());
}

/// Oracle: the cost of computing again, under the box: the exponential of a matrix of the column, the same in every lane, is
/// read by each lane's own product with a matrix of the row, so computing it at its reader computes it once per lane: it is
/// held once (one plane more than unboxed), and the boxed sinks leave nothing unplaced.
#[test]
fn a_value_all_lanes_share_that_is_dear_to_compute_is_held_once() {
    let mut k = Kernel::new();
    let (by_row, by_column) = (k.filled(k.row), k.filled(k.column));
    let e =
        k.c.make_op("exp", &[by_column], &raptor_ir::value::Val::None)
            .unwrap();
    let read =
        k.c.make_op("mul", &[e, by_row], &raptor_ir::value::Val::None)
            .unwrap();
    let sinks = [k.stored_sum("y", read)];
    let (_, unboxed) = plan(&mut k, &sinks, None);
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    assert_eq!(found.len(), unboxed.len() + 1, "{unboxed:?} {found:?}");
    let boxed = k.boxed(&made);
    assert_eq!(unplaced(k.c, &boxed), Vec::<u32>::new());
}

/// Oracle: the class a writer asks is the class the plan placed by, as both take the one stage: the exponential of a matrix
/// of the column read by each lane's product is computed at its reader unboxed (AT_READER) and held once along the box, so
/// the class asked on the box's stage is HELD, the plan's, where a class asked without the box named AT_READER.
#[test]
fn the_class_asked_on_a_boxed_stage_is_the_class_the_plan_placed_by() {
    let mut k = Kernel::new();
    let (by_row, by_column) = (k.filled(k.row), k.filled(k.column));
    let e =
        k.c.make_op("exp", &[by_column], &raptor_ir::value::Val::None)
            .unwrap();
    let read =
        k.c.make_op("mul", &[e, by_row], &raptor_ir::value::Val::None)
            .unwrap();
    let sinks = [k.stored_sum("y", read)];
    let (_, unboxed) = plan(&mut k, &sinks, None);
    let (_, boxed) = plan(&mut k, &sinks, Some(ROWS));
    assert_eq!(boxed.len(), unboxed.len() + 1, "the box holds e");
    assert_eq!(class_of(k.c, &sinks, -1, e), RW_HELD_CLASS_AT_READER);
    assert_eq!(class_of(k.c, &sinks, ROWS as i64, e), RW_HELD_CLASS_HELD);
}

// a fused loop that carries a matrix: one carry per lane in the slot's own shape, held per lane

/// The trips of the fused loops below.
const TRIPS: i64 = 3;

impl Kernel {
    /// A carry of slot 0 of a loop at depth 0, of the shape and dtype.
    fn carry(&mut self, shape: &[i64], dtype: &str) -> u32 {
        let fields = "(('depth', 0), ('slot', 0), ('name', 'm'))";
        self.c
            .make("LoopCarry", dtype, shape, None, &[], fields)
            .unwrap()
    }

    /// The value the loop of `TRIPS` trips over the one carry leaves in it.
    fn looped(&mut self, carry: u32, init: u32, next: u32) -> u32 {
        let index = self
            .c
            .make(
                "LoopIndex",
                "int32",
                &[],
                None,
                &[],
                "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
            )
            .unwrap();
        let parts = raptor_ir::build::LoopParts {
            index,
            carries: &[carry],
            inits: &[init],
            nexts: &[next],
            range: (0, TRIPS, 1),
            body_sinks: &[],
            exit_cond: None,
            exit_values: &[],
            count: None,
            count_tail: false,
            dynamic: None,
        };
        let lp = self.c.build_loop(&parts).unwrap();
        let (dtype, shape) = (
            self.c.nodes[carry as usize].dtype.clone(),
            self.c.nodes[carry as usize].shape.clone(),
        );
        self.c
            .make(
                "LoopValue",
                &dtype,
                &shape,
                None,
                &[lp],
                "(('kind', 'loop_value'), ('literal', 0))",
            )
            .unwrap()
    }

    /// The `N x N` matrix of zeros, the same in every lane.
    fn zeros(&mut self) -> u32 {
        let zero = self
            .c
            .make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
            .unwrap();
        self.c
            .make(
                "Op",
                "f64",
                &[N, N],
                None,
                &[zero],
                "(('kind', 'splat'), ('literal', None))",
            )
            .unwrap()
    }

    /// The sink of `M <- M B + B` over `TRIPS` trips from `init`, `B` the row's matrix: the sum of what the loop leaves in `M`.
    fn walked(&mut self, init: u32) -> u32 {
        let b = self.filled(self.row);
        let m = self.carry(&[N, N], "f64");
        let mb = self.product(m, b);
        let next = self.c.make_op("add", &[mb, b], &Val::None).unwrap();
        let left = self.looped(m, init, next);
        self.stored_sum("w", left)
    }

    /// The sink `o = feat[index]`: a plane every lane reads at the same cells when `index` does not move along the box.
    fn read_at(&mut self, index: u32) -> u32 {
        let feat = self
            .c
            .make(
                "Leaf",
                "f64",
                &[],
                None,
                &[],
                "(('kind', 'table_read'), ('name', 'feat'), ('role', 'lookup'))",
            )
            .unwrap();
        let read = self
            .c
            .make("At", "f64", &[], None, &[feat, index], "()")
            .unwrap();
        let fields = "(('kind', 'assign'), ('name', 'o'), ('role', 'mutable'))";
        self.c
            .make("Assign", "f64", &[], None, &[read], fields)
            .unwrap()
    }

    /// The box the kernel's sinks with a read of a plane at the sample's column are written with, at `card` lanes.
    fn chosen(&mut self, sinks: &[u32], card: i64) -> Option<(usize, i64, i64)> {
        let mut all = sinks.to_vec();
        all.push(self.read_at(self.column));
        choose_box(self.c, &all, 1, card)
            .unwrap()
            .map(|b| (b.axis, b.lanes, b.stride))
    }
}

/// The loops under the sinks.
fn loops_under(c: &Ctx, sinks: &[u32]) -> Vec<u32> {
    every_node(c, sinks)
        .into_iter()
        .filter(|&n| c.table.classes[c.nodes[n as usize].class].name == "Loop")
        .collect()
}

/// The nodes a field of the node lists.
fn listed(c: &Ctx, node: u32, field: &str) -> Vec<u32> {
    match c.field(node, field).unwrap() {
        Val::Tuple(items) | Val::List(items) => items
            .into_iter()
            .filter_map(|v| match v {
                Val::Node(n) => Some(n),
                _ => None,
            })
            .collect(),
        _ => vec![],
    }
}

/// Whether `from` reaches `to` through operands.
fn reaches(c: &Ctx, from: u32, to: u32) -> bool {
    every_node(c, &[from]).contains(&to)
}

/// Oracle: the fused loop by hand: a fused loop over a 9x9 carry takes one carry per lane, each `9 x 9`, its
/// initial value and next value that lane's own (each a held resident naming the lane's sample, `sample + 8k`), and lane `k`'s
/// box store reads what the loop leaves in carry `k`; no node packs the lanes into a vector of 4.
#[test]
fn a_fused_loop_over_a_matrix_carries_each_lane_s_matrix_in_its_own_shape() {
    let mut k = Kernel::new();
    let init = k.filled(k.row);
    let sinks = [k.walked(init)];
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    let boxed = k.boxed(&made);
    let loops = loops_under(k.c, &boxed);
    assert_eq!(loops.len(), 1, "one loop for the box: {found:?}");
    let lp = loops[0];
    let carries = listed(k.c, lp, "carries");
    let nexts = listed(k.c, lp, "nexts");
    assert_eq!(carries.len(), LANES);
    let inits = &k.c.nodes[lp as usize].ops[..LANES];
    for lane in 0..LANES {
        assert_eq!(k.c.nodes[carries[lane] as usize].shape, [N, N]);
        let at = Some(lane as i64 * STRIDE);
        assert_eq!(lane_offset(k.c, inits[lane]), at, "lane {lane}'s init");
        assert_eq!(lane_offset(k.c, nexts[lane]), at, "lane {lane}'s next");
    }
    for node in every_node(k.c, &boxed) {
        assert_ne!(k.c.nodes[node as usize].shape, [LANES as i64], "{node}");
    }
    for (lane, &store) in boxed.iter().enumerate() {
        let value = every_node(k.c, &[store])
            .into_iter()
            .find(|&n| k.c.table.classes[k.c.nodes[n as usize].class].name == "LoopValue");
        let slot = k.c.field(value.unwrap(), "literal").unwrap();
        assert_eq!(slot, Val::Int(lane as i128), "lane {lane} reads its carry");
    }
}

/// Oracle: the plane bound: a boxed loop holds the unboxed loop's slot planes and never more. The carry starts
/// from zeros, the same in every lane, so only the plan's per-lane residents keep the lanes apart: lane `k`'s carry and next
/// are held at `sample + 8k`, every lane's carry in the slot's one plane and every lane's next in the next's one plane.
#[test]
fn a_fused_loop_holds_each_lane_s_carry_at_its_lane_s_sample_in_the_unboxed_planes() {
    let mut k = Kernel::new();
    let init = k.zeros();
    let sinks = [k.walked(init)];
    let (_, unboxed) = plan(&mut k, &sinks, None);
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    assert_eq!(found.len(), unboxed.len(), "{unboxed:?} {found:?}");
    let boxed = k.boxed(&made);
    let lp = loops_under(k.c, &boxed)[0];
    let (inits, nexts) = (
        k.c.nodes[lp as usize].ops[..LANES].to_vec(),
        listed(k.c, lp, "nexts"),
    );
    let per_lane: Vec<Option<i64>> = (0..LANES as i64).map(|l| Some(l * STRIDE)).collect();
    assert_eq!(offsets(k.c, &inits), per_lane);
    assert_eq!(offsets(k.c, &nexts), per_lane);
    let planes_of = |residents: &[u32]| -> HashSet<String> {
        residents.iter().map(|&r| plane(k.c, r)).collect()
    };
    let (slot, next) = (planes_of(&inits), planes_of(&nexts));
    assert_eq!((slot.len(), next.len()), (1, 1), "{found:?}");
    assert_ne!(slot, next);
}

/// Oracle: the order of the trips: each of the 3 trips writes every lane's `M`, then reads them. The fused
/// loop's nexts are its lanes' in order, so trip `t + 1` binds lane `k`'s carry to the next lane `k` wrote in trip `t`, after
/// every lane wrote; lane `k`'s next reads lane `k`'s carry and no other lane's.
#[test]
fn every_trip_of_a_fused_loop_writes_each_lane_s_matrix_before_any_lane_reads_it() {
    let mut k = Kernel::new();
    let init = k.filled(k.row);
    let sinks = [k.walked(init)];
    let (made, _) = plan(&mut k, &sinks, Some(ROWS));
    let boxed = k.boxed(&made);
    let lp = loops_under(k.c, &boxed)[0];
    let stop = k.c.field(lp, "stop").unwrap();
    assert_eq!(stop, Val::Int(TRIPS as i128));
    let (carries, nexts) = (listed(k.c, lp, "carries"), listed(k.c, lp, "nexts"));
    assert_eq!((carries.len(), nexts.len()), (LANES, LANES));
    for (lane, &next) in nexts.iter().enumerate() {
        for (other, &carry) in carries.iter().enumerate() {
            assert_eq!(reaches(k.c, next, carry), lane == other, "{lane} {other}");
        }
    }
}

/// FNV-1a of the text: a fixed hash of a fixed text.
fn fnv(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The text of the nodes under the sinks: each node's class, type, fields and operands, a node seen before by its number in
/// the walk, so that two texts are equal when the graphs are.
fn text_of(c: &Ctx, sinks: &[u32]) -> String {
    fn node(c: &Ctx, n: u32, seen: &mut HashMap<u32, usize>, out: &mut String) {
        if let Some(at) = seen.get(&n) {
            out.push_str(&format!("@{at}"));
            return;
        }
        seen.insert(n, seen.len());
        let nd = &c.nodes[n as usize];
        let class = &c.table.classes[nd.class].name;
        out.push_str(&format!("{class}:{}{:?}{:?}[", nd.dtype, nd.shape, nd.tag));
        for v in &nd.fields {
            val(c, v, seen, out);
            out.push(',');
        }
        out.push_str("](");
        for &o in &nd.ops {
            node(c, o, seen, out);
            out.push(',');
        }
        out.push(')');
    }
    fn val(c: &Ctx, v: &Val, seen: &mut HashMap<u32, usize>, out: &mut String) {
        match v {
            Val::Node(n) => node(c, *n, seen, out),
            Val::Tuple(items) | Val::List(items) => {
                out.push('(');
                for item in items {
                    val(c, item, seen, out);
                    out.push(',');
                }
                out.push(')');
            }
            other => out.push_str(&raptor_ir::value::text_val(other)),
        }
    }
    let (mut seen, mut out) = (HashMap::new(), String::new());
    for &s in sinks {
        node(c, s, &mut seen, &mut out);
        out.push('\n');
    }
    out
}

impl Kernel {
    /// The row as a real.
    fn row_real(&mut self) -> u32 {
        self.c
            .make(
                "Op",
                "f64",
                &[],
                None,
                &[self.row],
                "(('kind', 'cast'), ('literal', 'f64'))",
            )
            .unwrap()
    }

    /// The scalar store `w` of the value.
    fn stored(&mut self, value: u32) -> u32 {
        let fields = "(('kind', 'assign'), ('name', 'w'), ('role', 'mutable'))";
        self.c
            .make("Assign", "f64", &[], None, &[value], fields)
            .unwrap()
    }

    /// The digest of the text of the kernel's sinks boxed along the rows.
    fn boxed_digest(&mut self, sink: u32) -> u64 {
        assert!(self.chosen(&[sink], 4).is_some());
        let boxed = self.boxed(&[sink]);
        fnv(&text_of(self.c, &boxed))
    }
}

/// Oracle: the text of the boxed sinks on the parent of this change, taken there: a fused loop over scalar carries keeps one
/// carry of the 4 lanes per slot, read back by component. The digest covers every node under the boxed sinks, node for node:
/// its class, dtype, shape, tag, fields (a node a field names as its own text) and operands, in walk order. Two kernels: one
/// slot `s <- s r`; two slots `a <- a r`, `b <- b + a`, the next of one reading the other.
#[test]
fn a_fused_loop_over_a_scalar_keeps_its_vector_of_the_lanes() {
    let mut k = Kernel::new();
    let real = k.row_real();
    let s = k.carry(&[], "f64");
    let next = k.c.make_op("mul", &[s, real], &Val::None).unwrap();
    let left = k.looped(s, real, next);
    let sink = k.stored(left);
    assert_eq!(k.boxed_digest(sink), 5_461_961_134_307_779_424);

    let mut k = Kernel::new();
    let real = k.row_real();
    let a = k.carry(&[], "f64");
    let b =
        k.c.make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 1), ('name', 'b'))",
        )
        .unwrap();
    let next_a = k.c.make_op("mul", &[a, real], &Val::None).unwrap();
    let next_b = k.c.make_op("add", &[b, a], &Val::None).unwrap();
    let index =
        k.c.make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[a, b],
        inits: &[real, real],
        nexts: &[next_a, next_b],
        range: (0, TRIPS, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = k.c.build_loop(&parts).unwrap();
    let mut left = vec![];
    for slot in 0..2 {
        let fields = format!("(('kind', 'loop_value'), ('literal', {slot}))");
        left.push(
            k.c.make("LoopValue", "f64", &[], None, &[lp], &fields)
                .unwrap(),
        );
    }
    let both = k.c.make_op("add", &left, &Val::None).unwrap();
    let sink = k.stored(both);
    assert_eq!(k.boxed_digest(sink), 5_160_542_442_671_292_366);
}

/// Oracle: the eligibility rule: a carry of rank 1 or more that the plan does not hold (a vector, or a
/// matrix of at most the thread limit, 8 x 8 = 64 elements) keeps the loop unboxed, where the same loop over a 9x9 carry
/// boxes; asked to box it anyway, the box refuses it by name, so no writer receives a fused carry it cannot spell.
#[test]
fn a_fused_carry_the_plan_does_not_hold_keeps_the_loop_unboxed() {
    for (shape, boxes) in [(vec![N, N], true), (vec![N], false), (vec![8, 8], false)] {
        let mut k = Kernel::new();
        let real =
            k.c.make(
                "Op",
                "f64",
                &[],
                None,
                &[k.row],
                "(('kind', 'cast'), ('literal', 'f64'))",
            )
            .unwrap();
        let fill = "(('kind', 'splat'), ('literal', None))";
        let init = k.c.make("Op", "f64", &shape, None, &[real], fill).unwrap();
        let m = k.carry(&shape, "f64");
        let next = k.c.make_op("mul", &[m, init], &Val::None).unwrap();
        let left = k.looped(m, init, next);
        let sinks = [k.stored_sum("w", left)];
        assert_eq!(k.chosen(&sinks, 4).is_some(), boxes, "{shape:?}");
        if !boxes {
            let (made, _) = plan(&mut k, &sinks, Some(ROWS));
            let mut out = vec![0u32; LANES];
            let mut count = 0;
            let status = unsafe {
                rw_box_boxed_sinks(
                    k.c,
                    made.as_ptr(),
                    made.len(),
                    ROWS,
                    LANES,
                    STRIDE,
                    out.as_mut_ptr(),
                    out.len(),
                    &mut count,
                )
            };
            let err = k.c.err.to_string_lossy().into_owned();
            assert!(status != 0 && err.contains("held"), "{shape:?}: {err}");
        }
    }
}

/// Oracle: what boxed before this change and does not now still does not: a matrix carry of integers, a loop holding a loop,
/// and lanes that do not divide the axis (a sample space of rows of 8 in groups of 6, boxed along the 6: 3 lanes box, 4 do not).
#[test]
fn a_fused_loop_the_box_cannot_take_stays_unboxed() {
    let mut k = Kernel::new();
    let m = k.carry(&[N, N], "i32");
    let fill = "(('kind', 'splat'), ('literal', None))";
    let init =
        k.c.make("Op", "i32", &[N, N], None, &[k.row], fill)
            .unwrap();
    let next = k.c.make_op("add", &[m, init], &Val::None).unwrap();
    let left = k.looped(m, init, next);
    let sum = k.c.make_op("sum", &[left], &Val::None).unwrap();
    let real =
        k.c.make_op("cast", &[sum], &Val::Str("f64".into()))
            .unwrap();
    let fields = "(('kind', 'assign'), ('name', 'w'), ('role', 'mutable'))";
    let sink =
        k.c.make("Assign", "f64", &[], None, &[real], fields)
            .unwrap();
    assert_eq!(k.chosen(&[sink], 4), None, "a carry of integers");

    let mut k = Kernel::new();
    let b = k.filled(k.row);
    let m = k.carry(&[N, N], "f64");
    let inner_carry =
        k.c.make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 1), ('slot', 0), ('name', 's'))",
        )
        .unwrap();
    let total = k.c.make_op("sum", &[m], &Val::None).unwrap();
    let inner_next =
        k.c.make_op("add", &[inner_carry, total], &Val::None)
            .unwrap();
    let inner = k.looped(inner_carry, total, inner_next);
    let spread =
        k.c.make_op("splat", &[inner], &Val::Tuple(vec![Val::Int(N as i128); 2]))
            .unwrap();
    let next = k.c.make_op("mul", &[spread, b], &Val::None).unwrap();
    let left = k.looped(m, b, next);
    let sinks = [k.stored_sum("w", left)];
    assert_eq!(k.chosen(&sinks, 4), None, "a loop holding a loop");

    let mut k = Kernel::new();
    let sample =
        k.c.make("SampleIndex", "i32", &[], None, &[], "()")
            .unwrap();
    let group =
        k.c.make("Const", "i32", &[], None, &[], "(('literal', 48),)")
            .unwrap();
    let eight =
        k.c.make("Const", "i32", &[], None, &[], "(('literal', 8),)")
            .unwrap();
    let block = Kernel::int_op(k.c, "div", sample, group);
    let start = Kernel::int_op(k.c, "mul", block, eight);
    let cell = Kernel::int_op(k.c, "add", start, k.column);
    let init = k.filled(k.row);
    let sinks = [k.walked(init), k.read_at(cell)];
    assert_eq!(
        choose_box(k.c, &sinks, 1, 3)
            .unwrap()
            .map(|b| (b.axis, b.lanes)),
        Some((1, 3))
    );
    assert!(
        choose_box(k.c, &sinks, 1, 4).unwrap().is_none(),
        "4 lanes do not divide 6"
    );
}

/// Oracle: the bound when a fused loop's next value is the same in every lane: lane `k` still writes it in its own slice, so it
/// keeps the unboxed colours (here zeros replace `M` each trip; after the loop `P = R R`, `Q = P R` and `Q R`, all
/// live at once, take the planes of the carry and of the next value once the loop is done, as unboxed).
#[test]
fn a_fused_loop_s_next_value_alike_in_every_lane_keeps_the_unboxed_planes() {
    let mut k = Kernel::new();
    let by_row = k.filled(k.row);
    let m = k.carry(&[N, N], "f64");
    let next = k.zeros();
    let left = k.looped(m, by_row, next);
    let w = k.stored_sum("w", left);
    let after = k.filled(k.row);
    let p = k.product(after, after);
    let q = k.product(p, after);
    let r = k.product(q, after);
    let sinks = [
        w,
        k.stored_sum("y0", p),
        k.stored_sum("y1", q),
        k.stored_sum("y2", r),
        k.stored_sum("y3", p),
        k.stored_sum("y4", q),
    ];
    let (_, unboxed) = plan(&mut k, &sinks, None);
    let (made, found) = plan(&mut k, &sinks, Some(ROWS));
    assert_eq!(found.len(), unboxed.len(), "{unboxed:?} {found:?}");
    let boxed = k.boxed(&made);
    let lp = loops_under(k.c, &boxed)[0];
    let per_lane: Vec<Option<i64>> = (0..LANES as i64).map(|l| Some(l * STRIDE)).collect();
    assert_eq!(offsets(k.c, &listed(k.c, lp, "nexts")), per_lane);
}

impl Kernel {
    /// A `resident` op placing the value in the plane `pl`, as a pass before the box leaves it.
    fn resident(&mut self, value: u32) -> u32 {
        let leaf = self
            .c
            .make(
                "Leaf",
                "f64",
                &[N, N],
                None,
                &[],
                "(('kind', 'table_read'), ('name', 'pl'), ('role', 'lookup'))",
            )
            .unwrap();
        self.c
            .make(
                "Op",
                "f64",
                &[N, N],
                None,
                &[value, leaf],
                "(('kind', 'resident'), ('literal', 'pl'))",
            )
            .unwrap()
    }
}

/// Oracle: the eligibility rule for a 9x9 carry the plan would otherwise hold: it boxes only when the loop changes it and
/// neither its initial nor its next value is already a resident. A carry the loop passes through unchanged has no next value
/// to hold per lane, and a resident made before the plan is written at no lane's sample; each keeps the loop unboxed, where
/// the box would refuse it.
#[test]
fn a_matrix_carry_unchanged_or_already_placed_keeps_the_loop_unboxed() {
    for case in ["unchanged", "init placed", "next placed"] {
        let mut k = Kernel::new();
        let (b, m) = (k.filled(k.row), k.carry(&[N, N], "f64"));
        let mut init = k.filled(k.row);
        let mut next = k.product(m, b);
        match case {
            "unchanged" => next = m,
            "init placed" => init = k.resident(init),
            _ => next = k.resident(next),
        }
        let left = k.looped(m, init, next);
        let sinks = [k.stored_sum("w", left)];
        assert_eq!(k.chosen(&sinks, 4), None, "{case}");
    }
}

impl Kernel {
    /// Why the box entry refuses the sinks; it must refuse them.
    fn refusal(&mut self, sinks: &[u32]) -> String {
        let mut out = vec![0u32; sinks.len() * LANES];
        let mut count = 0;
        let status = unsafe {
            rw_box_boxed_sinks(
                self.c,
                sinks.as_ptr(),
                sinks.len(),
                ROWS,
                LANES,
                STRIDE,
                out.as_mut_ptr(),
                out.len(),
                &mut count,
            )
        };
        assert_ne!(status, 0, "the box entry took the sinks");
        self.c.err.to_string_lossy().into_owned()
    }
}

/// Oracle: what the box's choice keeps unboxed, the box entry refuses by name when it is called on it all the same: the fused
/// loop is built with no exit test, no count and no body, and a lane's copy reads lane 0's mutable, so a loop that exits
/// early, a loop holding a loop and a read of a mutable would each be written wrong with no refusal.
#[test]
fn the_box_entry_refuses_by_name_what_the_box_s_choice_keeps_unboxed() {
    let mut k = Kernel::new();
    let real = k.row_real();
    let s = k.carry(&[], "f64");
    let next = k.c.make_op("mul", &[s, real], &Val::None).unwrap();
    let stop = k.c.make_op("gt", &[s, real], &Val::None).unwrap();
    let index =
        k.c.make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 64)))",
        )
        .unwrap();
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[s],
        inits: &[real],
        nexts: &[next],
        range: (0, 64, 1),
        body_sinks: &[],
        exit_cond: Some(stop),
        exit_values: &[s],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = k.c.build_loop(&parts).unwrap();
    let left =
        k.c.make(
            "LoopValue",
            "f64",
            &[],
            None,
            &[lp],
            "(('kind', 'loop_value'), ('literal', 0))",
        )
        .unwrap();
    let sink = k.stored(left);
    let why = k.refusal(&[sink]);
    assert!(
        why.contains(&format!("loop {lp} has an exit test")) && why.contains("not boxed"),
        "{why}"
    );

    let mut k = Kernel::new();
    let real = k.row_real();
    let outer = k.carry(&[], "f64");
    let inner =
        k.c.make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 1), ('slot', 0), ('name', 's'))",
        )
        .unwrap();
    let inner_next = k.c.make_op("add", &[inner, inner], &Val::None).unwrap();
    let inner_left = k.looped(inner, outer, inner_next);
    let next = k.c.make_op("mul", &[inner_left, real], &Val::None).unwrap();
    let left = k.looped(outer, real, next);
    let sink = k.stored(left);
    let why = k.refusal(&[sink]);
    assert!(
        why.contains("holds loop") && why.contains("not boxed"),
        "{why}"
    );

    let mut k = Kernel::new();
    let real = k.row_real();
    let own =
        k.c.make(
            "Leaf",
            "f64",
            &[],
            None,
            &[],
            "(('kind', 'table_read'), ('name', 'v'), ('role', 'mutable'))",
        )
        .unwrap();
    let read = k.c.make_op("add", &[own, real], &Val::None).unwrap();
    let sink = k.stored(read);
    let why = k.refusal(&[sink]);
    assert!(
        why.contains(&format!("leaf {own}")) && why.contains("not boxed"),
        "{why}"
    );
}
