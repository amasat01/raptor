//! The body's frame: on a stage with frame bytes, a held value whose life stays inside one run of the body's iteration is
//! its own array of the body, with no resident, leaf or plane, and the class `RW_HELD_CLASS_FRAME`; everything else is held
//! as without them. Oracle: the rule's conditions and its budget, written by hand on small kernels whose samples run in rows
//! of 8 (`row = sample / 8`).
use raptor_door::decl::{
    rw_held_frame, rw_held_plane, rw_held_stage, rx_ctx_free, rx_ctx_new, RW_HELD_CLASS_FRAME,
    RW_HELD_CLASS_HELD,
};
use raptor_ir::build::LoopParts;
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{
    held_plan, rw_held_class, rw_held_plan, HeldFrame, HeldLayout, HeldPlane, HeldStage, HeldUnit,
};
use std::collections::HashSet;

/// The frame bytes of a host stage.
const FRAME: i64 = 131_072;

/// A context with the wings' kinds declared and the sample's row.
struct Kernel {
    c: &'static mut Ctx,
    row: u32,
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
        let row = c
            .make(
                "Op",
                "i32",
                &[],
                None,
                &[sample, eight],
                "(('kind', 'div'), ('literal', None))",
            )
            .unwrap();
        Kernel { c, row }
    }

    /// The row as a real.
    fn real(&mut self) -> u32 {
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

    /// The `n x n` matrix of every entry the row.
    fn filled(&mut self, n: i64) -> u32 {
        let real = self.real();
        self.c
            .make(
                "Op",
                "f64",
                &[n, n],
                None,
                &[real],
                "(('kind', 'splat'), ('literal', None))",
            )
            .unwrap()
    }

    /// The product of two square matrices.
    fn product(&mut self, a: u32, b: u32) -> u32 {
        let shape = self.c.nodes[a as usize].shape.clone();
        self.c
            .make(
                "Op",
                "f64",
                &shape,
                None,
                &[a, b],
                "(('kind', 'mm'), ('literal', None))",
            )
            .unwrap()
    }

    /// The sum of a value.
    fn sum(&mut self, value: u32) -> u32 {
        self.c.make_op("sum", &[value], &Val::None).unwrap()
    }

    /// The store of a scalar into `name`.
    fn store(&mut self, name: &str, value: u32) -> u32 {
        let fields = format!("(('kind', 'assign'), ('name', '{name}'), ('role', 'mutable'))");
        self.c
            .make("Assign", "f64", &[], None, &[value], &fields)
            .unwrap()
    }

    /// The store of the sum of a value into `name`.
    fn stored_sum(&mut self, name: &str, value: u32) -> u32 {
        let sum = self.sum(value);
        self.store(name, sum)
    }

    /// Four `n x n` values of a sample's run, `A` of the row and `B = A A`, `C = B B`, `D = C C`, each read twice, and their
    /// sinks.
    fn four(&mut self, n: i64) -> ([u32; 4], Vec<u32>) {
        let a = self.filled(n);
        let b = self.product(a, a);
        let c = self.product(b, b);
        let d = self.product(c, c);
        let mut sinks = vec![];
        for (k, v) in [b, c, d, d].into_iter().enumerate() {
            sinks.push(self.stored_sum(&format!("y{k}"), v));
        }
        ([a, b, c, d], sinks)
    }

    /// The value a loop of 3 trips leaves in its one carry.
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
        let parts = LoopParts {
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
        let lp = self.c.build_loop(&parts).unwrap();
        let node = &self.c.nodes[carry as usize];
        let (dtype, shape) = (node.dtype.clone(), node.shape.clone());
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

    /// A carry of slot 0 of a loop at depth 0.
    fn carry(&mut self, shape: &[i64]) -> u32 {
        self.c
            .make(
                "LoopCarry",
                "f64",
                shape,
                None,
                &[],
                "(('depth', 0), ('slot', 0), ('name', 'm'))",
            )
            .unwrap()
    }

    /// The class the door names for `node` under the sinks on the stage.
    fn class(&mut self, sinks: &[u32], stage: HeldStage, node: u32) -> i32 {
        let record = record(stage);
        let mut class = -1;
        let status = unsafe {
            rw_held_class(
                self.c,
                sinks.as_ptr(),
                sinks.len(),
                &record,
                node,
                &mut class,
            )
        };
        assert_eq!(status, 0, "{}", self.c.err.to_string_lossy());
        class
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe { rx_ctx_free((self.c as *mut Ctx).cast()) };
    }
}

/// The stage over `unit` with contiguous planes and `frame_bytes`.
fn stage(unit: HeldUnit, frame_bytes: i64) -> HeldStage {
    HeldStage {
        unit,
        layout: HeldLayout::Contiguous,
        frame_bytes,
        stores: raptor_wings::held::HeldStores::Sliced,
    }
}

/// The door's record of a stage.
fn record(stage: HeldStage) -> rw_held_stage {
    rw_held_stage {
        unit: stage.unit as i32,
        layout: stage.layout as i32,
        frame_bytes: stage.frame_bytes,
        stores: stage.stores as i32,
    }
}

/// Every node under the sinks, loop bodies included.
fn under(c: &Ctx, sinks: &[u32]) -> HashSet<u32> {
    let (mut stack, mut seen) = (sinks.to_vec(), HashSet::new());
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        stack.extend(c.nodes[node as usize].ops.iter().copied());
        if c.table.classes[c.nodes[node as usize].class].name == "Loop" {
            stack.extend(c.body_nodes(node).unwrap());
        }
    }
    seen
}

/// The `resident` ops under the sinks.
fn residents(c: &Ctx, sinks: &[u32]) -> Vec<u32> {
    let mut found: Vec<u32> = under(c, sinks)
        .into_iter()
        .filter(|&n| c.str_field(n, "kind").is_ok_and(|k| k == "resident"))
        .collect();
    found.sort_unstable();
    found
}

/// The leaves under the sinks.
fn leaves(c: &Ctx, sinks: &[u32]) -> HashSet<u32> {
    under(c, sinks)
        .into_iter()
        .filter(|&n| c.table.classes[c.nodes[n as usize].class].name == "Leaf")
        .collect()
}

/// The slots of the canonical walk of the sinks.
fn slots(c: &mut Ctx, sinks: &[u32]) -> String {
    let w = c.canonical(sinks, &Default::default(), None, &[]).unwrap() as u32;
    let walk = c.walk(w).unwrap();
    format!(
        "{:?}",
        walk.leaves.iter().map(|(key, _)| key).collect::<Vec<_>>()
    )
}

/// The plan of the sinks on the stage.
fn plan(k: &mut Kernel, sinks: &[u32], stage: HeldStage) -> (Vec<u32>, Vec<HeldPlane>) {
    let (made, planes, _) = held_plan(k.c, sinks, stage, &[]).unwrap();
    (made, planes)
}

/// Oracle: the rule by hand. Four 33x33 values, each made and read inside one sample's run outside every loop (8712 bytes
/// each, 34848 together, within 131072), are FRAME: no resident, leaf or plane, and the sinks keep the leaves and canonical
/// slots of the unit without them. With no frame bytes the same values are HELD in planes, under residents.
#[test]
fn values_inside_a_sample_s_run_live_in_the_frame_with_no_plane() {
    let mut k = Kernel::new();
    let (values, sinks) = k.four(33);
    let (before, slots_before) = (leaves(k.c, &sinks), slots(k.c, &sinks));
    let (made, planes) = plan(&mut k, &sinks, stage(HeldUnit::Sample, FRAME));
    assert_eq!(planes, vec![]);
    assert_eq!(residents(k.c, &made), Vec::<u32>::new());
    assert_eq!(leaves(k.c, &made), before);
    assert_eq!(slots(k.c, &made), slots_before);
    for v in values {
        assert_eq!(
            k.class(&sinks, stage(HeldUnit::Sample, FRAME), v),
            RW_HELD_CLASS_FRAME
        );
        assert_eq!(
            k.class(&made, stage(HeldUnit::Sample, FRAME), v),
            RW_HELD_CLASS_FRAME
        );
    }
    let (made, planes) = plan(&mut k, &sinks, stage(HeldUnit::Sample, 0));
    assert!(!planes.is_empty());
    assert_eq!(residents(k.c, &made).len(), 4);
    for v in values {
        assert_eq!(
            k.class(&sinks, stage(HeldUnit::Sample, 0), v),
            RW_HELD_CLASS_HELD
        );
    }
}

/// Oracle: a KEY stage's values are its key's, inside the key's run: FRAME as on a stage over the samples.
#[test]
fn a_key_stage_s_values_live_in_the_frame() {
    let mut k = Kernel::new();
    let (values, sinks) = k.four(33);
    let (made, planes) = plan(&mut k, &sinks, stage(HeldUnit::Key, FRAME));
    assert_eq!((planes, residents(k.c, &made)), (vec![], vec![]));
    for v in values {
        assert_eq!(
            k.class(&sinks, stage(HeldUnit::Key, FRAME), v),
            RW_HELD_CLASS_FRAME
        );
    }
}

/// Oracle: what crosses a loop stays in a plane: a value made outside a loop and read in its body, the loop's 33x33 carried
/// slot and its next value; a value made and read after the loop still lives in the frame.
#[test]
fn a_value_read_across_a_loop_and_a_carried_slot_stay_in_planes() {
    let mut k = Kernel::new();
    let a = k.filled(33);
    let outside = k.product(a, a);
    let m = k.carry(&[33, 33]);
    let step = k.product(m, outside);
    let left = k.looped(m, a, step);
    let after = k.product(left, left);
    let sinks = vec![
        k.stored_sum("y0", after),
        k.stored_sum("y1", after),
        k.stored_sum("y2", outside),
    ];
    let frame = stage(HeldUnit::Sample, FRAME);
    let (made, planes) = plan(&mut k, &sinks, frame);
    let (_, unframed) = plan(&mut k, &sinks, stage(HeldUnit::Sample, 0));
    assert!(
        planes.len() >= 3,
        "the slot, its next and the value read in the loop: {planes:?}"
    );
    assert!(planes.len() <= unframed.len(), "{planes:?} {unframed:?}");
    assert_eq!(k.class(&sinks, frame, outside), RW_HELD_CLASS_HELD);
    assert_eq!(k.class(&sinks, frame, step), RW_HELD_CLASS_HELD);
    assert_eq!(k.class(&sinks, frame, after), RW_HELD_CLASS_FRAME);
    let placed: Vec<u32> = residents(k.c, &made)
        .into_iter()
        .map(|r| k.c.nodes[r as usize].ops[0])
        .collect();
    assert!(!placed.contains(&after), "{placed:?}");
}

/// The factorisation of a 33x33 matrix of the row, tagged as the thread form's struct.
fn factor(k: &mut Kernel) -> u32 {
    let a = k.filled(33);
    k.c.make(
        "Op",
        "f64",
        &[33, 33],
        Some("lu_factor"),
        &[a],
        "(('kind', 'lu'), ('literal', None))",
    )
    .unwrap()
}

/// The solve of the factorisation against the splat of a scalar.
fn solved(k: &mut Kernel, f: u32, scalar: u32) -> u32 {
    let rhs =
        k.c.make(
            "Op",
            "f64",
            &[33],
            None,
            &[scalar],
            "(('kind', 'splat'), ('literal', None))",
        )
        .unwrap();
    k.c.make(
        "Op",
        "f64",
        &[33],
        None,
        &[f, rhs],
        "(('kind', 'lu_solve'), ('literal', None))",
    )
    .unwrap()
}

/// Oracle: a held factorisation's parts stay planes, its work part too: an LU a loop reads is held by its parts on a stage
/// with frame bytes exactly as on one without.
#[test]
fn a_held_factorisation_keeps_every_part_in_a_plane() {
    let mut k = Kernel::new();
    let f = factor(&mut k);
    let s = k.carry(&[]);
    let x = solved(&mut k, f, s);
    let next = k.sum(x);
    let zero =
        k.c.make("Const", "f64", &[], None, &[], "(('literal', 0.0),)")
            .unwrap();
    let left = k.looped(s, zero, next);
    let sinks = [k.store("y", left)];
    let (_, framed) = plan(&mut k, &sinks, stage(HeldUnit::Sample, FRAME));
    let (_, unframed) = plan(&mut k, &sinks, stage(HeldUnit::Sample, 0));
    assert!(!framed.is_empty());
    assert_eq!(framed, unframed);
}

/// Oracle: the stage's thread-form factorisation takes its struct's bytes first: an LU of 33x33 outside every loop keeps a
/// struct of 33 * 33 * 8 + 4 * 33 + 4 = 8848 bytes, The matrix `A` it factors, read by the factorisation and a product, and
/// the product `B = A A` are held 33x33 values (8712 bytes each): both live in a frame of 8848 + 2 * 8712 bytes, and with one
/// byte less `A` does and `B` is held in a plane.
#[test]
fn a_thread_factorisation_s_struct_takes_the_frame_first() {
    let mut k = Kernel::new();
    let f = factor(&mut k);
    let one = k.real();
    let x = solved(&mut k, f, one);
    let a = k.c.nodes[f as usize].ops[0];
    let b = k.product(a, a);
    let sinks = [
        k.stored_sum("y0", x),
        k.stored_sum("y1", b),
        k.stored_sum("y2", b),
    ];
    let (fr, held) = (RW_HELD_CLASS_FRAME, RW_HELD_CLASS_HELD);
    for (bytes, want) in [(8848 + 2 * 8712, [fr, fr]), (8847 + 2 * 8712, [fr, held])] {
        let frame = stage(HeldUnit::Sample, bytes);
        let got = [k.class(&sinks, frame, a), k.class(&sinks, frame, b)];
        assert_eq!(got, want, "{bytes}");
    }
}

/// Oracle: the budget sums the values with no reuse, in walk order: at n = 64 each value is 32768 bytes, so `A` and `B` fit in
/// 65536 and `C`, and `D` after it, are held in planes, never refused.
#[test]
fn the_frame_takes_values_in_walk_order_within_its_bytes() {
    let mut k = Kernel::new();
    let ([a, b, c, d], sinks) = k.four(64);
    let frame = stage(HeldUnit::Sample, 65_536);
    let classes: Vec<i32> = [a, b, c, d]
        .iter()
        .map(|&v| k.class(&sinks, frame, v))
        .collect();
    let (fr, held) = (RW_HELD_CLASS_FRAME, RW_HELD_CLASS_HELD);
    assert_eq!(classes, [fr, fr, held, held]);
    let (made, planes) = plan(&mut k, &sinks, frame);
    assert!(!planes.is_empty(), "{planes:?}");
    // C and D, each under its resident
    assert_eq!(residents(k.c, &made).len(), 2);
}

/// Oracle: the four 33x33 values of the first row, 8712 bytes each: the answer of both calls says the frame holds four values
/// of 34848 bytes; with no frame bytes it holds none.
#[test]
fn the_answer_states_the_values_in_the_frame_and_their_bytes() {
    let held = HeldFrame {
        values: 4,
        bytes: 34_848,
        guarded: 0,
    };
    for (bytes, want) in [(FRAME, held), (0, HeldFrame::default())] {
        let mut k = Kernel::new();
        let (_, sinks) = k.four(33);
        let (_, _, frame) = held_plan(k.c, &sinks, stage(HeldUnit::Sample, bytes), &[]).unwrap();
        assert_eq!(frame, want);
        let mut k = Kernel::new();
        let (_, sinks) = k.four(33);
        let (mut made, mut count, mut npl) = (vec![0u32; sinks.len()], 0usize, 0usize);
        let mut planes = [unsafe { std::mem::zeroed::<rw_held_plane>() }; 8];
        let mut frame = rw_held_frame {
            values: 9,
            bytes: 9,
            guarded: 9,
        };
        let status = unsafe {
            rw_held_plan(
                k.c,
                sinks.as_ptr(),
                sinks.len(),
                &record(stage(HeldUnit::Sample, bytes)),
                c"".as_ptr(),
                made.as_mut_ptr(),
                made.len(),
                &mut count,
                planes.as_mut_ptr(),
                planes.len(),
                &mut npl,
                &mut frame,
            )
        };
        assert_eq!(status, 0, "{}", k.c.err.to_string_lossy());
        assert_eq!(
            (frame.values, frame.bytes, frame.guarded),
            (want.values, want.bytes, want.guarded)
        );
    }
}

/// Oracle: a frame is a host body's, whose planes are contiguous: frame bytes with element-major planes are refused by name
/// by the plan and the class alike, and nothing is made.
#[test]
fn frame_bytes_with_element_major_planes_are_refused_by_both_calls() {
    let mut k = Kernel::new();
    let ([b, ..], sinks) = k.four(33);
    let before = k.c.nodes.len();
    let record = rw_held_stage {
        unit: 0,
        layout: 1,
        frame_bytes: FRAME,
        stores: raptor_door::decl::RW_HELD_STORES_SLICED,
    };
    let (mut made, mut count, mut npl) = (vec![0u32; sinks.len()], 0usize, 0usize);
    let mut planes = [unsafe { std::mem::zeroed::<rw_held_plane>() }; 4];
    let status = unsafe {
        rw_held_plan(
            k.c,
            sinks.as_ptr(),
            sinks.len(),
            &record,
            c"".as_ptr(),
            made.as_mut_ptr(),
            made.len(),
            &mut count,
            planes.as_mut_ptr(),
            4,
            &mut npl,
            std::ptr::null_mut(),
        )
    };
    let why = k.c.err.to_string_lossy().to_string();
    assert!(status != 0 && why.contains("frame_bytes 131072"), "{why}");
    assert_eq!(k.c.nodes.len(), before);
    let mut class = -1;
    let status = unsafe { rw_held_class(k.c, sinks.as_ptr(), sinks.len(), &record, b, &mut class) };
    let why = k.c.err.to_string_lossy().to_string();
    assert!(status != 0 && why.contains("frame_bytes 131072"), "{why}");
}
