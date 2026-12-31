//! The thread box and the held plan: a unit that holds a value is planned and written unboxed (a held `resident` names the
//! sample whose slice it writes, the thread's own), and a unit the box copies holds nothing; a fused loop carries scalars only.
//! Oracle: the rules written by hand on a kernel whose samples run in rows of 8 (`row = sample / 8`, `column = sample - row *
//! 8`), boxed along the rows: 4 lanes, 8 samples apart.
use raptor_door::decl::{rx_ctx_free, rx_ctx_new};
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::boxing::{choose_box, rw_box_boxed_sinks};
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{held_plan, HeldLayout, HeldPlane, HeldStage, HeldUnit};
use std::collections::HashMap;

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

/// The sinks the plan of the stage over the samples makes, with its planes.
fn plan(k: &mut Kernel, sinks: &[u32]) -> (Vec<u32>, Vec<HeldPlane>) {
    let stage = HeldStage {
        unit: HeldUnit::Sample,
        layout: HeldLayout::Contiguous,
        frame_bytes: 0,
        stores: raptor_wings::held::HeldStores::Sliced,
    };
    let (made, planes, _) = held_plan(k.c, sinks, stage, &[]).unwrap();
    (made, planes)
}

// fused loops: a loop that carries scalars is boxed with one vector of the lanes per slot; any other is not boxed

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

/// Oracle: the box's choice on loops: a matrix carry of integers and a loop holding a loop are not boxed, and a loop over a
/// scalar is boxed only by lanes that do not divide the axis (a sample space of rows of 8 in groups of 6, boxed along the 6: 3 lanes box, 4 do not).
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
    let real = k.row_real();
    let s = k.carry(&[], "f64");
    let next = k.c.make_op("mul", &[s, real], &Val::None).unwrap();
    let left = k.looped(s, real, next);
    let sinks = [k.stored(left), k.read_at(cell)];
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

/// Oracle: a loop whose carry is a vector or a matrix is not boxed, whatever its size: a 9x9 carry the loop changes, which the
/// plan holds, a vector and an 8x8 matrix. Its plan is the unboxed one (the 9x9 slot is held at the thread's own sample), and
/// the box entry asked to box the planned sinks all the same refuses them by name.
#[test]
fn a_loop_that_carries_a_vector_or_a_matrix_is_not_boxed() {
    for shape in [vec![N, N], vec![N], vec![8, 8]] {
        let mut k = Kernel::new();
        let real = k.row_real();
        let fill = "(('kind', 'splat'), ('literal', None))";
        let init = k.c.make("Op", "f64", &shape, None, &[real], fill).unwrap();
        let m = k.carry(&shape, "f64");
        let next = k.c.make_op("mul", &[m, init], &Val::None).unwrap();
        let left = k.looped(m, init, next);
        let sinks = [k.stored_sum("w", left)];
        assert_eq!(k.chosen(&sinks, 4), None, "{shape:?}");
        let (made, found) = plan(&mut k, &sinks);
        if shape == [N, N] {
            assert!(!found.is_empty(), "the 9x9 slot is held");
        }
        let why = k.refusal(&made);
        assert!(
            why.contains("is not a real scalar") && why.contains("not boxed"),
            "{shape:?}: {why}"
        );
    }
}
