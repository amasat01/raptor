//! The class the held plan gives each value, as the door answers it on the sinks a writer writes: a value the plan leaves
//! without a plane is AT_READER or VIEW by name, so a writer never reads a class from the absence of a plane. Oracle: the
//! classes of the plan, worked by hand on chol(x)'s reverse stage and a product of a transpose at n = 33.
use raptor_door::decl::{
    rx_ctx_new, RW_HELD_CLASS_AT_READER, RW_HELD_CLASS_HELD, RW_HELD_CLASS_IN_MEMORY,
    RW_HELD_CLASS_STRAIGHT, RW_HELD_CLASS_UNPLANNED, RW_HELD_CLASS_VIEW,
};
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{held_plan, rw_held_class, HeldUnit};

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

/// The class the door answers for `node` under the sinks.
fn class(c: &mut Ctx, sinks: &[u32], node: u32) -> i32 {
    let mut found = -1;
    let status = unsafe { rw_held_class(c, sinks.as_ptr(), sinks.len(), node, &mut found) };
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
    let (made, planes) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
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
    let (made, planes) = held_plan(c, &[sink], HeldUnit::Sample, &[]).unwrap();
    assert_eq!(planes.len(), 1);
    assert_eq!(class(c, &made, product), RW_HELD_CLASS_STRAIGHT);
}
