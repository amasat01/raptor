//! The safe forms answer what the door answers, through the declarations linked against the real libraries, and turn
//! every status other than `RX_OK` into the status and the context's reason.
use raptor_door::decl::{
    rx_canonical, rx_ctx, rx_ctx_free, rx_ctx_new, rx_make, rx_node, rx_walk, RX_ABSENT, RX_BADARG,
    RX_KIND_INTEGER, RX_KIND_TEXT, RX_OK,
};
use raptor_door::safe::{self, Part, RxCtxPtr, Scalar};
use std::ffi::CString;
// the implementing libraries, linked only
use raptor_ir as _;
use raptor_wings as _;

/// A context with a small graph: x -> exp -> assign o, and a compensated accumulate of exp into plane acc.
struct Graph {
    /// The context.
    ctx: RxCtxPtr,
    /// The leaf x, the exp, the assign and the accumulate.
    nodes: [rx_node; 4],
    /// The canonical walk over the two sinks.
    walk: rx_walk,
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe { rx_ctx_free(self.ctx.raw()) }
    }
}

fn make(ctx: *mut rx_ctx, class: &str, ops: &[rx_node], fields: &str) -> rx_node {
    let (class, dtype) = (CString::new(class).unwrap(), c"f64");
    let mut out = 0;
    let status = unsafe {
        rx_make(
            ctx,
            class.as_ptr(),
            dtype.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr().cast(),
            fields.len(),
            &mut out,
        )
    };
    assert_eq!(
        status,
        RX_OK,
        "{}",
        safe::last_error(unsafe { RxCtxPtr::new(ctx) })
    );
    out
}

fn graph() -> Graph {
    let raw = unsafe { rx_ctx_new() };
    let x = make(raw, "Leaf", &[], "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
    let exp = make(raw, "Op", &[x], "(('kind', 'exp'), ('literal', None))");
    let o = make(
        raw,
        "Assign",
        &[exp],
        "(('kind', 'assign'), ('name', 'o'), ('role', 'mutable'))",
    );
    let acc = make(raw, "Update", &[exp], "(('kind', 'update'), ('name', 'acc'), ('role', 'plane_out'), ('op', 'add'), ('summation', 'compensated'), ('reduced', None))");
    let sinks = [o, acc];
    let mut walk = 0;
    let declared = c"(IndexWidth(bits=32), Slot(role='plane_out', name='acc_c', ttype=TensorType(shape=(), dtype='f64', tag=None), companion_of='acc'),)";
    let status = unsafe {
        rx_canonical(
            raw,
            sinks.as_ptr(),
            2,
            declared.as_ptr(),
            std::ptr::null(),
            c"[]".as_ptr(),
            &mut walk,
        )
    };
    let ctx = unsafe { RxCtxPtr::new(raw) };
    assert_eq!(status, RX_OK, "{}", safe::last_error(ctx));
    Graph {
        ctx,
        nodes: [x, exp, o, acc],
        walk,
    }
}

#[test]
fn the_node_readers_answer_the_class_operands_type_and_fields() {
    let g = graph();
    let [x, exp, o, acc] = g.nodes;
    assert_eq!(safe::class(g.ctx, exp).unwrap(), "Op");
    assert_eq!(safe::operands(g.ctx, o).unwrap(), vec![exp]);
    assert_eq!(safe::operands(g.ctx, x).unwrap(), Vec::<rx_node>::new());
    let ttype = safe::ttype_of(g.ctx, exp).unwrap();
    assert_eq!(
        (ttype.shape, ttype.dtype.as_str(), ttype.tag),
        (vec![], "f64", None)
    );
    assert_eq!(
        safe::field_text(g.ctx, exp, "kind").unwrap().as_deref(),
        Some("exp")
    );
    assert_eq!(safe::field_kind(g.ctx, exp, "kind").unwrap(), RX_KIND_TEXT);
    assert_eq!(
        safe::field_kind(g.ctx, x, "wire_index").unwrap(),
        RX_KIND_INTEGER
    );
    assert_eq!(safe::field_int(g.ctx, x, "wire_index").unwrap(), Some(0));
    assert_eq!(safe::field_real(g.ctx, x, "wire_index").unwrap(), Some(0.0));
    assert_eq!(safe::field_flag(g.ctx, x, "sorted").unwrap(), Some(false));
    assert_eq!(
        safe::field_text(g.ctx, exp, "literal").unwrap(),
        None,
        "a field that holds None is absent"
    );
    assert!(safe::is_a(g.ctx, acc, "update").unwrap());
    assert!(safe::compensates(g.ctx, acc).unwrap());
    assert!(!safe::compensates(g.ctx, exp).unwrap());
}

#[test]
fn the_walk_readers_answer_its_order_slots_digest_and_companions() {
    let g = graph();
    let [x, exp, o, acc] = g.nodes;
    let order = safe::walk_order(g.ctx, g.walk).unwrap();
    assert!(
        [x, exp, o, acc].iter().all(|n| order.contains(n)),
        "{order:?}"
    );
    assert!(safe::walk_binds(g.ctx, g.walk, "plane_in", "x").unwrap());
    assert!(!safe::walk_binds(g.ctx, g.walk, "plane_in", "y").unwrap());
    let args = safe::walk_args(g.ctx, g.walk).unwrap();
    assert!(
        args.contains(&("plane_in".to_string(), "x".to_string())),
        "{args:?}"
    );
    let digest = safe::digest(g.ctx, g.walk).unwrap();
    assert_eq!(digest.len(), 64, "{digest}");
    assert!(safe::walk_position(g.ctx, g.walk, exp).is_ok());
    assert!(!safe::in_loop_body(g.ctx, g.walk, exp).unwrap());
    assert_eq!(
        safe::walk_accum_companions(g.ctx, g.walk).unwrap(),
        vec![(Part::Text("acc_c".into()), Part::Text("acc".into()))]
    );
    let like = safe::canonical_like(g.ctx, &[o, acc], g.walk).unwrap();
    assert_eq!(safe::digest(g.ctx, like).unwrap(), digest);
}

#[test]
fn a_hostile_argument_answers_the_status_and_a_reason() {
    let g = graph();
    let [_, exp, ..] = g.nodes;
    let nul = safe::field_text(g.ctx, exp, "ki\0nd").unwrap_err();
    assert_eq!(nul.status, RX_BADARG, "{nul}");
    assert!(nul.reason.contains("NUL"), "{nul}");
    let unknown = safe::class(g.ctx, 1_000_000).unwrap_err();
    assert_ne!(unknown.status, RX_OK);
    assert!(
        !unknown.reason.is_empty(),
        "the context's reason is carried"
    );
    let no_field = safe::field_text(g.ctx, exp, "no_such_field").unwrap_err();
    assert!(!no_field.reason.is_empty(), "{no_field:?}");
    let wrong_kind = safe::field_int(g.ctx, exp, "kind").unwrap_err();
    assert!(!wrong_kind.reason.is_empty(), "{wrong_kind:?}");
    assert!(
        safe::walk_order(g.ctx, 9_999).is_err(),
        "a walk the context does not hold"
    );
    assert_eq!(safe::field_names(g.ctx, exp, "literal").unwrap(), None);
    let empty = safe::field_text(g.ctx, exp, "").unwrap_err();
    assert_ne!(empty.status, RX_OK, "an empty field name: {empty}");
}

/// A leaf with an axis list in the graph's context.
fn leaf_with_axes(g: &Graph) -> rx_node {
    make(g.ctx.raw(), "Leaf", &[], "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'w'), ('quantity', None), ('wire_index', 0), ('sorted', True), ('axes', (('i', 4), ('j', None))))")
}

#[test]
fn the_class_and_text_readers_answer_the_exact_class_and_a_required_text() {
    let g = graph();
    let [_, exp, ..] = g.nodes;
    assert!(safe::class_is(g.ctx, exp, "Op").unwrap());
    assert!(!safe::class_is(g.ctx, exp, "Leaf").unwrap());
    assert_eq!(safe::text_field(g.ctx, exp, "kind").unwrap(), "exp");
    let none = safe::text_field(g.ctx, exp, "literal").unwrap_err();
    assert_eq!(none.status, RX_ABSENT, "{none}");
    assert!(none.reason.contains("literal"), "{none}");
    assert!(safe::class_is(g.ctx, 1_000_000, "Op").is_err());
    assert!(safe::text_field(g.ctx, 1_000_000, "kind").is_err());
    let nul = safe::text_field(g.ctx, exp, "ki\0nd").unwrap_err();
    assert_eq!(nul.status, RX_BADARG, "{nul}");
}

#[test]
fn the_axis_readers_answer_the_labels_the_extents_and_the_count() {
    let g = graph();
    let [x, ..] = g.nodes;
    let w = leaf_with_axes(&g);
    assert_eq!(safe::axes_declared(g.ctx, w).unwrap(), 2);
    assert_eq!(
        safe::field_axes(g.ctx, w, "axes").unwrap(),
        Some(vec![("i".to_string(), Some(4)), ("j".to_string(), None)])
    );
    assert_eq!(safe::axes_declared(g.ctx, x).unwrap(), 0);
    assert_eq!(safe::field_axes(g.ctx, x, "axes").unwrap(), Some(vec![]));
    assert_eq!(
        safe::field_axes(g.ctx, g.nodes[1], "literal").unwrap(),
        None
    );
    assert_eq!(safe::axes_declared(g.ctx, g.nodes[1]).unwrap_or(0), 0);
    assert!(safe::axes_declared(g.ctx, 1_000_000).is_err());
    assert!(safe::field_axes(g.ctx, 1_000_000, "axes").is_err());
    let (index, _) = bounds_and_real(&g);
    let not_axes = safe::field_axes(g.ctx, index, "bounds").unwrap_err();
    assert!(!not_axes.reason.is_empty(), "{not_axes:?}");
}

/// A loop index with integer bounds and a constant holding a real, in the graph's context.
fn bounds_and_real(g: &Graph) -> (rx_node, rx_node) {
    let index = {
        let (class, dtype) = (c"LoopIndex", c"int32");
        let fields = "(('depth', 0), ('name', '_'), ('bounds', (1, 2)))";
        let mut out = 0;
        let status = unsafe {
            rx_make(
                g.ctx.raw(),
                class.as_ptr(),
                dtype.as_ptr(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                fields.as_ptr().cast(),
                fields.len(),
                &mut out,
            )
        };
        assert_eq!(status, RX_OK, "{}", safe::last_error(g.ctx));
        out
    };
    let real = make(
        g.ctx.raw(),
        "Op",
        &[],
        "(('kind', 'const'), ('literal', 2.5))",
    );
    (index, real)
}

#[test]
fn the_scalar_reader_picks_the_typed_reader_of_the_field_kind() {
    let g = graph();
    let [x, exp, ..] = g.nodes;
    let w = leaf_with_axes(&g);
    let (index, real) = bounds_and_real(&g);
    assert_eq!(
        safe::field_scalar(g.ctx, exp, "kind").unwrap(),
        Scalar::Text("exp".into())
    );
    assert_eq!(
        safe::field_scalar(g.ctx, x, "wire_index").unwrap(),
        Scalar::Int(0)
    );
    assert_eq!(
        safe::field_scalar(g.ctx, real, "literal").unwrap(),
        Scalar::Real(2.5)
    );
    assert_eq!(
        safe::field_scalar(g.ctx, w, "sorted").unwrap(),
        Scalar::Flag(true)
    );
    assert_eq!(
        safe::field_scalar(g.ctx, index, "bounds").unwrap(),
        Scalar::Ints(vec![1, 2])
    );
    assert_eq!(
        safe::field_scalar(g.ctx, exp, "literal").unwrap(),
        Scalar::Absent
    );
    let more = safe::field_scalar(g.ctx, w, "axes").unwrap_err();
    assert_eq!(more.status, RX_BADARG, "{more}");
    let operands = safe::field_scalar(g.ctx, g.nodes[2], "name").unwrap();
    assert_eq!(operands.kind_name(), "text");
    assert!(safe::field_scalar(g.ctx, exp, "no_such_field").is_err());
    assert!(safe::field_scalar(g.ctx, 1_000_000, "kind").is_err());
}

#[test]
fn two_scalars_are_the_same_value_when_of_one_kind_and_a_real_bit_for_bit() {
    assert!(Scalar::Real(f64::NAN).same_value(&Scalar::Real(f64::NAN)));
    assert!(!Scalar::Real(0.0).same_value(&Scalar::Real(-0.0)));
    assert!(!Scalar::Int(1).same_value(&Scalar::Real(1.0)));
    assert!(Scalar::Ints(vec![1]).same_value(&Scalar::Ints(vec![1])));
}

#[test]
fn the_type_of_a_uint64_plane_node_names_its_dtype() {
    let g = graph();
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'w'), ('quantity', None), ('wire_index', 1), ('sorted', False))";
    let (class, dtype) = (c"Leaf", c"uint64");
    let mut wide = 0;
    let status = unsafe {
        rx_make(
            g.ctx.raw(),
            class.as_ptr(),
            dtype.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null(),
            0,
            fields.as_ptr().cast(),
            fields.len(),
            &mut wide,
        )
    };
    assert_eq!(status, RX_OK, "{}", safe::last_error(g.ctx));
    assert_eq!(safe::ttype_of(g.ctx, wide).unwrap().dtype, "uint64");
}
