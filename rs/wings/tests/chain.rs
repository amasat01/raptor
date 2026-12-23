//! Tests of the chain composition, the cut rule and the pieces, on a chain of two small kernels: the first writes `y` from `x`,
//! the second writes `z` from `y`.
use raptor_door::decl::{rx_ctx_free, rx_ctx_new, rx_last_error, rx_make};
use raptor_ir::record::Ctx;
use raptor_wings::chain::{bind, cuts, pieces, FusionRow, Member};
use std::collections::HashSet;
use std::ffi::{CStr, CString};

/// A node of the class with the given type, operands and fields text.
fn make(c: *mut Ctx, cls: &str, ops: &[u32], fields: &str) -> u32 {
    let (cls, dtype, f) = (
        CString::new(cls).unwrap(),
        CString::new("f64").unwrap(),
        CString::new(fields).unwrap(),
    );
    let mut out = 0;
    let status = unsafe {
        rx_make(
            c.cast(),
            cls.as_ptr(),
            dtype.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            f.as_ptr(),
            f.as_bytes().len(),
            &mut out,
        )
    };
    let why = unsafe { CStr::from_ptr(rx_last_error(c.cast_const().cast())) }.to_string_lossy();
    assert_eq!(status, 0, "{why}");
    out
}

/// A read of the plane `name` as a per-sample value.
fn leaf(c: *mut Ctx, name: &str) -> u32 {
    let fields = format!(
        "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
    );
    make(c, "Leaf", &[], &fields)
}

/// A write of `value` to the mutable plane `name`.
fn assign(c: *mut Ctx, name: &str, value: u32) -> u32 {
    let fields =
        format!("((\"kind\", \"assign\"), (\"name\", \"{name}\"), (\"role\", \"mutable\"))");
    make(c, "Assign", &[value], &fields)
}

/// The exponential of a value.
fn exp(c: *mut Ctx, value: u32) -> u32 {
    make(
        c,
        "Op",
        &[value],
        "((\"kind\", \"exp\"), (\"literal\", None))",
    )
}

/// The two kernels' sinks.
fn kernels(c: *mut Ctx) -> ([u32; 1], [u32; 1]) {
    let first = assign(c, "y", exp(c, leaf(c, "x")));
    let second = assign(c, "z", exp(c, leaf(c, "y")));
    ([first], [second])
}

/// A row that fuses up to `file` registers and has no measured costs.
fn row(file: i64) -> FusionRow {
    FusionRow {
        regs_base: 0,
        regs_file: file,
        launch_us: None,
        plane_us_per_byte: None,
        local_over_plane: None,
    }
}

#[test]
fn binding_composes_the_members_into_one_set_of_sinks() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (first, second) = kernels(c);
    let members = [
        Member {
            name: "a",
            sinks: &first,
        },
        Member {
            name: "b",
            sinks: &second,
        },
    ];
    let context = unsafe { &mut *c };
    let composed = bind(context, &members, &HashSet::new()).unwrap();
    assert_eq!(composed.sinks.len(), 1, "only the output z stays a sink");
    assert_eq!(
        composed.crossing,
        vec![1],
        "one element crosses the boundary"
    );
    let value = context.nodes[composed.sinks[0] as usize].ops[0];
    let inner = context.nodes[value as usize].ops[0];
    assert_eq!(
        context.nodes[inner as usize].ops.len(),
        1,
        "y is bound to exp(x), not read"
    );
    unsafe { rx_ctx_free(c.cast()) };
}

#[test]
fn a_wide_register_file_fuses_every_boundary() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (first, second) = kernels(c);
    let members = [
        Member {
            name: "a",
            sinks: &first,
        },
        Member {
            name: "b",
            sinks: &second,
        },
    ];
    let found = cuts(unsafe { &mut *c }, &members, &row(1000), false).unwrap();
    assert!(found.is_empty());
    unsafe { rx_ctx_free(c.cast()) };
}

#[test]
fn a_cut_chain_hands_its_value_on_in_a_plane() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (first, second) = kernels(c);
    let members = [
        Member {
            name: "a",
            sinks: &first,
        },
        Member {
            name: "b",
            sinks: &second,
        },
    ];
    let parts = pieces(unsafe { &mut *c }, &members, &[1]).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].planes.len(), 1);
    assert_eq!(parts[0].planes[0].name, "hwc_y");
    assert_eq!(parts[0].planes[0].dtype, "real");
    assert!(parts[1].planes.is_empty());
    unsafe { rx_ctx_free(c.cast()) };
}

/// A chain whose fused segment holds five inputs live where either member holds at most four: fusing it spills, so its cut
/// turns on the weighing.
fn spilling_kernels(c: *mut Ctx) -> ([u32; 1], [u32; 1]) {
    let binary = |kind: &str, a: u32, b: u32| {
        make(
            c,
            "Op",
            &[a, b],
            &format!("((\"kind\", \"{kind}\"), (\"literal\", None))"),
        )
    };
    let ab = binary("mul", leaf(c, "a"), leaf(c, "b"));
    let first = assign(
        c,
        "y",
        binary("add", ab, binary("mul", leaf(c, "c"), leaf(c, "d"))),
    );
    let (y, e) = (leaf(c, "y"), leaf(c, "e"));
    let second = assign(
        c,
        "z",
        binary(
            "add",
            binary("mul", exp(c, y), e),
            binary("mul", exp(c, e), y),
        ),
    );
    ([first], [second])
}

/// Oracle: the cuts of the rule weighed at 1 << 16 samples, recorded from the call that took the samples from its caller (the
/// value every caller passed); at 1024 samples the second and fourth rows fuse.
#[test]
fn cuts_weigh_unknown_extents_at_one_rule() {
    let rows: [(f64, f64, &[usize]); 5] = [
        (0.0, 1.0, &[]),
        (1.0, 10.0, &[1]),
        (10.0, 10.0, &[]),
        (10.0, 100.0, &[1]),
        (100.0, 1.0, &[]),
    ];
    for (launch, local, want) in rows {
        let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
        let (first, second) = spilling_kernels(c);
        let members = [
            Member {
                name: "a",
                sinks: &first,
            },
            Member {
                name: "b",
                sinks: &second,
            },
        ];
        let measured = FusionRow {
            regs_base: 64,
            regs_file: 1,
            launch_us: Some(launch),
            plane_us_per_byte: Some(1e-6),
            local_over_plane: Some(local),
        };
        let found = cuts(unsafe { &mut *c }, &members, &measured, false).unwrap();
        assert_eq!(
            found, want,
            "launch {launch} us, local {local} times a plane byte"
        );
        unsafe { rx_ctx_free(c.cast()) };
    }
}
