use raptor_door::decl::*;
use raptor_ir::canon::rx_walk_field;
use raptor_ir::record::Ctx;
use std::ffi::{CStr, CString};

fn make(c: *mut raptor_ir::record::Ctx, cls: &str, ops: &[u32], fields: &str) -> u32 {
    let (cls, dt) = (CString::new(cls).unwrap(), CString::new("f64").unwrap());
    let mut o = 0;
    let st = unsafe {
        rx_make(
            c.cast(),
            cls.as_ptr(),
            dt.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            fields.as_ptr() as *const _,
            fields.len(),
            &mut o,
        )
    };
    assert_eq!(st, RX_OK);
    o
}

#[test]
fn probe_digest() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let leaf = |n: &str| {
        format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{n}'), ('quantity', None), ('wire_index', 0), ('sorted', False))")
    };
    let (a, b) = (
        make(c, "Leaf", &[], &leaf("a")),
        make(c, "Leaf", &[], &leaf("b")),
    );
    let op = "(('kind', 'add'), ('literal', None))";
    let s = make(c, "Op", &[a, b], op);
    let k = make(c, "Const", &[], "(('literal', 2.0),)");
    let e = make(c, "Op", &[s, k], op);
    let y = make(c, "Assign", &[e], "(('name', 'y'),)");
    let mut w = 0;
    assert_eq!(
        unsafe {
            rx_canonical(
                c.cast(),
                &y,
                1,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                &mut w,
            )
        },
        RX_OK
    );
    let mut d = [0 as std::ffi::c_char; 65];
    assert_eq!(unsafe { rx_digest(c.cast(), w, d.as_mut_ptr()) }, RX_OK);
    assert_eq!(
        unsafe { CStr::from_ptr(d.as_ptr()) }.to_str().unwrap(),
        "5822d803d90146cc81ffa03b8c357ee07e1b1faba2e520342aac9851898ed233"
    );
    let mut order = [0u32; 8];
    let mut n = 0;
    assert_eq!(
        unsafe { rx_walk_order(c.cast(), w, order.as_mut_ptr(), 8, &mut n) },
        RX_OK
    );
    assert_eq!(&order[..n], &[a, b, s, k, e, y]);
    let f = CString::new("arg_spec").unwrap();
    let mut buf = [0 as std::ffi::c_char; 256];
    assert_eq!(
        unsafe { rx_walk_field(c, w, f.as_ptr(), buf.as_mut_ptr(), 256, &mut n) },
        RX_OK
    );
    assert_eq!(
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_str().unwrap(),
        "(('mutable', 'y'), ('plane_in', 'a'), ('plane_in', 'b'))"
    );
    walk_slot_answers(c, w, y);
    unsafe { rx_ctx_free(c.cast()) };
}

/// The typed answers about a walk's slots: the walk of the test binds ('mutable', 'y') and the two
/// reads, and a canonical walk that keeps its slots binds them again.
fn walk_slot_answers(c: *mut raptor_ir::record::Ctx, w: u32, y: u32) {
    let binds = |w: u32, role: &str, name: &str| {
        let (role, name) = (CString::new(role).unwrap(), CString::new(name).unwrap());
        let mut out = -1;
        assert_eq!(
            unsafe { rx_walk_binds(c.cast(), w, role.as_ptr(), name.as_ptr(), &mut out) },
            RX_OK
        );
        out
    };
    assert_eq!(binds(w, "mutable", "y"), 1);
    assert_eq!(binds(w, "plane_in", "b"), 1);
    assert_eq!(binds(w, "plane_in", "y"), 0);
    assert_eq!(binds(w, "terminated", "b"), 0);
    let (mut len, mut count) = (0usize, 0usize);
    assert_eq!(
        unsafe { rx_walk_args(c.cast(), w, std::ptr::null_mut(), 0, &mut len, &mut count) },
        RX_TRUNC
    );
    let mut buf = vec![0 as std::ffi::c_char; len + 1];
    assert_eq!(
        unsafe { rx_walk_args(c.cast(), w, buf.as_mut_ptr(), len + 1, &mut len, &mut count) },
        RX_OK
    );
    let bytes: Vec<u8> = buf[..len].iter().map(|&b| b as u8).collect();
    let texts: Vec<&str> = bytes
        .split(|&b| b == 0)
        .take(count * 2)
        .map(|t| std::str::from_utf8(t).unwrap())
        .collect();
    assert_eq!(count, 3);
    assert_eq!(texts, ["mutable", "y", "plane_in", "a", "plane_in", "b"]);
    let mut again = 0;
    assert_eq!(
        unsafe { rx_canonical_like(c.cast(), &y, 1, w, &mut again) },
        RX_OK
    );
    assert_eq!(binds(again, "plane_in", "a"), 1);
    assert_eq!(rx_walk_binds_refuses(c), RX_REFUSED);
}

/// A walk the context does not hold is refused.
fn rx_walk_binds_refuses(c: *mut raptor_ir::record::Ctx) -> i32 {
    let (role, name) = (CString::new("a").unwrap(), CString::new("b").unwrap());
    let mut out = 0;
    unsafe { rx_walk_binds(c.cast(), 999, role.as_ptr(), name.as_ptr(), &mut out) }
}
