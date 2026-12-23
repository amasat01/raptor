//! What two reductions over the samples must differ in to be two nodes of a walk and two digests.
//! Oracle: the reduction's own declared fields (operation, operands, contract, kept, grid): a reduction that differs in
//! any of them computes something else, so no walk may merge it with the other.
mod common;
use common::*;
use raptor_door::decl::*;
use raptor_ir::record::Ctx;
use std::ffi::CStr;

/// A reduction `sum` over a real leaf, with the extra fields `extra`, and the keyed operands when `keyed`.
fn reduce(c: *mut Ctx, keyed: bool, extra: &str) -> u32 {
    let x = leaf(c, "x");
    if keyed {
        let key = mk_of(c, "SampleIndex", "i32", None, &[], "()");
        let fields = format!("(('op', 'sum'), ('key', #{key}), ('count', #{key}){extra})");
        mk(c, "ReduceSamples", None, &[x], &fields)
    } else {
        let fields = format!("(('op', 'sum'){extra})");
        mk(c, "ReduceSamples", None, &[x], &fields)
    }
}

/// The sink that stores the reduction `r`; a walk is rooted at sinks only.
fn sink(c: *mut Ctx, r: u32) -> u32 {
    mk(c, "Assign", None, &[r], "(('name', 'o'),)")
}

/// The number of walk positions and the digest of the walk that has `roots`.
fn walk(c: *mut Ctx, roots: &[u32]) -> (usize, String) {
    let mut w = 0;
    let none = std::ptr::null();
    assert_eq!(
        unsafe {
            rx_canonical(
                c.cast(),
                roots.as_ptr(),
                roots.len(),
                none,
                none,
                none,
                &mut w,
            )
        },
        RX_OK,
        "{}",
        err(c)
    );
    let mut order = [0u32; 16];
    let mut n = 0;
    assert_eq!(
        unsafe { rx_walk_order(c.cast(), w, order.as_mut_ptr(), 16, &mut n) },
        RX_OK
    );
    let mut d = [0 as std::ffi::c_char; 65];
    assert_eq!(unsafe { rx_digest(c.cast(), w, d.as_mut_ptr()) }, RX_OK);
    let text = unsafe { CStr::from_ptr(d.as_ptr()) }.to_str().unwrap();
    (n, text.to_string())
}

/// Two reductions with equal operation and operands, in one walk: the positions the walk holds and the digest it has.
fn pair(keyed: bool, first: &str, second: &str) -> (usize, String) {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let a = reduce(c, keyed, first);
    let b = reduce(c, keyed, second);
    walk(c, &[sink(c, a), sink(c, b)])
}

/// One reduction alone: its digest.
fn alone(keyed: bool, extra: &str) -> String {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let a = reduce(c, keyed, extra);
    walk(c, &[sink(c, a)]).1
}

#[test]
fn two_contracts_take_two_walk_positions_and_two_digests() {
    let auto = ", ('contract', 'auto')";
    let compensated = ", ('contract', 'compensated')";
    let (same, _) = pair(false, auto, auto);
    let (apart, _) = pair(false, auto, compensated);
    assert!(
        apart > same,
        "equal reductions share positions, a different contract does not: {apart} vs {same}"
    );
    assert_ne!(alone(false, auto), alone(false, compensated));
}

#[test]
fn two_grid_extents_of_a_keyed_reduction_take_two_walk_positions_and_two_digests() {
    let kept = ", ('kept', (('a', None),))";
    let grid4 = format!("{kept}, ('grid', (('a', 4),))");
    let grid8 = format!("{kept}, ('grid', (('a', 8),))");
    let (same, _) = pair(true, &grid4, &grid4);
    let (apart, _) = pair(true, &grid4, &grid8);
    assert!(apart > same, "{apart} vs {same}");
    assert_ne!(alone(true, &grid4), alone(true, &grid8));
}
