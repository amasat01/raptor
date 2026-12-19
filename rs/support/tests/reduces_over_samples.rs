//! Which walks reduce over samples. Oracle: the rule stated by hand: a sample sum, a reduction read in the body and a keyed
//! update that holds a reduction are reductions; a plain store and a keyed scatter-add (one value per key, no total) are not.
mod common;
use common::*;
use raptor_door::decl::*;
use raptor_ir::record::Ctx;

/// The `reduces_over_samples` answer of the walk rooted at `sinks`.
fn reduces(c: *mut Ctx, sinks: &[u32]) -> i32 {
    let (mut walk, mut out) = (0, -1);
    let none = std::ptr::null();
    let status = unsafe {
        rx_canonical(
            c.cast(),
            sinks.as_ptr(),
            sinks.len(),
            none,
            none,
            none,
            &mut walk,
        )
    };
    assert_eq!(status, RX_OK, "{}", err(c));
    assert_eq!(
        unsafe { rx_walk_reduces_over_samples(c.cast(), walk, &mut out) },
        RX_OK
    );
    out
}

/// A real leaf `x` and a sum over the samples of it.
fn leaf_and_sum(c: *mut Ctx) -> (u32, u32) {
    let x = leaf(c, "x");
    let fields =
        "(('op', 'sum'), ('key', None), ('count', None), ('contract', 'auto'), ('kept', ()))";
    (x, mk(c, "ReduceSamples", None, &[x], fields))
}

#[test]
fn a_plain_store_does_not_reduce() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (x, _) = leaf_and_sum(c);
    let store = mk(c, "Assign", None, &[x], "(('name', 'o'),)");
    assert_eq!(reduces(c, &[store]), 0);
}

#[test]
fn a_sample_sum_sink_reduces() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let x = leaf(c, "x");
    let fields = "(('name', 's'), ('op', 'sum'), ('cell', 's'), ('columns', 1))";
    let sink = mk(c, "SampleSum", None, &[x], fields);
    assert_eq!(reduces(c, &[sink]), 1);
}

#[test]
fn a_reduction_read_in_the_body_reduces() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (_, total) = leaf_and_sum(c);
    let store = mk(c, "Assign", None, &[total], "(('name', 'o'),)");
    assert_eq!(reduces(c, &[store]), 1);
}

#[test]
fn a_keyed_scatter_add_does_not_reduce_and_a_keyed_reduction_does() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let (x, total) = leaf_and_sum(c);
    let scatter = mk(
        c,
        "Update",
        None,
        &[x],
        "(('name', 'o'), ('op', 'add'), ('reduced', None))",
    );
    assert_eq!(reduces(c, &[scatter]), 0);
    let fields = format!("(('name', 'p'), ('op', 'add'), ('reduced', #{total}))");
    let keyed = mk(c, "Update", None, &[x], &fields);
    assert_eq!(reduces(c, &[keyed]), 1);
}

#[test]
fn a_walk_the_context_does_not_hold_is_refused() {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    let mut out = 0;
    assert_ne!(
        unsafe { rx_walk_reduces_over_samples(c.cast(), 7, &mut out) },
        RX_OK
    );
}
