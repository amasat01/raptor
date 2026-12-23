//! A leaf's state beyond its role and name chooses the code written for it. Reference: a sorted key plane takes the sorted
//! accumulate, and the quantity and the axes are read by the wings, so leaves that differ in one take two digests.
use raptor_ir::record::Ctx;

/// The digest of the walk rooted at `sinks`, and the number of entries the walk holds.
fn walk(c: &mut Ctx, sinks: &[u32]) -> (String, usize) {
    let w = c.canonical(sinks, &Default::default(), None, &[]).unwrap();
    (c.walks[w].digest.clone(), c.walks[w].order.len())
}

/// The plane `name` read per sample.
fn plane(c: &mut Ctx, name: &str) -> u32 {
    let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
    c.make("Leaf", "f64", &[], None, &[], &fields).unwrap()
}

/// The key plane of a scatter declared sorted takes the sorted accumulate; the plane's quantity and axes are read by the wings.
/// Leaves of one role and name that differ in one of them take two digests.
#[test]
fn a_leaf_keeps_its_sortedness_its_quantity_and_its_axes_in_the_digest() {
    let digest_with = |state: &str| {
        let mut c = Ctx::new().unwrap();
        let x = plane(&mut c, "x");
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'k'), ('wire_index', 0), {state})");
        let key = c.make("Leaf", "i32", &[], None, &[], &fields).unwrap();
        let params = "(('name', 'acc'), ('value', #0), ('indices', (#1,)), ('op', 'add'), ('summation', 'plain'))";
        let sink = c.new_node("Update", params, &[x, key]).unwrap();
        walk(&mut c, &[sink]).0
    };
    let base = digest_with("('quantity', None), ('sorted', False)");
    assert_eq!(
        base,
        digest_with("('quantity', None), ('sorted', False), ('axes', ())")
    );
    assert_ne!(base, digest_with("('quantity', None), ('sorted', True)"));
    assert_ne!(
        base,
        digest_with("('quantity', None), ('sorted', False), ('axes', (('sample', 8),))")
    );
    assert_ne!(
        base,
        digest_with("('quantity', 'length'), ('sorted', False)")
    );
}
