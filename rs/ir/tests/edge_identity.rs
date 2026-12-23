//! The identity of a node that holds nodes on an edge: a reduction's `key` and `count`. Reference: the walk
//! follows operands only, so two nodes that differ only in what an edge reaches are one node unless the identity states it.
//! The pinned digests are those the same graphs had before an edge entered the identity.
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

fn plane(c: &mut Ctx, name: &str) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", &[], None, &[], &fields).unwrap()
}

/// `sample * stride`, an address of the sample.
fn address(c: &mut Ctx, stride: i64) -> u32 {
    let sample = c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap();
    let params =
        format!("(('literal', {stride}), ('ttype', TensorType(shape=(), dtype='i32', tag=None)))");
    let stride = c.new_node("Const", &params, &[]).unwrap();
    c.make_op("mul", &[sample, stride], &Val::None).unwrap()
}

/// The sample count, the extent a count holds.
fn count(c: &mut Ctx) -> u32 {
    let fields = "(('kind', 'nsamples'), ('role', 'nsamples'), ('name', 'n'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    c.make("Leaf", "i32", &[], None, &[], fields).unwrap()
}

/// A keyed sum of `value` by `key`.
fn keyed(c: &mut Ctx, value: u32, key: u32, count: u32) -> u32 {
    let params = "(('op', 'sum'), ('value', #0), ('key', #1), ('count', #2))";
    c.new_node("ReduceSamples", params, &[value, key, count])
        .unwrap()
}

/// The accumulate into `acc` of `value` at `index`, stating `reduced` when it is a node.
fn update(c: &mut Ctx, value: u32, index: u32, reduced: Option<u32>) -> u32 {
    let (edge, refs) = match reduced {
        Some(r) => (", ('reduced', #2)", vec![value, index, r]),
        None => ("", vec![value, index]),
    };
    let params = format!("(('name', 'acc'), ('value', #0), ('indices', (#1,)), ('op', 'add'), ('summation', 'plain'){edge})");
    c.new_node("Update", &params, &refs).unwrap()
}

/// The walk positions the nodes take and the digest of the walk rooted at `sinks`.
fn walk(c: &mut Ctx, sinks: &[u32]) -> (usize, String) {
    let w = c.canonical(sinks, &Default::default(), None, &[]).unwrap() as u32;
    let walk = c.walk(w).unwrap();
    (walk.order.len(), c.walks[w as usize].digest.clone())
}

fn store(c: &mut Ctx, value: u32) -> u32 {
    c.make(
        "Assign",
        "f64",
        &[],
        None,
        &[value],
        "(('kind', 'assign'), ('name', 'y'), ('role', 'mutable'))",
    )
    .unwrap()
}

#[test]
fn two_keys_that_differ_in_a_constant_take_two_positions_and_two_digests() {
    let mut c = Ctx::new().unwrap();
    let (x, n) = (plane(&mut c, "x"), count(&mut c));
    let (four, eight, four_again) = (address(&mut c, 4), address(&mut c, 8), address(&mut c, 4));
    let (a, b, a_again) = (
        keyed(&mut c, x, four, n),
        keyed(&mut c, x, eight, n),
        keyed(&mut c, x, four_again, n),
    );
    let (sa, sb, sa_again) = (store(&mut c, a), store(&mut c, b), store(&mut c, a_again));
    let (apart, _) = walk(&mut c, &[sa, sb]);
    let (same, _) = walk(&mut c, &[sa, sa_again]);
    assert!(apart > same, "{apart} vs {same}");
    assert_ne!(walk(&mut c, &[sa]).1, walk(&mut c, &[sb]).1);
    assert_eq!(walk(&mut c, &[sa]).1, walk(&mut c, &[sa_again]).1);
}

#[test]
fn an_unkeyed_reduction_and_an_update_without_a_reduction_keep_their_digest() {
    let mut c = Ctx::new().unwrap();
    let (x, sample) = (plane(&mut c, "x"), address(&mut c, 1));
    let sum = c
        .new_node("ReduceSamples", "(('op', 'sum'), ('value', #0))", &[x])
        .unwrap();
    let total = store(&mut c, sum);
    let plain = update(&mut c, x, sample, None);
    assert_eq!(
        walk(&mut c, &[total]).1,
        "7afe908764a69afa411f763415b7e5390da9ff51bd32cd9bfbcc1c49f40d1b3f"
    );
    assert_eq!(
        walk(&mut c, &[plain]).1,
        "89c1ed2e560d52b3f0056f8165f3f3f7d961f0dccd24e1f72bab626fd283ce66"
    );
}

/// Reference: a walk binds the planes it reaches by operands. A reduction stated on `reduced` that reads a plane the update's
/// value and indices do not reach would leave that plane unbound, so the constructor refuses it and names what is read.
#[test]
fn an_update_refuses_a_reduction_that_reads_a_plane_its_operands_do_not() {
    let mut c = Ctx::new().unwrap();
    let (x, q, n) = (plane(&mut c, "x"), plane(&mut c, "q"), count(&mut c));
    let sample = address(&mut c, 1);
    let reduction = keyed(&mut c, q, sample, n);
    let params = "(('name', 'acc'), ('value', #0), ('indices', (#1,)), ('op', 'add'), ('summation', 'plain'), ('reduced', #2))";
    let fault = c
        .new_node("Update", params, &[x, sample, reduction])
        .unwrap_err();
    let text = format!("{fault:?}");
    assert!(
        text.contains(
            "reads a Leaf in the role 'plane_in' that the value and the indices do not reach"
        ),
        "{text}"
    );
    let bound = keyed(&mut c, x, sample, n);
    assert!(c.new_node("Update", params, &[x, sample, bound]).is_ok());
}
