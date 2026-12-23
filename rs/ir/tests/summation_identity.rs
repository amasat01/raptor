//! The summation of an accumulate chooses the code written for it. Reference: a plain add is a slot add, the automatic
//! summation is the scatter, so the two take two digests.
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

/// An accumulate into `acc` of `x` at the sample index, written with `summation`.
fn add(c: &mut Ctx, x: u32, summation: &str) -> u32 {
    let sample = c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap();
    let params = format!("(('name', 'acc'), ('value', #0), ('indices', (#1,)), ('op', 'add'), ('summation', '{summation}'))");
    c.new_node("Update", &params, &[x, sample]).unwrap()
}

/// An accumulate written plainly and one written by the automatic summation are built differently (a slot add against the
/// scatter), so they take two digests.
#[test]
fn a_plain_and_an_automatic_summation_take_two_digests() {
    let mut c = Ctx::new().unwrap();
    let x = plane(&mut c, "x");
    let (plain, auto) = (add(&mut c, x, "plain"), add(&mut c, x, "auto"));
    assert_ne!(walk(&mut c, &[plain]).0, walk(&mut c, &[auto]).0);
    let again = add(&mut c, x, "plain");
    assert_eq!(walk(&mut c, &[plain]).0, walk(&mut c, &[again]).0);
}
