//! An effect is performed once for each node a program holds. Reference: two equal accumulates, stores and sample sums are as
//! many writes as the program states, so a walk that holds both is not the walk of one.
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

/// Two accumulates of one value into one plane are two writes: a walk of both is not the walk of one.
#[test]
fn two_equal_accumulates_are_two_entries_of_the_walk() {
    let mut c = Ctx::new().unwrap();
    let x = plane(&mut c, "x");
    let (first, second) = (add(&mut c, x, "plain"), add(&mut c, x, "plain"));
    let (one, one_entries) = walk(&mut c, &[first]);
    let (two, two_entries) = walk(&mut c, &[first, second]);
    assert_ne!(one, two);
    assert_eq!(two_entries, one_entries + 1);
    // the same sink named twice is still one write
    assert_eq!(walk(&mut c, &[first, first]), (one, one_entries));
}

/// Two stores of one value to one plane, and two sample sums of one value into one cell, are as many writes as the program has.
#[test]
fn two_equal_stores_and_two_equal_sample_sums_are_two_entries() {
    let mut c = Ctx::new().unwrap();
    let x = plane(&mut c, "x");
    let store = |c: &mut Ctx| {
        let fields = "(('kind', 'assign'), ('name', 'y'), ('role', 'mutable'))";
        c.make("Assign", "f64", &[], None, &[x], fields).unwrap()
    };
    let total = |c: &mut Ctx| {
        c.new_node(
            "SampleSum",
            "(('name', 's'), ('value', #0), ('op', 'sum'))",
            &[x],
        )
        .unwrap()
    };
    for pair in [
        [store(&mut c), store(&mut c)],
        [total(&mut c), total(&mut c)],
    ] {
        let (one, _) = walk(&mut c, &[pair[0]]);
        let (two, _) = walk(&mut c, &pair);
        assert_ne!(one, two);
    }
}
