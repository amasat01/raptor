//! The names of a loop's carried values and of its index are labels: they do not enter the digest. Reference: the digest of
//! the same loop built with other names; a different slot is a different loop and must differ.
use raptor_ir::build::LoopParts;
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// The digest of `c = c + x` over three trips with the carry named `carry`, the index named `index`, the carry at (`depth`, `slot`).
fn digest_of(carry: &str, index: &str, depth: i64, slot: i64) -> String {
    let mut c = Ctx::new().unwrap();
    let fields = "(('kind', 'uniform'), ('role', 'uniform'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let x = c.make("Leaf", "f64", &[], None, &[], fields).unwrap();
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            &format!("(('depth', 0), ('name', '{index}'), ('bounds', (0, 3)))"),
        )
        .unwrap();
    let carried = c
        .make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            &format!("(('depth', {depth}), ('slot', {slot}), ('name', '{carry}'))"),
        )
        .unwrap();
    let next = c.make_op("add", &[carried, x], &Val::None).unwrap();
    let store = c
        .make(
            "Assign",
            "f64",
            &[],
            None,
            &[next],
            "(('kind', 'assign'), ('name', 'y'), ('role', 'mutable'))",
        )
        .unwrap();
    let parts = LoopParts {
        index,
        carries: &[carried],
        inits: &[x],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[store],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    let lp = c.build_loop(&parts).unwrap();
    let w = c.canonical(&[lp], &Default::default(), None, &[]).unwrap();
    c.walks[w as usize].digest.clone()
}

#[test]
fn two_walks_that_differ_only_in_the_name_of_a_carry_or_an_index_have_one_digest() {
    let base = digest_of("total", "n", 0, 0);
    assert_eq!(base, digest_of("total1", "n", 0, 0));
    assert_eq!(base, digest_of("total", "k", 0, 0));
}

#[test]
fn two_walks_that_differ_in_the_slot_of_a_carry_have_two_digests() {
    let base = digest_of("total", "n", 0, 0);
    assert_ne!(base, digest_of("total", "n", 0, 1));
}
