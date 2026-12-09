//! What a loop captures is a set of values: whether a producer lists one value twice or two equal values does not change the
//! kernel. Reference: the digest of the same loop built the other way; a different captured value is a different loop.
use raptor_ir::build::LoopParts;
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// A scalar constant of `literal`.
fn constant(c: &mut Ctx, literal: f64) -> u32 {
    let params = format!(
        "(('literal', {literal:?}), ('ttype', TensorType(shape=(), dtype='f64', tag=None)))"
    );
    c.new_node("Const", &params, &[]).unwrap()
}

/// The digest of `c = c * a + b` over three trips, where `a` and `b` are constants of the literals given; `shared` makes
/// them one node (used in two places), otherwise each use has a node of its own.
fn digest_of(a: f64, b: f64, shared: bool) -> String {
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
            "(('depth', 0), ('name', 'n'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let carried = c
        .make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'total'))",
        )
        .unwrap();
    let first = constant(&mut c, a);
    let second = if shared { first } else { constant(&mut c, b) };
    let scaled = c.make_op("mul", &[carried, first], &Val::None).unwrap();
    let next = c.make_op("add", &[scaled, second], &Val::None).unwrap();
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
    c.walks[w].digest.clone()
}

#[test]
fn a_loop_capturing_one_constant_used_twice_and_one_capturing_two_equal_constants_have_one_digest()
{
    assert_eq!(digest_of(2.0, 2.0, true), digest_of(2.0, 2.0, false));
}

#[test]
fn a_loop_capturing_two_different_values_does_not_match_one_capturing_one_value_twice() {
    assert_ne!(digest_of(2.0, 2.0, true), digest_of(2.0, 3.0, false));
    assert_ne!(digest_of(2.0, 3.0, false), digest_of(3.0, 2.0, false));
}
