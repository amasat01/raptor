//! Structural keys (`structural_keys`): which nodes of an order are one value. Reference: the doc comment of `structkeys.rs`:
//! two nodes share a key when their class, kind, type, literal, identity state, name and operands' keys all agree; a literal
//! enters as the core's key text, so `nan` equals `nan` and `-0.0` is not `0.0`. The partition of a ten-node graph is written
//! out by hand below, as the dense numbers in order of first appearance.
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// A plane leaf of the given dtype and name.
fn leaf(c: &mut Ctx, dtype: &str, name: &str) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", dtype, &[], None, &[], &fields).unwrap()
}

/// The constant of the given literal text, typed `f64`.
fn constant(c: &mut Ctx, literal: &str) -> u32 {
    c.make(
        "Const",
        "f64",
        &[],
        None,
        &[],
        &format!("(('literal', {literal}),)"),
    )
    .unwrap()
}

/// The operation `kind` over `ops`.
fn op(c: &mut Ctx, kind: &str, ops: &[u32]) -> u32 {
    c.make_op(kind, ops, &Val::None).unwrap()
}

/// A reduction over the samples of `value`, keyed by `key`, with the extra parameter text `extra`.
fn reduce(c: &mut Ctx, value: u32, key: u32, extra: &str) -> u32 {
    let params = format!("(('value', #0), ('key', #1), ('count', #1){extra})");
    c.new_node("ReduceSamples", &params, &[value, key]).unwrap()
}

#[test]
fn the_partition_of_a_ten_node_graph_is_the_one_written_by_hand() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x"); // 0
    let y = leaf(&mut c, "f64", "y"); // 1
    let x_again = leaf(&mut c, "f64", "x"); // the same computation as x
    let x_single = leaf(&mut c, "f32", "x"); // another type
    let x_plus_y = op(&mut c, "add", &[x, y]);
    let x_again_plus_y = op(&mut c, "add", &[x_again, y]); // equal operands' keys
    let y_plus_x = op(&mut c, "add", &[y, x]); // operand order
    let x_minus_y = op(&mut c, "sub", &[x, y]); // operation
    let zero = constant(&mut c, "0.0");
    let zero_again = constant(&mut c, "0.0");
    let order = [
        x,
        y,
        x_again,
        x_single,
        x_plus_y,
        x_again_plus_y,
        y_plus_x,
        x_minus_y,
        zero,
        zero_again,
    ];
    // numbers: x=0 y=1 x=0 x(f32)=2 add(x,y)=3 add(x,y)=3 add(y,x)=4 sub=5 0.0=6 0.0=6
    let want = [0, 1, 0, 2, 3, 3, 4, 5, 6, 6];
    assert_eq!(c.structural_keys(&order).unwrap(), want);
}

#[test]
fn a_literal_enters_by_its_key_text_so_nan_equals_nan_and_negative_zero_is_not_zero() {
    let mut c = Ctx::new().unwrap();
    let order: Vec<u32> = ["nan", "nan", "0.0", "-0.0", "1.0", "1.5"]
        .iter()
        .map(|literal| constant(&mut c, literal))
        .collect();
    assert_eq!(c.structural_keys(&order).unwrap(), [0, 0, 1, 2, 3, 4]);
}

#[test]
fn each_single_difference_in_a_reduction_gives_its_own_key() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let k = leaf(&mut c, "i32", "k");
    let y = leaf(&mut c, "f64", "y");
    let base = reduce(&mut c, x, k, ", ('op', 'sum')");
    let same = reduce(&mut c, x, k, ", ('op', 'sum')");
    let table = [
        ("the same reduction", same, true),
        (
            "the contract",
            reduce(&mut c, x, k, ", ('op', 'sum'), ('contract', 'compensated')"),
            false,
        ),
        (
            "the kept axes",
            reduce(&mut c, x, k, ", ('op', 'sum'), ('kept', (0,))"),
            false,
        ),
        ("the value", reduce(&mut c, y, k, ", ('op', 'sum')"), false),
    ];
    let mut order = vec![x, k, y, base];
    order.extend(table.iter().map(|row| row.1));
    let keys = c.structural_keys(&order).unwrap();
    let (base_key, rest) = (keys[3], &keys[4..]);
    for (row, key) in table.iter().zip(rest) {
        assert_eq!(*key == base_key, row.2, "{}", row.0);
    }
    let mut distinct: Vec<i64> = rest[1..].to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 3, "each difference is a key of its own");
}

#[test]
fn an_operand_outside_the_order_has_no_key_so_two_such_operands_look_alike() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let y = leaf(&mut c, "f64", "y");
    let x_plus_y = op(&mut c, "add", &[x, y]);
    let y_plus_x = op(&mut c, "add", &[y, x]);
    assert_eq!(c.structural_keys(&[x_plus_y, y_plus_x]).unwrap(), [0, 0]);
    assert_eq!(
        c.structural_keys(&[x, x_plus_y, y_plus_x]).unwrap(),
        [0, 1, 2]
    );
}

#[test]
fn a_reduction_of_another_operation_has_another_key() {
    let mut c = Ctx::new().unwrap();
    let x = leaf(&mut c, "f64", "x");
    let mut keyless = |op: &str| {
        let params = format!("(('op', '{op}'), ('value', #0))");
        c.new_node("ReduceSamples", &params, &[x]).unwrap()
    };
    let order = [x, keyless("sum"), keyless("sum"), keyless("max")];
    assert_eq!(c.structural_keys(&order).unwrap(), [0, 1, 1, 2]);
}
