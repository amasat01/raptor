//! The key of an ordered scatter: an accumulate at several indices adds into the one cell of the target that the whole index
//! list names, the position in storage with the last axis fastest, as the ordered gradient's log states it.
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::blocks::expand_stores;
use raptor_wings::declare::{declare_kinds, rw_declare_kinds};
use raptor_wings::scatter::{logged, names};

/// The value of the integer expression `node` when the leaves named in `leaves` hold the given numbers.
fn eval(c: &Ctx, node: u32, leaves: &[(&str, i128)]) -> i128 {
    let ops = &c.nodes[node as usize].ops;
    if c.table.is_a(c.nodes[node as usize].class, "SampleIndex") {
        return leaves.iter().find(|l| l.0 == "key").unwrap().1;
    }
    match c.str_field(node, "kind") {
        Ok(kind) if kind == "vocab_read" || kind == "nsamples" => {
            let name = c.str_field(node, "name").unwrap();
            leaves.iter().find(|l| l.0 == name).unwrap().1
        }
        Ok(kind) if kind == "constant" => match c.field(node, "literal").unwrap() {
            Val::Int(n) => n,
            other => panic!("a constant of {other:?}"),
        },
        Ok(kind) => {
            let args: Vec<i128> = ops.iter().map(|&o| eval(c, o, leaves)).collect();
            match kind.as_str() {
                "cast" => args[0],
                "add" => args[0] + args[1],
                "sub" => args[0] - args[1],
                "mul" => args[0] * args[1],
                "div" => args[0] / args[1],
                other => {
                    panic!(
                        "an index expression holds only cast, add, sub, mul and div, not {other}"
                    )
                }
            }
        }
        Err(fault) => panic!("a node without a kind: {fault:?}"),
    }
}

/// An integer per-sample read of the plane `name`.
fn read(c: &mut Ctx, name: &str) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "i32", &[], None, &[], &fields).unwrap()
}

/// The cell each ordered add of `value` at `indices` over `axes` stores its key at, for the index values `at`.
fn key_of(axes: &str, indices: &[&str], at: &[(&str, i128)]) -> i128 {
    let mut c = Ctx::new().unwrap();
    assert_eq!(unsafe { rw_declare_kinds(&mut c) }, 0);
    let value = c
        .make("Const", "f64", &[], None, &[], "(('literal', 1.0),)")
        .unwrap();
    let mut ops = vec![value];
    ops.extend(indices.iter().map(|name| read(&mut c, name)));
    let fields = format!(
        "(('kind', 'update'), ('name', 'acc'), ('role', 'plane_out'), ('op', 'add'), ('summation', 'plain'), ('order', 'sample'), ('reduced', None), ('axes', {axes}))"
    );
    let sink = c.make("Update", "f64", &[], None, &ops, &fields).unwrap();
    let (stores, slots) = logged(&mut c, &[sink], (false, 32), &[]).unwrap().unwrap();
    assert_eq!(slots, [("acc".to_string(), 1)]);
    let keys = &names("acc")[0];
    let store = stores
        .into_iter()
        .find(|&s| c.str_field(s, "name").is_ok_and(|n| n == *keys))
        .expect("a store of the key");
    eval(&c, c.nodes[store as usize].ops[0], at)
}

#[test]
fn the_key_of_a_two_index_accumulate_is_the_storage_cell() {
    let axes = "(('row', 4), ('col', 5))";
    for (row, col) in [(0, 0), (0, 4), (1, 0), (2, 3), (3, 4)] {
        let key = key_of(axes, &["row", "col"], &[("row", row), ("col", col)]);
        assert_eq!(key, row * 5 + col, "cell ({row}, {col}) of a 4 x 5 plane");
    }
}

#[test]
fn the_key_of_a_one_index_accumulate_is_the_index() {
    assert_eq!(key_of("(('bin', 9),)", &["row"], &[("row", 7)]), 7);
}

/// The ordered add of a vector `value` at index `row` into a plane with the axis `bin`, as the lowering logs it.
fn logged_vector_add(shape: &[i64]) -> (Ctx, Vec<u32>, Vec<(String, i64)>) {
    let mut c = Ctx::new().unwrap();
    assert_eq!(unsafe { rw_declare_kinds(&mut c) }, 0);
    let fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'v'), ('quantity', None), ('wire_index', 0), ('sorted', False))";
    let value = c.make("Leaf", "f64", shape, None, &[], fields).unwrap();
    let index = read(&mut c, "row");
    let fields = "(('kind', 'update'), ('name', 'acc'), ('role', 'plane_out'), ('op', 'add'), ('summation', 'plain'), ('order', 'sample'), ('reduced', None), ('axes', (('bin', 9),)))";
    let sink = c
        .make("Update", "f64", shape, None, &[value, index], fields)
        .unwrap();
    let (stores, slots) = logged(&mut c, &[sink], (false, 32), &[]).unwrap().unwrap();
    (c, stores, slots)
}

#[test]
fn an_ordered_vector_add_is_logged_one_slot_per_component() {
    let (c, stores, slots) = logged_vector_add(&[3]);
    assert_eq!(slots, [("acc".to_string(), 3)]);
    let values = &names("acc")[1];
    let logs = stores
        .iter()
        .filter(|&&s| c.str_field(s, "name").is_ok_and(|n| n == *values))
        .count();
    assert_eq!(logs, 3, "one logged term per component");
}

#[test]
fn an_ordered_matrix_add_is_logged_one_slot_per_entry() {
    let (_, _, slots) = logged_vector_add(&[2, 2]);
    assert_eq!(slots, [("acc".to_string(), 4)]);
}

/// The keys the ordered log of a block sum of a vector of `width` entries, kept over the sample axes `kept`, stores at the key
/// `key` of a run of `keys` keys, one per entry, when the block is written into a plane of the axes `axes`.
fn block_keys(width: i64, (kept, axes): (&str, &str), (key, keys): (i128, i128)) -> Vec<i128> {
    let mut c = Ctx::new().unwrap();
    declare_kinds(&mut c).unwrap();
    let leaf = |c: &mut Ctx, kind: &str, name: &str, shape: &[i64], dtype: &str| {
        let role = if kind == "nsamples" {
            "nsamples"
        } else {
            "plane_in"
        };
        let fields = format!(
            "(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
        );
        c.make("Leaf", dtype, shape, None, &[], &fields).unwrap()
    };
    let value = leaf(&mut c, "vocab_read", "x", &[width], "f64");
    let key_node = c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap();
    let count = leaf(&mut c, "nsamples", "keys", &[], "i32");
    let fields = format!("(('contract', 'ordered'), ('kept', {kept}), ('grid', {kept}))");
    let block = c
        .make(
            "BlockSum",
            "f64",
            &[width],
            None,
            &[value, key_node, count],
            &fields,
        )
        .unwrap();
    let fields = format!("(('name', 'out'), ('axes', {axes}))");
    let write = c
        .make("BlockSumWrite", "f64", &[], None, &[block], &fields)
        .unwrap();
    let entries = expand_stores(&mut c, &[write]).unwrap();
    let (stores, _) = logged(&mut c, &entries, (false, 32), &[]).unwrap().unwrap();
    let plane = &names("out")[0];
    stores
        .into_iter()
        .filter(|&s| c.str_field(s, "name").is_ok_and(|n| n == *plane))
        .map(|s| {
            eval(
                &c,
                c.nodes[s as usize].ops[0],
                &[("key", key), ("keys", keys)],
            )
        })
        .collect()
}

/// An ordered block sum kept over a sample axis as long as the run is written into a plane whose first kept axis has no extent:
/// each entry's cell is the storage position, the entry's index times the run's length plus the key.
#[test]
fn the_cells_of_an_ordered_block_sum_over_a_sample_axis_as_long_as_the_run_are_storage_positions() {
    let axes = "(('component', 4), ('key', None))";
    for (key, keys) in [(0, 7), (3, 7), (6, 7), (0, 1)] {
        let got = block_keys(4, ("(('key', None),)", axes), (key, keys));
        let want: Vec<i128> = (0..4).map(|k| k * keys + key).collect();
        assert_eq!(got, want, "key {key} of {keys}");
    }
}

/// With a stated axis after the long one, the long axis is the count of the keys over that extent.
#[test]
fn the_cells_of_an_ordered_block_sum_over_two_kept_axes_divide_the_count_by_the_stated_extent() {
    let axes = "(('component', 2), ('row', None), ('net', 4))";
    let kept = "(('row', None), ('net', 4))";
    for (key, keys) in [(0, 12), (5, 12), (11, 12)] {
        let got = block_keys(2, (kept, axes), (key, keys));
        let want: Vec<i128> = (0..2).map(|k| k * keys + key).collect();
        assert_eq!(got, want, "key {key} of {keys}");
    }
}
