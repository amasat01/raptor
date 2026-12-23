//! The expansion of block-sum writes into accumulates. Oracle: tests/data/expand_stores.json, recorded from the previous Python function
//! on the same sinks (structural text, one line per distinct node in post-order).
use codec::json::{self, J};
use raptor_ir::record::Ctx;
use raptor_ir::value::{parse, text_val, ttype_val, Val};
use raptor_wings::blocks::expand_stores;
use raptor_wings::declare::declare_kinds;
use std::collections::HashMap;

/// A node of the class from its parameters.
fn made(c: &mut Ctx, class: &str, given: Vec<(&str, Val)>) -> u32 {
    let index = c.table.find(class).unwrap();
    let given: Vec<(String, Val)> = given.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    c.new_from(index, &given).unwrap()
}

/// The type value of a node.
fn type_of(c: &Ctx, n: u32) -> Val {
    let node = c.node(n).unwrap();
    ttype_val(&node.dtype, &node.shape, node.tag.as_deref())
}

/// The nodes a spec lists, built left to right.
fn all(c: &mut Ctx, specs: &[J], leaves: &mut HashMap<String, u32>) -> Vec<u32> {
    specs.iter().map(|s| build(c, s, leaves)).collect()
}

/// The graph a spec describes; a leaf name is one node however often it appears.
fn build(c: &mut Ctx, spec: &J, leaves: &mut HashMap<String, u32>) -> u32 {
    if let Some(name) = spec.get("leaf").and_then(J::str) {
        if let Some(&known) = leaves.get(name) {
            return known;
        }
        let shape: Vec<i64> = spec
            .get("shape")
            .unwrap()
            .arr()
            .iter()
            .map(J::int)
            .collect();
        let dtype = spec.get("dtype").and_then(J::str).unwrap();
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
        let n = c.make("Leaf", dtype, &shape, None, &[], &fields).unwrap();
        leaves.insert(name.to_string(), n);
        return n;
    }
    if let Some(value) = spec.get("const") {
        let dtype = spec.get("dtype").and_then(J::str).unwrap();
        let literal = match value {
            J::Num(v) if dtype == "i32" => Val::Int(*v as i128),
            J::Num(v) => Val::Float(*v),
            _ => panic!("a constant is a number"),
        };
        return made(
            c,
            "Const",
            vec![("literal", literal), ("ttype", ttype_val(dtype, &[], None))],
        );
    }
    if let Some(arms) = spec.get("select") {
        let n = all(c, arms.arr(), leaves);
        let ty = type_of(c, n[1]);
        let given = vec![
            ("cond", Val::Node(n[0])),
            ("on_true", Val::Node(n[1])),
            ("on_false", Val::Node(n[2])),
            ("ttype", ty),
        ];
        return made(c, "Select", given);
    }
    if let Some(d) = spec.get("dispatch") {
        let selector = build(c, d.get("selector").unwrap(), leaves);
        let branches = all(c, d.get("branches").unwrap().arr(), leaves);
        let ty = type_of(c, branches[0]);
        let given = vec![
            ("selector", Val::Node(selector)),
            (
                "branches",
                Val::Tuple(branches.iter().map(|&b| Val::Node(b)).collect()),
            ),
            ("ttype", ty),
        ];
        let core = made(c, "Dispatch", given);
        return match d.get("strategy").and_then(J::str).unwrap() {
            "switch" => core,
            word => {
                let class = format!("{}Dispatch", word[..1].to_uppercase() + &word[1..]);
                let (ops, node) = (c.node(core).unwrap().ops.clone(), c.node(core).unwrap());
                let (dtype, shape) = (node.dtype.clone(), node.shape.clone());
                c.make(&class, &dtype, &shape, None, &ops, "()").unwrap()
            }
        };
    }
    if let Some(name) = spec.get("assign").and_then(J::str) {
        let value = build(c, spec.get("value").unwrap(), leaves);
        let params = format!("(('name', '{name}'), ('value', #0))");
        return c.new_node("Assign", &params, &[value]).unwrap();
    }
    if spec.get("loop").is_some() {
        return counting_loop(c, leaves);
    }
    let args = all(c, spec.get("args").unwrap().arr(), leaves);
    let lit = parse(spec.get("lit").and_then(J::str).unwrap()).unwrap();
    c.make_op(spec.get("kind").and_then(J::str).unwrap(), &args, &lit)
        .unwrap()
}

/// A loop `c = c + x` over three trips.
fn counting_loop(c: &mut Ctx, leaves: &mut HashMap<String, u32>) -> u32 {
    let x = build(
        c,
        &json::parse(r#"{"leaf":"x","shape":[],"dtype":"f64"}"#).unwrap(),
        leaves,
    );
    let index = c
        .make(
            "LoopIndex",
            "int32",
            &[],
            None,
            &[],
            "(('depth', 0), ('name', '_'), ('bounds', (0, 3)))",
        )
        .unwrap();
    let carry = c
        .make(
            "LoopCarry",
            "f64",
            &[],
            None,
            &[],
            "(('depth', 0), ('slot', 0), ('name', 'c'))",
        )
        .unwrap();
    let next = c.make_op("add", &[carry, x], &Val::None).unwrap();
    let parts = raptor_ir::build::LoopParts {
        index,
        carries: &[carry],
        inits: &[x],
        nexts: &[next],
        range: (0, 3, 1),
        body_sinks: &[],
        exit_cond: None,
        exit_values: &[],
        count: None,
        count_tail: false,
        dynamic: None,
    };
    c.build_loop(&parts).unwrap()
}

/// The structural post-order text of the graphs under `roots`.
fn canon(c: &Ctx, roots: &[u32]) -> Vec<String> {
    let (mut seen, mut lines, mut memo) = (HashMap::new(), vec![], HashMap::new());
    let ids: Vec<usize> = roots
        .iter()
        .map(|&r| visit(c, r, &mut seen, &mut lines, &mut memo))
        .collect();
    lines.extend(ids.iter().map(|i| format!("root|{i}")));
    lines
}

/// The index of the line of node `h`, adding the lines of what it reads first.
fn visit(
    c: &Ctx,
    h: u32,
    seen: &mut HashMap<String, usize>,
    lines: &mut Vec<String>,
    memo: &mut HashMap<u32, usize>,
) -> usize {
    if let Some(&i) = memo.get(&h) {
        return i;
    }
    let node = c.node(h).unwrap();
    let ops: Vec<Val> = node
        .ops
        .clone()
        .into_iter()
        .map(|o| Val::Int(visit(c, o, seen, lines, memo) as i128))
        .collect();
    let class = c.table.classes[node.class].name.clone();
    let text = |f: &str| text_val(&c.field(h, f).unwrap());
    let key = match class.as_str() {
        "Op" => format!("{}|{}", c.str_field(h, "kind").unwrap(), text("literal")),
        "Const" => text("literal"),
        "Leaf" | "Assign" => c.str_field(h, "name").unwrap(),
        "SampleSum" => ["name", "op", "cell", "columns"].map(text).join("|"),
        "Update" => ["name", "op", "summation", "order"].map(text).join("|"),
        _ => String::new(),
    };
    let shape = Val::Tuple(node.shape.iter().map(|&d| Val::Int(d as i128)).collect());
    let tag = node.tag.clone().map_or(Val::None, Val::Str);
    let line = format!(
        "{class}|{}|{}|{}|{}|{key}",
        node.dtype,
        text_val(&shape),
        text_val(&tag),
        text_val(&Val::Tuple(ops))
    );
    let next = seen.len();
    let i = *seen.entry(line.clone()).or_insert(next);
    if i == lines.len() {
        lines.push(line);
    }
    memo.insert(h, i);
    i
}

/// A block sum of a payload of the shape, keyed (with a key, a count and a kept axis) or over every sample.
fn block(c: &mut Ctx, shape: &[i64], keyed: bool, contract: &str) -> u32 {
    let spec = |name: &str, shape: &[i64], dtype: &str| {
        let dims = shape
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        json::parse(&format!(
            r#"{{"leaf":"{name}","shape":[{dims}],"dtype":"{dtype}"}}"#
        ))
        .unwrap()
    };
    let mut leaves = HashMap::new();
    let value = build(c, &spec("x", shape, "f64"), &mut leaves);
    let (key, count, kept) = if keyed {
        (
            c.make("SampleIndex", "i32", &[], None, &[], "()").unwrap(),
            c.make("Leaf", "i32", &[], None, &[], "(('kind', 'nsamples'), ('role', 'nsamples'), ('name', 'n'), ('quantity', None), ('wire_index', 0), ('sorted', False))").unwrap(),
            "(('net', None),)",
        )
    } else {
        let zero = c
            .new_node(
                "Const",
                "(('literal', 0), ('ttype', TensorType(shape=(), dtype='i32', tag=None)))",
                &[],
            )
            .unwrap();
        let one = c
            .new_node(
                "Const",
                "(('literal', 1), ('ttype', TensorType(shape=(), dtype='i32', tag=None)))",
                &[],
            )
            .unwrap();
        (zero, one, "()")
    };
    let fields = format!("(('contract', '{contract}'), ('kept', {kept}))");
    let ty = c.node(value).unwrap().shape.clone();
    c.make("BlockSum", "f64", &ty, None, &[value, key, count], &fields)
        .unwrap()
}

/// A write of the block to the plane `name`.
fn write(c: &mut Ctx, name: &str, block: u32) -> u32 {
    c.make(
        "BlockSumWrite",
        "f64",
        &[],
        None,
        &[block],
        &format!("(('name', '{name}'),)"),
    )
    .unwrap()
}

/// Every recorded set of sinks is expanded as the previous function expanded it.
#[test]
fn the_block_writes_expand_as_the_recorded_ones() {
    let data = json::parse(include_str!("data/expand_stores.json")).unwrap();
    for case in data.get("cases").unwrap().arr() {
        let id = case.get("id").and_then(J::str).unwrap();
        let mut c = Ctx::new().unwrap();
        declare_kinds(&mut c).unwrap();
        let per = r#"{"leaf":"x","shape":[],"dtype":"f64"}"#;
        let x = build(&mut c, &json::parse(per).unwrap(), &mut HashMap::new());
        let assign = |c: &mut Ctx, name: &str| {
            c.new_node(
                "Assign",
                &format!("(('name', '{name}'), ('value', #0))"),
                &[x],
            )
            .unwrap()
        };
        let sinks: Vec<u32> = match id {
            "all_sample_vector" => {
                let b = block(&mut c, &[3], false, "auto");
                vec![write(&mut c, "g", b)]
            }
            "keyed_vector" => {
                let b = block(&mut c, &[3], true, "auto");
                vec![write(&mut c, "g", b)]
            }
            "keyed_matrix" => {
                let b = block(&mut c, &[2, 2], true, "ordered");
                vec![write(&mut c, "g", b)]
            }
            "all_sample_scalar" => {
                let b = block(&mut c, &[], false, "auto");
                vec![write(&mut c, "g", b)]
            }
            "keyed_scalar" => {
                let b = block(&mut c, &[], true, "auto");
                vec![write(&mut c, "g", b)]
            }
            "passthrough" => vec![assign(&mut c, "o")],
            "mixed_order" => {
                let (b1, b2) = (
                    block(&mut c, &[3], true, "auto"),
                    block(&mut c, &[3], false, "auto"),
                );
                vec![
                    assign(&mut c, "o"),
                    write(&mut c, "g", b1),
                    assign(&mut c, "p"),
                    write(&mut c, "h", b2),
                ]
            }
            other => panic!("no builder for {other}"),
        };
        let done = expand_stores(&mut c, &sinks).unwrap();
        let want: Vec<String> = case
            .get("expect")
            .unwrap()
            .arr()
            .iter()
            .map(|l| l.str().unwrap().to_string())
            .collect();
        assert_eq!(canon(&c, &done), want, "{id}");
    }
}

/// The launch grid a keyed block sum states is the grid of the keyed reduction its per-entry accumulates reduce.
#[test]
fn the_keyed_reduction_of_a_block_sum_states_the_grid_of_the_block() {
    let mut c = Ctx::new().unwrap();
    declare_kinds(&mut c).unwrap();
    let b = block(&mut c, &[], true, "ordered");
    let (value, key, count) = {
        let ops = &c.node(b).unwrap().ops;
        (ops[0], ops[1], ops[2])
    };
    let grid = "(('row', None), ('net', 4))";
    let fields = format!("(('contract', 'ordered'), ('kept', (('net', 4),)), ('grid', {grid}))");
    let block = c
        .make("BlockSum", "f64", &[], None, &[value, key, count], &fields)
        .unwrap();
    let sinks = vec![write(&mut c, "g", block)];
    let done = expand_stores(&mut c, &sinks).unwrap();
    let Val::Node(reduced) = c.field(done[0], "reduced").unwrap() else {
        panic!("the accumulate holds no reduction");
    };
    assert_eq!(c.field(reduced, "grid").unwrap(), parse(grid).unwrap());
}

/// A block-sum write into a plane that states axes becomes accumulates that state them, one index per axis: the entry's own, then
/// each kept sample axis taken out of the flat key (the last kept axis varies fastest).
#[test]
fn a_write_into_a_plane_with_axes_is_indexed_by_each_axis() {
    let mut c = Ctx::new().unwrap();
    declare_kinds(&mut c).unwrap();
    let b = block(&mut c, &[2], true, "auto");
    let (value, key, count) = {
        let ops = &c.node(b).unwrap().ops;
        (ops[0], ops[1], ops[2])
    };
    let kept = "(('row', None), ('net', 4))";
    let fields = format!("(('contract', 'auto'), ('kept', {kept}), ('grid', {kept}))");
    let block = c
        .make("BlockSum", "f64", &[2], None, &[value, key, count], &fields)
        .unwrap();
    let axes = "(('component', 2), ('row', None), ('net', 4))";
    let sink = c
        .make(
            "BlockSumWrite",
            "f64",
            &[],
            None,
            &[block],
            &format!("(('name', 'g'), ('axes', {axes}))"),
        )
        .unwrap();
    let done = expand_stores(&mut c, &[sink]).unwrap();
    assert_eq!(done.len(), 2);
    for (entry, &update) in done.iter().enumerate() {
        assert_eq!(c.field(update, "axes").unwrap(), parse(axes).unwrap());
        let indices = &c.node(update).unwrap().ops[1..];
        assert_eq!(indices.len(), 3, "one index per axis");
        let own = c.node(indices[0]).unwrap();
        assert_eq!(
            c.field(indices[0], "literal").unwrap(),
            Val::Int(entry as i128)
        );
        assert!(own.shape.is_empty());
    }
}
