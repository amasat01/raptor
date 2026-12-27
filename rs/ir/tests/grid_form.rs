//! The matrices the derivative rules build by index (`phi`, `eye`, `diag`, `tril`, `gaps`): built once over the two indices, a
//! fixed number of nodes whatever the order m, each entry the same scalar op on the same operands as the entry built alone.
//! Oracle: each def's entry written by hand from its manifest body (the old element-by-element instantiation), against the
//! built nodes evaluated by the small evaluator below (IEEE f64, one op per node, as the writer spells them).
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use std::collections::{HashMap, HashSet};

/// The order the rows are run at: above the build's fold threshold.
const M: usize = 33;

/// A per-sample input of `shape` reals, of the type tag `tag` when given.
fn tagged(c: &mut Ctx, name: &str, shape: &[i64], tag: Option<&str>) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", shape, tag, &[], &fields).unwrap()
}

/// A per-sample input of `shape` reals.
fn input(c: &mut Ctx, name: &str, shape: &[i64]) -> u32 {
    tagged(c, name, shape, None)
}

/// The nodes the def `name` builds at order `m`, its matrix operand tagged `tag`.
fn count_at(name: &str, m: i64, tag: Option<&str>) -> usize {
    let mut c = Ctx::new().unwrap();
    let f = tagged(&mut c, "f", &[m, m], tag);
    let v = input(&mut c, "v", &[m]);
    let root = match name {
        "diag" => def(&mut c, name, &[("f", f), ("vector", v)]),
        "tril" => def(&mut c, name, &[("f", f), ("m", f)]),
        _ => def(&mut c, name, &[("f", f)]),
    };
    nodes_under(&c, root).len()
}

/// Asserts the def builds the same few nodes at m = 33 and m = 48: its count does not grow with m.
fn fixed_count(name: &str, tag: Option<&str>) {
    let (at33, at48) = (count_at(name, 33, tag), count_at(name, 48, tag));
    assert_eq!(
        at33, at48,
        "{name}: {at33} nodes at m = 33, {at48} at m = 48"
    );
    assert!(at33 < 33, "{name}: {at33} nodes at m = 33");
}

/// The node the def `name` builds over the bound nodes.
fn def(c: &mut Ctx, name: &str, bound: &[(&str, u32)]) -> u32 {
    let bound: Vec<(String, u32)> = bound.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    c.rule_factor("defs", name, &bound, &[]).unwrap()[0]
}

/// The distinct nodes under `root`.
fn nodes_under(c: &Ctx, root: u32) -> HashSet<u32> {
    let (mut seen, mut stack) = (HashSet::new(), vec![root]);
    while let Some(n) = stack.pop() {
        if seen.insert(n) {
            stack.extend(c.nodes[n as usize].ops.iter().copied());
        }
    }
    seen
}

/// The values of a node, row-major, f64 (a truth value is 1 or 0).
type Values = Vec<f64>;

/// The op kind of a node, when it is an op.
fn kind(c: &Ctx, n: u32) -> Option<String> {
    c.str_field(n, "kind").ok()
}

/// The values of `n`, the nodes in `given` taking the values given (inputs, and an eigh result standing for the eigenvalues).
fn eval(c: &Ctx, n: u32, given: &HashMap<u32, Values>, memo: &mut HashMap<u32, Values>) -> Values {
    if let Some(v) = given.get(&n).or(memo.get(&n)) {
        return v.clone();
    }
    let node = &c.nodes[n as usize];
    let ops: Vec<Values> = node.ops.iter().map(|&o| eval(c, o, given, memo)).collect();
    let class = c.table.classes[node.class].name.clone();
    let numel: usize = node.shape.iter().product::<i64>() as usize;
    let at = |v: &Values, k: usize| if v.len() == 1 { v[0] } else { v[k] };
    let out: Values = match (class.as_str(), kind(c, n).as_deref()) {
        ("Const", _) => vec![match c.field(n, "literal").unwrap() {
            Val::Float(x) => x,
            Val::Bool(b) => f64::from(u8::from(b)),
            Val::Int(i) => i as f64,
            other => panic!("a constant of {other:?}"),
        }],
        ("Select", _) => (0..numel)
            .map(|k| {
                if at(&ops[0], k) != 0.0 {
                    at(&ops[1], k)
                } else {
                    at(&ops[2], k)
                }
            })
            .collect(),
        (_, Some("splat")) => vec![ops[0][0]; numel],
        (_, Some("vec")) => ops.iter().map(|v| v[0]).collect(),
        (_, Some("outer")) => {
            let (a, b) = (&ops[0], &ops[1]);
            a.iter()
                .flat_map(|x| b.iter().map(move |y| x * y))
                .collect()
        }
        (_, Some("transpose")) => (0..numel).map(|k| ops[0][(k % M) * M + k / M]).collect(),
        (_, Some(op @ ("add" | "sub" | "mul" | "div"))) => (0..numel)
            .map(|k| {
                let (x, y) = (at(&ops[0], k), at(&ops[1], k));
                match op {
                    "add" => x + y,
                    "sub" => x - y,
                    "mul" => x * y,
                    _ => x / y,
                }
            })
            .collect(),
        other => panic!("the evaluator has no rule for {other:?}"),
    };
    memo.insert(n, out.clone());
    out
}

/// Asserts each entry of the built matrix equals the hand-written entry bit for bit.
fn bit_equal(
    c: &Ctx,
    root: u32,
    given: &HashMap<u32, Values>,
    entry: impl Fn(usize, usize) -> f64,
    name: &str,
) {
    let got = eval(c, root, given, &mut HashMap::new());
    assert_eq!(got.len(), M * M, "{name}");
    for i in 0..M {
        for j in 0..M {
            assert_eq!(
                got[i * M + j].to_bits(),
                entry(i, j).to_bits(),
                "{name} at ({i}, {j})"
            );
        }
    }
}

/// Distinct values for an input of `count` entries.
fn ramp(count: usize, scale: f64) -> Values {
    (0..count).map(|k| (k as f64 + 0.25) * scale).collect()
}

/// Oracle: the manifest bodies of eye, phi, diag and tril written per entry by hand. Each is a fixed number of nodes at m = 33
/// (the element form made m^2 + 1 or more) and each entry is the element form's, bit for bit.
#[test]
fn eye_phi_diag_and_tril_are_a_few_nodes_each_entry_the_element_forms() {
    let mut c = Ctx::new().unwrap();
    let f = input(&mut c, "f", &[M as i64, M as i64]);
    let v = input(&mut c, "v", &[M as i64]);
    let (vv, fv) = (ramp(M, 0.5), ramp(M * M, 0.125));
    let given = HashMap::from([(v, vv.clone()), (f, fv.clone())]);
    let eye = def(&mut c, "eye", &[("f", f)]);
    let phi = def(&mut c, "phi", &[("f", f)]);
    let diag = def(&mut c, "diag", &[("f", f), ("vector", v)]);
    let tril = def(&mut c, "tril", &[("f", f), ("m", f)]);
    for name in ["eye", "phi", "diag", "tril"] {
        fixed_count(name, None);
    }
    bit_equal(
        &c,
        eye,
        &given,
        |i, j| if i == j { 1.0 } else { 0.0 },
        "eye",
    );
    bit_equal(
        &c,
        phi,
        &given,
        |i, j| {
            if i > j {
                1.0
            } else if i == j {
                0.5
            } else {
                0.0
            }
        },
        "phi",
    );
    bit_equal(
        &c,
        diag,
        &given,
        |i, j| if i == j { vv[i] } else { 0.0 },
        "diag",
    );
    bit_equal(
        &c,
        tril,
        &given,
        |i, j| if j <= i { fv[i * M + j] } else { 0.0 },
        "tril",
    );
}

/// Oracle: the manifest body of gaps written per entry by hand: 0 on the diagonal, 1 / (w_j - w_i) off it. A fixed number of
/// nodes at m = 33, each entry the element form's bit for bit, and no division of the built form has a zero denominator at any
/// entry, taken or not, so no derivative through it multiplies a zero cotangent by an infinite 1 / d^2.
#[test]
fn gaps_is_a_few_nodes_its_entries_the_element_forms_and_it_never_divides_by_zero() {
    let mut c = Ctx::new().unwrap();
    let f = tagged(&mut c, "f", &[M as i64, M as i64], Some("eigh_factor"));
    let gaps = def(&mut c, "gaps", &[("f", f)]);
    let under = nodes_under(&c, gaps);
    fixed_count("gaps", Some("eigh_factor"));
    let eigenvalues = *under
        .iter()
        .find(|&&n| kind(&c, n).as_deref() == Some("eigh_w"))
        .unwrap();
    let w = ramp(M, 0.75);
    let given = HashMap::from([(eigenvalues, w.clone())]);
    bit_equal(
        &c,
        gaps,
        &given,
        |i, j| if i == j { 0.0 } else { 1.0 / (w[j] - w[i]) },
        "gaps",
    );
    let mut memo = HashMap::new();
    for &n in &under {
        if kind(&c, n).as_deref() == Some("div") {
            let denominator = eval(&c, c.nodes[n as usize].ops[1], &given, &mut memo);
            assert!(
                denominator
                    .iter()
                    .all(|&d| d != 0.0 && (1.0 / (d * d)).is_finite()),
                "a division by zero in gaps"
            );
        }
    }
}
