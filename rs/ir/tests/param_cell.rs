//! The parameter-cell read: how `param_cell` lays out its two forms and which reads `is_param_cell` accepts.
//! Reference: the doc comments of `param_cell` (cell 0 of a one-cell `lookup` plane, or the cell the sample's own `param_cell`
//! plane names) and of `is_param_cell` (an `At` whose index is a role constant labelled `param_cell`), spelled out in the tables.
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;

/// A plane leaf of the given kind and role, typed `f64` of shape `shape` unless it is an index.
fn plane(c: &mut Ctx, (kind, role): (&str, &str), name: &str, dtype: &str, shape: &str) -> u32 {
    let fields = format!(
        "(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'), ('ttype', TensorType(shape={shape}, dtype='{dtype}', tag=None)))"
    );
    c.new_node("Leaf", &fields, &[]).unwrap()
}

/// The read of `plane` at `indices`, with the edge rule the cell reads state.
fn read(c: &mut Ctx, plane: u32, indices: &[u32]) -> u32 {
    let refs: String = (1..=indices.len()).map(|i| format!("#{i}, ")).collect();
    let params = format!(
        "(('plane', #0), ('indices', ({refs})), ('edge', 'unchecked'), ('ttype', TensorType(shape=(), dtype='f64', tag=None)))"
    );
    let mut ops = vec![plane];
    ops.extend_from_slice(indices);
    c.new_node("At", &params, &ops).unwrap()
}

/// A role constant of value `value` and label `label`, typed as an integer index.
fn role_const(c: &mut Ctx, value: i64, label: &str) -> u32 {
    let params = format!(
        "(('value', {value}), ('label', '{label}'), ('ttype', TensorType(shape=(), dtype='i32', tag=None)))"
    );
    c.new_node("RoleConst", &params, &[]).unwrap()
}

/// What the table says of a leaf: (class, kind, role, name).
fn leaf_of(c: &Ctx, h: u32) -> (String, String, String, String) {
    let text = |f: &str| match c.field(h, f).unwrap() {
        Val::Str(s) => s,
        v => panic!("{f} is {v:?}"),
    };
    let class = c.table.classes[c.node(h).unwrap().class].name.clone();
    (class, text("kind"), text("role"), text("name"))
}

fn strings(row: (&str, &str, &str, &str)) -> (String, String, String, String) {
    let (a, b, c, d) = row;
    (a.into(), b.into(), c.into(), d.into())
}

#[test]
fn the_one_cell_form_reads_cell_zero_of_a_lookup_plane_through_a_labelled_role_constant() {
    let mut c = Ctx::new().unwrap();
    let node = c
        .param_cell("gain", "f64", &[3], Some("unit"), false)
        .unwrap();
    let at = c.node(node).unwrap();
    assert_eq!(
        (&at.dtype[..], &at.shape[..], at.tag.as_deref()),
        ("f64", &[3][..], Some("unit"))
    );
    assert_eq!(at.ops.len(), 2);
    assert_eq!(
        leaf_of(&c, at.ops[0]),
        strings(("Leaf", "table_read", "lookup", "gain"))
    );
    let index = at.ops[1];
    assert_eq!(
        c.table.classes[c.node(index).unwrap().class].name,
        "RoleConst"
    );
    assert_eq!(c.field(index, "literal").unwrap(), Val::Int(0));
    assert_eq!(
        c.field(index, "label").unwrap(),
        Val::Str("param_cell".into())
    );
    assert_eq!(c.field(node, "edge").unwrap(), Val::Str("unchecked".into()));
}

#[test]
fn the_per_cell_form_reads_the_cell_the_samples_own_param_cell_plane_names() {
    let mut c = Ctx::new().unwrap();
    let node = c.param_cell("gain", "f32", &[], None, true).unwrap();
    let at = c.node(node).unwrap();
    assert_eq!(
        (&at.dtype[..], at.shape.len(), at.tag.as_deref()),
        ("f32", 0, None)
    );
    assert_eq!(
        leaf_of(&c, at.ops[0]),
        strings(("Leaf", "table_read", "lookup", "gain"))
    );
    assert_eq!(
        leaf_of(&c, at.ops[1]),
        strings(("Leaf", "vocab_read", "plane_in", "param_cell"))
    );
    assert_eq!(c.node(at.ops[1]).unwrap().dtype, "i32");
}

#[test]
fn the_question_is_true_only_for_a_read_at_a_role_constant_labelled_param_cell() {
    let mut c = Ctx::new().unwrap();
    let lookup = plane(&mut c, ("table_read", "lookup"), "g", "f64", "(4,)");
    let sample_index = plane(&mut c, ("vocab_read", "plane_in"), "i", "i32", "()");
    let (labelled, other_label) = (
        role_const(&mut c, 0, "param_cell"),
        role_const(&mut c, 0, "slot"),
    );
    let literal = c
        .make("Const", "i32", &[], None, &[], "(('literal', 0),)")
        .unwrap();
    let one_cell = c.param_cell("gain", "f64", &[], None, false).unwrap();
    let per_cell = c.param_cell("gain", "f64", &[], None, true).unwrap();
    let at = |c: &mut Ctx, i: u32| read(c, lookup, &[i]);
    let table = [
        ("a one-cell read built by param_cell", one_cell, true),
        (
            "a read at a role constant labelled param_cell",
            at(&mut c, labelled),
            true,
        ),
        (
            "a read at a role constant of another label",
            at(&mut c, other_label),
            false,
        ),
        ("a read at a plain constant", at(&mut c, literal), false),
        (
            "a read through an index leaf",
            at(&mut c, sample_index),
            false,
        ),
        (
            "a per-cell read, whose cell the sample names",
            per_cell,
            false,
        ),
        ("a plane leaf", lookup, false),
        ("a role constant", labelled, false),
    ];
    for (what, node, want) in table {
        assert_eq!(c.is_param_cell(node).unwrap(), want, "{what}");
    }
}
