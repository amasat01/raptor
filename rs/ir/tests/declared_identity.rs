//! A declared slot names the plane the body binds under its (role, name). Reference: a plane's type is its payload
//! followed by its leading components, one per dimension beyond the payload, taken from its leading axes; the axes after
//! those (samples, keys) are not part of the type. So a plane bound with the element type `()` and the axes (row=71, col=71)
//! is named by a declaration of (71, 71) or (71,); any other type is a second meaning of one key and stays refused.
use raptor_ir::canon::declared_slots;
use raptor_ir::record::{Ctx, Fault};

/// What a walk states: the text of each of its fields, and its digest.
type Stated = (Vec<(&'static str, String)>, String);

/// The walk of one sum into the plane `out` (element type `()`, axes `axes`, one index read per axis) over the declared
/// slots `declared`: what it states, or the refusal.
fn walk(axes: &str, declared: &str) -> Result<Stated, Fault> {
    let mut c = Ctx::new().unwrap();
    let read = |c: &mut Ctx, name: &str, dtype: &str| {
        let fields = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))");
        c.make("Leaf", dtype, &[], None, &[], &fields).unwrap()
    };
    let mut operands = vec![read(&mut c, "x", "f64")];
    let mut indices = String::new();
    for axis in 1..=axes.matches("('").count() {
        operands.push(read(&mut c, &format!("i{axis}"), "i32"));
        indices.push_str(&format!("#{axis}, "));
    }
    let params = format!("(('name', 'out'), ('value', #0), ('indices', ({indices})), ('op', 'add'), ('summation', 'plain'), ('axes', {axes}))");
    let sink = c.new_node("Update", &params, &operands).unwrap();
    let w = c.canonical(&[sink], &declared_slots(Some(declared))?, None, &[])?;
    Ok((c.walks[w].fields.clone(), c.walks[w].digest.clone()))
}

/// The declared slot `out` of the element type `dtype` and the shape `shape`, stating the axes `axes` when not empty.
fn slot(dtype: &str, shape: &str, axes: &str) -> String {
    let axes = if axes.is_empty() {
        String::new()
    } else {
        format!(", axes={axes}")
    };
    format!("(IndexWidth(bits=32), Slot(role='plane_out', name='out', ttype=TensorType(shape={shape}, dtype='{dtype}', tag=None{axes})),)")
}

/// Whether the walk of `out` with the axes `axes` refuses the declaration `declared` with the words of a typed slot.
fn refused_as_typed_otherwise(axes: &str, declared: &str) -> bool {
    match walk(axes, declared) {
        Err(Fault::Refused(why)) => {
            why.starts_with("declared slot (role='plane_out', name='out') is typed")
                && why.contains("but the body binds it as")
        }
        _ => false,
    }
}

#[test]
fn a_declaration_of_the_whole_plane_names_the_plane_bound_with_axes_and_leaves_its_text_and_digest()
{
    let axes = "(('row', 71), ('col', 71))";
    let undeclared = walk(axes, "(IndexWidth(bits=32),)").unwrap();
    let declared = walk(axes, &slot("f64", "(71, 71)", "")).unwrap();
    assert_eq!(declared, undeclared);
}

#[test]
fn a_declaration_of_the_leading_axes_names_the_plane_whatever_follows_them_and_leaves_its_text_and_digest(
) {
    for (shape, axes) in [
        (
            "(3,)",
            "(('component', 3), ('channel', None), ('input', 4))",
        ),
        ("(24, 24)", "(('row', 24), ('col', 24), ('key', None))"),
        ("(4100,)", "(('component', 4100), ('key', None))"),
        ("(71,)", "(('row', 71), ('col', 5))"),
    ] {
        let undeclared = walk(axes, "(IndexWidth(bits=32),)").unwrap();
        let declared = walk(axes, &slot("f64", shape, ""));
        assert!(
            declared.as_ref().is_ok_and(|d| *d == undeclared),
            "{shape} against {axes}"
        );
    }
}

#[test]
fn a_declaration_with_a_wrong_extent_a_wrong_order_or_more_than_the_axes_stays_refused() {
    let axes = "(('row', 71), ('col', 5))";
    assert!(walk(axes, &slot("f64", "(71, 5)", "")).is_ok());
    for shape in [
        "(71, 6)",
        "(5, 71)",
        "(5,)",
        "(72,)",
        "(71, 5, 1)",
        "(1, 71, 5)",
        "()",
    ] {
        assert!(
            refused_as_typed_otherwise(axes, &slot("f64", shape, "")),
            "{shape}"
        );
    }
}

#[test]
fn a_whole_declaration_that_states_axes_or_another_element_type_stays_refused() {
    let axes = "(('row', 71), ('col', 71))";
    assert!(refused_as_typed_otherwise(
        axes,
        &slot("f64", "(71, 71)", axes)
    ));
    assert!(refused_as_typed_otherwise(
        axes,
        &slot("f32", "(71, 71)", "")
    ));
}

#[test]
fn a_declaration_reaching_a_runtime_axis_stays_refused() {
    let axes = "(('row', None), ('col', 71))";
    for shape in ["(71, 71)", "(71,)"] {
        assert!(
            refused_as_typed_otherwise(axes, &slot("f64", shape, "")),
            "{shape}"
        );
    }
    let trailing_runtime = "(('row', 24), ('key', None))";
    assert!(refused_as_typed_otherwise(
        trailing_runtime,
        &slot("f64", "(24, 24)", "")
    ));
}
