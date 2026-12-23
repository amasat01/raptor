//! The team stages of a block sum: a factor that is a bare read of an input plane is read in place, with no copy of it in scratch;
//! over an active set the factor scratch starts at zero every run, so a row no listed sample wrote adds zero.
use raptor_ir::record::Ctx;
use raptor_wings::blocks::LinalgForm;
use raptor_wings::blockteam::{block_spec, blocks};
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::team::{Plane, TeamLimits};

/// A stored block sum of a scalar read of the plane `x` whose role is `role` and whose value has the given shape.
fn blocks_of(role: &str, shape: &[i64]) -> Vec<(&'static str, u32)> {
    let mut c = Ctx::new().unwrap();
    assert_eq!(unsafe { rw_declare_kinds(&mut c) }, 0);
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', '{role}'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    let payload = c.make("Leaf", "f64", shape, None, &[], &fields).unwrap();
    let key = fields.replace("'x'", "'k'");
    let key = c.make("Leaf", "i32", &[], None, &[], &key).unwrap();
    let count = c
        .make("Const", "i32", &[], None, &[], "(('literal', 4),)")
        .unwrap();
    let block = c
        .make(
            "BlockSum",
            "f64",
            shape,
            None,
            &[payload, key, count],
            "(('contract', 'ordered'), ('kept', ()))",
        )
        .unwrap();
    let write = c
        .make(
            "BlockSumWrite",
            "f64",
            &[],
            None,
            &[block],
            "(('kind', 'update'), ('name', 's'), ('role', 'plane_out'), ('op', 'add'), ('summation', 'plain'), ('order', 'any'), ('reduced', None), ('axes', ()))",
        )
        .unwrap();
    let found = blocks(&c, &[write], &[block], true, false).unwrap();
    assert_eq!(found.len(), 1);
    found[0].in_place.clone()
}

#[test]
fn a_block_sum_of_a_bare_scalar_read_of_an_input_plane_has_no_copy_stage() {
    let held = blocks_of("plane_in", &[]);
    assert_eq!(held.iter().map(|h| h.0).collect::<Vec<_>>(), ["u"]);
}

#[test]
fn a_block_sum_of_a_vector_read_keeps_its_copy_stage() {
    assert!(blocks_of("plane_in", &[3]).is_empty());
}

/// The scratch planes of the team stages of a stored block sum of `x * y` (a vector of 3 times a scalar, so the factors `u` and
/// `v` are copied into scratch), for a launch over an active set or not.
fn factor_planes(active_set: bool) -> Vec<Plane> {
    let mut c = Ctx::new().unwrap();
    assert_eq!(unsafe { rw_declare_kinds(&mut c) }, 0);
    let read = |c: &mut Ctx, name: &str, dtype: &str, shape: &[i64]| {
        let fields = format!(
            "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
        );
        c.make("Leaf", dtype, shape, None, &[], &fields).unwrap()
    };
    let (x, y, key) = (
        read(&mut c, "x", "f64", &[3]),
        read(&mut c, "y", "f64", &[]),
        read(&mut c, "k", "i32", &[]),
    );
    let payload = c
        .make(
            "Op",
            "f64",
            &[3],
            None,
            &[x, y],
            "(('kind', 'mul'), ('literal', None))",
        )
        .unwrap();
    let count = c
        .make("Const", "i32", &[], None, &[], "(('literal', 4),)")
        .unwrap();
    let block = c
        .make(
            "BlockSum",
            "f64",
            &[3],
            None,
            &[payload, key, count],
            "(('contract', 'ordered'), ('kept', ()))",
        )
        .unwrap();
    let write = c
        .make(
            "BlockSumWrite",
            "f64",
            &[],
            None,
            &[block],
            "(('kind', 'update'), ('name', 's'), ('role', 'plane_out'), ('op', 'add'), ('summation', 'plain'), ('order', 'any'), ('reduced', None), ('axes', ()))",
        )
        .unwrap();
    let found = blocks(&c, &[write], &[block], false, active_set).unwrap();
    let limits = TeamLimits {
        form: LinalgForm::Auto,
        max_dim: 32,
        team_max_dim: 4096,
        copy_threads: 256,
        team_threads: 128,
        team_threads_large: 256,
        forced: 0,
        warp_threads: None,
        warp_eigh: vec![],
    };
    block_spec(&c, &found[0], &limits)
        .unwrap()
        .into_iter()
        .flat_map(|spec| spec.planes)
        .collect()
}

#[test]
fn over_an_active_set_the_factor_planes_start_at_zero_and_nothing_else_changes() {
    let mapped = factor_planes(true);
    let unmapped = factor_planes(false);
    let factor = |p: &Plane| p.name.ends_with("_u") || p.name.ends_with("_v");
    assert_eq!(mapped.iter().filter(|p| factor(p)).count(), 2);
    for (m, u) in mapped.iter().zip(&unmapped) {
        assert_eq!(
            m.fill,
            if factor(m) { Some(0) } else { u.fill },
            "{}",
            m.name
        );
        assert_eq!(
            Plane {
                fill: u.fill,
                ..m.clone()
            },
            *u
        );
    }
    assert_eq!(mapped.len(), unmapped.len());
}

#[test]
fn without_an_active_set_the_factor_planes_promise_no_fill() {
    let unmapped = factor_planes(false);
    assert!(unmapped.iter().all(|p| p.fill.is_none()), "{unmapped:?}");
}
