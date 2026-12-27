//! A value the plan writes at its reader's index takes no plane: an elementwise value, an outer product of two vectors, a
//! transpose and a splat are each one scalar expression of their operands at the reader's index, so only a value that needs
//! memory is held. Oracle: the rule of the held plan's classes (written at the reader), worked by hand on the reverse and
//! tangent stages of the factorisations at n = 33 whose text the old build wrote as one fused expression.
use raptor_door::decl::rx_ctx_new;
use raptor_ir::record::Ctx;
use raptor_ir::value::Val;
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::held::{held_plan, HeldPlane, HeldUnit};

/// The order of the matrices.
const N: i64 = 33;

fn fresh() -> &'static mut Ctx {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    assert_eq!(unsafe { rw_declare_kinds(c) }, 0);
    unsafe { &mut *c }
}

/// A per-sample input plane of `shape` reals.
fn input(c: &mut Ctx, name: &str, shape: &[i64]) -> u32 {
    let fields = format!(
        "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', 0), ('sorted', False))"
    );
    c.make("Leaf", "f64", shape, None, &[], &fields).unwrap()
}

/// The op `kind` over the operands, its type inferred.
fn op(c: &mut Ctx, kind: &str, operands: &[u32]) -> u32 {
    c.make_op(kind, operands, &Val::None).unwrap()
}

/// The real constant `value`.
fn real(c: &mut Ctx, value: f64) -> u32 {
    c.make(
        "Const",
        "f64",
        &[],
        None,
        &[],
        &format!("(('literal', {value:?}),)"),
    )
    .unwrap()
}

/// `value` times the constant `by`.
fn scaled(c: &mut Ctx, value: u32, by: f64) -> u32 {
    let k = real(c, by);
    op(c, "mul", &[value, k])
}

/// A store of the whole value into the mutable `name`.
fn assign(c: &mut Ctx, name: &str, value: u32) -> u32 {
    let shape = c.nodes[value as usize].shape.clone();
    let fields = format!("(('kind', 'assign'), ('name', '{name}'), ('role', 'mutable'))");
    c.make("Assign", "f64", &shape, None, &[value], &fields)
        .unwrap()
}

/// `value` stored into the sample's slice of the team plane `tm0_x1`.
fn team_store(c: &mut Ctx, value: u32) -> u32 {
    let index = c.make("SampleIndex", "i64", &[], None, &[], "()").unwrap();
    let fields = "(('kind', 'update'), ('role', 'plane_out'), ('name', 'tm0_x1'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))";
    c.make("TeamStore", "f64", &[], None, &[value, index], fields)
        .unwrap()
}

/// The planes of the sinks' held plan.
fn planes(c: &mut Ctx, sinks: &[u32]) -> Vec<HeldPlane> {
    held_plan(c, sinks, HeldUnit::Sample, &[]).unwrap().1
}

/// The two vectors of the adjoint of a solve.
fn vectors(c: &mut Ctx) -> (u32, u32) {
    (input(c, "la0", &[N]), input(c, "la1", &[N]))
}

/// Oracle: the old text of chol(x)'s third reverse stage, `t5 = outer(la0, la1); bar_A = ((t5 + t5^T) * 0.5) * -1`: the outer
/// product is read twice, by the sum and by the transpose, and is one product of two vector entries, so each reader computes
/// it at its own index (the transpose at the swapped one); the sum and its two scalings are written by the store's loop.
/// Nothing is held (today: the outer product and its transpose, two planes of 1089).
#[test]
fn the_reverse_stage_of_a_cholesky_solve_holds_nothing() {
    let c = fresh();
    let (la0, la1) = vectors(c);
    let t5 = op(c, "outer", &[la0, la1]);
    let t = op(c, "transpose", &[t5]);
    let sum = op(c, "add", &[t5, t]);
    let half = scaled(c, sum, 0.5);
    let bar = scaled(c, half, -1.0);
    let sink = assign(c, "bar_A", bar);
    assert_eq!(planes(c, &[sink]), vec![]);
}

/// Oracle: the old text of lu(x)'s third reverse stage, `bar_A = outer(la0, la1) * -1`: one expression at the store's index.
/// Nothing is held (today: the outer product, one plane).
#[test]
fn the_reverse_stage_of_an_lu_solve_holds_nothing() {
    let c = fresh();
    let (la0, la1) = vectors(c);
    let outer = op(c, "outer", &[la0, la1]);
    let bar = scaled(c, outer, -1.0);
    let sink = assign(c, "bar_A", bar);
    assert_eq!(planes(c, &[sink]), vec![]);
}

/// Oracle: chol(L)'s stages: a team store reads its value at the sample's slice index, so a transpose stored there is the
/// operand at the swapped index, and `(dot_A + dot_A^T) * 0.5` is one expression of `dot_A`'s two entries; a splat of 0.0, the
/// other arm of a select, is the literal at every index. Nothing is held (today: the transposes, the symmetrised value and the
/// splat, one plane each).
#[test]
fn the_stages_of_a_cholesky_factor_hold_nothing_a_team_store_or_a_select_reads_by_element() {
    let c = fresh();
    let la0 = input(c, "la0", &[N, N]);
    let copied = op(c, "transpose", &[la0]);
    let sink = team_store(c, copied);
    assert_eq!(planes(c, &[sink]), vec![], "a transpose");
    let c = fresh();
    let dot = input(c, "dot_A", &[N, N]);
    let t = op(c, "transpose", &[dot]);
    let sum = op(c, "add", &[dot, t]);
    let half = scaled(c, sum, 0.5);
    let sink = team_store(c, half);
    assert_eq!(planes(c, &[sink]), vec![], "a symmetrised value");
    let c = fresh();
    let x = input(c, "x", &[N, N]);
    let zero = real(c, 0.0);
    let zeros = c
        .make(
            "Op",
            "f64",
            &[N, N],
            None,
            &[zero],
            "(('kind', 'splat'), ('literal', None))",
        )
        .unwrap();
    let positive = op(c, "gt", &[x, zeros]);
    let chosen = c
        .make("Select", "f64", &[N, N], None, &[positive, x, zeros], "()")
        .unwrap();
    let sink = assign(c, "y", chosen);
    assert_eq!(planes(c, &[sink]), vec![], "a splat");
}

/// Oracle: chol_from(x)'s tangent stage, `matMat(out, b, rt::transposed(la0))` in the old text: a transpose a product reads is
/// that product's view of its operand, which lies in memory, so it takes no plane; the product, stored into a plane that is not
/// scratch, is held as before (one plane, today two).
#[test]
fn a_transpose_a_product_reads_is_its_view_and_only_the_product_is_held() {
    let c = fresh();
    let (b, la0) = (input(c, "b", &[N, N]), input(c, "la0", &[N, N]));
    let t = op(c, "transpose", &[la0]);
    let product = op(c, "mm", &[b, t]);
    let sink = assign(c, "y", product);
    let found = planes(c, &[sink]);
    assert_eq!(found.len(), 1, "{found:?}");
}

/// Oracle: the limits of the rule, by hand at n = 33. An elementwise value of values in memory, read by two elementwise
/// readers, costs one operation per element at each, no more than reading it from a plane: written at both, nothing held.
/// One whose operand is itself written at its reader would be computed again with that operand at each reader: held, one
/// plane. A value a product reads is read whole: held, beside the product's own plane. A transpose a product reads is a
/// view, so its operand, written at no index the product reads, is held beside the product's plane.
#[test]
fn a_value_is_written_at_its_readers_only_while_that_costs_no_more_than_its_plane() {
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let sum = op(c, "add", &[a, b]);
    let (p, q) = (op(c, "mul", &[sum, a]), op(c, "sub", &[sum, b]));
    let sinks = [assign(c, "p", p), assign(c, "q", q)];
    assert_eq!(planes(c, &sinks), vec![], "read twice, of values in memory");
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let inner = op(c, "add", &[a, b]);
    let sum = op(c, "mul", &[inner, a]);
    let (p, q) = (op(c, "mul", &[sum, a]), op(c, "sub", &[sum, b]));
    let sinks = [assign(c, "p", p), assign(c, "q", q)];
    assert_eq!(
        planes(c, &sinks).len(),
        1,
        "read twice, of a value written at its reader"
    );
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let sum = op(c, "add", &[a, b]);
    let product = op(c, "mm", &[sum, a]);
    let product_read = op(c, "add", &[product, b]);
    let sink = assign(c, "y", product_read);
    assert_eq!(planes(c, &[sink]).len(), 2, "read by a product");
    let c = fresh();
    let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
    let sum = op(c, "add", &[a, b]);
    let t = op(c, "transpose", &[sum]);
    let product = op(c, "mm", &[b, t]);
    let product_read = op(c, "add", &[product, a]);
    let sink = assign(c, "y", product_read);
    assert_eq!(planes(c, &[sink]).len(), 2, "viewed by a product");
}

/// A leaf of the plane `name` the stage reads and may store into, `N x N` reals.
fn plane_read(c: &mut Ctx, name: &str, role: &str) -> u32 {
    let fields = format!("(('kind', 'table_read'), ('role', '{role}'), ('name', '{name}'))");
    c.make("Leaf", "f64", &[N, N], None, &[], &fields).unwrap()
}

/// A store of `value` into the plane `name` by the update kind `how`: an assign, a store update or a team store.
fn stored(c: &mut Ctx, how: &str, name: &str, value: u32) -> u32 {
    match how {
        "assign" => assign(c, name, value),
        "update" => {
            let fields = format!("(('kind', 'update'), ('name', '{name}'), ('role', 'plane_out'), ('op', 'store'), ('order', 'any'), ('reduced', None))");
            c.make("Update", "f64", &[N, N], None, &[value], &fields)
                .unwrap()
        }
        _ => {
            let index = c.make("SampleIndex", "i64", &[], None, &[], "()").unwrap();
            let fields = format!("(('kind', 'update'), ('role', 'plane_out'), ('name', '{name}'), ('op', 'store'), ('conflict', 'unique'), ('summation', 'auto'), ('order', 'any'), ('returns_old', False), ('reduced', None), ('edge', 'unchecked'), ('axes', ()))");
            c.make("TeamStore", "f64", &[], None, &[value, index], &fields)
                .unwrap()
        }
    }
}

/// Oracle: the walk's order by hand. `v = x + y` is read by `v * y`, stored first, and by `v - y`, stored after a store into
/// `x`'s plane: computed again at the second reader it would read the new `x`, so it is held, one plane, for each kind of
/// store (an assign, a store update, a team store).
#[test]
fn a_value_whose_operand_s_plane_is_stored_between_its_readers_is_held() {
    for how in ["assign", "update", "team"] {
        let c = fresh();
        let (x, y) = (plane_read(c, "x", "mutable"), input(c, "y", &[N, N]));
        let w = input(c, "w", &[N, N]);
        let v = op(c, "add", &[x, y]);
        let first = op(c, "mul", &[v, y]);
        let second = op(c, "sub", &[v, y]);
        let sinks = [
            assign(c, "z1", first),
            stored(c, how, "x", w),
            assign(c, "z2", second),
        ];
        let found = planes(c, &sinks);
        assert_eq!(found.len(), 1, "{how}: {found:?}");
    }
}

/// Oracle: the walk's order by hand for a view: the transpose of `x`, read first by an elementwise sum and then by a product
/// after a store into `x`'s plane, would show the product the new `x`: the transpose is held, beside the product's plane.
#[test]
fn a_transpose_whose_operand_s_plane_is_stored_before_its_product_is_held() {
    let c = fresh();
    let (x, b, w) = (
        plane_read(c, "x", "mutable"),
        input(c, "b", &[N, N]),
        input(c, "w", &[N, N]),
    );
    let t = op(c, "transpose", &[x]);
    let sum = op(c, "add", &[t, b]);
    let product = op(c, "mm", &[b, t]);
    let sinks = [
        assign(c, "s", sum),
        assign(c, "x", w),
        assign(c, "y", product),
    ];
    let found = planes(c, &sinks);
    assert_eq!(found.len(), 2, "{found:?}");
}

/// Oracle: the cost of computing again: a value read by two readers is computed at each only when it is one of the core's
/// kinds worth computing again (`RECOMPUTED_AT_READERS`); an exponential and a quotient read twice are held, one plane each,
/// and with one reader each is written at it.
#[test]
fn a_transcendental_or_a_quotient_read_twice_is_held_and_read_once_is_not() {
    for (kind, twice) in [("exp", 1), ("div", 1), ("add", 0)] {
        for readers in [1, 2] {
            let c = fresh();
            let (a, b) = (input(c, "a", &[N, N]), input(c, "b", &[N, N]));
            let v = if kind == "exp" {
                op(c, "exp", &[a])
            } else {
                op(c, kind, &[a, b])
            };
            let sinks: Vec<u32> = (0..readers)
                .map(|k| {
                    let read = op(c, ["mul", "sub"][k], &[v, b]);
                    assign(c, &format!("y{k}"), read)
                })
                .collect();
            let want = if readers == 1 { 0 } else { twice };
            assert_eq!(planes(c, &sinks).len(), want, "{kind} read {readers} times");
        }
    }
}

/// Oracle: the writer's index forms are of rank two: a value of rank three of more elements than the thread keeps, read by
/// two readers, is held as before (one plane), while one stored once is written straight by its store.
#[test]
fn a_rank_three_value_read_twice_is_held() {
    for (readers, held) in [(1, 0), (2, 1)] {
        let c = fresh();
        let (a, b) = (input(c, "a", &[2, 5, 9]), input(c, "b", &[2, 5, 9]));
        let v = op(c, "add", &[a, b]);
        let sinks: Vec<u32> = (0..readers)
            .map(|k| assign(c, &format!("y{k}"), v))
            .collect();
        assert_eq!(planes(c, &sinks).len(), held, "read {readers} times");
    }
}

/// Oracle: R1 through values written at their readers: `A = A + A^T` stored back into `A`'s plane reads that plane, so it is
/// held and copied (one plane); `bar_A = -(o + o^T) / 2 + bar_A` stored into `bar_A` likewise holds the stored value, while the
/// outer product `o` of two vectors is computed at its two readers (one plane).
#[test]
fn a_value_stored_into_a_plane_its_expression_reads_is_held_through_values_written_at_readers() {
    let c = fresh();
    let a = plane_read(c, "A", "mutable");
    let t = op(c, "transpose", &[a]);
    let sum = op(c, "add", &[a, t]);
    let sink = assign(c, "A", sum);
    assert_eq!(planes(c, &[sink]).len(), 1, "A = A + A^T");
    let c = fresh();
    let (la0, la1) = vectors(c);
    let bar = plane_read(c, "bar_A", "mutable");
    let o = op(c, "outer", &[la0, la1]);
    let ot = op(c, "transpose", &[o]);
    let sum = op(c, "add", &[o, ot]);
    let negated = op(c, "neg", &[sum]);
    let two = real(c, 2.0);
    let halved = op(c, "div", &[negated, two]);
    let value = op(c, "add", &[halved, bar]);
    let sink = assign(c, "bar_A", value);
    assert_eq!(
        planes(c, &[sink]).len(),
        1,
        "bar_A = -(o + o^T) / 2 + bar_A"
    );
}

/// A leaf of the plane `name` as the unit reads it: an input, or the prior value of a mutable plane.
fn unit_leaf(c: &mut Ctx, name: &str, kind: &str, role: &str) -> u32 {
    let fields = format!("(('kind', '{kind}'), ('role', '{role}'), ('name', '{name}'))");
    c.make("Leaf", "f64", &[N, N], None, &[], &fields).unwrap()
}

/// Oracle: R1 of section 3.1 by hand: `B = 2 A` stored whole while another sink reads the prior `B` (before or after the
/// store in the walk) would overwrite `B` before that read if written in place: the value is held, one plane. With no other
/// read of `B` it is written straight, no plane.
#[test]
fn a_store_into_a_plane_another_reader_reads_at_its_prior_value_is_held() {
    for (other_reads_b, first, held) in [(true, true, 1), (true, false, 1), (false, true, 0)] {
        let c = fresh();
        let a = unit_leaf(c, "A", "table_read", "plane_in");
        let prior = unit_leaf(c, "B", "prior_read", "mutable");
        let v = scaled(c, a, 2.0);
        let read = if other_reads_b { prior } else { a };
        let other = op(c, "add", &[read, a]);
        let (store, elsewhere) = (assign(c, "B", v), assign(c, "C", other));
        let sinks = if first {
            [store, elsewhere]
        } else {
            [elsewhere, store]
        };
        let found = planes(c, &sinks);
        assert_eq!(
            found.len(),
            held,
            "other reads B: {other_reads_b}, store first: {first}: {found:?}"
        );
    }
}

/// Oracle: the walk's order by hand: a held value is made once, at its point, so a store into the plane it read may be written
/// straight after it. `d = 2 m` read by `y1 = d` and `y2 = d + k`, with `m = k + 1` stored between them: `d` is held (one
/// plane) and made ahead of the store, which nothing else reads ahead of, so the store is written straight: one plane.
#[test]
fn a_store_after_the_held_value_that_reads_the_plane_s_prior_value_is_written_straight() {
    let c = fresh();
    let (m, k) = (plane_read(c, "m", "mutable"), input(c, "k", &[N, N]));
    let doubled = scaled(c, m, 2.0);
    let one = real(c, 1.0);
    let next = op(c, "add", &[k, one]);
    let later = op(c, "add", &[doubled, k]);
    let sinks = [
        assign(c, "y1", doubled),
        assign(c, "m", next),
        assign(c, "y2", later),
    ];
    let found = planes(c, &sinks);
    assert_eq!(found.len(), 1, "{found:?}");
}

/// Oracle: the walk's order by hand: a reader of the prior `m` computed at its reader after the store would read the new `m`.
/// `u = 2 m` read only by `y2 = u + k`, after the store `m = k + 1`, is computed at `y2`: the store is held (one plane). Read
/// also by `y1 = u - k` ahead of the store, `u` is held ahead of it instead and the store is written straight (one plane).
#[test]
fn a_store_ahead_of_a_value_computed_at_its_reader_that_reads_the_plane_is_held() {
    for read_ahead in [false, true] {
        let c = fresh();
        let (m, k) = (plane_read(c, "m", "mutable"), input(c, "k", &[N, N]));
        let u = scaled(c, m, 2.0);
        let one = real(c, 1.0);
        let next = op(c, "add", &[k, one]);
        let later = op(c, "add", &[u, k]);
        let mut sinks = vec![assign(c, "m", next), assign(c, "y2", later)];
        if read_ahead {
            let first = op(c, "sub", &[u, k]);
            sinks.insert(0, assign(c, "y1", first));
        }
        let found = planes(c, &sinks);
        assert_eq!(found.len(), 1, "read ahead: {read_ahead}: {found:?}");
    }
}

/// Oracle: the walk's order by hand: `u = m + k` feeds `h = exp(u)`, held as it has two readers. Read also by `y2 = u - k`
/// after the store `m = 2 k`, `u` is held ahead of the store, which is written straight (two planes: `u` and `h`); read only
/// by `h`, `u` is computed at `h`, so the plane is read through a value the plan does not hold and the store is held (two
/// planes: `h` and the store).
#[test]
fn a_store_after_a_held_value_whose_operand_reads_the_plane_is_held_unless_the_operand_is() {
    for read_after in [true, false] {
        let c = fresh();
        let (m, k) = (plane_read(c, "m", "mutable"), input(c, "k", &[N, N]));
        let u = op(c, "add", &[m, k]);
        let h = op(c, "exp", &[u]);
        let next = scaled(c, k, 2.0);
        let (first, last) = (op(c, "mul", &[h, k]), op(c, "sub", &[h, k]));
        let mut sinks = vec![
            assign(c, "y1", first),
            assign(c, "m", next),
            assign(c, "y3", last),
        ];
        if read_after {
            let again = op(c, "sub", &[u, k]);
            sinks.push(assign(c, "y2", again));
        }
        let found = planes(c, &sinks);
        assert_eq!(
            found.len(),
            2,
            "u read after the store: {read_after}: {found:?}"
        );
    }
}
