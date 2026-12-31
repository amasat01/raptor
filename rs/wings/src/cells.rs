//! The cells of a reduction over samples: how a reduction is stored to planes (one scalar plane per component of a vector or
//! matrix, keyed accumulates for a reduction over some sample axes) and how a later launch reads the finished value back.
use crate::planes::type_parts;
use crate::segment::{strategies, Strategy};
use crate::{add_fields, is_a, list_out, name_of, R};
use raptor_ir::canon::{declared_slots, Declared, Key, Tt};
use raptor_ir::door::guard;
use raptor_ir::record::{refuse, Ctx, Fault};
use raptor_ir::typed::{put_pairs, text_pair, RxPair};
use raptor_ir::value::{ttype_val, Val};
use rcore::integers;
use std::ffi::{c_char, c_int};

/// The role constant label of the read of a one-cell parameter plane.
const PARAM_CELL: &str = "param_cell";

/// A node of the class from its parameters.
pub(crate) fn build(ctx: &mut Ctx, class: &str, given: Vec<(&str, Val)>) -> R<u32> {
    let index = ctx.table.find(class);
    let index = index.ok_or_else(|| Fault::Refused(format!("no {class} class")))?;
    let given: Vec<(String, Val)> = given.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    ctx.new_from(index, &given)
}

/// An integer constant of the type of `like`, or of the narrowest index dtype holding `value` when `like` cannot hold it, so
/// that the operation it joins promotes to the wider dtype instead of wrapping the constant.
pub(crate) fn int_like(ctx: &mut Ctx, value: i64, like: u32) -> R<u32> {
    let kind = type_parts(ctx, like);
    let value_fits = integers::range(&kind.dtype)
        .is_none_or(|(lo, hi)| lo <= i128::from(value) && i128::from(value) <= hi);
    let dtype = if value_fits {
        kind.dtype.as_str()
    } else {
        integers::index_dtype_for(i128::from(value), i128::from(value))
    };
    let tt = ttype_val(dtype, &[], None);
    build(
        ctx,
        "Const",
        vec![("literal", Val::Int(i128::from(value))), ("ttype", tt)],
    )
}

/// The row-major component indices of a value of the shape: a number for a vector, one index per axis for a value of rank two or more.
pub(crate) fn components(shape: &[i64]) -> Vec<Val> {
    match shape {
        [] => vec![],
        [n] => (0..*n).map(|r| Val::Int(i128::from(r))).collect(),
        _ => {
            let mut out = vec![vec![]];
            for &extent in shape {
                out = out
                    .into_iter()
                    .flat_map(|head| {
                        (0..extent).map(move |k| {
                            let mut next = head.clone();
                            next.push(Val::Int(i128::from(k)));
                            next
                        })
                    })
                    .collect();
            }
            out.into_iter().map(Val::Tuple).collect()
        }
    }
}

/// The node a field of the reduction holds, when it holds one.
fn node_field(ctx: &Ctx, node: u32, field: &str) -> R<Option<u32>> {
    Ok(match ctx.field(node, field)? {
        Val::Node(found) => Some(found),
        _ => None,
    })
}

/// The index of entry `k` of a keyed payload: the key for the first, else `key + k * count`, `count` the plane's count of keys.
fn entry_index(ctx: &mut Ctx, key: u32, count: u32, k: usize) -> R<u32> {
    if k == 0 {
        return Ok(key);
    }
    let step = int_like(ctx, k as i64, count)?;
    let offset = ctx.make_op("mul", &[step, count], &Val::None)?;
    ctx.make_op("add", &[key, offset], &Val::None)
}

/// The cell sinks that store the reduction to the plane `name`: one for a scalar and one per component (planes `name_0`,
/// `name_1`, ...) for a vector or matrix, or the keyed accumulates of a reduction over some sample axes.
pub fn stored(ctx: &mut Ctx, reduction: u32, name: &str) -> R<Vec<u32>> {
    stored_over(ctx, reduction, name, None)
}

/// `stored` for the sink of a block-sum write: a keyed sum is written into the plane the sink declared, so its accumulates
/// state `axes`, the sink's own, exactly as a keyed sum the caller wrote as accumulates does.
pub fn stored_over(ctx: &mut Ctx, reduction: u32, name: &str, axes: Option<Val>) -> R<Vec<u32>> {
    let value = ctx.nodes[reduction as usize].ops[0];
    let parts = type_parts(ctx, value);
    let scalar = ttype_val(&parts.dtype, &[], None);
    let contract = ctx.str_field(reduction, "contract")?;
    let op = ctx.str_field(reduction, "op")?;
    if let Some(key) = node_field(ctx, reduction, "key")? {
        return stored_keyed(ctx, (reduction, key), name, (&contract, axes));
    }
    if parts.shape.is_empty() {
        let given = vec![
            ("name", Val::Str(name.into())),
            ("value", Val::Node(value)),
            ("op", Val::Str(op)),
            ("contract", Val::Str(contract)),
        ];
        return Ok(vec![build(ctx, "SampleSum", given)?]);
    }
    let all = components(&parts.shape);
    let columns = all.len() as i128;
    let mut out = vec![];
    for (k, index) in all.into_iter().enumerate() {
        let literal = match &index {
            Val::Tuple(at) if parts.shape.len() >= 2 => Val::Tuple(at.clone()),
            Val::Tuple(pair) => pair[0].clone(),
            other => other.clone(),
        };
        let entry = ctx.make_op("component", &[value], &literal)?;
        let given = vec![
            ("name", Val::Str(format!("{name}_{k}"))),
            ("value", Val::Node(entry)),
            ("ttype", scalar.clone()),
            ("op", Val::Str(op.clone())),
            ("cell", Val::Str(name.into())),
            ("columns", Val::Int(columns)),
            ("contract", Val::Str(contract.clone())),
        ];
        out.push(build(ctx, "SampleSum", given)?);
    }
    Ok(out)
}

/// The index of each kept sample axis in `key`, the flat key of the kept axes (the last varies fastest): the quotient of the key by
/// the extents of the axes after it, modulo the axis's own extent (the first kept axis may be as long as the run, so it has no
/// modulo).
fn kept_indices(ctx: &mut Ctx, key: u32, reduction: u32) -> R<Vec<u32>> {
    let kept = ctx.axes_in(reduction, "kept")?;
    let mut out = vec![];
    for (at, (_, extent)) in kept.iter().enumerate() {
        let stride = kept[at + 1..]
            .iter()
            .map(|(_, e)| {
                e.ok_or_else(|| Fault::Refused("a kept axis after the first has no extent".into()))
            })
            .product::<R<i64>>()?;
        let mut index = key;
        if stride != 1 {
            let by = int_like(ctx, stride, key)?;
            index = ctx.make_op("div", &[index, by], &Val::None)?;
        }
        if let (true, Some(extent)) = (at > 0, extent) {
            let by = int_like(ctx, *extent, key)?;
            let whole = ctx.make_op("div", &[index, by], &Val::None)?;
            let back = ctx.make_op("mul", &[whole, by], &Val::None)?;
            index = ctx.make_op("sub", &[index, back], &Val::None)?;
        }
        out.push(index);
    }
    Ok(out)
}

/// The accumulates of a reduction over some sample axes: entry `k` of the payload adds into the plane at `key + k * count`, or, for
/// a plane that states `axes`, at one index per axis: the entry's own, then those of the kept sample axes.
fn stored_keyed(
    ctx: &mut Ctx,
    (reduction, key): (u32, u32),
    name: &str,
    (contract, axes): (&str, Option<Val>),
) -> R<Vec<u32>> {
    let value = ctx.nodes[reduction as usize].ops[0];
    let parts = type_parts(ctx, value);
    let scalar = ttype_val(&parts.dtype, &[], None);
    let count = node_field(ctx, reduction, "count")?;
    let axes = axes.filter(|a| *a != Val::Tuple(vec![]));
    let kept = match axes {
        Some(_) => kept_indices(ctx, key, reduction)?,
        None => vec![],
    };
    let sink = |ctx: &mut Ctx, entry: u32, indices: Vec<u32>| {
        let mut given = vec![
            ("name", Val::Str(name.into())),
            ("value", Val::Node(entry)),
            (
                "indices",
                Val::Tuple(indices.into_iter().map(Val::Node).collect()),
            ),
            ("ttype", scalar.clone()),
        ];
        given.extend(add_fields(contract));
        if let Some(a) = axes.clone() {
            // A plane with axes states the reduction its entries are of: the count of its keys is what an ordered log needs
            // to name a cell of the plane when the first kept axis is as long as the run (see `cell_of`).
            given.push(("axes", a));
            given.push(("reduced", Val::Node(reduction)));
        }
        build(ctx, "Update", given)
    };
    if parts.shape.is_empty() {
        let at = if axes.is_some() { kept } else { vec![key] };
        let mut given = vec![
            ("name", Val::Str(name.into())),
            ("value", Val::Node(value)),
            (
                "indices",
                Val::Tuple(at.into_iter().map(Val::Node).collect()),
            ),
            ("ttype", scalar.clone()),
            ("reduced", Val::Node(reduction)),
        ];
        given.extend(add_fields(contract));
        given.extend(axes.map(|a| ("axes", a)));
        return Ok(vec![build(ctx, "Update", given)?]);
    }
    let count = count.ok_or_else(|| Fault::Refused("a keyed vector sum without a count".into()))?;
    let mut out = vec![];
    for (k, index) in components(&parts.shape).into_iter().enumerate() {
        let literal = match (&index, parts.shape.len()) {
            (Val::Tuple(pair), 1) => pair[0].clone(),
            _ => index.clone(),
        };
        let entry = ctx.make_op("component", &[value], &literal)?;
        let at = if axes.is_some() {
            let own = match &index {
                Val::Tuple(each) => each.clone(),
                one => vec![one.clone()],
            };
            let mut at = vec![];
            for part in own {
                let Val::Int(n) = part else {
                    return Err(Fault::Refused("a payload index is a whole number".into()));
                };
                at.push(int_like(ctx, n as i64, key)?);
            }
            at.extend(&kept);
            at
        } else {
            vec![entry_index(ctx, key, count, k)?]
        };
        out.push(sink(ctx, entry, at)?);
    }
    Ok(out)
}

/// The `lookup` leaf of the plane `plane` of scalars of `dtype`.
fn lookup_leaf(ctx: &mut Ctx, plane: &str, dtype: &str) -> R<u32> {
    let leaf = vec![
        ("kind", Val::Str("table_read".into())),
        ("role", Val::Str("lookup".into())),
        ("name", Val::Str(plane.into())),
        ("ttype", ttype_val(dtype, &[], None)),
    ];
    build(ctx, "Leaf", leaf)
}

/// The count of keys of a keyed plane of `width` entries per key, as a value of the type of `key`: the plane's own length over
/// its width. The plane is laid out by the stage that folds it, so a stage that reads it, whatever its own sample count, finds
/// the stride there.
fn keys_of_plane(ctx: &mut Ctx, plane: &str, dtype: &str, width: i64, key: u32) -> R<u32> {
    let leaf = lookup_leaf(ctx, plane, dtype)?;
    let given = vec![
        ("plane", Val::Node(leaf)),
        ("axis", Val::Int(0)),
        ("ttype", ttype_val(&type_parts(ctx, key).dtype, &[], None)),
    ];
    let length = build(ctx, "AxisExtent", given)?;
    let by = int_like(ctx, width, length)?;
    ctx.make_op("div", &[length, by], &Val::None)
}

/// A read of the one-cell plane `plane`, as an `At` of the given index over a `lookup` leaf of the scalar type.
pub(crate) fn plane_read(ctx: &mut Ctx, plane: &str, index: u32, dtype: &str) -> R<u32> {
    let scalar = ttype_val(dtype, &[], None);
    let leaf = lookup_leaf(ctx, plane, dtype)?;
    build(
        ctx,
        "At",
        vec![
            ("plane", Val::Node(leaf)),
            ("indices", Val::Tuple(vec![Val::Node(index)])),
            ("edge", Val::Str("unchecked".into())),
            ("ttype", scalar),
        ],
    )
}

/// The read of the finished cell of a reduction: the one-cell plane `cell` (a vector's column `k` is the plane `cell_k`), or the
/// plane of a keyed reduction at the sample's own key, or at `key_at` when a stage that has no sample states the key it reads. A value
/// of rank two or more is refused.
pub(crate) fn cell_read(ctx: &mut Ctx, reduction: u32, cell: &str, key_at: Option<u32>) -> R<u32> {
    let parts = type_parts(ctx, reduction);
    if parts.shape.len() >= 2 {
        return refuse(
            "a matrix or higher-rank value reduced over samples is not read back whole: reduce each entry the kernel reads",
        );
    }
    let key = node_field(ctx, reduction, "key")?.map(|key| key_at.unwrap_or(key));
    let width = parts.shape.first().copied().unwrap_or(1);
    let stride = match key {
        Some(key) if width > 1 => Some(keys_of_plane(ctx, cell, &parts.dtype, width, key)?),
        _ => None,
    };
    let mut reads = vec![];
    for k in 0..width as usize {
        let read = match key {
            Some(key) => {
                let at = match stride {
                    Some(stride) => entry_index(ctx, key, stride, k)?,
                    None => key,
                };
                plane_read(ctx, cell, at, &parts.dtype)?
            }
            None => {
                let name = if parts.shape.is_empty() {
                    cell.to_string()
                } else {
                    format!("{cell}_{k}")
                };
                let zero = vec![
                    ("value", Val::Int(0)),
                    ("label", Val::Str(PARAM_CELL.into())),
                    ("ttype", ttype_val("i32", &[], None)),
                ];
                let zero = build(ctx, "RoleConst", zero)?;
                plane_read(ctx, &name, zero, &parts.dtype)?
            }
        };
        reads.push(read);
    }
    if parts.shape.is_empty() {
        return Ok(reads[0]);
    }
    ctx.make_op("vec", &reads, &Val::None)
}

/// The cell sinks that store the reduction over samples `reduction` to the plane `name`, into `buf`: one for a scalar, one per
/// component for a vector or matrix, or the keyed accumulates of a reduction over some sample axes.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); `name` is a NUL-terminated string; `buf` is valid for
/// `cap` nodes and `n` for one write.
#[no_mangle]
pub unsafe extern "C" fn rw_cells_stored(
    ctx: *mut Ctx,
    reduction: u32,
    name: *const c_char,
    buf: *mut u32,
    cap: usize,
    n: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        c.node(reduction)?;
        if !crate::is_a(c, reduction, "ReduceSamples") {
            return refuse("stored takes a reduction over samples");
        }
        let sinks = stored(c, reduction, name_of(name, "name")?)?;
        list_out(buf, cap, n, &sinks)
    })
}

/// The reserved `lookup` plane a finishing kernel counts its newly finished samples into: one cell of the dtype that holds a
/// sample number at the kernel's stated index width.
pub const FINISHED_PLANE: &str = "finished_count";

/// The reserved `lookup` plane a kernel with an automatic step count reads its trip count from; the access class skips the read.
pub const FUSED_STEPS_PLANE: &str = "fused_steps";

/// The suffix of the companion plane a summing `sample_sum` keeps beside its target, from the manifest constant a front end reads
/// too (`SAMPLE_SUM_COMP_SUFFIX`).
fn sample_sum_comp() -> R<&'static str> {
    rcore::STR_CONSTS
        .iter()
        .find(|c| c.0 == "SAMPLE_SUM_COMP_SUFFIX")
        .map(|c| c.1)
        .map_or_else(|| refuse("the manifest has no SAMPLE_SUM_COMP_SUFFIX"), Ok)
}

/// The type of a node as a slot type.
fn slot_type(ctx: &Ctx, node: u32) -> R<Tt> {
    let n = ctx.node(node)?;
    Ok(Tt {
        dtype: n.dtype.clone(),
        shape: n.shape.clone(),
        tag: n.tag.clone(),
        axes: String::new(),
    })
}

/// Whether one of `nodes` is the position of a minimum or maximum over samples (a `sample_sum` of op `argmin` or `argmax`).
fn has_position(ctx: &Ctx, nodes: &[u32]) -> R<bool> {
    for &node in nodes {
        if is_a(ctx, node, "SampleSum") && ctx.str_field(node, "op")?.starts_with("arg") {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether the `sample_sum` has a companion plane: a sum has its compensation, and where a position is asked for every minimum,
/// maximum and position (`paired`) has the rows of the samples that won, which the fold of its rows pairs with the values.
fn has_companion(ctx: &Ctx, sink: u32, paired: bool) -> R<bool> {
    let op = ctx.str_field(sink, "op")?;
    Ok(op == "sum" || (paired && ["min", "max", "argmin", "argmax"].contains(&op.as_str())))
}

/// The compensation slot of each summing `sample_sum` among the sinks that the caller's slots do not already give one to: the sum's
/// name with the manifest suffix, of the sum's role and type, with the sum it belongs to. This is where a companion plane is made,
/// and the pair it returns is the fact every later reader takes. Refuses when a sink (or a body sink of a loop) already holds a
/// plane of that role and name.
pub fn companion_slots(
    ctx: &Ctx,
    sinks: &[u32],
    stated: &[(String, String)],
) -> R<Vec<(Key, Tt, String)>> {
    let (mut held, mut stack) = (vec![], sinks.to_vec());
    while let Some(node) = stack.pop() {
        if is_a(ctx, node, "Loop") {
            stack.extend(raptor_ir_refs(ctx, node)?);
        } else if is_a(ctx, node, "Sink") {
            held.push((ctx.str_field(node, "role")?, ctx.str_field(node, "name")?));
        }
    }
    let paired = has_position(ctx, sinks)?;
    let mut out = vec![];
    for &sink in sinks {
        if !is_a(ctx, sink, "SampleSum") || !has_companion(ctx, sink, paired)? {
            continue;
        }
        let sum = ctx.str_field(sink, "name")?;
        if stated.iter().any(|(_, of)| *of == sum) {
            continue;
        }
        let key = (
            ctx.str_field(sink, "role")?,
            format!("{sum}{}", sample_sum_comp()?),
        );
        if held.contains(&key) {
            return refuse(format!(
                "sample_sum {}: its compensation plane {} collides with a plane of the same name",
                rcore::keytext::py_str(&sum),
                rcore::keytext::py_str(&key.1)
            ));
        }
        out.push((key, slot_type(ctx, sink)?, sum));
    }
    Ok(out)
}

/// The summing sample sums of the walk, each as the pair (the sum's plane, its companion plane), in the walk's order: the companions
/// the walk states, found by the sum they belong to.
pub fn walk_companions(ctx: &Ctx, walk: u32) -> R<Vec<(String, String)>> {
    let stated = &ctx.walk(walk)?.companions;
    let mut pairs = vec![];
    for node in crate::walk_order(ctx, walk)? {
        if is_a(ctx, node, "SampleSum") {
            let row = ctx.str_field(node, "name")?;
            if let Some((companion, _)) = stated.iter().find(|(_, of)| *of == row) {
                pairs.push((row, companion.clone()));
            }
        }
    }
    Ok(pairs)
}

/// The summing sample sums of the walk as pairs (the sum's plane, its compensation plane `<name>_comp`), in the walk's order.
///
/// # Safety
/// `buf` is valid for `cap` pairs and `n` for one write.
#[no_mangle]
pub unsafe extern "C" fn rw_walk_companions(
    ctx: *mut Ctx,
    walk: u32,
    buf: *mut RxPair,
    cap: usize,
    n: *mut usize,
) -> std::ffi::c_int {
    guard(ctx, |c| {
        let pairs = walk_companions(c, walk)?
            .iter()
            .map(|(row, comp)| text_pair(row, Some(comp)))
            .collect::<Result<Vec<_>, _>>()?;
        put_pairs(&pairs, buf, cap, n)
    })
}

/// The body sinks of a loop.
fn raptor_ir_refs(ctx: &Ctx, lp: u32) -> R<Vec<u32>> {
    match ctx.field(lp, "body_sinks")? {
        Val::Tuple(v) | Val::List(v) => Ok(v
            .iter()
            .filter_map(|x| if let Val::Node(n) = x { Some(*n) } else { None })
            .collect()),
        _ => Ok(vec![]),
    }
}

/// The canonical walk of a kernel's sinks over the caller's declared slots, the compensation slot of every summing sample sum, the
/// finished-count slot when a sink finishes, and the branch-mix slot of every dispatch group that counts its branch mix (a second
/// pass, as the mix slots are named by the first walk's groups); the fused-steps plane and the planes `exempt` names are
/// exempt from the access class.
pub fn kernel_walk(
    ctx: &mut Ctx,
    sinks: &[u32],
    declared: &Declared,
    force: Option<&str>,
    exempt: &[String],
) -> R<u32> {
    let mut slots = declared.clone();
    // a compensation plane is folded into its sum by the runtime, which zeroes it like the sum
    for (key, tt, sum) in companion_slots(ctx, sinks, &declared.companions)? {
        slots.zeroed.insert(key.clone());
        slots.companions.push((key.1.clone(), sum));
        slots.slots.push((key, tt));
    }
    let uint32 = Tt {
        dtype: "uint32".into(),
        shape: vec![],
        tag: None,
        axes: String::new(),
    };
    let finishing = sinks.iter().any(|&s| is_a(ctx, s, "Finish"));
    let finished: Vec<(Key, Tt)> = if finishing {
        let Some(width) = declared.index_width else {
            return refuse("a finishing kernel counts its finished samples, and the declaration states no index width");
        };
        let count = Tt {
            dtype: width.sample_plane_dtype().into(),
            ..uint32.clone()
        };
        vec![(("lookup".into(), FINISHED_PLANE.into()), count)]
    } else {
        vec![]
    };
    let exempt = [&[FUSED_STEPS_PLANE.to_string()], exempt].concat();
    let all = with_slots(&slots, &finished);
    let found = ctx.canonical(sinks, &all, force, &exempt)? as u32;
    let mixes: Vec<(Key, Tt)> = strategies(ctx, found)?
        .into_iter()
        .filter(|(_, s)| *s == Strategy::Auto)
        .map(|(group, _)| {
            (
                ("lookup".into(), crate::segment::mix_name(&group)),
                uint32.clone(),
            )
        })
        .collect();
    if mixes.is_empty() {
        return Ok(found);
    }
    let all = with_slots(&slots, &[mixes, finished].concat());
    Ok(ctx.canonical(sinks, &all, force, &exempt)? as u32)
}

/// The declared slots with `more` slots, which no sink zeroes, after them.
fn with_slots(declared: &Declared, more: &[(Key, Tt)]) -> Declared {
    let mut all = declared.clone();
    all.slots.extend(more.iter().cloned());
    all
}

/// The canonical walk of a kernel's sinks as `kernel_walk` makes it, `declared_kt` the key text of the caller's declared slots
/// (a tuple of Slot records) and `force_access` NULL for none.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); `sinks` is valid for `nsinks` nodes, the texts are
/// NUL-terminated and `out` is valid for one write.
#[no_mangle]
pub unsafe extern "C" fn rw_cells_walk(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    declared_kt: *const c_char,
    force_access: *const c_char,
    out: *mut u32,
) -> c_int {
    guard(ctx, |c| {
        if out.is_null() || (sinks.is_null() && nsinks > 0) {
            return Err(Fault::BadArg("out or sinks is NULL".into()));
        }
        let given = if nsinks == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(sinks, nsinks) }
        };
        let declared = declared_slots(Some(name_of(declared_kt, "declared_kt")?))?;
        let force = if force_access.is_null() {
            None
        } else {
            Some(name_of(force_access, "force_access")?)
        };
        unsafe { *out = kernel_walk(c, given, &declared, force, &[])? };
        Ok(())
    })
}
