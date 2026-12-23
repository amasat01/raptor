//! The store of a value that is one per key: the sink that commits it keeps the plane's axes and is placed in a stage whose range
//! is the keys of the keyed reduction it reads, so that the value is computed once per key and no sample is in it. The stage's one
//! unit index is the key's flat index; the kept-axes coordinates the store is addressed by are that index's mixed-radix digits.
use crate::cells::{cell_read, int_like};
use crate::stages::Space;
use crate::{is_a, is_update_of, R};
use raptor_ir::query::KeptAxis;
use raptor_ir::record::{refuse, Ctx};
use raptor_ir::value::Val;
use std::collections::HashMap;

/// Where the value a sink stores is computed: once per run for a store at constant keys of a per-run value, once per key for a
/// store of a scalar per-key value at one coordinate per kept axis of the plane, else per sample. A sink that is no store is per sample.
pub(crate) fn space_of_store(ctx: &Ctx, sink: u32) -> R<Space> {
    if !is_update_of(ctx, sink, "store")? {
        return Ok(Space::Samples);
    }
    let record = &ctx.nodes[sink as usize];
    let (value, keys) = (record.ops[0], &record.ops[1..]);
    if keys.iter().all(|&key| is_a(ctx, key, "Const")) {
        return Ok(match ctx.is_per_run(value)? {
            true => Space::Run,
            false => Space::Samples,
        });
    }
    let scalar = ctx.nodes[value as usize].shape.is_empty();
    // the plane may leave an extent to the run that the reduction states, so the axes are told apart by their labels
    let labels = |axes: &[KeptAxis]| {
        axes.iter()
            .map(|(label, _)| label.clone())
            .collect::<Vec<_>>()
    };
    Ok(match ctx.is_per_key(value)? {
        Some(kept)
            if scalar
                && !kept.is_empty()
                && labels(&ctx.axes_in(sink, "axes")?) == labels(&kept)
                && keys.len() == kept.len() =>
        {
            Space::Keys(kept)
        }
        _ => Space::Samples,
    })
}

/// The coordinate each kept axis has at the flat key `at`, slowest axis first: a digit of the key in the mixed radix of the kept
/// extents. Every axis after the first needs its extent; the first may leave it to the run.
fn key_digits(ctx: &mut Ctx, at: u32, kept: &[KeptAxis]) -> R<Vec<u32>> {
    let mut strides = vec![1_i64; kept.len()];
    for axis in (0..kept.len().saturating_sub(1)).rev() {
        let (label, extent) = &kept[axis + 1];
        let Some(extent) = extent else {
            return refuse(format!(
                "a value per key over the kept axis {label:?}, whose extent is not known when the kernel is built, is not stored: only the slowest kept axis may leave its extent to the run"
            ));
        };
        strides[axis] = strides[axis + 1] * extent;
    }
    // the quotient of the key by each axis' stride; a digit is its quotient less the quotient of the axis before it, scaled back
    let mut quotients = vec![];
    for &stride in &strides {
        quotients.push(match stride > 1 {
            true => {
                let by = int_like(ctx, stride, at)?;
                ctx.make_op("div", &[at, by], &Val::None)?
            }
            false => at,
        });
    }
    let mut digits = vec![quotients[0]];
    for axis in 1..kept.len() {
        let by = int_like(ctx, strides[axis - 1] / strides[axis], at)?;
        let carried = ctx.make_op("mul", &[quotients[axis - 1], by], &Val::None)?;
        digits.push(ctx.make_op("sub", &[quotients[axis], carried], &Val::None)?);
    }
    Ok(digits)
}

/// The sink `sink`, a store of a per-key value, over the keys: the finished keyed cells it reads (`cuts`, each with the plane it
/// was stored to) are read at the stage's unit index, and the store is addressed by the digits of that index.
pub(crate) fn over_keys(
    ctx: &mut Ctx,
    sink: u32,
    kept: &[KeptAxis],
    cells: &[(u32, &str)],
) -> R<u32> {
    let at = ctx.make("SampleIndex", "i32", &[], None, &[], "()")?;
    let mut mapping = HashMap::new();
    for &(cut, cell) in cells {
        mapping.insert(cut, cell_read(ctx, cut, cell, Some(at))?);
    }
    let value = ctx.substitute(&[ctx.nodes[sink as usize].ops[0]], &mapping)?[0];
    let mut operands = vec![value];
    operands.extend(key_digits(ctx, at, kept)?);
    ctx.rebuild(sink, &operands)
}
