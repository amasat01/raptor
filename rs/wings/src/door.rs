//! The C forms of the analyses a backend's lowering reads (raptor_wings.h): each is a thin form of the analysis the Rust
//! callers use, answering a list, a number or a JSON record of `raptor_door::records` through the caller-buffer protocols.
use crate::blocks::{plain_blocks, BlockLimits, LinalgForm};
use crate::boxing::{choose_box, ChosenBox};
use crate::chain::{cuts, FusionRow, Member};
use crate::contraction::{recognize, Contraction, Operand, OperandRole, Stride, TermForm};
use crate::cost::{dispatch_costs, step_fp64_ops, BranchCost, GroupCost};
use crate::gemm::{gemm_plan, Extent, GemmCall, GemmPlan};
use crate::stages::{names_under, stages, Cell, Cut, Keyed, Space, Stage, StageFacts, Stages};
use crate::team::{Grid, Plane, Step, TeamLimits, TeamSpec, Unit, WarpEntry};
use crate::working_set::working_set_bytes;
use crate::{list_out, name_of, text_out, R};
use raptor_door::records::{self, from_text, to_text, Record};
use raptor_ir::consts::put_names;
use raptor_ir::door::guard;
use raptor_ir::record::{Ctx, Fault};
use rcore::integers::IndexWidth;
use std::ffi::{c_char, c_int};

/// The `n` values at `p`; refuses a null pointer with values to read.
fn given<'a, T>(p: *const T, n: usize, what: &str) -> R<&'a [T]> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(Fault::BadArg(format!("{what} is NULL")));
    }
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}

/// The sinks a caller gives, each a node of the context.
fn sinks_in<'a>(ctx: &Ctx, sinks: *const u32, n: usize) -> R<&'a [u32]> {
    let found = given(sinks, n, "sinks")?;
    for &sink in found {
        ctx.node(sink)?;
    }
    Ok(found)
}

/// The lines of a caller's text, none for an empty text.
fn lines_of(p: *const c_char, what: &str) -> R<Vec<String>> {
    Ok(name_of(p, what)?.lines().map(String::from).collect())
}

/// Writes a number to the caller's cell.
fn int_out(out: *mut i64, v: i64) -> R<()> {
    if out.is_null() {
        return Err(Fault::BadArg("out is NULL".into()));
    }
    unsafe { *out = v }
    Ok(())
}

/// Writes a record's JSON text by the text protocol.
fn record_out<T: Record>(buf: *mut c_char, cap: usize, len: *mut usize, record: &T) -> R<()> {
    let text = to_text(record).map_err(|why| Fault::Refused(format!("the answer: {why}")))?;
    text_out(buf, cap, len, &text)
}

impl From<&BranchCost> for records::BranchCost {
    fn from(b: &BranchCost) -> Self {
        Self {
            arith32: b.arith32,
            arith64: b.arith64,
            special32: b.special32,
            special64: b.special64,
            loads: b.loads,
            gathers: b.gathers,
            chain32: b.chain32,
            chain64: b.chain64,
            chain_special32: b.chain_special32,
            chain_special64: b.chain_special64,
            stores: b.stores,
            priced: b.priced,
        }
    }
}

impl From<&GroupCost> for records::GroupCost {
    fn from(g: &GroupCost) -> Self {
        Self {
            branches: g.branches.iter().map(Into::into).collect(),
            selector_reads: g.selector_reads.clone(),
        }
    }
}

impl From<&Operand> for records::Operand {
    fn from(o: &Operand) -> Self {
        Self {
            name: o.name.clone(),
            role: match o.role {
                OperandRole::Staged => records::OperandRole::Staged,
                OperandRole::Plane => records::OperandRole::Plane,
                OperandRole::Wide => records::OperandRole::Wide,
                OperandRole::Computed => records::OperandRole::Computed,
            },
            reduce_stride: o.reduce_stride.as_ref().map(|s| match s {
                Stride::Int(n) => records::Stride::Int(*n),
                Stride::Symbol(s) => records::Stride::Symbol(s.clone()),
            }),
            dense: o.dense,
            refusals: o.refusals.clone(),
            lane_ops: o.lane_ops.clone(),
            fanin: o.fanin,
        }
    }
}

impl From<&Contraction> for records::Contraction {
    fn from(c: &Contraction) -> Self {
        Self {
            carry: c.carry.clone(),
            reduce_var: c.reduce_var.clone(),
            reduce_extent: c.reduce_extent,
            reduce_start: c.reduce_start,
            reduce_step: c.reduce_step,
            operands: c.operands.iter().map(Into::into).collect(),
            term_form: match c.term_form {
                TermForm::BareRead => records::TermForm::BareRead,
                TermForm::ProductOfReads => records::TermForm::ProductOfReads,
                TermForm::Transformed => records::TermForm::Transformed,
            },
            outputs: c.outputs.clone(),
            dense: c.dense,
            refusals: c.refusals.clone(),
            staged_fanin: c.staged_fanin.clone(),
        }
    }
}

/// The record of an extent.
fn extent(e: Extent) -> records::Extent {
    match e {
        Extent::Fixed(n) => records::Extent::Fixed(n),
        Extent::PerLane => records::Extent::PerLane,
    }
}

impl From<&GemmCall> for records::GemmCall {
    fn from(g: &GemmCall) -> Self {
        Self {
            a: g.a.clone(),
            b: g.b.clone(),
            c: g.c.clone(),
            trans_a: g.trans_a,
            trans_b: g.trans_b,
            trans_c: g.trans_c,
            accumulate: g.accumulate,
            shapes: g.shapes.map(|(rows, cols)| (extent(rows), extent(cols))),
        }
    }
}

impl From<&GemmPlan> for records::GemmPlan {
    fn from(p: &GemmPlan) -> Self {
        Self {
            forward: (&p.forward).into(),
            adjoint: [(&p.adjoint[0]).into(), (&p.adjoint[1]).into()],
            lane_fanin: p.lane_fanin,
        }
    }
}

impl From<&ChosenBox> for records::ChosenBox {
    fn from(b: &ChosenBox) -> Self {
        Self {
            axis: b.axis,
            lanes: b.lanes,
            stride: b.stride,
        }
    }
}

impl From<&records::FusionRow> for FusionRow {
    fn from(r: &records::FusionRow) -> Self {
        Self {
            regs_base: r.regs_base,
            regs_file: r.regs_file,
            launch_us: r.launch_us,
            plane_us_per_byte: r.plane_us_per_byte,
            local_over_plane: r.local_over_plane,
        }
    }
}

/// The wing form of a record's linear-algebra form.
fn linalg_form(form: records::LinalgForm) -> LinalgForm {
    match form {
        records::LinalgForm::Auto => LinalgForm::Auto,
        records::LinalgForm::Team => LinalgForm::Team,
        records::LinalgForm::Thread => LinalgForm::Thread,
    }
}

impl TryFrom<&records::StageFacts> for StageFacts {
    type Error = Fault;
    /// The facts of the record; a stated index width that no index dtype has is refused by name.
    fn try_from(f: &records::StageFacts) -> Result<Self, Fault> {
        let t = &f.team;
        let index_width = IndexWidth::of_bits(f.index_width)
            .map_err(|why| Fault::BadArg(format!("facts: StageFacts.index_width: {why}")))?;
        Ok(Self {
            routed: f.routed,
            serial: f.serial,
            team: TeamLimits {
                form: linalg_form(t.form),
                max_dim: t.max_dim,
                team_max_dim: t.team_max_dim,
                copy_threads: t.copy_threads,
                team_threads: t.team_threads,
                team_threads_large: t.team_threads_large,
                forced: t.forced,
                warp_threads: t.warp_threads,
                warp_eigh: t
                    .warp_eigh
                    .iter()
                    .map(|w| WarpEntry {
                        kind: w.kind.clone(),
                        n: w.n,
                        scalar: w.scalar.clone(),
                        outputs: w.outputs.clone(),
                    })
                    .collect(),
            },
            scatter: f.scatter,
            in_place: f.in_place,
            active_set: f.active_set,
            winners: f.winners.clone(),
            companions: f.companions.clone(),
            index_width,
        })
    }
}

impl From<&Keyed> for records::Keyed {
    fn from(k: &Keyed) -> Self {
        Self {
            name: k.name.clone(),
            width: k.width,
            kept: k.kept.clone(),
            payload: k.payload.clone(),
        }
    }
}

impl From<&Plane> for records::Plane {
    fn from(p: &Plane) -> Self {
        Self {
            name: p.name.clone(),
            dtype: p.dtype.to_string(),
            per_lane: p.per_lane,
            unit: match p.unit {
                Unit::Lane => records::PlaneUnit::Lane,
                Unit::Key => records::PlaneUnit::Key,
                Unit::Target => records::PlaneUnit::Target,
                Unit::Once => records::PlaneUnit::Once,
            },
            fill: p.fill,
        }
    }
}

impl From<&Step> for records::Step {
    fn from(s: &Step) -> Self {
        Self {
            op: s.op.to_string(),
            n: s.n,
            k: s.k,
            m: s.m,
            max_chunks: s.max_chunks,
            key_axes: s.key_axes.as_ref().map(|axes| {
                axes.iter()
                    .map(|a| records::KeyAxis {
                        extent: a.extent,
                        stride: a.stride,
                        kept: a.kept,
                    })
                    .collect()
            }),
            planes: s.planes.clone(),
        }
    }
}

impl From<&TeamSpec> for records::TeamSpec {
    fn from(t: &TeamSpec) -> Self {
        Self {
            threads: t.threads,
            steps: t.steps.iter().map(Into::into).collect(),
            planes: t.planes.iter().map(Into::into).collect(),
            grid: match &t.grid {
                Grid::Lanes => records::Grid::Lanes,
                Grid::Keys { keyed, groups } => records::Grid::Keys {
                    keyed: keyed.into(),
                    groups: *groups,
                },
                Grid::Chunks { target } => records::Grid::Chunks {
                    target: target.clone(),
                },
                Grid::Targets { target } => records::Grid::Targets {
                    target: target.clone(),
                },
            },
            out: t.out.clone(),
            reads: t.reads.clone(),
        }
    }
}

impl From<&Stage> for records::Stage {
    fn from(s: &Stage) -> Self {
        Self {
            sinks: s.sinks.clone(),
            cells_in: s.cells_in.clone(),
            cells_out: s.cells_out.clone(),
            recomputed: s.recomputed.clone(),
            team: s.team.as_ref().map(Into::into),
            space: match &s.space {
                Space::Lanes => records::Space::Lanes,
                Space::Run => records::Space::Run,
                Space::Keys(kept) => records::Space::Keys(kept.clone()),
            },
        }
    }
}

impl From<&Cell> for records::Cell {
    fn from(c: &Cell) -> Self {
        Self {
            name: c.name.clone(),
            columns: c.columns,
            op: c.op.clone(),
            internal: c.internal,
        }
    }
}

impl From<&Cut> for records::Cut {
    fn from(c: &Cut) -> Self {
        Self {
            stages: c.stages.iter().map(Into::into).collect(),
            cells: c.cells.iter().map(Into::into).collect(),
            keyed: c.keyed.iter().map(Into::into).collect(),
            companions: c.companions.clone(),
        }
    }
}

impl From<&Stages> for records::Stages {
    fn from(s: &Stages) -> Self {
        match s {
            Stages::Whole => records::Stages::Whole,
            Stages::Cut(cut) => records::Stages::Cut(cut.into()),
            Stages::Refused(why) => records::Stages::Refused(why.clone()),
            Stages::Unwritten => records::Stages::Unwritten,
        }
    }
}

/// The names the nodes under the sinks carry, as the names protocol; see `raptor_wings.h`.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); every other pointer is valid for the reads and
/// writes `raptor_wings.h` gives it, and a list or text buffer holds `cap` elements.
#[no_mangle]
pub unsafe extern "C" fn rw_names_under(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
    count: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let sinks = sinks_in(c, sinks, nsinks)?;
        put_names(&names_under(c, sinks)?, buf, cap, len, count)
    })
}

/// The scratch planes of the ordered scatter into a plane, as the names protocol; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_scatter_plan(
    ctx: *mut Ctx,
    target: *const c_char,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
    count: *mut usize,
) -> c_int {
    guard(ctx, |_| {
        let target = name_of(target, "target")?;
        put_names(&crate::scatter::names(target), buf, cap, len, count)
    })
}

/// The 64-bit floating-point operations of one trip of the walk's one top-level loop; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_step_fp64_ops(ctx: *mut Ctx, walk: u32, out: *mut i64) -> c_int {
    guard(ctx, |c| match step_fp64_ops(c, walk)? {
        Some(ops) => int_out(out, ops),
        None => Err(Fault::Absent),
    })
}

/// The bytes of per-lane storage the walk's kernel declares for its library results; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_working_set_bytes(
    ctx: *mut Ctx,
    walk: u32,
    fold_min: *const i64,
    form: *const c_char,
    out: *mut i64,
) -> c_int {
    guard(ctx, |c| {
        let fold_min = unsafe { fold_min.as_ref() }.copied();
        let form = name_of(form, "form")?;
        let order = c.walk(walk)?.order.clone();
        int_out(out, working_set_bytes(c, &order, fold_min, form)?)
    })
}

/// The cost of every dispatch group of the walk, as a JSON list of `GroupCost` records; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_dispatch_costs(
    ctx: *mut Ctx,
    walk: u32,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let order = c.walk(walk)?.order.clone();
        let costs: Vec<records::GroupCost> =
            dispatch_costs(c, &order)?.iter().map(Into::into).collect();
        record_out(buf, cap, len, &costs)
    })
}

/// The contraction the sinks commit, as a JSON `Contraction` record; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_contraction(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    staged: *const c_char,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let sinks = sinks_in(c, sinks, nsinks)?;
        let staged = lines_of(staged, "staged")?;
        match recognize(c, sinks, &staged)? {
            Some(found) => record_out(buf, cap, len, &records::Contraction::from(&found)),
            None => Err(Fault::Absent),
        }
    })
}

/// The matrix product of the contraction the sinks commit, as a JSON `GemmPlan` record; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_gemm_plan(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    staged: *const c_char,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let sinks = sinks_in(c, sinks, nsinks)?;
        let staged = lines_of(staged, "staged")?;
        match recognize(c, sinks, &staged)?.as_ref().and_then(gemm_plan) {
            Some(plan) => record_out(buf, cap, len, &records::GemmPlan::from(&plan)),
            None => Err(Fault::Absent),
        }
    })
}

/// The box of a kernel, as a JSON `ChosenBox` record; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_choose_box(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    group: i64,
    card_lanes: i64,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let sinks = sinks_in(c, sinks, nsinks)?;
        match choose_box(c, sinks, group, card_lanes)? {
            Some(chosen) => record_out(buf, cap, len, &records::ChosenBox::from(&chosen)),
            None => Err(Fault::Absent),
        }
    })
}

/// The sinks with every block sum the form does not keep made its plain sum; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`; `changed` is valid for one write.
#[no_mangle]
pub unsafe extern "C" fn rw_plain_blocks(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    form: *const c_char,
    rolled_fold_min: i64,
    team_max_dim: i64,
    buf: *mut u32,
    cap: usize,
    count: *mut usize,
    changed: *mut c_int,
) -> c_int {
    guard(ctx, |c| {
        let given = sinks_in(c, sinks, nsinks)?;
        let form = match name_of(form, "form")? {
            "auto" => LinalgForm::Auto,
            "team" => LinalgForm::Team,
            "thread" => LinalgForm::Thread,
            other => {
                return Err(Fault::BadArg(format!(
                    "form {other:?} is not \"auto\", \"team\" or \"thread\""
                )))
            }
        };
        let limits = BlockLimits {
            rolled_fold_min,
            team_max_dim,
        };
        let made = plain_blocks(c, given, form, &limits)?;
        crate::flag_out(changed, made.is_some())?;
        list_out(buf, cap, count, made.as_deref().unwrap_or(given))
    })
}

/// The boundaries of a chain the cost rule cuts; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`; `member_sinks` is valid for `nmembers` counts whose sum is `nsinks`, and `buf` for `cap` counts.
#[no_mangle]
pub unsafe extern "C" fn rw_chain_cuts(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    member_sinks: *const usize,
    nmembers: usize,
    names: *const c_char,
    row: *const c_char,
    single: c_int,
    samples: i64,
    buf: *mut usize,
    cap: usize,
    count: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let all = sinks_in(c, sinks, nsinks)?;
        let counts = given(member_sinks, nmembers, "member_sinks")?;
        let names = lines_of(names, "names")?;
        if names.len() != nmembers || counts.iter().sum::<usize>() != nsinks {
            return Err(Fault::BadArg(format!(
                "{nmembers} members need {nmembers} names (given {}) and member_sinks summing to nsinks {nsinks}",
                names.len()
            )));
        }
        let row = from_text::<records::FusionRow>(name_of(row, "row")?)
            .map_err(|why| Fault::BadArg(format!("row: {why}")))?;
        if count.is_null() {
            return Err(Fault::BadArg("count is NULL".into()));
        }
        let most = nmembers.saturating_sub(1);
        if cap < most {
            unsafe { *count = most }
            return Err(Fault::Truncated);
        }
        let mut members = vec![];
        let mut at = 0;
        for (name, &n) in names.iter().zip(counts) {
            members.push(Member {
                name,
                sinks: &all[at..at + n],
            });
            at += n;
        }
        let found = cuts(c, &members, &(&row).into(), (single != 0, samples))?;
        unsafe { *count = found.len() }
        if !found.is_empty() {
            given(buf.cast_const(), found.len(), "buf")?;
            unsafe { std::ptr::copy_nonoverlapping(found.as_ptr(), buf, found.len()) }
        }
        Ok(())
    })
}

/// The cut of a kernel's sinks into stages, as a JSON `Stages` record; see `raptor_wings.h`.
///
/// # Safety
/// As `rw_names_under`.
#[no_mangle]
pub unsafe extern "C" fn rw_stages(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    facts: *const c_char,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let sinks = sinks_in(c, sinks, nsinks)?;
        let facts = from_text::<records::StageFacts>(name_of(facts, "facts")?)
            .map_err(|why| Fault::BadArg(format!("facts: {why}")))?;
        let found = stages(c, sinks, &StageFacts::try_from(&facts)?)?;
        record_out(buf, cap, len, &records::Stages::from(&found))
    })
}
