//! The held plan: where every matrix (a value of rank 2 or more) of more elements than the thread keeps (the core's
//! `held.THREAD_ELEMENTS_MAX`) lives, so that no stage holds a larger value on its stack; a vector is placement's, and stays in the thread when placement leaves it. Each
//! such matrix is read where it lies (IN MEMORY), written straight into the plane of its one reader
//! (WRITTEN STRAIGHT), or HELD in a per-sample plane `hd<k>`, the catch-all. What placement put in a plane is never held, nor is a
//! factorisation, which the thread form keeps as its work struct, unless a loop reads it: then its parts are held, by the core's
//! table `LINALG_HELD_PARTS`, factored once ahead of the loop and read in place by every step. Held values share planes by liveness within a class
//! (the stage's unit, which the caller states, and the dtype); the rewrite is placement's (`rewrite.rs`), binding each held plane by a `table_read` lookup leaf.
use crate::place::{is_a_resident, kind_of, Graph, Kind, Use, ELEMENTWISE};
use crate::plan::Slot;
use crate::planes::Planes;
use crate::rewrite::{rewritten, Rules};
use crate::slots::{carries, inits, literal_int, nexts};
use crate::stages::per_sample;
use crate::{factorisations, is_a, is_library_result, is_update_of, name_of, R};
use raptor_door::decl::{
    rw_held_frame, rw_held_guard, rw_held_plane, rw_held_stage, RW_HELD_NAME_CAP,
};
use raptor_ir::door::guard;
use raptor_ir::record::{refuse, Ctx, Fault};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::c_char;

/// The prefix of a held plane's name.
const HELD_PREFIX: &str = "hd";

/// The bytes of a held plane's name in the door's record, its terminating zero included.
const NAME_CAP: usize = RW_HELD_NAME_CAP as usize;

/// The kinds of plane a held factorisation's parts take, in the order its `resident` op binds them: the reals it keeps, its
/// integer words (the status word last), and the reals only the factorisation works in, which live where it is made.
pub(crate) const FACTOR_PLANES: [&str; 3] = ["real", "int32", "work"];

/// The position of the working reals in `FACTOR_PLANES`.
const WORK: usize = 2;

/// What one slice of a held plane stands for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum HeldUnit {
    /// A sample: the plane of a stage over the samples, or of a whole unit.
    Sample = 0,
    /// The run, once: the plane of a stage that runs once.
    Once = 1,
    /// A key of the keyed record the stage reads.
    Key = 2,
}

/// How the writer lays out a stage's held planes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeldLayout {
    /// A slice per unit index, `i * size + k`: every writer but the device's.
    Contiguous = 0,
    /// Element `k` of every unit index together, `k * pitch + i`: a writer that runs one sample per thread.
    ElementMajor = 1,
}

/// How the stage's writer spells the whole stores of its sinks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeldStores {
    /// Some whole store is not written as the sample's slice of its plane (a compensated sum, a group's pointer outputs, a
    /// warp or team stage): the default.
    Sliced = 0,
    /// Every whole store is written as the sample's slice of its plane.
    Plain = 1,
}

/// The stage the sinks belong to: the one tuple the plan and the class both take, so a class is the plan's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HeldStage {
    /// What the stage ranges over.
    pub unit: HeldUnit,
    /// How the writer lays out the stage's held planes.
    pub layout: HeldLayout,
    /// The bytes the body's frame gives the stage's held values that stay inside one run of its iteration (with its thread-form
    /// factorisations' structs); 0: none.
    pub frame_bytes: i64,
    /// How the stage's writer spells its whole stores.
    pub stores: HeldStores,
}

impl From<HeldUnit> for HeldStage {
    /// The stage over `unit` with contiguous held planes, no frame and sliced stores, the default.
    fn from(unit: HeldUnit) -> HeldStage {
        HeldStage {
            unit,
            layout: HeldLayout::Contiguous,
            frame_bytes: 0,
            stores: HeldStores::Sliced,
        }
    }
}

impl HeldStage {
    /// The stage of the door's record; a null record or a code that names nothing is refused by name.
    fn of_record(stage: *const rw_held_stage) -> R<HeldStage> {
        let Some(stage) = (unsafe { stage.as_ref() }) else {
            return Err(Fault::BadArg("stage is NULL".into()));
        };
        let layout = match stage.layout {
            0 => HeldLayout::Contiguous,
            1 => HeldLayout::ElementMajor,
            other => {
                return refuse(format!(
                    "layout {other} is none of RW_HELD_CONTIGUOUS (0) and RW_HELD_ELEMENT_MAJOR (1)"
                ))
            }
        };
        let stores = match stage.stores {
            0 => HeldStores::Sliced,
            1 => HeldStores::Plain,
            other => {
                return refuse(format!(
                "stores {other} is none of RW_HELD_STORES_SLICED (0) and RW_HELD_STORES_PLAIN (1)"
            ))
            }
        };
        Ok(HeldStage {
            unit: HeldUnit::of_code(stage.unit)?,
            layout,
            frame_bytes: stage.frame_bytes,
            stores,
        })
    }
}

/// The element type of a held plane, as the plane record states it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeldDtype {
    /// The unit's real type.
    Real = 0,
    /// A truth value.
    Bool = 1,
    /// A 32-bit signed integer.
    Int32 = 2,
    /// A 64-bit signed integer.
    Int64 = 3,
    /// A 32-bit unsigned integer.
    Uint32 = 4,
    /// A 64-bit unsigned integer.
    Uint64 = 5,
}

impl HeldDtype {
    /// The plane dtype of the IR dtype `dtype`: every IR dtype has one, a float being the real type.
    fn of(dtype: &str) -> R<HeldDtype> {
        Ok(match dtype {
            "f64" | "f32" => HeldDtype::Real,
            "bool" => HeldDtype::Bool,
            "i32" | "int32" => HeldDtype::Int32,
            "i64" => HeldDtype::Int64,
            "uint32" => HeldDtype::Uint32,
            "uint64" => HeldDtype::Uint64,
            other => {
                return refuse(format!(
                    "a held value of the dtype {other:?}, which no plane dtype holds"
                ))
            }
        })
    }
}

/// One held plane: its name, its element type and unit, and the elements of one slice.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldPlane {
    /// The plane's name, `hd<k>`.
    pub name: String,
    /// The plane dtype it is recorded with.
    pub dtype: HeldDtype,
    /// The IR dtype of the values it holds (a real's width: `f32` and `f64` never share a plane).
    pub element: String,
    /// What one slice stands for.
    pub unit: HeldUnit,
    /// The elements of one slice: the largest value the plane holds.
    pub size: i64,
}

/// Where a value above the threshold lives.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Where {
    /// Read where it lies.
    InMemory,
    /// Written into its one reader's plane: a plane placement put it in, or the slice a store or team store of the whole value
    /// writes.
    Straight,
    /// Computed at each reader's index, inside the reader's element loop (`RW_HELD_CLASS_AT_READER`).
    AtReader,
    /// A transpose a product reads: the product's view of its operand, which lies unchanged in memory until the product.
    View,
    /// In a slice of a held plane.
    Held,
    /// A factorisation: the thread form keeps its struct in the thread as its work, and its parts are read from there.
    Thread,
    /// A product an arm of a select takes into a store's slice under one condition per sample, or that select
    /// (`RW_HELD_CLASS_SELECT_STORE`, see `select_store`).
    SelectStore,
}

/// The select a product is an arm of, the store of the select, and the arm: 1 when the product is the value on a true
/// condition, 2 on a false one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Guard {
    /// The select the product is an arm of.
    select: u32,
    /// The store of the select's value.
    store: u32,
    /// The product's operand position in the select: 1 or 2.
    arm: usize,
}

/// The class a plane serves within one call: the IR dtype of its values (the unit is the stage's, one per call).
type Class = String;

/// What a held entry is: a value, or a carried slot of a loop.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Holder {
    /// A value of the walk.
    Value(u32),
    /// Carry `j` of a loop.
    Slot(Slot),
    /// The parts of a factorisation in the kind of plane `FACTOR_PLANES[k]`.
    Part(u32, usize),
    /// The element-major copy of a value products walk down its columns, read together by the threads of a device stage.
    Copy(u32),
}

/// The values copied for the products that walk them down their columns, each with those product edges.
type Copies = Vec<(u32, Vec<(u32, usize)>)>;

/// A held value or slot with its class, its closed interval of nodes and its elements.
struct Entry {
    /// What is held.
    holder: Holder,
    /// The class of planes it may take.
    class: Class,
    /// The first walk point at which the writer may write its plane and the last at which it may read it.
    interval: (usize, usize),
    /// Its elements.
    size: i64,
}

/// The elements of a node's value.
fn elements(ctx: &Ctx, node: u32) -> i64 {
    ctx.nodes[node as usize].shape.iter().product()
}

/// The elements of the largest matrix that stays in the thread (the core's `held.THREAD_ELEMENTS_MAX`): a writer refuses a
/// larger matrix the plan holds nowhere by this number.
pub const THREAD_ELEMENTS_MAX: i64 = rcore::facts::THREAD_ELEMENTS_MAX;

/// Whether the plan decides where the node's value lives: a matrix (rank 2 or more) of more than `THREAD_ELEMENTS_MAX` elements. A vector
/// is placement's, and stays in the thread when placement leaves it there.
pub(crate) fn is_planned(ctx: &Ctx, node: u32) -> bool {
    ctx.nodes[node as usize].shape.len() >= 2 && elements(ctx, node) > THREAD_ELEMENTS_MAX
}

impl HeldUnit {
    /// The unit of the door's code `code`; a code that names no unit is refused by name.
    fn of_code(code: i32) -> R<HeldUnit> {
        match code {
            0 => Ok(HeldUnit::Sample),
            1 => Ok(HeldUnit::Once),
            2 => Ok(HeldUnit::Key),
            other => refuse(format!(
                "unit {other} is none of RW_HELD_SAMPLE (0), RW_HELD_ONCE (1) and RW_HELD_KEY (2)"
            )),
        }
    }
}

/// The closed span of walk points at which each node is computed: its position at the top of the walk; in a loop's body,
/// the span of every loop whose body holds it (the writer writes a body node in each such loop, so a body that several loops
/// share spans from the first of them to the last).
fn points(graph: &Graph) -> HashMap<u32, Span> {
    let position: HashMap<u32, usize> = graph
        .order
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i))
        .collect();
    let mut points = HashMap::new();
    for &node in &graph.order {
        point_of(graph, &position, node, &mut points);
    }
    points
}

/// The span of `node` (see `points`), its holders' spans found first; a loop's body never holds the loop, so this ends.
fn point_of(
    graph: &Graph,
    position: &HashMap<u32, usize>,
    node: u32,
    points: &mut HashMap<u32, Span>,
) -> Span {
    if let Some(&span) = points.get(&node) {
        return span;
    }
    let scope = graph.scope.get(&node).copied().flatten();
    let others = graph.also_in.get(&node).into_iter().flatten().copied();
    let holders: Vec<u32> = scope.into_iter().chain(others).collect();
    let at = position[&node];
    let span = holders
        .into_iter()
        .map(|lp| point_of(graph, position, lp, points))
        .reduce(hull)
        .unwrap_or((at, at));
    points.insert(node, span);
    span
}

/// Whether the op kind acts on each element alone (a comparison included).
fn is_elementwise(kind: Option<&str>) -> R<bool> {
    let Some(kind) = kind else { return Ok(false) };
    if ELEMENTWISE.contains(&kind) {
        return Ok(true);
    }
    for list in ["COMPARE", "ELEMENTWISE_BINARY", "UNARY_MATH"] {
        let kinds = raptor_ir::consts::names(list)
            .ok_or_else(|| Fault::Refused(format!("the core lists no {list} kinds")))?;
        if kinds.contains(&kind) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether each element of `v` at an index is one scalar expression of its operands' elements, so its reader can compute it
/// there: an elementwise op or a select, a splat (its scalar), a transpose (its operand at the swapped index) and the outer
/// product of two vectors (`a[r] * b[c]`).
fn is_index_form(ctx: &Ctx, v: u32) -> R<bool> {
    let kind = kind_of(ctx, v)?;
    Ok(match kind.as_deref() {
        Some("splat" | "transpose") => true,
        Some("outer") => ctx.nodes[v as usize]
            .ops
            .iter()
            .all(|&o| ctx.nodes[o as usize].shape.len() == 1),
        other => is_elementwise(other)?,
    })
}

/// Whether the reader is a store or team store of a whole value into the plane its `name` field names.
fn is_store(ctx: &Ctx, reader: u32) -> R<bool> {
    Ok(is_a(ctx, reader, "TeamStore")
        || is_a(ctx, reader, "TeamCopy")
        || is_update_of(ctx, reader, "store")?
        || is_a(ctx, reader, "Assign"))
}

/// Whether the use `u` of `v` reads `v` at the index it writes: a store or team store of the whole value that `v` does not
/// read (R1), an elementwise reader of `v`'s shape, or a transpose that is not a product's view.
fn reads_at_index(ctx: &Ctx, graph: &Graph, v: u32, u: &Use) -> R<bool> {
    if u.kind != Kind::Operand {
        return Ok(false);
    }
    let reader = u.user;
    if is_store(ctx, reader)? {
        return Ok(u.k == 0 && !reads_prior(ctx, graph, &ctx.str_field(reader, "name")?)?);
    }
    if !is_index_form(ctx, reader)? || kind_of(ctx, reader)?.as_deref() == Some("outer") {
        return Ok(false);
    }
    if kind_of(ctx, reader)?.as_deref() == Some("transpose") {
        return Ok(!is_view(ctx, graph, reader)?);
    }
    Ok(ctx.nodes[reader as usize].shape == ctx.nodes[v as usize].shape)
}

/// Whether the node is a factorisation the core lists in `LINALG_IN_PLACE`: one the library factors in place in its own
/// matrix storage, which its matrix operand can be written straight into.
fn takes_operand_into_storage(ctx: &Ctx, node: u32) -> R<bool> {
    let Some(kind) = kind_of(ctx, node)? else {
        return Ok(false);
    };
    let in_place = raptor_ir::consts::names("LINALG_IN_PLACE")
        .ok_or(Fault::Refused("the core lists no LINALG_IN_PLACE".into()))?;
    Ok(in_place.contains(&kind.as_str()))
}

/// Whether the use is a product's read of its operand.
fn is_product_read(ctx: &Ctx, u: &Use) -> R<bool> {
    Ok(u.kind == Kind::Operand && matches!(kind_of(ctx, u.user)?.as_deref(), Some("mm" | "mv")))
}

/// The product edges that walk `x` down its columns, each the product and the operand it reads `x` at: the matrix of an `mm`
/// or `mv` read through a transpose the plan reads as the product's view (VIEW) as the left operand, or the plain right
/// operand of an `mm`. A plain left operand and a transposed right operand are walked along their rows.
fn column_walks(ctx: &Ctx, graph: &Graph, stage: HeldStage, x: u32) -> R<Vec<(u32, usize)>> {
    let mut walks = vec![];
    for u in graph.users(x).iter().filter(|u| u.kind == Kind::Operand) {
        match kind_of(ctx, u.user)?.as_deref() {
            Some("mm") if u.k == 1 => walks.push((u.user, 1)),
            // a transpose the plan holds is read from its own element-major plane, not through the copy
            Some("transpose") if where_of(ctx, graph, stage, u.user)? == Where::View => {
                for p in graph.users(u.user) {
                    if p.kind == Kind::Operand && p.k == 0 && is_product_read(ctx, p)? {
                        walks.push((p.user, 0));
                    }
                }
            }
            _ => {}
        }
    }
    walks.sort_by_key(|&(p, k)| (graph.order.iter().position(|&n| n == p), k));
    walks.dedup();
    Ok(walks)
}

/// The product edges that read the copy of `x` the plan makes, in the walk's order. A product walks its right operand (and a
/// transposed left operand) down the columns; where each sample's matrix lies whole and one thread runs each sample, every
/// step of that walk reads a new cache line per sample, while a copy laid out element by element is read together by the
/// threads in any order. So on a stage whose held planes are element-major, a rank-two value the plan decides (more
/// elements than the thread keeps: the copy is measured faster at every such size) that lies in a plane laid out by sample
/// (a team read, differing per sample), made at the top of the walk (one made in a loop's body would be copied in every
/// trip), and that products walk down its columns is copied once; none on any other stage or value.
fn copied_walks(ctx: &Ctx, graph: &Graph, stage: HeldStage, x: u32) -> R<Vec<(u32, usize)>> {
    // on such a stage only a team plane keeps each sample's matrix whole; inputs, states and held planes lie element-major
    let by_sample = is_a(ctx, x, "TeamRead");
    let large = ctx.nodes[x as usize].shape.len() == 2 && is_planned(ctx, x);
    let at_top = graph.scope.get(&x).copied().flatten().is_none();
    let copied = stage.layout == HeldLayout::ElementMajor && by_sample && large && at_top;
    if !copied || !per_sample(ctx, x)? {
        return Ok(vec![]);
    }
    column_walks(ctx, graph, stage, x)
}

/// Whether the transpose `t` is read by a product, which reads it as its view of `t`'s operand.
fn is_view(ctx: &Ctx, graph: &Graph, t: u32) -> R<bool> {
    for u in graph.users(t) {
        if is_product_read(ctx, u)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Whether every plane the expression of `v` reads is left unchanged between `v`'s point of the walk and `reader`'s: no store
/// or team store into it lies between them, so computing `v` again at `reader`, or reading through a view there, gives the
/// value `v` has at its own point.
fn unchanged_until(ctx: &Ctx, graph: &Graph, v: u32, reader: u32) -> R<bool> {
    let position = |n: u32| graph.order.iter().position(|&m| m == n);
    let (Some(from), Some(to)) = (position(v), position(reader)) else {
        return Ok(true);
    };
    let read: HashSet<String> = Graph::build(ctx, &[v])?
        .order
        .into_iter()
        .filter(|&n| is_a(ctx, n, "Leaf") || is_a(ctx, n, "TeamRead"))
        .filter_map(|n| ctx.str_field(n, "name").ok())
        .collect();
    for &node in &graph.order[from..to] {
        if is_store(ctx, node)? && read.contains(&ctx.str_field(node, "name")?) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether `v` is computed at its readers' index (AT_READER): a rank-two index form every reader reads at the index it
/// writes, with every plane it reads unchanged until each reader; read by several readers, only a kind the core lists as
/// worth computing again (`RECOMPUTED_AT_READERS`) whose operands are each read where they lie (in memory, held, a vector or a
/// value the thread keeps), so computing it at each reader costs a few operations per element, no more than a plane's read.
fn at_readers(ctx: &Ctx, graph: &Graph, stage: HeldStage, v: u32) -> R<bool> {
    let users = graph.users(v);
    if users.is_empty() || ctx.nodes[v as usize].shape.len() != 2 || !is_index_form(ctx, v)? {
        return Ok(false);
    }
    for u in users {
        if !reads_at_index(ctx, graph, v, u)? || !unchanged_until(ctx, graph, v, u.user)? {
            return Ok(false);
        }
    }
    if users.len() == 1 {
        return Ok(true);
    }
    let recomputed = raptor_ir::consts::names("RECOMPUTED_AT_READERS").ok_or(Fault::Refused(
        "the core lists no RECOMPUTED_AT_READERS kinds".into(),
    ))?;
    if !kind_of(ctx, v)?.is_some_and(|k| recomputed.contains(&k.as_str())) {
        return Ok(false);
    }
    for &o in &ctx.nodes[v as usize].ops {
        if is_planned(ctx, o) && where_of(ctx, graph, stage, o)? == Where::AtReader {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether the unit reads the prior value of the plane `plane` anywhere, the stored value's own expression or any other reader
/// (R1: a value is written in place only when nothing reads the plane afterwards in its old meaning).
fn reads_prior(ctx: &Ctx, graph: &Graph, plane: &str) -> R<bool> {
    Ok(graph.order.iter().any(|&node| {
        is_a(ctx, node, "Leaf") && ctx.str_field(node, "name").is_ok_and(|name| name == plane)
    }))
}

/// Whether every read of the prior value of `plane` in the unit is made ahead of `store`, the store of `v` into it, so writing
/// `v` straight leaves each as it was (R1): a leaf of the plane is read only by values the plan holds, each at the top of the
/// walk, outside `v`'s expression and at a point before the store's (a held value is made once, at its point). A store in a
/// loop's body is read again by the next trip, and a value computed at its reader or written into a sink reads the plane at
/// that reader's point, so either leaves the store held.
fn read_ahead_of(
    ctx: &Ctx,
    graph: &Graph,
    stage: HeldStage,
    v: u32,
    store: u32,
    plane: &str,
) -> R<bool> {
    if !reads_prior(ctx, graph, plane)? {
        return Ok(true);
    }
    let top = |n: u32| graph.scope.get(&n).copied().flatten().is_none();
    if !top(store) {
        return Ok(false);
    }
    let own: HashSet<u32> = Graph::build(ctx, &[v])?.order.into_iter().collect();
    let at = points(graph);
    let Some(&(stored_at, _)) = at.get(&store) else {
        return Ok(false);
    };
    for &leaf in &graph.order {
        let named = ctx.str_field(leaf, "name").is_ok_and(|name| name == plane);
        if !is_a(ctx, leaf, "Leaf") || !named {
            continue;
        }
        for u in graph.users(leaf) {
            let r = u.user;
            let ahead = u.kind == Kind::Operand
                && top(r)
                && !own.contains(&r)
                && at.get(&r).is_some_and(|&(_, last)| last < stored_at)
                && is_planned(ctx, r);
            if !ahead || where_of(ctx, graph, stage, r)? != Where::Held {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Whether placement put the slot `j` of the loop `lp` in a plane: its initial or its next value is placed there.
fn is_placed_slot(ctx: &Ctx, lp: u32, j: usize) -> R<bool> {
    let placed = |values: Vec<u32>| values.get(j).map_or(Ok(false), |&v| is_a_resident(ctx, v));
    Ok(placed(inits(ctx, lp)?)? || placed(nexts(ctx, lp)?)?)
}

/// Whether slot `j` of the loop `lp` passes its initial value through every trip unchanged and that value is in memory (a
/// plane read, a placed value, a constant table): the slot is read where its initial value lies, so it takes no plane.
fn is_unchanged_in_memory(
    ctx: &Ctx,
    graph: &Graph,
    stage: HeldStage,
    lp: u32,
    j: usize,
) -> R<bool> {
    let unchanged = carries(ctx, lp)?[j] == nexts(ctx, lp)?[j];
    Ok(unchanged && where_of(ctx, graph, stage, inits(ctx, lp)?[j])? == Where::InMemory)
}

/// The loop and slot whose value `v` is, when `v` is the value a loop leaves in one of its slots.
fn slot_left(ctx: &Ctx, v: u32) -> Option<Slot> {
    let j = literal_int(ctx, v).filter(|_| is_a(ctx, v, "LoopValue"))?;
    Some((ctx.nodes[v as usize].ops[0], j as usize))
}

/// Whether the plan holds slot `j` of the loop `lp` in a plane of its own: a slot placement left, of a carry the plan decides,
/// that does not pass a value in memory through unchanged. Placing puts the slot's initial value in that plane, after which the
/// slot reads as placed (`is_placed_slot`).
fn is_held_slot(ctx: &Ctx, graph: &Graph, stage: HeldStage, lp: u32, j: usize) -> R<bool> {
    Ok(!is_placed_slot(ctx, lp, j)?
        && is_planned(ctx, carries(ctx, lp)?[j])
        && !is_unchanged_in_memory(ctx, graph, stage, lp, j)?)
}

/// Whether `v` is the value a loop leaves in a slot that lies in a plane, placement's or the plan's, which it is read from where
/// it lies: the same answer when the plan is counted and on the placed sinks, where the plan's slot reads as placed.
fn is_value_of_slot_in_plane(ctx: &Ctx, graph: &Graph, stage: HeldStage, v: u32) -> R<bool> {
    let Some((lp, j)) = slot_left(ctx, v) else {
        return Ok(false);
    };
    Ok(is_placed_slot(ctx, lp, j)? || is_held_slot(ctx, graph, stage, lp, j)?)
}

/// The row of `LINALG_HELD_PARTS` the factorisation `f` takes: its kind, an `eigh` none of whose readers takes its vectors being
/// `eigh_values`.
fn parts_kind(ctx: &Ctx, graph: &Graph, f: u32) -> R<String> {
    let kind = kind_of(ctx, f)?.unwrap_or_default();
    if kind != "eigh" {
        return Ok(kind);
    }
    for u in graph.users(f) {
        if kind_of(ctx, u.user)?.as_deref() == Some("eigh_v") {
            return Ok(kind);
        }
    }
    Ok("eigh_values".into())
}

/// The elements of each kind of plane of `FACTOR_PLANES` the factorisation `f` takes (0 where it has no part): the sums of the
/// extents of its rows in the core's table `LINALG_HELD_PARTS` (kind, part, plane, extent); none when the table has no row for
/// it (QR, which only a team works).
fn factor_sizes(ctx: &Ctx, graph: &Graph, f: u32) -> R<Option<[i64; 3]>> {
    let key = parts_kind(ctx, graph, f)?;
    let n = ctx.nodes[f as usize].shape[0];
    let table = raptor_ir::consts::names("LINALG_HELD_PARTS")
        .ok_or(Fault::Refused("the core lists no LINALG_HELD_PARTS".into()))?;
    let (mut sizes, mut found) = ([0; 3], false);
    for row in table.chunks(4) {
        let &[kind, part, plane, extent] = row else {
            return refuse("LINALG_HELD_PARTS is not rows of kind, part, plane and extent");
        };
        if kind != key {
            continue;
        }
        let Some(at) = FACTOR_PLANES.iter().position(|&p| p == plane) else {
            return refuse(format!(
                "part {part:?} of {kind:?} takes the plane {plane:?}, none of {FACTOR_PLANES:?}"
            ));
        };
        sizes[at] += match extent {
            "n*n" => n * n,
            "n" => n,
            "1" => 1,
            other => {
                return refuse(format!(
                    "part {part:?} of {kind:?} has the extent {other:?}, none of n*n, n and 1"
                ))
            }
        };
        found = true;
    }
    Ok(found.then_some(sizes))
}

/// The planes the factorisation `v` takes when its parts are held: a factorisation made at the top, of more elements than the
/// thread keeps, of an operand that differs per sample, that a loop reads (a factor of a sample-free operand, one the thread
/// keeps and one a loop makes again in every step keep today's form); none for any other node.
fn held_factor(ctx: &Ctx, graph: &Graph, v: u32) -> R<Option<[i64; 3]>> {
    let factorisation = kind_of(ctx, v)?
        .as_deref()
        .is_some_and(|k| factorisations().contains(&k));
    if !factorisation || elements(ctx, v) <= THREAD_ELEMENTS_MAX {
        return Ok(None);
    }
    let at_top = graph.scope.get(&v).copied().flatten().is_none();
    let looped = graph
        .users(v)
        .iter()
        .any(|u| u.kind == Kind::Boundary && is_a(ctx, u.user, "Loop"));
    if !at_top || !looped || !per_sample(ctx, ctx.nodes[v as usize].ops[0])? {
        return Ok(None);
    }
    factor_sizes(ctx, graph, v)
}

/// Where the value `v` above the threshold lives (the classes are tried in order, HELD last).
fn where_of(ctx: &Ctx, graph: &Graph, stage: HeldStage, v: u32) -> R<Where> {
    let kind = kind_of(ctx, v)?;
    if kind
        .as_deref()
        .is_some_and(|k| factorisations().contains(&k))
    {
        return Ok(Where::Thread);
    }
    let node = &ctx.nodes[v as usize];
    let table = kind.as_deref() == Some("vec")
        && node.shape.len() == 2
        && node.ops.iter().all(|&o| is_a(ctx, o, "Const"));
    let placed = is_a_resident(ctx, v)? || is_value_of_slot_in_plane(ctx, graph, stage, v)?;
    if is_a(ctx, v, "Leaf") || is_a(ctx, v, "TeamRead") || placed || table {
        return Ok(Where::InMemory);
    }
    if select_store(ctx, graph, stage, v)?.is_some() {
        return Ok(Where::SelectStore);
    }
    if let [only] = graph.users(v) {
        if only.kind == Kind::Operand && only.k == 0 && is_a_resident(ctx, only.user)? {
            // placement put the value in a plane: it is written there, never held
            return Ok(Where::Straight);
        }
        // a store writes its slice: a library result into a team plane through an item of the slice, and an index form by
        // the store's loop at each index (R1: never into a plane its expression reads)
        let team = is_a(ctx, only.user, "TeamStore") || is_a(ctx, only.user, "TeamCopy");
        let library = team && kind.as_deref().is_some_and(is_library_result);
        let by_index = is_index_form(ctx, v)? && is_store(ctx, only.user)?;
        // a factorisation copies its operand into its own matrix storage and works there: an index form only it reads is
        // written straight into that storage (the thread's struct, or the held factor's real plane)
        let into_factor = only.kind == Kind::Operand
            && only.k == 0
            && ctx.nodes[v as usize].shape.len() == 2
            && is_index_form(ctx, v)?
            && takes_operand_into_storage(ctx, only.user)?;
        if into_factor {
            return Ok(Where::Straight);
        }
        if only.kind == Kind::Operand && only.k == 0 && (library || by_index) {
            let plane = ctx.str_field(only.user, "name")?;
            if read_ahead_of(ctx, graph, stage, v, only.user, &plane)? {
                return Ok(Where::Straight);
            }
        }
    }
    if at_readers(ctx, graph, stage, v)? {
        return Ok(Where::AtReader);
    }
    if kind.as_deref() == Some("transpose") && is_view(ctx, graph, v)? {
        let operand = ctx.nodes[v as usize].ops[0];
        let mut fits =
            !is_planned(ctx, operand) || where_of(ctx, graph, stage, operand)? != Where::AtReader;
        for u in graph.users(v) {
            let read = is_product_read(ctx, u)? || reads_at_index(ctx, graph, v, u)?;
            fits &= read && unchanged_until(ctx, graph, v, u.user)?;
        }
        if fits {
            return Ok(Where::View);
        }
    }
    Ok(Where::Held)
}

/// The guard of `node` when it is a product a select takes into a store, or that select: on a stage whose stores are plain,
/// a planned `mm` or `mv` whose one use is an arm of a select whose condition has one value per sample (rank 0) and whose
/// other arm is a constant of the select's shape or a splat of a rank-0 constant, the select's one use the value of an
/// output store of the whole value (a store update or an assignment, never a team store or copy) into a plane the
/// select's expression does not read (R1). The writer then writes the product's call into the store's slice when the
/// condition picks it and the constant otherwise, so neither the product nor the select needs a plane.
fn select_store(ctx: &Ctx, graph: &Graph, stage: HeldStage, node: u32) -> R<Option<Guard>> {
    if stage.stores != HeldStores::Plain {
        return Ok(None);
    }
    if kind_of(ctx, node)?.as_deref() == Some("select") {
        for arm in [1, 2] {
            let product = ctx.nodes[node as usize].ops[arm];
            if let Some(guard) = product_guard(ctx, graph, stage, product)? {
                if guard.select == node {
                    return Ok(Some(guard));
                }
            }
        }
        return Ok(None);
    }
    product_guard(ctx, graph, stage, node)
}

/// The guard of the product `p` (see `select_store`); `stage`'s stores are plain.
fn product_guard(ctx: &Ctx, graph: &Graph, stage: HeldStage, p: u32) -> R<Option<Guard>> {
    let product = matches!(kind_of(ctx, p)?.as_deref(), Some("mm" | "mv"));
    let [arm] = graph.users(p) else {
        return Ok(None);
    };
    let select = arm.user;
    let is_arm = arm.kind == Kind::Operand && (arm.k == 1 || arm.k == 2);
    if !product
        || !is_planned(ctx, p)
        || !is_arm
        || kind_of(ctx, select)?.as_deref() != Some("select")
    {
        return Ok(None);
    }
    let ops = &ctx.nodes[select as usize].ops;
    if !ctx.nodes[ops[0] as usize].shape.is_empty() || !is_constant_of(ctx, ops[3 - arm.k], select)?
    {
        return Ok(None);
    }
    let [store] = graph.users(select) else {
        return Ok(None);
    };
    // a team store or copy is an update of the store op too, but writes the team's plane, not the sample's slice
    let team = is_a(ctx, store.user, "TeamStore") || is_a(ctx, store.user, "TeamCopy");
    let output =
        !team && (is_update_of(ctx, store.user, "store")? || is_a(ctx, store.user, "Assign"));
    if store.kind != Kind::Operand || store.k != 0 || !output {
        return Ok(None);
    }
    let plane = ctx.str_field(store.user, "name")?;
    if !read_ahead_of(ctx, graph, stage, select, store.user, &plane)? {
        return Ok(None);
    }
    Ok(Some(Guard {
        select,
        store: store.user,
        arm: arm.k,
    }))
}

/// Whether `arm` is one value at every element of `select`: a constant of its shape, or a splat of a rank-0 constant.
fn is_constant_of(ctx: &Ctx, arm: u32, select: u32) -> R<bool> {
    let shaped = ctx.nodes[arm as usize].shape == ctx.nodes[select as usize].shape;
    if is_a(ctx, arm, "Const") {
        return Ok(shaped);
    }
    let scalar = ctx.nodes[arm as usize].ops.first().copied();
    let splat_of_constant = kind_of(ctx, arm)?.as_deref() == Some("splat")
        && scalar.is_some_and(|k| is_a(ctx, k, "Const") && ctx.nodes[k as usize].shape.is_empty());
    Ok(shaped && splat_of_constant)
}

/// The closed span of walk points at which the writer computes a node: where it may read the node's operands and write its value.
type Span = (usize, usize);

/// The smallest span holding both.
fn hull(a: Span, b: Span) -> Span {
    (a.0.min(b.0), a.1.max(b.1))
}

/// The structural key of every node of the walk, the key the walk the text is written from merges equal values by.
fn keys_of(ctx: &Ctx, graph: &Graph) -> R<HashMap<u32, i64>> {
    let keys = ctx.structural_keys(&graph.order)?;
    Ok(graph.order.iter().copied().zip(keys).collect())
}

/// The dispatches the writer may write in one switch, at the first one's point: those of one scope whose selectors are one
/// value and whose operand counts agree, each group in walk order (the writer's groups are parts of these).
fn selector_groups(ctx: &Ctx, graph: &Graph, keys: &HashMap<u32, i64>) -> Vec<Vec<u32>> {
    let mut groups: BTreeMap<(Option<u32>, i64, usize), Vec<u32>> = BTreeMap::new();
    for &node in &graph.order {
        let operands = &ctx.nodes[node as usize].ops;
        let selector = operands.first().and_then(|s| keys.get(s));
        let (true, Some(&selector)) = (is_a(ctx, node, "Dispatch"), selector) else {
            continue;
        };
        let scope = graph.scope.get(&node).copied().flatten();
        groups
            .entry((scope, selector, operands.len()))
            .or_default()
            .push(node);
    }
    groups.into_values().collect()
}

/// The span of every node of the walk. A node is computed at its own point, with three exceptions the writer makes:
/// - a group of dispatches of one selector is written in one switch at its first member's point, and every node its arms read
///   may be computed inside a case or ahead of the switch: each spans the group's points;
/// - nodes of one structural key are one value of the walk, written at the first and read at every one's point: each spans all;
/// - a node with no home (not in `homed`) is computed inside whoever reads it: it spans to its last reader's span.
fn spans(
    ctx: &Ctx,
    graph: &Graph,
    points: &HashMap<u32, Span>,
    homed: &HashSet<u32>,
    keys: &HashMap<u32, i64>,
) -> HashMap<u32, Span> {
    let mut spans: HashMap<u32, Span> = graph.order.iter().map(|&n| (n, points[&n])).collect();
    for group in selector_groups(ctx, graph, keys) {
        let at = group.iter().map(|m| points[m]).fold((usize::MAX, 0), hull);
        let (mut stack, mut seen) = (group.clone(), HashSet::new());
        while let Some(node) = stack.pop() {
            let Some(span) = spans.get_mut(&node).filter(|_| seen.insert(node)) else {
                continue;
            };
            *span = hull(*span, at);
            let operands = &ctx.nodes[node as usize].ops;
            let read = if group.contains(&node) {
                &operands[1..]
            } else {
                &operands[..]
            };
            stack.extend(read.iter().copied());
        }
    }
    let mut values: HashMap<i64, Vec<u32>> = HashMap::new();
    for &node in &graph.order {
        if !is_a(ctx, node, "Sink") {
            values.entry(keys[&node]).or_default().push(node);
        }
    }
    for nodes in values.values().filter(|nodes| nodes.len() > 1) {
        let at = nodes.iter().map(|n| spans[n]).fold((usize::MAX, 0), hull);
        for &node in nodes {
            spans.insert(node, at);
        }
    }
    for &node in graph.order.iter().rev() {
        if homed.contains(&node) {
            continue;
        }
        let last = graph
            .users(node)
            .iter()
            .filter_map(|u| spans.get(&u.user))
            .fold(spans[&node].1, |last, s| last.max(s.1));
        spans.insert(node, (spans[&node].0, last));
    }
    spans
}

/// The closed span over which the writer may write or read the value of `v`: its own span and the spans of its readers.
fn reach(graph: &Graph, spans: &HashMap<u32, Span>, v: u32) -> Span {
    graph
        .users(v)
        .iter()
        .filter_map(|u| spans.get(&u.user))
        .fold(spans[&v], |at, &s| (at.0, at.1.max(s.1)))
}

/// The closed interval of the slot `j` of the loop `lp`: the writer writes its initial value into the slot's plane where that
/// value is made, and reads every value the loop leaves in the slot from the slot's plane, so it runs from the initial value's
/// span to the last read of those values, and over the loop.
fn slot_interval(
    ctx: &Ctx,
    graph: &Graph,
    spans: &HashMap<u32, Span>,
    (lp, j): Slot,
    init: u32,
) -> Span {
    let at = spans[&lp];
    let mut interval = hull(at, spans.get(&init).copied().unwrap_or(at));
    for &v in &graph.order {
        if slot_left(ctx, v) == Some((lp, j)) {
            interval = hull(interval, reach(graph, spans, v));
        }
    }
    interval
}

/// The twin of every node of the walk that has an earlier one of its structural key, the key the IR gives a value traced
/// twice and the walk the text is written from merges by: the earlier node. Only a node at the top of the walk, neither a sink
/// nor a loop and read by no loop or loop body, is folded, as a loop's body holds its nodes by identity.
fn twins(ctx: &Ctx, graph: &Graph, keys: &HashMap<u32, i64>) -> HashMap<u32, u32> {
    let (mut first, mut twins) = (HashMap::new(), HashMap::new());
    for &node in &graph.order {
        let at_top =
            |n: u32| graph.scope.get(&n).copied().flatten().is_none() && !is_a(ctx, n, "Loop");
        let foldable = at_top(node)
            && !is_a(ctx, node, "Sink")
            && graph.users(node).iter().all(|u| at_top(u.user));
        if !foldable {
            continue;
        }
        let earliest = *first.entry(keys[&node]).or_insert(node);
        if earliest != node {
            twins.insert(node, earliest);
        }
    }
    twins
}

/// The graph with every node that has a twin folded into it: its uses become the twin's, a use by a folded node becomes a use
/// by its twin, and it leaves the order. The plan then speaks of values, one per key, as the text does.
fn one_per_value(graph: Graph, twins: &HashMap<u32, u32>) -> Graph {
    if twins.is_empty() {
        return graph;
    }
    let of = |n: u32| twins.get(&n).copied().unwrap_or(n);
    let mut users: HashMap<u32, Vec<Use>> = HashMap::new();
    for (node, uses) in graph.users {
        let into = users.entry(of(node)).or_default();
        for usage in uses {
            let usage = Use {
                user: of(usage.user),
                ..usage
            };
            let known = into
                .iter()
                .any(|u| u.user == usage.user && u.k == usage.k && u.kind == usage.kind);
            if !known {
                into.push(usage);
            }
        }
    }
    Graph {
        order: graph
            .order
            .into_iter()
            .filter(|n| !twins.contains_key(n))
            .collect(),
        users,
        scope: graph.scope,
        also_in: graph.also_in,
        loops: graph.loops,
    }
}

/// The held values the body's frame holds instead of a plane.
type Framed = HashSet<u32>;

/// What a plan put in the body's frame, how many values and their bytes summed with no reuse, and the products it gave no
/// plane because a select takes them into a store under one condition per sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldFrame {
    /// The values the frame holds.
    pub values: usize,
    /// Their bytes, each value its own array.
    pub bytes: i64,
    /// The products of class `RW_HELD_CLASS_SELECT_STORE`.
    pub guarded: usize,
}

/// The bytes one element of the dtype takes.
fn element_bytes(dtype: &str) -> R<i64> {
    Ok(match HeldDtype::of(dtype)? {
        HeldDtype::Bool => 1,
        HeldDtype::Int32 | HeldDtype::Uint32 => 4,
        HeldDtype::Int64 | HeldDtype::Uint64 => 8,
        HeldDtype::Real if dtype == "f32" => 4,
        HeldDtype::Real => 8,
    })
}

/// Whether the node lies in the body of the loop `lp`, at any depth.
fn inside(graph: &Graph, node: u32, lp: u32) -> bool {
    let mut at = node;
    while let Some(Some(outer)) = graph.scope.get(&at) {
        if *outer == lp {
            return true;
        }
        at = *outer;
    }
    false
}

/// The held values of `held` (with their closed intervals) the body's frame holds instead of a plane, on a stage with frame
/// bytes: a value every reader of which lies in the loop body it lies in, whose interval holds no point of a loop it does not
/// lie in. A carried slot, its next value and a factorisation's parts are never offered. The stage's thread-form
/// factorisations' structs take their bytes first; the values are then taken in walk order while their bytes, summed with no
/// reuse (each value is its own array), stay within what is left. The value that would pass it, and every one after it, stays
/// in a plane, even one small enough to fit. Within a loop body the walk gives every node the point of its outermost loop, so a
/// value in a loop body that holds another loop always stays in a plane.
fn framed(
    ctx: &Ctx,
    graph: &Graph,
    stage: HeldStage,
    (held, intervals): (&[u32], &HashMap<u32, Span>),
    points: &HashMap<u32, Span>,
) -> R<Framed> {
    let mut framed = HashSet::new();
    if stage.frame_bytes <= 0 {
        return Ok(framed);
    }
    let mut left = stage.frame_bytes;
    for &v in &graph.order {
        if let Some(kind) = kind_of(ctx, v)? {
            if factorisations().contains(&kind.as_str()) && held_factor(ctx, graph, v)?.is_none() {
                left -= crate::working_set::linalg_bytes(ctx, v, &kind)?;
            }
        }
    }
    for &v in held {
        let scope = graph.scope.get(&v).copied().flatten();
        let one_body = graph
            .users(v)
            .iter()
            .all(|u| graph.scope.get(&u.user).copied().flatten() == scope);
        let (from, to) = intervals[&v];
        let crosses = graph.loops.iter().any(|&lp| {
            let (first, last) = points[&lp];
            first <= to && from <= last && !inside(graph, v, lp)
        });
        if !one_body || crosses {
            continue;
        }
        let bytes = elements(ctx, v) * element_bytes(&ctx.nodes[v as usize].dtype)?;
        if bytes > left {
            break;
        }
        left -= bytes;
        framed.insert(v);
    }
    Ok(framed)
}

/// What the plan finds under the sinks: the held entries, the walk with one node per value, the copies, the values the frame
/// holds and the twin of every folded node.
struct Found {
    /// The held values and slots, each with its class and interval.
    entries: Vec<Entry>,
    /// The walk with every twin folded into its earlier node.
    graph: Graph,
    /// The values copied for the products that walk them down their columns.
    copies: Copies,
    /// The held values the body's frame holds instead of a plane.
    framed: Framed,
    /// The earlier node of every folded node.
    twins: HashMap<u32, u32>,
}

/// The held values and slots under the sinks, each with its class and interval, one per value.
fn entries(ctx: &Ctx, sinks: &[u32], stage: HeldStage) -> R<Found> {
    let graph = Graph::build(ctx, sinks)?;
    let keys = keys_of(ctx, &graph)?;
    let twins = twins(ctx, &graph, &keys);
    let graph = one_per_value(graph, &twins);
    let points = points(&graph);
    let class = |node: u32| -> Class { ctx.nodes[node as usize].dtype.clone() };
    let (mut slot_nodes, mut next_values) = (HashSet::new(), HashSet::new());
    let mut slots = vec![];
    for &lp in &graph.loops {
        for (j, ((carry, next), init)) in carries(ctx, lp)?
            .into_iter()
            .zip(nexts(ctx, lp)?)
            .zip(inits(ctx, lp)?)
            .enumerate()
        {
            slot_nodes.insert(carry);
            if is_placed_slot(ctx, lp, j)? {
                // the slot and its next value are placement's
                slot_nodes.insert(next);
                continue;
            }
            if !is_held_slot(ctx, &graph, stage, lp, j)? {
                continue;
            }
            // a next value several loops of one body share is the next value of each of their slots
            let shared = next_values.contains(&next);
            let next = (next != carry && (slot_nodes.insert(next) || shared)).then_some(next);
            next_values.extend(next);
            let init = twins.get(&init).copied().unwrap_or(init);
            slots.push(((lp, j), carry, next, init));
        }
    }
    let (mut held, mut factors, mut homed) = (vec![], vec![], HashSet::new());
    for &v in &graph.order {
        if is_a(ctx, v, "Sink") || is_a(ctx, v, "Loop") || slot_nodes.contains(&v) {
            homed.insert(v);
            continue;
        }
        if let Some(sizes) = held_factor(ctx, &graph, v)? {
            homed.insert(v);
            factors.push((v, sizes));
            continue;
        }
        if !is_planned(ctx, v) {
            continue;
        }
        let place = where_of(ctx, &graph, stage, v)?;
        if !matches!(
            place,
            Where::Straight | Where::AtReader | Where::View | Where::SelectStore
        ) {
            homed.insert(v);
        }
        if place == Where::Held {
            held.push(v);
        }
    }
    let spans = spans(ctx, &graph, &points, &homed, &keys);
    let mut values: HashMap<i64, Vec<u32>> = HashMap::new();
    for &node in &graph.order {
        values.entry(keys[&node]).or_default().push(node);
    }
    // a value is read wherever a node of its key is read, the walk the text is written from having one node per key
    let mut intervals: HashMap<u32, Span> = held
        .iter()
        .chain(factors.iter().map(|(f, _)| f))
        .map(|&v| {
            let at = values[&keys[&v]]
                .iter()
                .map(|&m| reach(&graph, &spans, m))
                .fold(spans[&v], hull);
            (v, at)
        })
        .collect();
    let (mut found, mut next_at) = (vec![], HashMap::new());
    for (slot, carry, next, init) in slots {
        let interval = slot_interval(ctx, &graph, &spans, slot, init);
        // a held initial value is the plane the writer reads the slot through, so it lives as long as the slot
        if let Some(at) = intervals.get_mut(&init) {
            *at = hull(*at, interval);
        }
        found.push(Entry {
            holder: Holder::Slot(slot),
            class: class(carry),
            interval,
            size: elements(ctx, carry),
        });
        if let Some(next) = next {
            if let Some(&at) = next_at.get(&next) {
                let entry: &mut Entry = &mut found[at];
                entry.interval = hull(entry.interval, interval);
            } else {
                next_at.insert(next, found.len());
                found.push(Entry {
                    holder: Holder::Value(next),
                    class: class(next),
                    interval,
                    size: elements(ctx, next),
                });
            }
        }
    }
    let framed = framed(ctx, &graph, stage, (&held, &intervals), &points)?;
    for v in held.into_iter().filter(|v| !framed.contains(v)) {
        found.push(Entry {
            holder: Holder::Value(v),
            class: class(v),
            interval: intervals[&v],
            size: elements(ctx, v),
        });
    }
    for (f, sizes) in factors {
        for (k, size) in sizes.into_iter().enumerate().filter(|&(_, size)| size > 0) {
            // the head factors in place, then every step reads the parts; the working reals serve the factorisation alone
            let (class, interval) = match FACTOR_PLANES[k] {
                "int32" => ("int32".to_string(), intervals[&f]),
                _ if k == WORK => (class(f), spans[&f]),
                _ => (class(f), intervals[&f]),
            };
            found.push(Entry {
                holder: Holder::Part(f, k),
                class,
                interval,
                size,
            });
        }
    }
    let mut copies = vec![];
    for &x in &graph.order {
        let walks = copied_walks(ctx, &graph, stage, x)?;
        let Some(&(first, _)) = walks.first() else {
            continue;
        };
        // made ahead of the first product that reads it, at the top, and read by every one of them
        let interval = walks
            .iter()
            .fold(spans[&first], |at, (p, _)| hull(at, spans[p]));
        found.push(Entry {
            holder: Holder::Copy(x),
            class: class(x),
            interval,
            size: elements(ctx, x),
        });
        copies.push((x, walks));
    }
    Ok(Found {
        entries: found,
        graph,
        copies,
        framed,
        twins,
    })
}

/// The next name `hd<k>` that no taken name and no plane under the sinks has.
fn fresh_name(next: &mut usize, avoid: &HashSet<String>) -> String {
    loop {
        let name = format!("{HELD_PREFIX}{next}");
        *next += 1;
        if !avoid.contains(&name) {
            return name;
        }
    }
}

/// The planes of the entries: within each class, the lowest plane whose last interval ends before the entry's starts (R2:
/// closed intervals, so a result never shares a plane with an operand), the entries taken by their start.
fn coloured(
    ctx: &Ctx,
    unit: HeldUnit,
    graph: &Graph,
    found: &mut [Entry],
    taken: &[String],
) -> R<(Planes, Vec<HeldPlane>)> {
    let mut avoid: HashSet<String> = taken.iter().cloned().collect();
    for &node in &graph.order {
        if let Ok(name) = ctx.str_field(node, "name") {
            avoid.insert(name);
        }
    }
    found.sort_by_key(|e| e.interval);
    let (mut planes, mut held, mut next) = (Planes::default(), Vec::<HeldPlane>::new(), 0);
    let mut parts: BTreeMap<(u32, usize), (String, String)> = BTreeMap::new();
    let mut open: BTreeMap<Class, Vec<(usize, usize)>> = BTreeMap::new();
    for entry in found.iter() {
        let colours = open.entry(entry.class.clone()).or_default();
        let at = match colours.iter().position(|&(_, end)| end < entry.interval.0) {
            Some(free) => free,
            None => {
                let element = entry.class.clone();
                let dtype = HeldDtype::of(&element)?;
                held.push(HeldPlane {
                    name: fresh_name(&mut next, &avoid),
                    dtype,
                    element,
                    unit,
                    size: 0,
                });
                colours.push((held.len() - 1, 0));
                colours.len() - 1
            }
        };
        colours[at].1 = entry.interval.1;
        let plane = &mut held[colours[at].0];
        plane.size = plane.size.max(entry.size);
        planes.held.insert(plane.name.clone());
        match entry.holder {
            Holder::Value(v) => {
                planes.of.insert(v, plane.name.clone());
            }
            Holder::Slot(slot) => {
                planes.slots.insert(slot, plane.name.clone());
            }
            Holder::Part(f, k) => {
                parts.insert((f, k), (plane.name.clone(), entry.class.clone()));
            }
            Holder::Copy(x) => {
                planes.copy_planes.insert(x, plane.name.clone());
            }
        }
    }
    for ((f, _), part) in parts {
        planes.parts.entry(f).or_default().push(part);
    }
    Ok((planes, held))
}

/// The sinks with every held value placed in its plane, and the held planes in the order they were made. `unit` is what the
/// stage the sinks belong to ranges over (a whole unit's sinks range over the samples): a stage cut from a unit reads the
/// values it needs as cells at its own unit index, so its graph does not say whether that index is a sample's or a key's. A kernel that holds
/// nothing comes back as given with no plane. The third answer is what the plan put in the body's frame (see `framed`).
///
/// # Errors
/// Refuses a held value of a dtype no plane dtype holds, and what the rewrite refuses.
pub fn held_plan(
    ctx: &mut Ctx,
    sinks: &[u32],
    stage: impl Into<HeldStage>,
    taken: &[String],
) -> R<(Vec<u32>, Vec<HeldPlane>, HeldFrame)> {
    let plan = planned(ctx, sinks, stage.into(), taken)?;
    let made = placed(ctx, sinks, &plan)?;
    Ok((made, plan.held, plan.frame))
}

/// The plan of the sinks, counted once: the plane of every held value, the planes in the order they were made, what the
/// frame holds, and the twin of every folded node, which the rewrite reads as its earlier node.
struct Plan {
    /// The plane of every held value, slot, part and copy.
    planes: Planes,
    /// The held planes, in the order they were made.
    held: Vec<HeldPlane>,
    /// What the plan put in the body's frame.
    frame: HeldFrame,
    /// The earlier node of every folded node.
    twins: HashMap<u32, u32>,
}

/// The plan of the held values under the sinks, nothing made yet.
fn planned(ctx: &Ctx, sinks: &[u32], stage: HeldStage, taken: &[String]) -> R<Plan> {
    if sinks.is_empty() {
        return Ok(Plan {
            planes: Planes::default(),
            held: vec![],
            frame: HeldFrame::default(),
            twins: HashMap::new(),
        });
    }
    checked(stage)?;
    let Found {
        entries: mut found,
        graph,
        copies,
        framed,
        twins,
    } = entries(ctx, sinks, stage)?;
    let mut frame = HeldFrame::default();
    for &v in &framed {
        frame.values += 1;
        frame.bytes += elements(ctx, v) * element_bytes(&ctx.nodes[v as usize].dtype)?;
    }
    for &v in &graph.order {
        let product = matches!(kind_of(ctx, v)?.as_deref(), Some("mm" | "mv"));
        if product && is_planned(ctx, v) && where_of(ctx, &graph, stage, v)? == Where::SelectStore {
            frame.guarded += 1;
        }
    }
    let (mut planes, held) = coloured(ctx, stage.unit, &graph, &mut found, taken)?;
    for (x, walks) in copies {
        let plane = planes.copy_planes[&x].clone();
        for walk in walks {
            planes.copies.insert(walk, (x, plane.clone()));
        }
    }
    Ok(Plan {
        planes,
        held,
        frame,
        twins,
    })
}

/// The sinks with the plan placed: each held value in its plane, and each folded node read as its earlier node, so the walk
/// placed holds each value once, as it was counted; the sinks as given when nothing is held.
fn placed(ctx: &mut Ctx, sinks: &[u32], plan: &Plan) -> R<Vec<u32>> {
    if plan.held.is_empty() {
        return Ok(sinks.to_vec());
    }
    let none = (HashSet::new(), BTreeMap::new());
    let rules = Rules {
        planes: &plan.planes,
        twins: &plan.twins,
        carried: &none.0,
        sunk: &none.1,
        each: |_, node| Ok(node),
        on_loop: None,
    };
    rewritten(ctx, sinks, &rules)
}

/// The door's record of `plane`; a name that does not fit the record is refused.
fn record_of(plane: &HeldPlane) -> R<rw_held_plane> {
    let bytes = plane.name.as_bytes();
    if bytes.len() >= NAME_CAP {
        return refuse(format!(
            "held plane name {:?} does not fit {NAME_CAP} bytes",
            plane.name
        ));
    }
    let mut name = [0 as c_char; NAME_CAP];
    for (to, &from) in name.iter_mut().zip(bytes) {
        *to = from as c_char;
    }
    Ok(rw_held_plane {
        name,
        dtype: plane.dtype as i32,
        unit: plane.unit as i32,
        size: plane.size,
    })
}

/// The class the plan gives `node` under the sinks, as the door's code (`RW_HELD_CLASS_*` of `raptor_wings.h`).
pub(crate) fn class_of(ctx: &Ctx, sinks: &[u32], stage: HeldStage, node: u32) -> R<i32> {
    let (graph, node) = asked(ctx, sinks, stage, node)?;
    if held_factor(ctx, &graph, node)?.is_some() {
        return Ok(5);
    }
    if !is_planned(ctx, node) {
        return Ok(0);
    }
    Ok(match where_of(ctx, &graph, stage, node)? {
        Where::InMemory => 1,
        Where::Straight => 2,
        Where::AtReader => 3,
        Where::View => 4,
        // the frame is the plan's own choice among its held values, so the class asks the plan
        Where::Held
            if stage.frame_bytes > 0 && entries(ctx, sinks, stage)?.framed.contains(&node) =>
        {
            7
        }
        Where::Held => 5,
        Where::Thread => 6,
        Where::SelectStore => 8,
    })
}

/// The walk of the sinks with one node per value, and the node that stands for `node` in it; the stage is checked and a
/// node not under the sinks is refused.
fn asked(ctx: &Ctx, sinks: &[u32], stage: HeldStage, node: u32) -> R<(Graph, u32)> {
    checked(stage)?;
    let graph = Graph::build(ctx, sinks)?;
    let twins = twins(ctx, &graph, &keys_of(ctx, &graph)?);
    let graph = one_per_value(graph, &twins);
    let node = twins.get(&node).copied().unwrap_or(node);
    if !graph.order.contains(&node) {
        return refuse(format!("node {node} is not under the sinks"));
    }
    Ok((graph, node))
}

/// The select, store and arm of a node of class `RW_HELD_CLASS_SELECT_STORE`; a node of any other class is refused by name.
fn guard_of(ctx: &Ctx, sinks: &[u32], stage: HeldStage, node: u32) -> R<Guard> {
    let (graph, stands) = asked(ctx, sinks, stage, node)?;
    if !is_planned(ctx, stands) {
        return refuse(format!(
            "node {node} is not of class RW_HELD_CLASS_SELECT_STORE"
        ));
    }
    match select_store(ctx, &graph, stage, stands)? {
        Some(guard) => Ok(guard),
        None => refuse(format!(
            "node {node} is not of class RW_HELD_CLASS_SELECT_STORE"
        )),
    }
}

/// The guard of a node of class SELECT_STORE; see `raptor_wings.h`.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); `sinks` holds `nsinks` nodes, `stage` and
/// `guard` are valid for the reads and writes `raptor_wings.h` gives them.
#[no_mangle]
pub unsafe extern "C" fn rw_held_guard_of(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    stage: *const rw_held_stage,
    node: u32,
    guard: *mut rw_held_guard,
) -> i32 {
    raptor_ir::door::guard(ctx, |ctx| {
        if (nsinks > 0 && sinks.is_null()) || guard.is_null() {
            return Err(Fault::BadArg("sinks or guard is NULL".into()));
        }
        let given = if nsinks == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(sinks, nsinks) }
        };
        let found = guard_of(ctx, given, HeldStage::of_record(stage)?, node)?;
        let arm = i32::from(found.arm == 2) + 1;
        unsafe {
            *guard = rw_held_guard {
                select: found.select,
                store: found.store,
                arm,
            };
        }
        Ok(())
    })
}

/// The stage, refused by name when it gives frame bytes to element-major held planes: the frame is a host body's, whose planes
/// are contiguous.
fn checked(stage: HeldStage) -> R<()> {
    if stage.frame_bytes != 0 && stage.layout == HeldLayout::ElementMajor {
        return refuse(format!(
            "frame_bytes {} gives a frame to a stage with element-major held planes (RW_HELD_ELEMENT_MAJOR), which has none",
            stage.frame_bytes
        ));
    }
    Ok(())
}

/// The class of a node under the sinks; see `raptor_wings.h`.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); `sinks` holds `nsinks` nodes and `class` is
/// valid for one write.
#[no_mangle]
pub unsafe extern "C" fn rw_held_class(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    stage: *const rw_held_stage,
    node: u32,
    class: *mut i32,
) -> i32 {
    guard(ctx, |ctx| {
        if (nsinks > 0 && sinks.is_null()) || class.is_null() {
            return Err(Fault::BadArg("sinks or class is NULL".into()));
        }
        let given = if nsinks == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(sinks, nsinks) }
        };
        let found = class_of(ctx, given, HeldStage::of_record(stage)?, node)?;
        unsafe { *class = found };
        Ok(())
    })
}

/// The held plan of a unit's or stage's sinks; see `raptor_wings.h`.
///
/// # Safety
/// `ctx` is a live context from the IR door, or null (then the call refuses); every other pointer is valid for the reads and
/// writes `raptor_wings.h` gives it, `made` holds `cap` nodes and `planes` holds `pcap` records.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rw_held_plan(
    ctx: *mut Ctx,
    sinks: *const u32,
    nsinks: usize,
    stage: *const rw_held_stage,
    taken: *const c_char,
    made: *mut u32,
    cap: usize,
    count: *mut usize,
    planes: *mut rw_held_plane,
    pcap: usize,
    npl: *mut usize,
    frame: *mut rw_held_frame,
) -> i32 {
    guard(ctx, |ctx| {
        if (nsinks > 0 && sinks.is_null()) || count.is_null() || npl.is_null() {
            return Err(Fault::BadArg("sinks, count or npl is NULL".into()));
        }
        let given = if nsinks == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(sinks, nsinks) }
        };
        let taken: Vec<String> = name_of(taken, "taken")?.lines().map(String::from).collect();
        let stage = HeldStage::of_record(stage)?;
        let plan = planned(ctx, given, stage, &taken)?;
        let (held, framed) = (&plan.held, plan.frame);
        unsafe {
            *count = nsinks;
            *npl = held.len();
            if let Some(frame) = frame.as_mut() {
                *frame = rw_held_frame {
                    values: framed.values,
                    bytes: framed.bytes,
                    guarded: framed.guarded,
                };
            }
        }
        let short =
            |buf_null: bool, room: usize, need: usize| room < need || (buf_null && need > 0);
        if short(made.is_null(), cap, nsinks) || short(planes.is_null(), pcap, held.len()) {
            // nothing is made until both of the caller's buffers can hold the answer
            return Err(Fault::Truncated);
        }
        let new = placed(ctx, given, &plan)?;
        let records = held.iter().map(record_of).collect::<R<Vec<_>>>()?;
        unsafe {
            std::ptr::copy_nonoverlapping(new.as_ptr(), made, new.len());
            std::ptr::copy_nonoverlapping(records.as_ptr(), planes, records.len());
        }
        Ok(())
    })
}
