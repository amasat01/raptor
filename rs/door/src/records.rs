//! The records the door's JSON answers hold, each defined once here: the implementing library writes one with `to_text`
//! and a caller reads it with `from_text`. An object is read strictly: a member missing, repeated or unknown is refused by
//! name, and `null` stands for an absent value only where a member's type says it may be absent.
use codec::json::{parse, quoted, J};
use std::fmt::Write;

/// A value that crosses the door as JSON.
pub trait Record: Sized {
    /// Appends the JSON text of the value.
    ///
    /// # Errors
    /// A number JSON cannot hold (not finite).
    fn write(&self, out: &mut String) -> Result<(), String>;
    /// The value a JSON value holds.
    ///
    /// # Errors
    /// What the value lacks, by the member's name.
    fn read(value: &J) -> Result<Self, String>;
}

/// The JSON text of a record.
///
/// # Errors
/// As `Record::write`.
pub fn to_text<T: Record>(record: &T) -> Result<String, String> {
    let mut out = String::new();
    record.write(&mut out)?;
    Ok(out)
}

/// The record a JSON text holds.
///
/// # Errors
/// A text that is not JSON, or a value that is not the record.
pub fn from_text<T: Record>(text: &str) -> Result<T, String> {
    T::read(&parse(text)?)
}

impl Record for bool {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push_str(if *self { "true" } else { "false" });
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Bool(b) => Ok(*b),
            other => Err(format!("not true or false: {other:?}")),
        }
    }
}

impl Record for f64 {
    fn write(&self, out: &mut String) -> Result<(), String> {
        if !self.is_finite() {
            return Err(format!("{self} is not a number JSON holds"));
        }
        let _ = write!(out, "{self:?}");
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Num(n) => Ok(*n),
            other => Err(format!("not a number: {other:?}")),
        }
    }
}

/// The largest whole number a JSON number holds exactly.
const EXACT: f64 = 9_007_199_254_740_992.0;

impl Record for i64 {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push_str(&self.to_string());
        Ok(())
    }
    #[allow(clippy::cast_possible_truncation)]
    fn read(value: &J) -> Result<Self, String> {
        let n = f64::read(value)?;
        if n.fract() != 0.0 || n.abs() > EXACT {
            return Err(format!("not a whole number held exactly: {n}"));
        }
        Ok(n as i64)
    }
}

impl Record for u32 {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push_str(&self.to_string());
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let n = i64::read(value)?;
        u32::try_from(n).map_err(|_| format!("not a node handle: {n}"))
    }
}

impl Record for usize {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push_str(&self.to_string());
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let n = i64::read(value)?;
        usize::try_from(n).map_err(|_| format!("not a count: {n}"))
    }
}

impl Record for String {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push_str(&quoted(self));
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        value
            .str()
            .map(String::from)
            .ok_or_else(|| format!("not a text: {value:?}"))
    }
}

impl<T: Record> Record for Option<T> {
    fn write(&self, out: &mut String) -> Result<(), String> {
        if let Some(v) = self {
            v.write(out)
        } else {
            out.push_str("null");
            Ok(())
        }
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Null => Ok(None),
            v => T::read(v).map(Some),
        }
    }
}

impl<T: Record> Record for Vec<T> {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push('[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            v.write(out)?;
        }
        out.push(']');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let J::Arr(items) = value else {
            return Err(format!("not a list: {value:?}"));
        };
        items
            .iter()
            .enumerate()
            .map(|(i, v)| T::read(v).map_err(|e| format!("[{i}]: {e}")))
            .collect()
    }
}

impl<T: Record, const N: usize> Record for [T; N] {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push('[');
        for (i, v) in self.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            v.write(out)?;
        }
        out.push(']');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let items: Vec<T> = Vec::read(value)?;
        let n = items.len();
        items
            .try_into()
            .map_err(|_| format!("a list of {n}, not of {N}"))
    }
}

impl<A: Record, B: Record> Record for (A, B) {
    fn write(&self, out: &mut String) -> Result<(), String> {
        out.push('[');
        self.0.write(out)?;
        out.push(',');
        self.1.write(out)?;
        out.push(']');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Arr(items) if items.len() == 2 => Ok((A::read(&items[0])?, B::read(&items[1])?)),
            other => Err(format!("not a pair: {other:?}")),
        }
    }
}

/// The members of an object of the record `name` whose members are exactly `fields`, each once.
fn members<'a>(value: &'a J, name: &str, fields: &[&str]) -> Result<Vec<&'a J>, String> {
    let J::Obj(given) = value else {
        return Err(format!("{name} is not an object: {value:?}"));
    };
    for (i, (key, _)) in given.iter().enumerate() {
        if !fields.contains(&&**key) {
            return Err(format!("{name} has no member {key:?}"));
        }
        if given[..i].iter().any(|(k, _)| k == key) {
            return Err(format!("{name} repeats the member {key:?}"));
        }
    }
    fields
        .iter()
        .map(|field| {
            given
                .iter()
                .find(|(k, _)| k == field)
                .map(|(_, v)| v)
                .ok_or_else(|| format!("{name} lacks the member {field:?}"))
        })
        .collect()
}

/// A record struct: its JSON form is an object with one member per field, named as the field.
macro_rules! record {
    ($(#[$m:meta])* pub struct $name:ident { $($(#[$fm:meta])* pub $field:ident: $ty:ty,)* }) => {
        $(#[$m])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name { $($(#[$fm])* pub $field: $ty,)* }
        impl Record for $name {
            fn write(&self, out: &mut String) -> Result<(), String> {
                let open = out.len();
                $(
                    out.push_str(concat!(",\"", stringify!($field), "\":"));
                    self.$field.write(out)?;
                )*
                if out.len() == open {
                    out.push('{');
                } else {
                    out.replace_range(open..=open, "{");
                }
                out.push('}');
                Ok(())
            }
            fn read(value: &J) -> Result<Self, String> {
                let fields = [$(stringify!($field)),*];
                let mut given = members(value, stringify!($name), &fields)?.into_iter();
                Ok(Self {$(
                    $field: given
                        .next()
                        .map(|v| <$ty>::read(v))
                        .unwrap_or_else(|| Err("no member".into()))
                        .map_err(|e| format!(concat!(stringify!($name), ".", stringify!($field), ": {}"), e))?,
                )*})
            }
        }
    };
}

/// A closed set of words: its JSON form is the word.
macro_rules! words {
    ($(#[$m:meta])* pub enum $name:ident { $($(#[$vm:meta])* $variant:ident = $word:literal,)* }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name { $($(#[$vm])* $variant,)* }
        impl $name {
            /// The word of the value.
            #[must_use]
            pub fn word(self) -> &'static str {
                match self { $(Self::$variant => $word,)* }
            }
        }
        impl Record for $name {
            fn write(&self, out: &mut String) -> Result<(), String> {
                out.push_str(&quoted(self.word()));
                Ok(())
            }
            fn read(value: &J) -> Result<Self, String> {
                match value.str() {
                    $(Some($word) => Ok(Self::$variant),)*
                    _ => Err(format!(concat!("not a word of ", stringify!($name), ": {:?}"), value)),
                }
            }
        }
    };
}

record! {
    /// The cost of one branch of a dispatch group (`rw_dispatch_costs`).
    pub struct BranchCost {
        /// Arithmetic operations on 32-bit values (integer work included).
        pub arith32: f64,
        /// Arithmetic operations on 64-bit floats.
        pub arith64: f64,
        /// Library calls (transcendentals, random draws) on 32-bit values.
        pub special32: f64,
        /// Library calls on 64-bit floats.
        pub special64: f64,
        /// Plane elements read.
        pub loads: f64,
        /// Indexed reads.
        pub gathers: f64,
        /// Critical path of the 32-bit arithmetic.
        pub chain32: f64,
        /// Critical path of the 64-bit arithmetic.
        pub chain64: f64,
        /// Critical path of the 32-bit library calls.
        pub chain_special32: f64,
        /// Critical path of the 64-bit library calls.
        pub chain_special64: f64,
        /// Plane elements the branch writes, when the group's value is written.
        pub stores: Option<f64>,
        /// Whether the branch is priced (it holds no loop whose trips are open).
        pub priced: bool,
    }
}

record! {
    /// One dispatch group of a walk: the cost of each branch and the planes its selector reads (`rw_dispatch_costs` answers a
    /// list of them in the walk's dispatch listing order).
    pub struct GroupCost {
        /// One cost per branch, in branch order.
        pub branches: Vec<BranchCost>,
        /// The sorted (role, name) slots of the selector's reads.
        pub selector_reads: Vec<(String, String)>,
    }
}

/// How one step of a contraction's reduce axis moves an operand's index: a number of elements (a JSON number) or a run-time
/// stride named by its symbol (a JSON text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stride {
    /// A compile-time number of elements.
    Int(i64),
    /// A run-time stride, by its symbol (`n_samples`).
    Symbol(String),
}

impl Record for Stride {
    fn write(&self, out: &mut String) -> Result<(), String> {
        match self {
            Stride::Int(n) => n.write(out),
            Stride::Symbol(s) => s.write(out),
        }
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Str(s) => Ok(Stride::Symbol(s.to_string())),
            v => i64::read(v).map(Stride::Int),
        }
    }
}

words! {
    /// What kind of value a contraction's operand is read from.
    pub enum OperandRole {
        /// A plane the caller declared staged.
        Staged = "staged",
        /// Any other plane.
        Plane = "plane",
        /// The components of a vector input.
        Wide = "wide",
        /// The components of a value built in the kernel.
        Computed = "computed",
    }
}

words! {
    /// The shape of a term of a contraction's fold.
    pub enum TermForm {
        /// One operand, each term a bare read of it.
        BareRead = "bare_read",
        /// Two operands, each term the product of a read of each.
        ProductOfReads = "product_of_reads",
        /// Any other term.
        Transformed = "transformed",
    }
}

record! {
    /// One operand of a contraction.
    pub struct Operand {
        /// The plane's name, the vector input's name, or `computed#k` for the k-th computed value read.
        pub name: String,
        /// What the operand is.
        pub role: OperandRole,
        /// How one step of the reduce axis moves its index; none when its reads disagree.
        pub reduce_stride: Option<Stride>,
        /// Whether its walk can be taken as a matrix.
        pub dense: bool,
        /// Why not, one sentence per reason.
        pub refusals: Vec<String>,
        /// The kinds of the operations the reads' indices apply directly to the sample index, sorted.
        pub sample_ops: Vec<String>,
        /// The samples that read one slot of this operand, when its address states it.
        pub fanin: Option<i64>,
    }
}

record! {
    /// A recognised contraction (`rw_contraction`).
    pub struct Contraction {
        /// The first output's name.
        pub carry: String,
        /// The reduce variable's name.
        pub reduce_var: String,
        /// The trip count of the loop.
        pub reduce_extent: i64,
        /// The first value of the reduce variable.
        pub reduce_start: i64,
        /// The step of the reduce variable.
        pub reduce_step: i64,
        /// The operands in first-read order: one (a matrix-vector product) or two (a matrix product).
        pub operands: Vec<Operand>,
        /// The shape of the terms.
        pub term_form: TermForm,
        /// The outputs, each with its rank (0 scalar, 1 vector, 2 matrix).
        pub outputs: Vec<(String, usize)>,
        /// Whether every operand is dense.
        pub dense: bool,
        /// The operands' refusals, in operand order.
        pub refusals: Vec<String>,
        /// For each staged operand, the samples that read one of its slots, when the address states it.
        pub staged_fanin: Vec<(String, Option<i64>)>,
    }
}

/// An extent of a stored plane of a product: a number known when the unit is lowered (a JSON number), or the run's sample
/// count divided by the product's `sample_fanin` (the text `"per_sample"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// A number known when the unit is lowered.
    Fixed(i64),
    /// The run's sample count divided by the product's `sample_fanin`.
    PerSample,
}

/// The JSON word of `Extent::PerSample`.
const PER_SAMPLE: &str = "per_sample";

impl Record for Extent {
    fn write(&self, out: &mut String) -> Result<(), String> {
        match self {
            Extent::Fixed(n) => n.write(out),
            Extent::PerSample => PER_SAMPLE.to_string().write(out),
        }
    }
    fn read(value: &J) -> Result<Self, String> {
        match value {
            J::Str(s) if s == PER_SAMPLE => Ok(Extent::PerSample),
            J::Str(s) => Err(format!("not an extent: {s:?}")),
            v => i64::read(v).map(Extent::Fixed),
        }
    }
}

record! {
    /// One matrix product `C = op(A) * op(B)` over three planes.
    pub struct GemmCall {
        /// The name of the plane that is A.
        pub a: String,
        /// The name of the plane that is B.
        pub b: String,
        /// The name of the plane that is C.
        pub c: String,
        /// A is stored (k, m): op(A) is its transpose.
        pub trans_a: bool,
        /// B is stored (n, k): op(B) is its transpose.
        pub trans_b: bool,
        /// C is stored through a transposed view: (n, m).
        pub trans_c: bool,
        /// C accumulates the product (beta 1) instead of being set to it.
        pub accumulate: bool,
        /// The stored shapes (rows, cols) of A, B and C.
        pub shapes: [(Extent, Extent); 3],
    }
}

record! {
    /// The product of a unit (`rw_gemm_plan`): its call and the samples that share one slot of the plane counted by the launch.
    pub struct GemmPlan {
        /// The forward product.
        pub forward: GemmCall,
        /// The adjoint's two products, in order: the first operand's gradient, then the second's.
        pub adjoint: [GemmCall; 2],
        /// The other operand's free extent: a per-sample extent is the sample count over it; 0 when no extent is per sample.
        pub sample_fanin: i64,
    }
}

record! {
    /// The box a kernel is written in (`rw_choose_box`): `lanes` lanes along sample axis `axis`, `stride` flat samples apart.
    pub struct ChosenBox {
        /// The sample axis the box runs along.
        pub axis: usize,
        /// How many lanes the box holds.
        pub lanes: i64,
        /// How many flat samples apart two neighbouring box lanes are.
        pub stride: i64,
    }
}

record! {
    /// A target's row of the fusion cost rule (`rw_chain_cuts` reads it): the registers of a fixed frame, the register file,
    /// and the costs of a launch and of a byte through a plane (a row whose costs are not measured fuses up to the register
    /// file).
    pub struct FusionRow {
        /// The registers a kernel uses before any value.
        pub regs_base: i64,
        /// The register file.
        pub regs_file: i64,
        /// The cost of one more launch, in microseconds.
        pub launch_us: Option<f64>,
        /// The cost of one byte through a plane, in microseconds.
        pub plane_us_per_byte: Option<f64>,
        /// The cost of a byte of local frame over a byte of plane.
        pub local_over_plane: Option<f64>,
    }
}

/// The kind word of a record that is one of several forms (`{"kind": ..., members of the form}`), and the object's members
/// that the form `kind` holds besides it, in the order given.
fn form_members<'a>(
    value: &'a J,
    name: &str,
    members_of: impl Fn(&str) -> Option<&'static [&'static str]>,
) -> Result<(String, Vec<&'a J>), String> {
    let kind = value
        .get("kind")
        .and_then(J::str)
        .ok_or_else(|| format!("{name} has no kind word: {value:?}"))?;
    let fields = members_of(kind).ok_or_else(|| format!("{name} has no form {kind:?}"))?;
    let all: Vec<&str> = std::iter::once("kind")
        .chain(fields.iter().copied())
        .collect();
    let found = members(value, name, &all)?;
    Ok((kind.to_string(), found[1..].to_vec()))
}

/// Writes `{"kind": kind` and leaves the object open for the form's members, each written `,"name":value`.
fn open_form(out: &mut String, kind: &str) {
    out.push_str("{\"kind\":");
    out.push_str(&quoted(kind));
}

/// Writes the member `,"name":value` of an open object.
fn member<T: Record>(out: &mut String, name: &str, value: &T) -> Result<(), String> {
    out.push_str(",\"");
    out.push_str(name);
    out.push_str("\":");
    value.write(out)
}

words! {
    /// How a build holds the linear algebra of a sample.
    pub enum LinalgForm {
        /// A block is kept for a team when it is large.
        Auto = "auto",
        /// A block is always kept for a team.
        Team = "team",
        /// Every sum is worked per entry.
        Thread = "thread",
    }
}

record! {
    /// A card row: a factorisation the device works with one warp per sample instead of a team.
    pub struct WarpEntry {
        /// The factorisation's kind (`eigh`).
        pub kind: String,
        /// The matrix order.
        pub n: i64,
        /// The scalar type name, `float32` or `float64`.
        pub scalar: String,
        /// The outputs read besides the info word: `v` or nothing.
        pub outputs: Vec<String>,
    }
}

record! {
    /// The numbers a team plan reads: the build's settings and the target's limits.
    pub struct TeamLimits {
        /// How the build holds the linear algebra of a sample.
        pub form: LinalgForm,
        /// The largest dimension one sample factors alone.
        pub max_dim: i64,
        /// The largest dimension a team of threads works on.
        pub team_max_dim: i64,
        /// The threads of the block that copies operands into team scratch.
        pub copy_threads: i64,
        /// The threads of a team for a matrix of order up to this many.
        pub team_threads: i64,
        /// The threads of a team for a larger matrix.
        pub team_threads_large: i64,
        /// The team size the caller forces, or 0 for the default.
        pub forced: i64,
        /// The lanes of a warp; none for a target without warps.
        pub warp_threads: Option<i64>,
        /// The factorisations a warp takes per sample in this build, already narrowed by the caller.
        pub warp_eigh: Vec<WarpEntry>,
    }
}

record! {
    /// What the split into stages reads besides the IR (`rw_stages` takes it).
    pub struct StageFacts {
        /// Whether keyed accumulates take the ordered stages.
        pub routed: bool,
        /// Whether the target runs the samples of a launch one after another in sample order.
        pub serial: bool,
        /// The numbers a team plan reads.
        pub team: TeamLimits,
        /// The most chunks an ordered scatter cuts the samples into, and the team of each of its stages.
        pub scatter: (i64, i64),
        /// Whether a reduction's input that is a bare read of an input plane may be read in place by its team stage.
        pub in_place: bool,
        /// Whether the launch runs over an active set.
        pub active_set: bool,
        /// The winner planes the caller declares, each as (winner plane, the plane it ranks).
        pub winners: Vec<(String, String)>,
        /// The companion planes the caller declares, each as (companion plane, the plane it compensates).
        pub companions: Vec<(String, String)>,
        /// The kernel's stated index width in bits (32 or 64): the dtype of the planes that hold a sample number follows it.
        pub index_width: i64,
    }
}

record! {
    /// A keyed plane the runtime owns between stages: `width` payload entries over the kept sample axes.
    pub struct Keyed {
        /// The plane's name.
        pub name: String,
        /// The entries of one key's payload.
        pub width: i64,
        /// The kept sample axes, each a label and an extent when it has them.
        pub kept: Vec<(Option<String>, Option<i64>)>,
        /// The shape of one key's payload.
        pub payload: Vec<i64>,
    }
}

record! {
    /// A cell: a reduction stored in rows, one plane per column.
    pub struct Cell {
        /// The cell's name.
        pub name: String,
        /// The width of the cell.
        pub columns: i64,
        /// The reduction's operation.
        pub op: String,
        /// Whether a later stage reads the cell back.
        pub internal: bool,
    }
}

words! {
    /// What one unit's slice of a scratch plane stands for.
    pub enum PlaneUnit {
        /// A sample.
        Sample = "sample",
        /// A key of a block sum.
        Key = "key",
        /// The cells of the plane an ordered scatter adds into, per chunk.
        Target = "target",
        /// One slice for the whole launch.
        Once = "once",
    }
}

record! {
    /// One scratch plane of a team stage: `size` elements of `dtype` for each unit.
    pub struct Plane {
        /// The plane's name.
        pub name: String,
        /// `real` (the kernel's scalar type), `int32` or `partial`.
        pub dtype: String,
        /// The elements of one slice (a slice per sample, key, target or launch, as `unit` states); the plane holds `size`
        /// times the slice count.
        pub size: i64,
        /// What a slice stands for.
        pub unit: PlaneUnit,
        /// What the plane holds at the start of every run, when something is promised.
        pub fill: Option<i64>,
    }
}

record! {
    /// A sample axis of a keyed sum whose keys do not own contiguous sample ranges.
    pub struct KeyAxis {
        /// How many steps the axis has; none for the run-time first axis.
        pub extent: Option<i64>,
        /// The flat-sample distance of one step.
        pub stride: i64,
        /// Whether the key of the reduction moves along the axis.
        pub kept: bool,
    }
}

record! {
    /// One collective call of a team stage.
    pub struct Step {
        /// The operation, by name.
        pub op: String,
        /// The matrix order or element count.
        pub n: i64,
        /// The right-hand columns.
        pub k: i64,
        /// The rows of a tall factor.
        pub m: i64,
        /// The most chunks an ordered scatter's first stage cuts the samples into (0 for any other call).
        pub max_chunks: i64,
        /// The sample axes of a keyed sum whose keys do not own contiguous sample ranges, none when they do.
        pub key_axes: Option<Vec<KeyAxis>>,
        /// The scratch planes the call works on, as (role, plane name).
        pub planes: Vec<(String, String)>,
    }
}

/// What one block of a team stage's launch is: `{"kind": "lanes"}`, `{"kind": "keys", "keyed": Keyed, "groups": n}`,
/// `{"kind": "chunks", "target": plane}` or `{"kind": "targets", "target": plane}`.
#[derive(Clone, Debug, PartialEq)]
pub enum Grid {
    /// The grid of the team's lanes: the launch's grid is the lane count.
    Lanes,
    /// A key of a block sum: the grid is the key count, in `groups` blocks per key.
    Keys {
        /// The keyed plane the keys are those of.
        keyed: Keyed,
        /// The blocks of a key.
        groups: i64,
    },
    /// A chunk of samples of an ordered scatter into the plane `target`.
    Chunks {
        /// The plane the scatter adds into.
        target: String,
    },
    /// A cell of the plane `target` of an ordered scatter.
    Targets {
        /// The plane the scatter adds into.
        target: String,
    },
}

impl Record for Grid {
    fn write(&self, out: &mut String) -> Result<(), String> {
        match self {
            Grid::Lanes => open_form(out, "lanes"),
            Grid::Keys { keyed, groups } => {
                open_form(out, "keys");
                member(out, "keyed", keyed)?;
                member(out, "groups", groups)?;
            }
            Grid::Chunks { target } => {
                open_form(out, "chunks");
                member(out, "target", target)?;
            }
            Grid::Targets { target } => {
                open_form(out, "targets");
                member(out, "target", target)?;
            }
        }
        out.push('}');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let (kind, given) = form_members(value, "Grid", |kind| match kind {
            "lanes" => Some(&[]),
            "keys" => Some(&["keyed", "groups"]),
            "chunks" | "targets" => Some(&["target"]),
            _ => None,
        })?;
        Ok(match kind.as_str() {
            "keys" => Grid::Keys {
                keyed: Keyed::read(given[0])?,
                groups: i64::read(given[1])?,
            },
            "chunks" => Grid::Chunks {
                target: String::read(given[0])?,
            },
            "targets" => Grid::Targets {
                target: String::read(given[0])?,
            },
            _ => Grid::Lanes,
        })
    }
}

record! {
    /// A team stage: its size, the calls in order and the scratch planes they touch.
    pub struct TeamSpec {
        /// The threads of one team.
        pub threads: i64,
        /// The calls in order.
        pub steps: Vec<Step>,
        /// The scratch planes the calls touch.
        pub planes: Vec<Plane>,
        /// What a block of the launch is.
        pub grid: Grid,
        /// The plane the stage commits its result to, which is not scratch of its own.
        pub out: Option<String>,
        /// The input planes (leaf nodes) the stage reads in place.
        pub reads: Vec<u32>,
    }
}

/// What a stage's unit ranges over: `{"kind": "samples"}`, `{"kind": "run"}` or `{"kind": "keys", "kept": [[label, extent]
/// ...]}`.
#[derive(Clone, Debug, PartialEq)]
pub enum Space {
    /// The samples of the launch: the ordinary stage.
    Samples,
    /// The run, once.
    Run,
    /// The keys of the keyed plane the stage reads, once each, over these kept axes.
    Keys(Vec<(Option<String>, Option<i64>)>),
}

impl Record for Space {
    fn write(&self, out: &mut String) -> Result<(), String> {
        match self {
            Space::Samples => open_form(out, "samples"),
            Space::Run => open_form(out, "run"),
            Space::Keys(kept) => {
                open_form(out, "keys");
                member(out, "kept", kept)?;
            }
        }
        out.push('}');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let (kind, given) = form_members(value, "Space", |kind| match kind {
            "samples" | "run" => Some(&[]),
            "keys" => Some(&["kept"]),
            _ => None,
        })?;
        match kind.as_str() {
            "keys" => Ok(Space::Keys(Vec::read(given[0])?)),
            "run" => Ok(Space::Run),
            "samples" => Ok(Space::Samples),
            other => Err(format!("Space: no kind {other:?}")),
        }
    }
}

record! {
    /// One launch of a split kernel.
    pub struct Stage {
        /// The stage's sinks.
        pub sinks: Vec<u32>,
        /// The cells it reads.
        pub cells_in: Vec<String>,
        /// The cells it stores.
        pub cells_out: Vec<String>,
        /// The kinds of the per-sample values it computes again.
        pub recomputed: Vec<String>,
        /// The team the stage runs on, when it has one.
        pub team: Option<TeamSpec>,
        /// The space the stage's unit ranges over.
        pub space: Space,
    }
}

record! {
    /// The stages of a kernel and the cells and keyed planes between them.
    pub struct Cut {
        /// The stages in launch order.
        pub stages: Vec<Stage>,
        /// The cells the stages store, in first-stored order.
        pub cells: Vec<Cell>,
        /// The keyed planes the stages accumulate into.
        pub keyed: Vec<Keyed>,
        /// The correction planes the cut made for the compensated cells it stores, each as (correction plane, the cell).
        pub companions: Vec<(String, String)>,
    }
}

/// What the split makes of a kernel's sinks (`rw_stages`): `{"kind": "whole"}`, `{"kind": "cut", "cut": Cut}`,
/// `{"kind": "refused", "reason": text}` (an ordered accumulate the log cannot hold) or `{"kind": "unwritten"}` (a block
/// payload whose stages are not planned).
#[derive(Clone, Debug, PartialEq)]
pub enum Stages {
    /// The body reads no reduction over samples: one kernel, unchanged.
    Whole,
    /// The kernel is cut into stages.
    Cut(Cut),
    /// An ordered accumulate the log cannot hold, and why.
    Refused(String),
    /// A sum over the samples of a key has a payload whose block stages are not planned.
    Unwritten,
}

impl Record for Stages {
    fn write(&self, out: &mut String) -> Result<(), String> {
        match self {
            Stages::Whole => open_form(out, "whole"),
            Stages::Cut(cut) => {
                open_form(out, "cut");
                member(out, "cut", cut)?;
            }
            Stages::Refused(reason) => {
                open_form(out, "refused");
                member(out, "reason", reason)?;
            }
            Stages::Unwritten => open_form(out, "unwritten"),
        }
        out.push('}');
        Ok(())
    }
    fn read(value: &J) -> Result<Self, String> {
        let (kind, given) = form_members(value, "Stages", |kind| match kind {
            "whole" | "unwritten" => Some(&[]),
            "cut" => Some(&["cut"]),
            "refused" => Some(&["reason"]),
            _ => None,
        })?;
        Ok(match kind.as_str() {
            "cut" => Stages::Cut(Cut::read(given[0])?),
            "refused" => Stages::Refused(String::read(given[0])?),
            "unwritten" => Stages::Unwritten,
            _ => Stages::Whole,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record written and read back is the record.
    #[test]
    fn a_record_reads_back_as_itself() {
        let row = FusionRow {
            regs_base: 24,
            regs_file: 255,
            launch_us: Some(3.25),
            plane_us_per_byte: None,
            local_over_plane: Some(0.1),
        };
        assert_eq!(from_text::<FusionRow>(&to_text(&row).unwrap()), Ok(row));
        let call = GemmCall {
            a: "a\"q".into(),
            b: "b".into(),
            c: "c".into(),
            trans_a: true,
            trans_b: false,
            trans_c: false,
            accumulate: true,
            shapes: [(Extent::Fixed(8), Extent::PerSample); 3],
        };
        assert_eq!(from_text::<GemmCall>(&to_text(&call).unwrap()), Ok(call));
    }

    /// A member missing, repeated or unknown, a word outside its set and a number that is not whole are refused by name.
    #[test]
    fn a_malformed_record_is_refused_by_name() {
        let refused = |text: &str| from_text::<ChosenBox>(text).unwrap_err();
        assert!(refused(r#"{"axis":1,"lanes":2}"#).contains("lacks the member \"stride\""));
        assert!(refused(r#"{"axis":1,"lanes":2,"stride":1,"lanes":3}"#).contains("repeats"));
        assert!(refused(r#"{"axis":1,"lanes":2,"stride":1,"x":0}"#).contains("no member \"x\""));
        assert!(refused(r#"{"axis":-1,"lanes":2,"stride":1}"#).contains("ChosenBox.axis"));
        assert!(refused(r#"{"axis":1,"lanes":2.5,"stride":1}"#).contains("whole"));
        assert!(refused("[]").contains("not an object"));
        assert!(from_text::<TermForm>(r#""sideways""#).is_err());
        assert!(from_text::<Extent>(r#""per_run""#).is_err());
        assert!(to_text(&f64::NAN).is_err());
        assert!(from_text::<Grid>(r#"{"kind":"keys","groups":2}"#)
            .unwrap_err()
            .contains("keyed"));
        assert!(from_text::<Grid>(r#"{"kind":"rows"}"#)
            .unwrap_err()
            .contains("no form"));
        assert!(from_text::<Space>(r#"{"kind":"run","kept":[]}"#)
            .unwrap_err()
            .contains("no member"));
    }

    /// The kind word `lanes` names the team Grid of lanes and no stage Space, whose kind for the ordinary stage is `samples`.
    #[test]
    fn the_kind_lanes_is_a_grid_and_not_a_space() {
        let space = from_text::<Space>(r#"{"kind":"lanes"}"#).unwrap_err();
        assert!(space.contains("lanes"), "{space}");
        assert_eq!(from_text::<Grid>(r#"{"kind":"lanes"}"#), Ok(Grid::Lanes));
        assert_eq!(
            from_text::<Space>(r#"{"kind":"samples"}"#),
            Ok(Space::Samples)
        );
    }

    /// Each form of a record of several forms reads back as itself.
    #[test]
    fn every_form_reads_back_as_itself() {
        let keyed = Keyed {
            name: "k".into(),
            width: 3,
            kept: vec![(Some("i".into()), None), (None, Some(4))],
            payload: vec![3],
        };
        for grid in [
            Grid::Lanes,
            Grid::Keys { keyed, groups: 2 },
            Grid::Chunks { target: "t".into() },
            Grid::Targets { target: "t".into() },
        ] {
            assert_eq!(from_text::<Grid>(&to_text(&grid).unwrap()), Ok(grid));
        }
        for space in [
            Space::Samples,
            Space::Run,
            Space::Keys(vec![(None, Some(2))]),
        ] {
            assert_eq!(from_text::<Space>(&to_text(&space).unwrap()), Ok(space));
        }
        for stages in [
            Stages::Whole,
            Stages::Unwritten,
            Stages::Refused("why \"so\"".into()),
        ] {
            assert_eq!(from_text::<Stages>(&to_text(&stages).unwrap()), Ok(stages));
        }
    }
}
