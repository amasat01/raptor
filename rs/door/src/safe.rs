//! The safe forms of the door's reads: each calls one function of `decl` through the caller-buffer protocols of
//! `raptor_ir.h` and answers owned values, or the status and the context's reason. The safe form of `rx_x` or `rw_x` is
//! named `x`. Only reads that answer values have a safe form; a caller that builds nodes calls `decl` directly.
use crate::decl::{
    rw_chain_cuts, rw_choose_box, rw_contraction, rw_dispatch_costs, rw_gemm_plan, rw_names_under,
    rw_scatter_plan, rw_stages, rw_step_fp64_ops, rw_walk_companions, rw_working_set_bytes,
    rx_body_nodes, rx_body_roots, rx_canonical_like, rx_class, rx_compensates, rx_ctx, rx_digest,
    rx_dispatch_nodes, rx_field_flag, rx_field_int, rx_field_ints, rx_field_kind, rx_field_names,
    rx_field_node_list, rx_field_nodes, rx_field_pairs, rx_field_real, rx_field_text,
    rx_in_loop_body, rx_is_a, rx_last_error, rx_node, rx_node_count, rx_operands, rx_pair,
    rx_pair_part, rx_same_index, rx_ttype_of, rx_type, rx_walk, rx_walk_accum_companions,
    rx_walk_args, rx_walk_binds, rx_walk_order, rx_walk_position, rx_zeroes_plane, RX_ABSENT,
    RX_BADARG, RX_BOOL, RX_F32, RX_F64, RX_I32, RX_I64, RX_INT32, RX_KIND_ABSENT, RX_KIND_FLAG,
    RX_KIND_INTEGER, RX_KIND_INTS, RX_KIND_REAL, RX_KIND_TEXT, RX_MAX_RANK, RX_OK, RX_PANIC,
    RX_TAG_CAP, RX_TRUNC, RX_UINT32, RX_UINT64,
};
use crate::records::{
    from_text, to_text, ChosenBox, Contraction, FusionRow, GemmPlan, GroupCost, Record, StageFacts,
    Stages,
};
use std::ffi::{c_char, c_int, CStr, CString};
use std::fmt;

/// A context the IR core made and has not freed. Holding one is the promise every safe form relies on.
#[derive(Clone, Copy, Debug)]
pub struct RxCtxPtr(*mut rx_ctx);

impl RxCtxPtr {
    /// The context behind the pointer.
    ///
    /// # Safety
    /// `ctx` comes from `rx_ctx_new` and is not freed while the value or a copy of it is used.
    #[must_use]
    pub unsafe fn new(ctx: *mut rx_ctx) -> Self {
        Self(ctx)
    }

    /// The raw pointer, for a function of `decl`.
    #[must_use]
    pub fn raw(self) -> *mut rx_ctx {
        self.0
    }
}

/// A call that did not answer: the door's status (`RX_REFUSED`, `RX_BADARG`, `RX_PANIC`) and the reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DoorError {
    /// The status the door returned, or `RX_BADARG` for an argument no call could take, `RX_PANIC` for an answer that
    /// is not the protocol's.
    pub status: c_int,
    /// The context's text of the refusal, or what was wrong with the argument or the answer.
    pub reason: String,
}

impl fmt::Display for DoorError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.reason)
    }
}

impl std::error::Error for DoorError {}

/// A node's type: extents, dtype name and tag (`None` for no tag).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ttype {
    /// The extents.
    pub shape: Vec<i64>,
    /// The element type, by name.
    pub dtype: String,
    /// The tag, when the type has one.
    pub tag: Option<String>,
}

/// One part of a pair of `rx_pair`: absent, a whole number or a text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Part {
    /// The part is absent (kind 0).
    Absent,
    /// A whole number (kind 1).
    Number(i64),
    /// A text (kind 2).
    Text(String),
}

/// The text of the context's last refusal.
#[must_use]
pub fn last_error(ctx: RxCtxPtr) -> String {
    // SAFETY: the context is live (RxCtxPtr) and the door answers a NUL-terminated text it owns.
    unsafe { CStr::from_ptr(rx_last_error(ctx.raw())) }
        .to_string_lossy()
        .into_owned()
}

/// The error a status other than `RX_OK` stands for, with the context's reason.
#[must_use]
pub fn failed(ctx: RxCtxPtr, status: c_int) -> DoorError {
    DoorError {
        status,
        reason: last_error(ctx),
    }
}

/// `Ok` for `RX_OK`, the error with the context's reason otherwise.
fn check(ctx: RxCtxPtr, status: c_int) -> Result<(), DoorError> {
    if status == RX_OK {
        Ok(())
    } else {
        Err(failed(ctx, status))
    }
}

/// `Ok(false)` for `RX_ABSENT`, `Ok(true)` for `RX_OK`, the error otherwise.
fn present(ctx: RxCtxPtr, status: c_int) -> Result<bool, DoorError> {
    if status == RX_ABSENT {
        Ok(false)
    } else {
        check(ctx, status).map(|()| true)
    }
}

/// The C string of an argument; a text holding a NUL is refused as a bad argument.
fn c_text(text: &str) -> Result<CString, DoorError> {
    CString::new(text).map_err(|_| DoorError {
        status: RX_BADARG,
        reason: format!("the text {text:?} holds a NUL"),
    })
}

/// Bytes the door answered as UTF-8 text.
fn utf8(bytes: Vec<u8>) -> Result<String, DoorError> {
    String::from_utf8(bytes).map_err(|e| DoorError {
        status: RX_PANIC,
        reason: format!("the door answered no UTF-8 text: {e}"),
    })
}

/// A text answer: asks for the length, then the text (the text protocol). `None` when the door answers `RX_ABSENT`.
fn text(
    ctx: RxCtxPtr,
    call: impl Fn(*mut c_char, usize, &mut usize) -> c_int,
) -> Result<Option<String>, DoorError> {
    let mut len = 0usize;
    let status = call(std::ptr::null_mut(), 0, &mut len);
    if status != RX_TRUNC {
        return Ok(present(ctx, status)?.then(String::new));
    }
    let mut buf = vec![0u8; len + 1];
    check(ctx, call(buf.as_mut_ptr().cast(), len + 1, &mut len))?;
    buf.truncate(len);
    utf8(buf).map(Some)
}

/// A list of texts (the names protocol: NUL-terminated texts back to back). `None` when the door answers `RX_ABSENT`.
fn names(
    ctx: RxCtxPtr,
    call: impl Fn(*mut c_char, usize, &mut usize, &mut usize) -> c_int,
) -> Result<Option<Vec<String>>, DoorError> {
    let (mut len, mut count) = (0usize, 0usize);
    let status = call(std::ptr::null_mut(), 0, &mut len, &mut count);
    if status != RX_TRUNC {
        return Ok(present(ctx, status)?.then(Vec::new));
    }
    let mut buf = vec![0u8; len + 1];
    check(
        ctx,
        call(buf.as_mut_ptr().cast(), len + 1, &mut len, &mut count),
    )?;
    buf.truncate(len);
    Ok(Some(
        utf8(buf)?
            .split_terminator('\0')
            .map(String::from)
            .collect(),
    ))
}

/// A list of values (the array protocol). `None` when the door answers `RX_ABSENT`.
fn array<T: Copy + Default>(
    ctx: RxCtxPtr,
    call: impl Fn(*mut T, usize, &mut usize) -> c_int,
) -> Result<Option<Vec<T>>, DoorError> {
    let mut count = 0usize;
    let status = call(std::ptr::null_mut(), 0, &mut count);
    if status != RX_TRUNC {
        return Ok(present(ctx, status)?.then(Vec::new));
    }
    let mut buf = vec![T::default(); count];
    check(ctx, call(buf.as_mut_ptr(), count, &mut count))?;
    buf.truncate(count);
    Ok(Some(buf))
}

/// A list the door answers for every valid question: `RX_ABSENT` there is an answer outside the protocol.
fn always<T>(answer: Result<Option<T>, DoorError>) -> Result<T, DoorError> {
    answer?.ok_or_else(|| DoorError {
        status: RX_PANIC,
        reason: "the door answered RX_ABSENT for a list it always answers".into(),
    })
}

/// An `int` flag answer (`*out` is 0 or 1).
fn flag(ctx: RxCtxPtr, call: impl FnOnce(&mut c_int) -> c_int) -> Result<bool, DoorError> {
    let mut out: c_int = 0;
    check(ctx, call(&mut out))?;
    Ok(out != 0)
}

/// The text of a NUL-terminated C character array.
fn array_text(chars: &[c_char]) -> Result<String, DoorError> {
    utf8(
        chars
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c.to_ne_bytes()[0])
            .collect(),
    )
}

/// The part of a pair as the door answered it.
fn part(raw: &rx_pair_part) -> Result<Part, DoorError> {
    match raw.kind {
        0 => Ok(Part::Absent),
        1 => Ok(Part::Number(raw.number)),
        2 => array_text(&raw.text).map(Part::Text),
        kind => Err(DoorError {
            status: RX_PANIC,
            reason: format!("a pair part of kind {kind}"),
        }),
    }
}

/// A list of pairs (the two-call protocol of `rx_field_pairs`). `None` when the door answers `RX_ABSENT`.
fn pairs(
    ctx: RxCtxPtr,
    call: impl Fn(*mut rx_pair, usize, &mut usize) -> c_int,
) -> Result<Option<Vec<(Part, Part)>>, DoorError> {
    let empty = rx_pair_part {
        kind: 0,
        number: 0,
        text: [0; RX_TAG_CAP as usize],
    };
    let mut count = 0usize;
    let status = call(std::ptr::null_mut(), 0, &mut count);
    if status != RX_TRUNC {
        return Ok(present(ctx, status)?.then(Vec::new));
    }
    let mut buf = vec![
        rx_pair {
            first: empty,
            second: empty
        };
        count
    ];
    check(ctx, call(buf.as_mut_ptr(), count, &mut count))?;
    buf.truncate(count);
    buf.iter()
        .map(|p| Ok((part(&p.first)?, part(&p.second)?)))
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

/// The class name of a node.
///
/// # Errors
/// The door's status and reason (a node the context does not hold).
pub fn class(ctx: RxCtxPtr, node: rx_node) -> Result<String, DoorError> {
    // SAFETY: the context is live; the buffer and length come from `text`.
    always(text(ctx, |b, c, l| unsafe {
        rx_class(ctx.raw(), node, b, c, l)
    }))
}

/// Whether the node's class is exactly `name` (a refinement of it does not count, unlike `is_a`).
///
/// # Errors
/// As `class`.
pub fn class_is(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<bool, DoorError> {
    Ok(class(ctx, node)? == name)
}

/// The operands of a node, in order.
///
/// # Errors
/// As `class`.
pub fn operands(ctx: RxCtxPtr, node: rx_node) -> Result<Vec<rx_node>, DoorError> {
    // SAFETY: the context is live; the buffer and count come from `array`.
    always(array(ctx, |b, c, n| unsafe {
        rx_operands(ctx.raw(), node, b, c, n)
    }))
}

/// The nodes of a walk, in order.
///
/// # Errors
/// The door's status and reason (a walk the context does not hold).
pub fn walk_order(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<rx_node>, DoorError> {
    // SAFETY: as `operands`.
    always(array(ctx, |b, c, n| unsafe {
        rx_walk_order(ctx.raw(), walk, b, c, n)
    }))
}

/// The nodes of a loop's body, post-order.
///
/// # Errors
/// As `class`.
pub fn body_nodes(ctx: RxCtxPtr, lp: rx_node) -> Result<Vec<rx_node>, DoorError> {
    // SAFETY: as `operands`.
    always(array(ctx, |b, c, n| unsafe {
        rx_body_nodes(ctx.raw(), lp, b, c, n)
    }))
}

/// What a loop's body evaluates, in emission order.
///
/// # Errors
/// As `class`.
pub fn body_roots(ctx: RxCtxPtr, lp: rx_node) -> Result<Vec<rx_node>, DoorError> {
    // SAFETY: as `operands`.
    always(array(ctx, |b, c, n| unsafe {
        rx_body_roots(ctx.raw(), lp, b, c, n)
    }))
}

/// The dispatch nodes of a walk.
///
/// # Errors
/// As `walk_order`.
pub fn dispatch_nodes(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<rx_node>, DoorError> {
    // SAFETY: as `operands`.
    always(array(ctx, |b, c, n| unsafe {
        rx_dispatch_nodes(ctx.raw(), walk, b, c, n)
    }))
}

/// Whether the walk binds the slot (role, name).
///
/// # Errors
/// As `walk_order`, or a text holding a NUL.
pub fn walk_binds(ctx: RxCtxPtr, walk: rx_walk, role: &str, name: &str) -> Result<bool, DoorError> {
    let (role, name) = (c_text(role)?, c_text(name)?);
    // SAFETY: the context is live; the texts are NUL-terminated and outlive the call.
    flag(ctx, |out| unsafe {
        rx_walk_binds(ctx.raw(), walk, role.as_ptr(), name.as_ptr(), out)
    })
}

/// The walk's argument list as (role, name) pairs in argument order.
///
/// # Errors
/// As `walk_order`.
pub fn walk_args(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<(String, String)>, DoorError> {
    // SAFETY: the context is live; the buffer and lengths come from `names`.
    let texts = always(names(ctx, |b, c, l, n| unsafe {
        rx_walk_args(ctx.raw(), walk, b, c, l, n)
    }))?;
    Ok(texts
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[role, name]| (role.clone(), name.clone()))
        .collect())
}

/// The digest of a walk, 64 hex digits.
///
/// # Errors
/// As `walk_order`.
pub fn digest(ctx: RxCtxPtr, walk: rx_walk) -> Result<String, DoorError> {
    let mut out = [0 as c_char; 65];
    // SAFETY: the context is live; the buffer holds the 65 bytes the door writes.
    check(ctx, unsafe { rx_digest(ctx.raw(), walk, out.as_mut_ptr()) })?;
    array_text(&out)
}

/// The canonical position of a node the walk reached.
///
/// # Errors
/// As `walk_order`, or a node the walk did not reach.
pub fn walk_position(ctx: RxCtxPtr, walk: rx_walk, node: rx_node) -> Result<u32, DoorError> {
    let mut position = 0u32;
    // SAFETY: the context is live; `position` takes one write.
    check(ctx, unsafe {
        rx_walk_position(ctx.raw(), walk, node, &raw mut position)
    })?;
    Ok(position)
}

/// Whether a node lies inside a loop body of the walk.
///
/// # Errors
/// As `walk_position`.
pub fn in_loop_body(ctx: RxCtxPtr, walk: rx_walk, node: rx_node) -> Result<bool, DoorError> {
    // SAFETY: the context is live; `out` takes one write.
    flag(ctx, |out| unsafe {
        rx_in_loop_body(ctx.raw(), walk, node, out)
    })
}

/// The canonical walk over the sinks that keeps the slots the walk `like` binds.
///
/// # Errors
/// The door's status and reason.
pub fn canonical_like(
    ctx: RxCtxPtr,
    sinks: &[rx_node],
    like: rx_walk,
) -> Result<rx_walk, DoorError> {
    let mut walk = rx_walk::MAX;
    // SAFETY: the context is live; the slice is valid for its length; `walk` takes one write.
    check(ctx, unsafe {
        rx_canonical_like(ctx.raw(), sinks.as_ptr(), sinks.len(), like, &raw mut walk)
    })?;
    Ok(walk)
}

/// Whether a node is of the kind named or of a kind that refines it.
///
/// # Errors
/// As `class`, or a text holding a NUL.
pub fn is_a(ctx: RxCtxPtr, node: rx_node, kind: &str) -> Result<bool, DoorError> {
    let kind = c_text(kind)?;
    // SAFETY: the context is live; the text is NUL-terminated and outlives the call.
    flag(ctx, |out| unsafe {
        rx_is_a(ctx.raw(), node, kind.as_ptr(), out)
    })
}

/// Whether the runtime zeroes the written plane a sink commits to before the run.
///
/// # Errors
/// As `class`.
pub fn zeroes_plane(ctx: RxCtxPtr, node: rx_node) -> Result<bool, DoorError> {
    // SAFETY: the context is live; `out` takes one write.
    flag(ctx, |out| unsafe { rx_zeroes_plane(ctx.raw(), node, out) })
}

/// Whether the update commits through a companion plane.
///
/// # Errors
/// As `class`.
pub fn compensates(ctx: RxCtxPtr, node: rx_node) -> Result<bool, DoorError> {
    // SAFETY: the context is live; `out` takes one write.
    flag(ctx, |out| unsafe { rx_compensates(ctx.raw(), node, out) })
}

/// Whether two index expressions are the same value.
///
/// # Errors
/// As `class`.
pub fn same_index(ctx: RxCtxPtr, a: rx_node, b: rx_node) -> Result<bool, DoorError> {
    // SAFETY: the context is live; `out` takes one write.
    flag(ctx, |out| unsafe { rx_same_index(ctx.raw(), a, b, out) })
}

/// The dtype name of a dtype code of `raptor_ir_front.h`.
fn dtype_name(code: c_int) -> Option<&'static str> {
    Some(match code {
        RX_F64 => "f64",
        RX_F32 => "f32",
        RX_I32 => "i32",
        RX_I64 => "i64",
        RX_BOOL => "bool",
        RX_INT32 => "int32",
        RX_UINT32 => "uint32",
        RX_UINT64 => "uint64",
        _ => return None,
    })
}

/// The type of a node.
///
/// # Errors
/// As `class`; a dtype code or rank the header does not state is `RX_PANIC`.
pub fn ttype_of(ctx: RxCtxPtr, node: rx_node) -> Result<Ttype, DoorError> {
    let mut raw = rx_type {
        rank: 0,
        dims: [0; RX_MAX_RANK as usize],
        dtype: 0,
        tag: [0; RX_TAG_CAP as usize],
    };
    // SAFETY: the context is live; `raw` takes one write.
    check(ctx, unsafe { rx_ttype_of(ctx.raw(), node, &raw mut raw) })?;
    let protocol = |what: String| DoorError {
        status: RX_PANIC,
        reason: what,
    };
    let dtype =
        dtype_name(raw.dtype).ok_or_else(|| protocol(format!("the dtype code {}", raw.dtype)))?;
    let shape = usize::try_from(raw.rank)
        .ok()
        .and_then(|rank| raw.dims.get(..rank))
        .ok_or_else(|| protocol(format!("the rank {}", raw.rank)))?;
    let tag = array_text(&raw.tag)?;
    Ok(Ttype {
        shape: shape.to_vec(),
        dtype: dtype.to_string(),
        tag: (!tag.is_empty()).then_some(tag),
    })
}

/// The kind of value a field holds, one of the `RX_KIND_` codes.
///
/// # Errors
/// As `class`, a node without the field, or a text holding a NUL.
pub fn field_kind(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<c_int, DoorError> {
    let name = c_text(name)?;
    let mut kind: c_int = 0;
    // SAFETY: the context is live; the text outlives the call; `kind` takes one write.
    check(ctx, unsafe {
        rx_field_kind(ctx.raw(), node, name.as_ptr(), &raw mut kind)
    })?;
    Ok(kind)
}

/// A text field; `None` when it holds None.
///
/// # Errors
/// As `field_kind`, or a field of another kind.
pub fn field_text(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<String>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: the context is live; the text outlives the call; the buffer and length come from `text`.
    text(ctx, |b, c, l| unsafe {
        rx_field_text(ctx.raw(), node, name.as_ptr(), b, c, l)
    })
}

/// A text field that must hold text: the same read as `field_text`, refused with `RX_ABSENT` when the field holds None.
///
/// # Errors
/// As `field_text`, or the field holds None.
pub fn text_field(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<String, DoorError> {
    field_text(ctx, node, name)?.ok_or_else(|| DoorError {
        status: RX_ABSENT,
        reason: format!("node {node} has no {name}"),
    })
}

/// An integer field; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_int(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<i64>, DoorError> {
    let name = c_text(name)?;
    let mut out = 0i64;
    // SAFETY: the context is live; the text outlives the call; `out` takes one write.
    let status = unsafe { rx_field_int(ctx.raw(), node, name.as_ptr(), &raw mut out) };
    Ok(present(ctx, status)?.then_some(out))
}

/// A real field (an integer field is read as its real value); `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_real(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<f64>, DoorError> {
    let name = c_text(name)?;
    let mut out = 0f64;
    // SAFETY: as `field_int`.
    let status = unsafe { rx_field_real(ctx.raw(), node, name.as_ptr(), &raw mut out) };
    Ok(present(ctx, status)?.then_some(out))
}

/// A flag field; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_flag(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<bool>, DoorError> {
    let name = c_text(name)?;
    let mut out: c_int = 0;
    // SAFETY: as `field_int`.
    let status = unsafe { rx_field_flag(ctx.raw(), node, name.as_ptr(), &raw mut out) };
    Ok(present(ctx, status)?.then_some(out != 0))
}

/// The nodes a field refers to, each distinct node once; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_nodes(
    ctx: RxCtxPtr,
    node: rx_node,
    name: &str,
) -> Result<Option<Vec<rx_node>>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: the context is live; the text outlives the call; the buffer and count come from `array`.
    array(ctx, |b, c, n| unsafe {
        rx_field_nodes(ctx.raw(), node, name.as_ptr(), b, c, n)
    })
}

/// The nodes a field refers to in the order they appear; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_node_list(
    ctx: RxCtxPtr,
    node: rx_node,
    name: &str,
) -> Result<Option<Vec<rx_node>>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: as `field_nodes`.
    array(ctx, |b, c, n| unsafe {
        rx_field_node_list(ctx.raw(), node, name.as_ptr(), b, c, n)
    })
}

/// A tuple or list of integers; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_ints(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<Vec<i64>>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: as `field_nodes`.
    array(ctx, |b, c, n| unsafe {
        rx_field_ints(ctx.raw(), node, name.as_ptr(), b, c, n)
    })
}

/// A tuple or list of texts; `None` when it holds None.
///
/// # Errors
/// As `field_text`.
pub fn field_names(
    ctx: RxCtxPtr,
    node: rx_node,
    name: &str,
) -> Result<Option<Vec<String>>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: the context is live; the text outlives the call; the buffer and lengths come from `names`.
    names(ctx, |b, c, l, n| unsafe {
        rx_field_names(ctx.raw(), node, name.as_ptr(), b, c, l, n)
    })
}

/// A tuple of pairs; `None` when it holds None.
///
/// # Errors
/// As `field_text`, or anything but pairs of the three part kinds.
pub fn field_pairs(
    ctx: RxCtxPtr,
    node: rx_node,
    name: &str,
) -> Result<Option<Vec<(Part, Part)>>, DoorError> {
    let name = c_text(name)?;
    // SAFETY: the context is live; the text outlives the call; the buffer and count come from `pairs`.
    pairs(ctx, |b, c, n| unsafe {
        rx_field_pairs(ctx.raw(), node, name.as_ptr(), b, c, n)
    })
}

/// How many pairs a field holds: 0 for a field that holds None (the axes a plane leaf declares).
///
/// # Errors
/// As `field_pairs`.
pub fn axes_declared(ctx: RxCtxPtr, leaf: rx_node) -> Result<usize, DoorError> {
    let name = c_text("axes")?;
    let mut count = 0usize;
    // SAFETY: the context is live; the text outlives the call; no buffer is given, `count` takes one write.
    let status = unsafe {
        rx_field_pairs(
            ctx.raw(),
            leaf,
            name.as_ptr(),
            std::ptr::null_mut(),
            0,
            &raw mut count,
        )
    };
    if status != RX_TRUNC {
        present(ctx, status)?;
    }
    Ok(count)
}

/// The (label, extent) pairs of an axis list.
pub type AxisList = Vec<(String, Option<i64>)>;

/// An axis list: the (label, extent) pairs a field holds, in order, an extent known only at run time being `None`;
/// `None` when the field holds None.
///
/// # Errors
/// As `field_pairs`, or a label that is not a text, or an extent that is neither a whole number nor absent.
pub fn field_axes(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Option<AxisList>, DoorError> {
    let wrong = |what: &str| DoorError {
        status: RX_PANIC,
        reason: format!("the axis list {name} holds {what}"),
    };
    field_pairs(ctx, node, name)?
        .map(|held| {
            held.into_iter()
                .map(|pair| match pair {
                    (Part::Text(label), Part::Absent) => Ok((label, None)),
                    (Part::Text(label), Part::Number(extent)) => Ok((label, Some(extent))),
                    (Part::Text(_), Part::Text(_)) => {
                        Err(wrong("an extent that is not a whole number"))
                    }
                    _ => Err(wrong("a label that is not a text")),
                })
                .collect()
        })
        .transpose()
}

/// The summing sample sums of the walk as pairs (the sum's plane, its companion plane).
///
/// # Errors
/// As `walk_order`.
pub fn walk_companions(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<(Part, Part)>, DoorError> {
    // SAFETY: the context is live; the buffer and count come from `pairs`.
    always(pairs(ctx, |b, c, n| unsafe {
        rw_walk_companions(ctx.raw(), walk, b, c, n)
    }))
}

/// The companion planes of the compensated keyed accumulates of the walk as pairs (companion, the plane it compensates).
///
/// # Errors
/// As `walk_order`.
pub fn walk_accum_companions(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<(Part, Part)>, DoorError> {
    // SAFETY: as `walk_companions`.
    always(pairs(ctx, |b, c, n| unsafe {
        rx_walk_accum_companions(ctx.raw(), walk, b, c, n)
    }))
}

/// What a field holds when it holds a scalar, a list of integers or nothing.
#[derive(Clone, Debug, PartialEq)]
pub enum Scalar {
    /// The field holds nothing.
    Absent,
    /// A text.
    Text(String),
    /// An integer.
    Int(i64),
    /// A real number.
    Real(f64),
    /// A flag.
    Flag(bool),
    /// A tuple of integers.
    Ints(Vec<i64>),
}

impl Scalar {
    /// Whether two scalars are the same value: of one kind, and a real bit for bit (so `0.0` and `-0.0` differ and a
    /// not-a-number equals itself).
    #[must_use]
    pub fn same_value(&self, other: &Scalar) -> bool {
        match (self, other) {
            (Scalar::Real(a), Scalar::Real(b)) => a.to_bits() == b.to_bits(),
            _ => self == other,
        }
    }

    /// The kind of the scalar in words, for a message.
    #[must_use]
    pub fn kind_name(&self) -> &'static str {
        match self {
            Scalar::Absent => "nothing",
            Scalar::Text(_) => "text",
            Scalar::Int(_) => "an integer",
            Scalar::Real(_) => "a real",
            Scalar::Flag(_) => "a flag",
            Scalar::Ints(_) => "a tuple of integers",
        }
    }
}

/// The scalar a field holds, read by the typed reader its kind picks.
///
/// # Errors
/// As `field_kind`; a field that holds more than a scalar is refused with `RX_BADARG`.
pub fn field_scalar(ctx: RxCtxPtr, node: rx_node, name: &str) -> Result<Scalar, DoorError> {
    let lost = || DoorError {
        status: RX_PANIC,
        reason: format!("node {node} lost its {name}"),
    };
    Ok(match field_kind(ctx, node, name)? {
        RX_KIND_ABSENT => Scalar::Absent,
        RX_KIND_TEXT => Scalar::Text(field_text(ctx, node, name)?.ok_or_else(lost)?),
        RX_KIND_INTEGER => Scalar::Int(field_int(ctx, node, name)?.ok_or_else(lost)?),
        RX_KIND_REAL => Scalar::Real(field_real(ctx, node, name)?.ok_or_else(lost)?),
        RX_KIND_FLAG => Scalar::Flag(field_flag(ctx, node, name)?.ok_or_else(lost)?),
        RX_KIND_INTS => Scalar::Ints(field_ints(ctx, node, name)?.ok_or_else(lost)?),
        _ => {
            return Err(DoorError {
                status: RX_BADARG,
                reason: format!("the field {name} holds more than a scalar"),
            })
        }
    })
}

/// How many nodes the context holds.
///
/// # Errors
/// The door's status and reason.
pub fn node_count(ctx: RxCtxPtr) -> Result<usize, DoorError> {
    let mut out = 0usize;
    // SAFETY: the context is live; `out` is one cell.
    check(ctx, unsafe { rx_node_count(ctx.raw(), &raw mut out) })?;
    Ok(out)
}

/// The names the nodes under the sinks carry.
///
/// # Errors
/// The door's status and reason (a sink the context does not hold).
pub fn names_under(ctx: RxCtxPtr, sinks: &[rx_node]) -> Result<Vec<String>, DoorError> {
    // SAFETY: the context is live; the sinks outlive the call; the buffer and lengths come from `names`.
    always(names(ctx, |b, c, l, n| unsafe {
        rw_names_under(ctx.raw(), sinks.as_ptr(), sinks.len(), b, c, l, n)
    }))
}

/// The scratch planes of the ordered scatter into `target`: keys, values, partial sums and status.
///
/// # Errors
/// As `names_under`, or a target holding a NUL.
pub fn scatter_plan(ctx: RxCtxPtr, target: &str) -> Result<Vec<String>, DoorError> {
    let target = c_text(target)?;
    // SAFETY: the context is live; the text outlives the call; the buffer and lengths come from `names`.
    always(names(ctx, |b, c, l, n| unsafe {
        rw_scatter_plan(ctx.raw(), target.as_ptr(), b, c, l, n)
    }))
}

/// The 64-bit floating-point operations of one trip of the walk's one top-level loop; `None` when it has not exactly one.
///
/// # Errors
/// As `walk_order`.
pub fn step_fp64_ops(ctx: RxCtxPtr, walk: rx_walk) -> Result<Option<i64>, DoorError> {
    let mut out = 0i64;
    // SAFETY: the context is live; `out` is one cell.
    let found = present(ctx, unsafe {
        rw_step_fp64_ops(ctx.raw(), walk, &raw mut out)
    })?;
    Ok(found.then_some(out))
}

/// The bytes of per-lane storage the walk's kernel declares for its library results.
///
/// # Errors
/// As `walk_order`, or a refusal of the form or the threshold.
pub fn working_set_bytes(
    ctx: RxCtxPtr,
    walk: rx_walk,
    fold_min: Option<i64>,
    form: &str,
) -> Result<i64, DoorError> {
    let form = c_text(form)?;
    let fold_min = fold_min
        .as_ref()
        .map_or(std::ptr::null(), std::ptr::from_ref);
    let mut out = 0i64;
    // SAFETY: the context is live; the text and threshold outlive the call; `out` is one cell.
    check(ctx, unsafe {
        rw_working_set_bytes(ctx.raw(), walk, fold_min, form.as_ptr(), &raw mut out)
    })?;
    Ok(out)
}

/// A record answer: the text protocol, then the record read from it. `None` when the door answers `RX_ABSENT`.
fn record<T: Record>(
    ctx: RxCtxPtr,
    call: impl Fn(*mut c_char, usize, &mut usize) -> c_int,
) -> Result<Option<T>, DoorError> {
    text(ctx, call)?
        .map(|answer| {
            from_text(&answer).map_err(|why| DoorError {
                status: RX_PANIC,
                reason: format!("the door answered a record that does not read: {why}"),
            })
        })
        .transpose()
}

/// The planes a caller declared staged, as the door takes them: one per line.
fn staged_lines(staged: &[&str]) -> Result<CString, DoorError> {
    c_text(&staged.join("\n"))
}

/// The cost of every dispatch group of the walk, in the walk's dispatch listing order.
///
/// # Errors
/// As `walk_order`.
pub fn dispatch_costs(ctx: RxCtxPtr, walk: rx_walk) -> Result<Vec<GroupCost>, DoorError> {
    // SAFETY: the context is live; the buffer and length come from `text`.
    always(record(ctx, |b, c, l| unsafe {
        rw_dispatch_costs(ctx.raw(), walk, b, c, l)
    }))
}

/// The contraction the sinks commit; `None` for sinks outside the family.
///
/// # Errors
/// As `names_under`.
pub fn contraction(
    ctx: RxCtxPtr,
    sinks: &[rx_node],
    staged: &[&str],
) -> Result<Option<Contraction>, DoorError> {
    let staged = staged_lines(staged)?;
    // SAFETY: the context is live; the sinks and text outlive the call; the buffer and length come from `text`.
    record(ctx, |b, c, l| unsafe {
        rw_contraction(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            staged.as_ptr(),
            b,
            c,
            l,
        )
    })
}

/// The matrix product of the contraction the sinks commit; `None` when there is none.
///
/// # Errors
/// As `names_under`.
pub fn gemm_plan(
    ctx: RxCtxPtr,
    sinks: &[rx_node],
    staged: &[&str],
) -> Result<Option<GemmPlan>, DoorError> {
    let staged = staged_lines(staged)?;
    // SAFETY: as `contraction`.
    record(ctx, |b, c, l| unsafe {
        rw_gemm_plan(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            staged.as_ptr(),
            b,
            c,
            l,
        )
    })
}

/// The thread box of the kernel with the sinks; `None` when it is not written boxed.
///
/// # Errors
/// As `names_under`.
pub fn choose_box(
    ctx: RxCtxPtr,
    sinks: &[rx_node],
    group: i64,
    card_lanes: i64,
) -> Result<Option<ChosenBox>, DoorError> {
    // SAFETY: the context is live; the sinks outlive the call; the buffer and length come from `text`.
    record(ctx, |b, c, l| unsafe {
        rw_choose_box(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            group,
            card_lanes,
            b,
            c,
            l,
        )
    })
}

/// One kernel of a chain: its name and its sinks.
#[derive(Clone, Copy, Debug)]
pub struct ChainMember<'a> {
    /// The kernel's name.
    pub name: &'a str,
    /// The kernel's sinks.
    pub sinks: &'a [rx_node],
}

/// The boundaries the fusion cost rule cuts in the chain (boundary `b` is before member `b`). The cut is weighed by composing
/// the members in the context, which makes nodes there.
///
/// # Errors
/// As `names_under`, or a row the door refuses.
pub fn chain_cuts(
    ctx: RxCtxPtr,
    members: &[ChainMember],
    row: &FusionRow,
    single: bool,
    samples: i64,
) -> Result<Vec<usize>, DoorError> {
    let sinks: Vec<rx_node> = members
        .iter()
        .flat_map(|m| m.sinks.iter().copied())
        .collect();
    let counts: Vec<usize> = members.iter().map(|m| m.sinks.len()).collect();
    let names: Vec<&str> = members.iter().map(|m| m.name).collect();
    let names = staged_lines(&names)?;
    let row = to_text(row).map_err(|why| DoorError {
        status: RX_BADARG,
        reason: format!("row: {why}"),
    })?;
    let row = c_text(&row)?;
    let mut buf = vec![0usize; members.len().saturating_sub(1)];
    let mut count = 0usize;
    // SAFETY: the context is live; every slice and text outlives the call; buf holds the most boundaries a chain has, so
    // the call answers in one pass and composes the members once.
    check(ctx, unsafe {
        rw_chain_cuts(
            ctx.raw(),
            sinks.as_ptr(),
            sinks.len(),
            counts.as_ptr(),
            counts.len(),
            names.as_ptr(),
            row.as_ptr(),
            c_int::from(single),
            samples,
            buf.as_mut_ptr(),
            buf.len(),
            &raw mut count,
        )
    })?;
    buf.truncate(count);
    Ok(buf)
}

/// The cut of a kernel's sinks into stages. The split makes nodes in the context on every call, so the answer is asked for
/// with a buffer that grows until one call's answer fits; that call's answer is the one returned.
///
/// # Errors
/// As `names_under`, or facts the door refuses.
pub fn stages(ctx: RxCtxPtr, sinks: &[rx_node], facts: &StageFacts) -> Result<Stages, DoorError> {
    let facts = to_text(facts).map_err(|why| DoorError {
        status: RX_BADARG,
        reason: format!("facts: {why}"),
    })?;
    let facts = c_text(&facts)?;
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let mut len = 0usize;
        // SAFETY: the context is live; the sinks and text outlive the call; buf holds buf.len() bytes.
        let status = unsafe {
            rw_stages(
                ctx.raw(),
                sinks.as_ptr(),
                sinks.len(),
                facts.as_ptr(),
                buf.as_mut_ptr().cast(),
                buf.len(),
                &raw mut len,
            )
        };
        if status == RX_TRUNC {
            buf.resize(2 * (len + 1), 0);
            continue;
        }
        check(ctx, status)?;
        buf.truncate(len);
        return from_text(&utf8(buf)?).map_err(|why| DoorError {
            status: RX_PANIC,
            reason: format!("the door answered a record that does not read: {why}"),
        });
    }
}
