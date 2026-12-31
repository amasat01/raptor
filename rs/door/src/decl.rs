//! The C door of raptor as Rust declarations, written by raptor_door_gen from raptor_ir.h, raptor_ir_front.h, raptor_ir_query.h, raptor_wings.h, raptor_wings_front.h, raptor_integers.h.
//! Never edited by hand: the test `the_declarations_equal_the_header` writes them again and compares.
//! The names are the headers' own, so each item is found in its header under the same name.
#![allow(non_camel_case_types)] // the C type names of the headers
#![allow(clippy::doc_markdown)] // the docs are the headers' comments, word for word

use std::ffi::{c_char, c_int};

// raptor_ir.h

/// * An IR context: the arena that owns every node and walk the calls make. Made by rx_ctx_new, freed by rx_ctx_free; opaque to a caller.
#[repr(C)]
pub struct rx_ctx {
    /// Keeps the type from being made in Rust: it is only reached through a pointer.
    _opaque: [u8; 0],
}
/// * The handle of a node: its index in the context that made it, valid only with that context.
pub type rx_node = u32;
/// * The handle of a canonical walk that rx_canonical or rx_canonical_like stored in a context, valid only with that context.
pub type rx_walk = u32;
/// * The status every call returns: RX_OK done; RX_REFUSED the request is refused, and rx_last_error says why; RX_BADARG a NULL context or argument, or one malformed; RX_TRUNC the caller's buffer is too small; RX_PANIC an internal failure, caught at the door; RX_ABSENT a valid question whose answer is that there is none, not a refusal.
pub const RX_OK: c_int = 0;
/// `RX_REFUSED` of raptor_ir.h.
pub const RX_REFUSED: c_int = 1;
/// `RX_BADARG` of raptor_ir.h.
pub const RX_BADARG: c_int = 2;
/// `RX_TRUNC` of raptor_ir.h.
pub const RX_TRUNC: c_int = 3;
/// `RX_PANIC` of raptor_ir.h.
pub const RX_PANIC: c_int = 4;
/// `RX_ABSENT` of raptor_ir.h.
pub const RX_ABSENT: c_int = 5;
extern "C" {
    /// * A new empty context, or NULL when it cannot be made.
    pub fn rx_ctx_new() -> *mut rx_ctx;
    /// * Frees the context and every node and walk it holds; NULL is allowed. No handle of the context is valid afterwards.
    pub fn rx_ctx_free(ctx: *mut rx_ctx);
    /// * The text of the last refusal or failure of a call on the context, "" before any and for a NULL context. The pointer is valid until the next failing call on the context or rx_ctx_free.
    pub fn rx_last_error(ctx: *const rx_ctx) -> *const c_char;
    /// * The code of the last refusal, "" when it has none. A code is a promise to callers, who may match on it; the text is not. The codes: "derived_loop_rewrite" (rx_rebuild of a loop that commits once per iteration).
    pub fn rx_last_code(ctx: *const rx_ctx) -> *const c_char;
    /// * Declares the node classes of a dialect manifest (JSON) in this context.
    pub fn rx_declare_dialect(ctx: *mut rx_ctx, manifest_json: *const c_char, n: usize, first_party_kt: *const c_char) -> c_int;
    /// * Appends one node record and returns its handle; two equal calls give two handles. fields_kt is key text: a tuple of (name, value) pairs, a value being None, True, False, an int, a float, a string, a tuple, a list, a record Name(f=v, ...) or a node reference #h.
    pub fn rx_make(ctx: *mut rx_ctx, cls: *const c_char, dtype: *const c_char, shape: *const i64, rank: usize, tag: *const c_char, ops: *const rx_node, nops: usize, fields_kt: *const c_char, n: usize, out: *mut rx_node) -> c_int;
    /// * Builds a node from constructor parameters (a tuple of (name, value) pairs; #i in a value is refs[i]): the declared program runs forward.
    pub fn rx_new(ctx: *mut rx_ctx, cls: *const c_char, params_kt: *const c_char, n: usize, refs: *const rx_node, nrefs: usize, out: *mut rx_node) -> c_int;
    /// * Builds an Op of a kind with its result type inferred from the operands; literal_kt is value text, empty for None.
    pub fn rx_make_op(ctx: *mut rx_ctx, kind: *const c_char, ops: *const rx_node, nops: usize, literal_kt: *const c_char, n: usize, out: *mut rx_node) -> c_int;
    /// * Builds an Op of a kind over the operands that carries the `literal` field of the node *like (NULL: no literal); the result type is inferred as rx_make_op does.
    pub fn rx_make_op_like(ctx: *mut rx_ctx, kind: *const c_char, ops: *const rx_node, nops: usize, like: *const rx_node, out: *mut rx_node) -> c_int;
    /// * The canonical walk of the sinks, stored in the context, its handle in *out: the traversal of the sinks (and of the loop bodies they commit), the slots the walk binds in argument order, its access class and a digest. declared_kt is the key text of a tuple of Slot records and one IndexWidth(bits=n) record (NULL: none); force_access raises the access class to the one named when that is higher (NULL: no raising); exempt_kt is a tuple of plane names (NULL: none). Refuses an empty set of roots, a root that is not a sink, and a binding conflict.
    pub fn rx_canonical(ctx: *mut rx_ctx, sinks: *const rx_node, n: usize, declared_kt: *const c_char, force_access: *const c_char, exempt_kt: *const c_char, out: *mut rx_walk) -> c_int;
    /// * The canonical walk over the sinks that keeps the slots the walk `like` binds (a sub-render of a unit binds the same arguments as its entry); no plane is exempt.
    pub fn rx_canonical_like(ctx: *mut rx_ctx, sinks: *const rx_node, n: usize, like: rx_walk, out: *mut rx_walk) -> c_int;
    /// * The digest of the walk as 64 lower-case hexadecimal digits and a NUL in out65. Equal digests mean equal walks.
    pub fn rx_digest(ctx: *mut rx_ctx, walk: rx_walk, out65: *mut c_char) -> c_int;
    /// * Sets the context's last error text (a backend reports its own refusals through the same channel).
    pub fn rx_set_error(ctx: *mut rx_ctx, msg: *const c_char, n: usize) -> c_int;
    /// * Sets the code of the last refusal (see rx_last_code), for a backend that forwards a refusal of its own context. Every call clears the code, so this one follows the rx_set_error it belongs to.
    pub fn rx_set_code(ctx: *mut rx_ctx, code: *const c_char, n: usize) -> c_int;
    /// * Builds a Loop and computes its boundary: the free operands are not given but found, as the maximal loop-invariant subexpressions of the body (reads under a dispatch arm are gated first). carries, inits and nexts are ncarries long; exit_cond, count and dynamic are NULL for none.
    pub fn rx_new_loop(ctx: *mut rx_ctx, index: rx_node, carries: *const rx_node, ncarries: usize, inits: *const rx_node, nexts: *const rx_node, start: i64, stop: i64, step: i64, body_sinks: *const rx_node, nsinks: usize, exit_cond: *const rx_node, exit_values: *const rx_node, nexit: usize, count: *const rx_node, count_tail: c_int, dynamic: *const c_char, out: *mut rx_node) -> c_int;
    /// * The loop-invariant boundary values of the body roots, maximal and in deterministic order (two-call array protocol: *n is the count, RX_TRUNC when cap is smaller): the walk from the roots stops at the highest node that does not depend on the nodes in own (the carries and the index). A read under a dispatch or select arm that gathers stays in the body unless it is in gates.
    pub fn rx_loop_boundary(ctx: *mut rx_ctx, roots: *const rx_node, nroots: usize, own: *const rx_node, nown: usize, gates: *const rx_node, ngates: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The roots with every node of the mapping (from[i] becomes to[i], by handle) replaced; an unchanged subtree is reused, not copied.
    pub fn rx_substitute(ctx: *mut rx_ctx, roots: *const rx_node, nroots: usize, from: *const rx_node, to: *const rx_node, nmap: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The node over other operands, every other field kept (a loop is minted again by the loop constructor).
    pub fn rx_rebuild(ctx: *mut rx_ctx, node: rx_node, operands: *const rx_node, nops: usize, out: *mut rx_node) -> c_int;
    /// * The text record of the graph the n roots reach, which rx_load reads back (the text protocol of this header).
    pub fn rx_dump(ctx: *mut rx_ctx, roots: *const rx_node, n: usize, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The line of the dump of the roots that each root is (the number `root|#p` of its line), in the order of roots: the number a node has in that dump.
    pub fn rx_dump_numbers(ctx: *mut rx_ctx, roots: *const rx_node, n: usize, buf: *mut i64, cap: usize, count: *mut usize) -> c_int;
    /// * Makes the nodes of a text written by rx_dump (n bytes, not NUL-terminated) in the context and gives the handles of its roots in roots: *nroots is their count, RX_TRUNC when cap is smaller. A text that is not a dump is a refusal and no node is kept.
    pub fn rx_load(ctx: *mut rx_ctx, text: *const c_char, n: usize, roots: *mut rx_node, cap: usize, nroots: *mut usize) -> c_int;
}

// raptor_ir_front.h

/// * The most extents a node type holds, and the size in bytes of a tag with its NUL.
pub const RX_MAX_RANK: c_int = 8;
/// `RX_TAG_CAP` of raptor_ir_front.h.
pub const RX_TAG_CAP: c_int = 64;
/// * The dtype codes of rx_type: the positions in the core's dtype list.
pub const RX_F64: c_int = 0;
/// `RX_F32` of raptor_ir_front.h.
pub const RX_F32: c_int = 1;
/// `RX_I32` of raptor_ir_front.h.
pub const RX_I32: c_int = 2;
/// `RX_I64` of raptor_ir_front.h.
pub const RX_I64: c_int = 3;
/// `RX_BOOL` of raptor_ir_front.h.
pub const RX_BOOL: c_int = 4;
/// `RX_INT32` of raptor_ir_front.h.
pub const RX_INT32: c_int = 5;
/// `RX_UINT32` of raptor_ir_front.h.
pub const RX_UINT32: c_int = 6;
/// `RX_UINT64` of raptor_ir_front.h.
pub const RX_UINT64: c_int = 7;
/// * The type of a node: the rank, the extents in dims (those past rank are zero), the dtype code and the tag (empty for none, NUL-terminated).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rx_type {
    /// The member `rank` of `rx_type`.
    pub rank: u32,
    /// The member `dims` of `rx_type`.
    pub dims: [i64; 8],
    /// The member `dtype` of `rx_type`.
    pub dtype: c_int,
    /// The member `tag` of `rx_type`.
    pub tag: [c_char; 64],
}
/// * The kinds of value a field holds, as rx_field_kind answers them.
pub const RX_KIND_ABSENT: c_int = 0;
/// `RX_KIND_TEXT` of raptor_ir_front.h.
pub const RX_KIND_TEXT: c_int = 1;
/// `RX_KIND_INTEGER` of raptor_ir_front.h.
pub const RX_KIND_INTEGER: c_int = 2;
/// `RX_KIND_REAL` of raptor_ir_front.h.
pub const RX_KIND_REAL: c_int = 3;
/// `RX_KIND_FLAG` of raptor_ir_front.h.
pub const RX_KIND_FLAG: c_int = 4;
/// `RX_KIND_NODES` of raptor_ir_front.h.
pub const RX_KIND_NODES: c_int = 5;
/// `RX_KIND_NAMES` of raptor_ir_front.h.
pub const RX_KIND_NAMES: c_int = 6;
/// `RX_KIND_INTS` of raptor_ir_front.h.
pub const RX_KIND_INTS: c_int = 7;
/// `RX_KIND_OTHER` of raptor_ir_front.h.
pub const RX_KIND_OTHER: c_int = 8;
/// * A pair of parts, each absent (kind 0), a whole number (kind 1, in number) or a text shorter than RX_TAG_CAP (kind 2, in text): what a tuple of pairs holds, such as the kept sample axes (label, extent). An absent part is the kind, never a text that stands for it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rx_pair_part {
    /// The member `kind` of `rx_pair_part`.
    pub kind: c_int,
    /// The member `number` of `rx_pair_part`.
    pub number: i64,
    /// The member `text` of `rx_pair_part`.
    pub text: [c_char; 64],
}
/// * A pair of two parts, as a tuple of pairs holds them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rx_pair {
    /// The member `first` of `rx_pair`.
    pub first: rx_pair_part,
    /// The member `second` of `rx_pair`.
    pub second: rx_pair_part,
}
extern "C" {
    /// * The class name of a node (the text protocol of raptor_ir.h).
    pub fn rx_class(ctx: *mut rx_ctx, node: rx_node, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The type of a node, in *out. Refuses a rank over RX_MAX_RANK or a tag of RX_TAG_CAP bytes or more.
    pub fn rx_ttype_of(ctx: *mut rx_ctx, node: rx_node, out: *mut rx_type) -> c_int;
    /// * A field that holds text, copied without quotes (the text protocol). Every typed field reader answers RX_ABSENT for a field that holds None (a valid question, no value) and refuses a field of another kind than its own or a node without such a field.
    pub fn rx_field_text(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * A field that holds an integer, in *out; a refusal for one that does not fit 64 bits.
    pub fn rx_field_int(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut i64) -> c_int;
    /// * An integer field is read as its real value.
    pub fn rx_field_real(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut f64) -> c_int;
    /// * *out is 0 or 1.
    pub fn rx_field_flag(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut c_int) -> c_int;
    /// * The nodes a field refers to, each distinct node once in order of first appearance, wherever they sit in the value (two-call array protocol: *n is the count, RX_TRUNC when cap is smaller). A field with no reference answers an empty array.
    pub fn rx_field_nodes(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The nodes a field refers to in the order they appear, a node listed as often as the field names it (a positional list; the same two-call array protocol).
    pub fn rx_field_node_list(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The kind of value a field holds (*out is one of the RX_KIND_ codes), so a caller picks the typed reader; a field that holds None answers RX_KIND_ABSENT with the status RX_OK. A list of integers is RX_KIND_INTS, of texts RX_KIND_NAMES, of references RX_KIND_NODES. Refuses a node without the field.
    pub fn rx_field_kind(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut c_int) -> c_int;
    /// * A field that holds a tuple of pairs (the tuple field of kind RX_KIND_OTHER): *n is the count (RX_TRUNC when cap is smaller). A field that holds None answers RX_ABSENT; anything but pairs of those parts is a refusal.
    pub fn rx_field_pairs(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * A tuple or list of integers (the two-call array protocol: *n is the count, RX_TRUNC when cap is smaller).
    pub fn rx_field_ints(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut i64, cap: usize, n: *mut usize) -> c_int;
    /// * A tuple or list of texts: *count names, each NUL-terminated, back to back in buf; *len is the bytes they take with their NULs (the text protocol: cap is at least *len + 1).
    pub fn rx_field_names(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The operands of a node, in order (two-call array protocol: *n is the count, RX_TRUNC when cap is smaller).
    pub fn rx_operands(ctx: *mut rx_ctx, node: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The reading form of the graph the roots reach, for a person; not stable across releases (rx_dump is the record). words: a JSON object of word tables by category (role, tag, dtype, call, keyword), or an empty text for the IR's own words. Text protocol of raptor_ir.h; a refused table is RX_REFUSED with a sentence naming the key.
    pub fn rx_reading(ctx: *mut rx_ctx, roots: *const rx_node, n: usize, words: *const c_char, nwords: usize, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
}

// raptor_ir_query.h

extern "C" {
    /// * Whether a node lies inside a loop body of the walk (*out is 0 or 1): the flat walk gives such a node no position. Refuses a node or walk the context does not hold.
    pub fn rx_in_loop_body(ctx: *mut rx_ctx, walk: rx_walk, node: rx_node, out: *mut c_int) -> c_int;
    /// * How many nodes the context holds: every handle below it is a node of the context.
    pub fn rx_node_count(ctx: *mut rx_ctx, out: *mut usize) -> c_int;
    /// * The nodes of the walk in canonical order, children before parents (the two-call array protocol: *n is the count, RX_TRUNC when cap is smaller).
    pub fn rx_walk_order(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Whether the walk binds the slot (role, name): *out is 1 when its argument list holds that pair, else 0.
    pub fn rx_walk_binds(ctx: *mut rx_ctx, walk: rx_walk, role: *const c_char, name: *const c_char, out: *mut c_int) -> c_int;
    /// * Whether the runtime zeroes the written plane (role, name) before the run (*out is 0 or 1): some sink on it accumulates, sums samples or is an ordered accumulate. A slot that is not a written plane, or is not bound, answers 0.
    pub fn rx_walk_zeroed(ctx: *mut rx_ctx, walk: rx_walk, role: *const c_char, name: *const c_char, out: *mut c_int) -> c_int;
    /// * Whether the walk reduces over samples (*out is 0 or 1): some sink, or a node reached from a sink through its operands or the nodes its fields hold (a keyed update's reduced value, a loop body), states the feather reduces_samples. A keyed scatter-add does not.
    pub fn rx_walk_reduces_over_samples(ctx: *mut rx_ctx, walk: rx_walk, out: *mut c_int) -> c_int;
    /// * The walk's argument list as (role, name) pairs in argument order: *count pairs, role then name, each NUL-terminated, back to back in buf; *len is the bytes they take with their NULs (the text protocol: cap is at least *len + 1).
    pub fn rx_walk_args(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The canonical position of any node the walk's traversal reached (a duplicate answers its representative's position).
    pub fn rx_walk_position(ctx: *mut rx_ctx, walk: rx_walk, node: rx_node, pos: *mut u32) -> c_int;
    /// * The nodes of a loop's body, post-order, by record identity (boundary values and the loop's placeholders excluded).
    pub fn rx_body_nodes(ctx: *mut rx_ctx, r#loop: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * What a loop's body evaluates, in emission order: carried results, sink operands, then the break condition and values.
    pub fn rx_body_roots(ctx: *mut rx_ctx, r#loop: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Whether two index expressions are the same value (out is 0 or 1).
    pub fn rx_same_index(ctx: *mut rx_ctx, a: rx_node, b: rx_node, out: *mut c_int) -> c_int;
    /// * Whether a node is of the kind named (a kind name as the manifest lists it) or of a kind that refines it.
    pub fn rx_is_a(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut c_int) -> c_int;
    /// * Whether the runtime zeroes the written plane a sink node commits to before the run (out is 0 or 1): the one rule the walk's per-slot zeroed fact is built from. A node that is not a sink on a written plane answers 0.
    pub fn rx_zeroes_plane(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The dispatch nodes of a walk, top-level first, then those inside loop bodies: the nodes its `dispatches` listing names, in its order.
    pub fn rx_dispatch_nodes(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * A constant raptor owns that is a list of strings (a string constant answers its one text, an integer fact its decimal text): *count texts, each NUL-terminated, back to back in buf; *len is the bytes they take with their NULs (the text protocol: cap is at least *len + 1). A name that is no such list is a refusal.
    pub fn rx_const_names(ctx: *mut rx_ctx, name: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * Whether the kind of a node states the feather `name` (*out is 0 or 1); a name that is no feather is a refusal.
    pub fn rx_has_feather(ctx: *mut rx_ctx, node: rx_node, name: *const c_char, out: *mut c_int) -> c_int;
    /// * Whether the value of a node is one value per run that a whole-run reduction gives (*out is 0 or 1): it reads a reduction over all the samples and otherwise only constants, uniforms, the sample count and parameter-cell reads, through operations and selections. A per-sample leaf, a keyed reduction, a loop, a dispatch or a group below makes it 0; so does a value with no reduction in it.
    pub fn rx_is_per_run(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The sample axes over which the value of a node is one value per key: it reads at least one reduction over the samples and otherwise only constants, uniforms, the sample count and parameter-cell reads, and every reduction it reads is a plain-sum reduction over some sample axes keeping the same axes (or a whole-run reduction, which keeps none). The kept axes, a label and an extent each when it has one, come by the two-call protocol of rx_field_pairs (*n is the count; none: a value per run, the case rx_is_per_run answers). A value per sample (a per-sample leaf, a keyed reduction over other axes or one that is not a plain sum, a loop, a dispatch, a group, a value with no reduction in it) answers RX_ABSENT.
    pub fn rx_is_per_key(ctx: *mut rx_ctx, node: rx_node, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * Whether a node reads a parameter cell: an At of a role constant labelled so (*out is 0 or 1).
    pub fn rx_is_param_cell(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The sink `sink` committing `value` instead (a commit, sample sum, keyed accumulate or finish, or a sink whose kind states the commits_value feather; any other sink is a refusal).
    pub fn rx_with_value(ctx: *mut rx_ctx, sink: rx_node, value: rx_node, out: *mut rx_node) -> c_int;
    /// * The node where a matrix is wanted: a Cholesky factor becomes its projection, another factor is refused by name, any other node answers itself.
    pub fn rx_as_matrix(ctx: *mut rx_ctx, node: rx_node, out: *mut rx_node) -> c_int;
    /// * The terms of an add chain, left to right (the two-call array protocol); any other node is its own one term. A sub at the top alternates the sign of what follows, so only add is flattened.
    pub fn rx_add_terms(ctx: *mut rx_ctx, node: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Refuses, by name, a loop whose body holds a nested loop that leaves early, commits a sink or runs a recorded trip count (neither direction of differentiation can carry it); answers RX_OK otherwise.
    pub fn rx_refuse_nesting(ctx: *mut rx_ctx, r#loop: rx_node) -> c_int;
    /// * Whether a loop is an accumulator (*out is 1: every carry's next value is an add chain holding that carry once as a bare term, read nowhere else) or a recurrence (0). Refuses a loop neither direction can carry, by name.
    pub fn rx_loop_is_accumulator(ctx: *mut rx_ctx, r#loop: rx_node, out: *mut c_int) -> c_int;
    /// * The addend a of each carry of an accumulator loop (c = c + a), in carry order (the two-call array protocol); the addends of one carry are summed left to right in the context. A recurrence is a refusal.
    pub fn rx_loop_addends(ctx: *mut rx_ctx, r#loop: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Whether the update commits through a companion plane (*out is 0 or 1): an add under the compensated summation.
    pub fn rx_compensates(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The read of the named parameter of the type (dtype, shape, tag; tag NULL = none): cell 0 of a one-cell lookup plane, or, with per_cell, the cell the sample's param_cell plane names. rx_is_param_cell answers 1 for the first form.
    pub fn rx_param_cell(ctx: *mut rx_ctx, name: *const c_char, dtype: *const c_char, shape: *const i64, rank: usize, tag: *const c_char, per_cell: c_int, out: *mut rx_node) -> c_int;
    /// * The affine form of an integer index expression in the index variable var (NULL: the sample index): how the index moves with the variable. The answer is a list of texts (the names protocol): the one text "none" when no form is claimed, else "form", the coefficient "n/d", the offset "n/d" or "-" (not a compile-time integer), "1" when a bare literal scales it else "0", the symbol ("n_samples" when the launch's sample count scales it) or "-", then the declaration-named constants it is scaled by. A non-integer coefficient means the index depends on the variable only through floor(coefficient * s + offset). quotients: 0 refuses a division. Conservative: "none" claims nothing.
    pub fn rx_index_form(ctx: *mut rx_ctx, node: rx_node, var: *const rx_node, quotients: c_int, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * A number per node of an order (children before parents; the two-call array protocol into *buf): equal numbers mean the nodes are one value, so a value traced twice counts once. Two nodes are one value when their class, kind, type, literal (as the core's key text: nan equals nan, -0.0 is not 0.0, True is not 1), identity state, name and operand numbers are equal; an operand outside the order has no number. The numbers are dense from 0 in order of first appearance and mean something only within one call.
    pub fn rx_structural_keys(ctx: *mut rx_ctx, order: *const rx_node, n: usize, buf: *mut i64, cap: usize, count: *mut usize) -> c_int;
    /// * Refuses, by name, a compound quantity declaration: a pack outside the manifest's QUANTITY_PACKS, an empty slug, no wire, a wire whose role no leaf kind mints (QUANTITY_ROLE_PAIRS) or two wires of one name. wires_kt is the key text of a tuple of (role, name) pairs, in declaration order, such as (('plane_in', 'x'), ('plane_in', 'm')). Answers RX_OK for a sound one.
    pub fn rx_quantity_check(ctx: *mut rx_ctx, slug: *const c_char, pack: *const c_char, wires_kt: *const c_char) -> c_int;
    /// * The derivative rules, as templates of the manifest run over the nodes of the context. A table is one of the manifest's rule tables (unary_d, bin_vjp, bin_jvp for rx_rule_factor; core, linalg, rays for the programs of rx_rule_vjp / rx_rule_jvp). Results come back as nodes in buf (the array protocol: *n is the count, RX_TRUNC when cap is smaller). * The factor table/kind names over the nodes bound by name: bound is the names separated by white space, nodes[i] the node of the i-th name; the names in absent are bound to no value (an operand without a tangent). Answers one node for a factor, the live entries for bin_jvp (their sum is the tangent), the pairs (child, contribution) flattened for bin_vjp.
    pub fn rx_rule_factor(ctx: *mut rx_ctx, table: *const c_char, kind: *const c_char, bound: *const c_char, bound_len: usize, nodes: *const rx_node, nnodes: usize, absent: *const c_char, absent_len: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The reverse contributions of node under the program table/kind, cot the incoming adjoint: pairs (child, adjoint) flattened.
    pub fn rx_rule_vjp(ctx: *mut rx_ctx, table: *const c_char, kind: *const c_char, node: rx_node, cot: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The tangent of node under the program table/kind: tangent[i] is the tangent of the operand tangent_of[i], an operand not listed has none. Answers one node, or none when the rule yields no derivative.
    pub fn rx_rule_jvp(ctx: *mut rx_ctx, table: *const c_char, kind: *const c_char, node: rx_node, tangent_of: *const rx_node, tangent: *const rx_node, count: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The same two directions for a sum over samples read in the body (a ReduceSamples node); any other reduction is refused by name. The reverse answers the pair (operand, the sum over cot).
    pub fn rx_reduce_vjp(ctx: *mut rx_ctx, node: rx_node, cot: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The tangent of a sum over samples (a ReduceSamples node), as rx_rule_jvp takes its tangents (tangent_of[i] has the tangent tangent[i]; an operand not listed has none): zero or one node into buf.
    pub fn rx_reduce_jvp(ctx: *mut rx_ctx, node: rx_node, tangent_of: *const rx_node, tangent: *const rx_node, count: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The kinds a rule table has templates for, in manifest order (the names protocol of rx_const_names).
    pub fn rx_rule_kinds(ctx: *mut rx_ctx, table: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The kinds of a rule mode, in table order: "zero" (no derivative) or "walker" (left to the transform).
    pub fn rx_rule_modes(ctx: *mut rx_ctx, mode: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * An op of the kind over the nodes: made directly when every node is rank 0, else entry by entry and re-assembled with vec.
    pub fn rx_entrywise(ctx: *mut rx_ctx, kind: *const c_char, nodes: *const rx_node, nnodes: usize, out: *mut rx_node) -> c_int;
    /// * A structural zero of the dtype and shape: a rank-0 constant, else a splat of it.
    pub fn rx_zero_of(ctx: *mut rx_ctx, dtype: *const c_char, shape: *const i64, rank: usize, out: *mut rx_node) -> c_int;
    /// * The type of the slot (role, name) the walk binds; refuses a slot it does not bind.
    pub fn rx_walk_slot_type(ctx: *mut rx_ctx, walk: rx_walk, role: *const c_char, name: *const c_char, out: *mut rx_type) -> c_int;
    /// * The names of the planes whose launch-start value the walk reads, sorted (the names protocol of rx_const_names).
    pub fn rx_walk_prior(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * Whether the selector of the dispatch at index (the order of rx_dispatch_nodes) is static: no sink of the walk writes a plane it reads (*out is 0 or 1).
    pub fn rx_walk_static_selector(ctx: *mut rx_ctx, walk: rx_walk, index: i64, out: *mut c_int) -> c_int;
    /// * The (role, name) slots the selector of the dispatch at index (the order of rx_dispatch_nodes) reads, sorted, as pairs (the two-call protocol of rx_field_pairs); refuses an index the walk lacks.
    pub fn rx_walk_selector_reads(ctx: *mut rx_ctx, walk: rx_walk, index: i64, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The companion planes of the compensated keyed accumulates of the walk as pairs (the companion plane the declaration states with companion_of, the plane it compensates), in the walk's order, once per companion (the two-call protocol of rx_field_pairs). A walk holds no compensated accumulate whose plane has no stated companion: rx_canonical refuses it by name.
    pub fn rx_walk_accum_companions(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The counting planes of the walk as pairs (count plane, the plane it counts), in the order the caller declared them: a Slot record's counts member states which plane a one-element count belongs to (the two-call protocol of rx_field_pairs).
    pub fn rx_walk_counts(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The winner planes of the walk as pairs (winner plane, the plane it ranks), in the order the caller declared them: a Slot record's winner_of member states which plane a plane of samples belongs to; each element of it names the sample whose value a minimum or a maximum kept, as an unsigned sample index, all ones for none (the two-call protocol of rx_field_pairs).
    pub fn rx_walk_winners(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The wires of the quantities the walk reaches, in the walk's order, one pair (namespace, slot name of the wire) per wire in declaration order, the pairs of a quantity together; the two-call protocol of rx_field_pairs.
    pub fn rx_walk_quantity_wires(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The slot numbers of those wires (the place of each in the walk's arguments): one pair (namespace, slot number) per wire, in exactly the order of rx_walk_quantity_wires.
    pub fn rx_walk_quantity_slots(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The access class of the walk as text ("sample_local", "cross_sample_read", ...: the text protocol, cap is at least *len + 1).
    pub fn rx_walk_access_class(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
}

// raptor_wings.h

/// * What a held plan's stage ranges over, in rw_held_stage.unit and rw_held_plane.unit: RW_HELD_SAMPLE a whole unit or a stage over the samples, RW_HELD_ONCE a stage that runs once, RW_HELD_KEY a stage over keys.
pub const RW_HELD_SAMPLE: c_int = 0;
/// `RW_HELD_ONCE` of raptor_wings.h.
pub const RW_HELD_ONCE: c_int = 1;
/// `RW_HELD_KEY` of raptor_wings.h.
pub const RW_HELD_KEY: c_int = 2;
/// * How a writer lays out a stage's held planes (rw_held_stage.layout): a slice per unit index, or element k of every index together.
pub const RW_HELD_CONTIGUOUS: c_int = 0;
/// `RW_HELD_ELEMENT_MAJOR` of raptor_wings.h.
pub const RW_HELD_ELEMENT_MAJOR: c_int = 1;
/// * How a stage's writer spells its whole stores (rw_held_stage.stores): not every one as the sample's slice of its plane, or every one so.
pub const RW_HELD_STORES_SLICED: c_int = 0;
/// `RW_HELD_STORES_PLAIN` of raptor_wings.h.
pub const RW_HELD_STORES_PLAIN: c_int = 1;
/// * The stage the sinks belong to: the ONE tuple rw_held_plan and rw_held_class both take, so a class a writer asks is the class the plan placed by. unit is what the stage ranges over (above); layout is how the writer lays out the stage's held planes: RW_HELD_CONTIGUOUS (the default: a slice per unit index) or RW_HELD_ELEMENT_MAJOR (element k of every index together, the stage of a writer that runs one sample per thread). frame_bytes is what the body's frame gives the stage (0: none): a HELD value whose readers all lie in the loop body it lies in and whose life holds no point of a loop it does not lie in, not a loop's carried slot or next value nor a factorisation's part, is FRAME, its own array of the body with no resident, leaf or plane, taken in walk order while the values' bytes (summed with no reuse) and the structs of the stage's thread-form factorisations stay within frame_bytes; the value that would pass it, and every one after, is HELD in a plane. A code that names nothing, or frame_bytes other than 0 with RW_HELD_ELEMENT_MAJOR, is refused, by both calls alike. stores is how the stage's writer spells its whole stores: RW_HELD_STORES_SLICED (the default: some whole store is not written as the sample's slice of its plane, as a compensated sum, a group's pointer outputs or a warp or team stage writes it) or RW_HELD_STORES_PLAIN (every whole store is the sample's slice of its plane); only a PLAIN stage has values of class SELECT_STORE (see rw_held_class). A stage that holds is never boxed: a unit the thread box copies (rw_box_boxed_sinks) holds nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_held_stage {
    /// The member `unit` of `rw_held_stage`.
    pub unit: i32,
    /// The member `layout` of `rw_held_stage`.
    pub layout: i32,
    /// The member `frame_bytes` of `rw_held_stage`.
    pub frame_bytes: i64,
    /// The member `stores` of `rw_held_stage`.
    pub stores: i32,
}
/// * The element type of a held plane (rw_held_plane.dtype): REAL is the unit's real type, then truth value, 32-bit signed, 64-bit signed, 32-bit unsigned and 64-bit unsigned integers.
pub const RW_HELD_REAL: c_int = 0;
/// `RW_HELD_BOOL` of raptor_wings.h.
pub const RW_HELD_BOOL: c_int = 1;
/// `RW_HELD_INT32` of raptor_wings.h.
pub const RW_HELD_INT32: c_int = 2;
/// `RW_HELD_INT64` of raptor_wings.h.
pub const RW_HELD_INT64: c_int = 3;
/// `RW_HELD_UINT32` of raptor_wings.h.
pub const RW_HELD_UINT32: c_int = 4;
/// `RW_HELD_UINT64` of raptor_wings.h.
pub const RW_HELD_UINT64: c_int = 5;
/// * The size in bytes of a held plane's name with its NUL.
pub const RW_HELD_NAME_CAP: c_int = 16;
/// * One held plane of a stage: a plane `hd<k>` that holds the slices of the values rw_held_plan placed in it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_held_plane {
    /// The member `name` of `rw_held_plane`.
    pub name: [c_char; 16],
    /// The member `dtype` of `rw_held_plane`.
    pub dtype: i32,
    /// The member `unit` of `rw_held_plane`.
    pub unit: i32,
    /// The member `size` of `rw_held_plane`.
    pub size: i64,
}
/// * What rw_held_plan put in the body's frame (see rw_held_stage), in *frame when frame is not NULL: values, the FRAME values, and bytes, their bytes summed with no reuse, which the stack a writer declares for them holds; and guarded, the products of class SELECT_STORE, which have no plane.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_held_frame {
    /// The member `values` of `rw_held_frame`.
    pub values: usize,
    /// The member `bytes` of `rw_held_frame`.
    pub bytes: i64,
    /// The member `guarded` of `rw_held_frame`.
    pub guarded: usize,
}
/// * The classes the held plan gives a value, as rw_held_class answers them.
pub const RW_HELD_CLASS_UNPLANNED: c_int = 0;
/// `RW_HELD_CLASS_IN_MEMORY` of raptor_wings.h.
pub const RW_HELD_CLASS_IN_MEMORY: c_int = 1;
/// `RW_HELD_CLASS_STRAIGHT` of raptor_wings.h.
pub const RW_HELD_CLASS_STRAIGHT: c_int = 2;
/// `RW_HELD_CLASS_AT_READER` of raptor_wings.h.
pub const RW_HELD_CLASS_AT_READER: c_int = 3;
/// `RW_HELD_CLASS_VIEW` of raptor_wings.h.
pub const RW_HELD_CLASS_VIEW: c_int = 4;
/// `RW_HELD_CLASS_HELD` of raptor_wings.h.
pub const RW_HELD_CLASS_HELD: c_int = 5;
/// `RW_HELD_CLASS_FACTOR` of raptor_wings.h.
pub const RW_HELD_CLASS_FACTOR: c_int = 6;
/// `RW_HELD_CLASS_FRAME` of raptor_wings.h.
pub const RW_HELD_CLASS_FRAME: c_int = 7;
/// `RW_HELD_CLASS_SELECT_STORE` of raptor_wings.h.
pub const RW_HELD_CLASS_SELECT_STORE: c_int = 8;
/// * The guard of a SELECT_STORE value, as rw_held_guard_of answers it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_held_guard {
    /// The member `select` of `rw_held_guard`.
    pub select: rx_node,
    /// The member `store` of `rw_held_guard`.
    pub store: rx_node,
    /// The member `arm` of `rw_held_guard`.
    pub arm: i32,
}
extern "C" {
    /// * Whether the lanes of a tile may run side by side over the walk (*out is 0 or 1).
    pub fn rw_cpu_lane_form_access(ctx: *mut rx_ctx, walk: rx_walk, out: *mut c_int) -> c_int;
    /// * The top-level loops the host runs interchanged, in walk order; a loop folding a vector longer than unroll_limit (the most trips the host compiler unrolls) is not one.
    pub fn rw_cpu_interchanged_loops(ctx: *mut rx_ctx, walk: rx_walk, unroll_limit: i64, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Whether the node is a call of a library function (*out is 0 or 1).
    pub fn rw_cost_is_library_call(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * Whether the node is a linear-algebra factorisation, consumer or projection, which branches per sample (*out is 0 or 1).
    pub fn rw_linalg_is_linalg(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * Whether a dispatch node renders as a switch (*out is 0 or 1).
    pub fn rw_dispatch_switch_form(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * Whether the walk promotes the lookup plane of that name to a parameter cell (*out is 0 or 1).
    pub fn rw_ir_param_plane(ctx: *mut rx_ctx, walk: rx_walk, name: *const c_char, out: *mut c_int) -> c_int;
    /// * Whether one trip of the loop is safe to run and discard for a stopped sample (no computed-index read, switch or integer division) (*out is 0 or 1).
    pub fn rw_loops_speculative_step(ctx: *mut rx_ctx, r#loop: rx_node, out: *mut c_int) -> c_int;
    /// * The nodes and everything inside their loop bodies, in order.
    pub fn rw_loops_flat(ctx: *mut rx_ctx, nodes: *const rx_node, n: usize, buf: *mut rx_node, cap: usize, count: *mut usize) -> c_int;
    /// * The sinks of a boxed entry: each sink once per sample of the box (lanes along sample axis `axis`, `stride` flat samples apart), as copies made in ctx, whose dialect must declare box_store. buf must hold nsinks * lanes nodes: otherwise RX_TRUNC with *count set and nothing made. A loop that moves along the axis is made once for the box, each carried slot as one carry holding the lanes' values (a vector of `lanes`, each lane reading its component). Every kernel rw_choose_box keeps unboxed is refused by name (a loop that exits, counts, commits or nests, a carry that is not a real scalar, a per-sample plane of rank one or more, a mutable, a dispatch, a random draw, a sink that is not a scalar write of the sample's own column).
    pub fn rw_box_boxed_sinks(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, axis: usize, lanes: usize, stride: i64, buf: *mut rx_node, cap: usize, count: *mut usize) -> c_int;
    /// * The sinks with every least-squares node (lstsq, lstsq_gram_solve, lstsq_info) lowered to a Cholesky factor of J^T J and its solve, or to QR when J has more columns than *max_dim; max_dim is NULL when the target states none (refused when a node needs it). *changed is 0 when the sinks come back as given. buf must hold nsinks nodes (else RX_TRUNC, nothing made). A least-squares node inside a loop body is refused (it needs the core's loop constructor). The caller takes the walk again over the result.
    pub fn rw_lstsq_lowered(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, max_dim: *const i64, buf: *mut rx_node, cap: usize, count: *mut usize, changed: *mut c_int) -> c_int;
    /// * The sinks of a kernel in the warp form (one warp serves a sample; every wide value is held sliced across the warp's lanes: element j of lane l is element j * warp + l), made in ctx, whose dialect must declare warp_lane and warp_store. A value is sliced when it is a vector of a whole number of warps and at least slice_min long. A kernel with a sliced value whose slice (its length / warp) is more than fold_min elements (the build's rolled_fold_min) is not in the form, explicit or not: *found is 0 and the kernel keeps the thread form, where rw_held_plan plans its wide values. *found is 0 when a node has no rule in the form, or the automatic choice (explicit 0) declines the kernel (only run-time indexed writes, or nothing sliced wider than team_min); then nothing is returned. A commit becomes a warp store, a sum, dot or norm of sliced values a sum over the lanes of each lane's partial sum. buf must hold nsinks nodes (else RX_TRUNC, nothing made). The caller takes the walk again over the result.
    pub fn rw_lanes_slice_sinks(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, warp: i64, slice_min: i64, team_min: i64, fold_min: i64, explicit: c_int, buf: *mut rx_node, cap: usize, count: *mut usize, found: *mut c_int) -> c_int;
    /// * The names the nodes under the sinks carry (a caller that names a new plane must not reuse one), in the order they are found, as the names protocol of raptor_ir_front.h.
    pub fn rw_names_under(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The scratch planes of the ordered scatter into the plane `target`, as the names protocol: its keys, its values, its partial sums and its status, in that order.
    pub fn rw_scatter_plan(ctx: *mut rx_ctx, target: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The 64-bit floating-point operations of one trip of the walk's one top-level loop (a finishing kernel's step); RX_ABSENT when the walk has no such loop or more than one.
    pub fn rw_step_fp64_ops(ctx: *mut rx_ctx, walk: rx_walk, out: *mut i64) -> c_int;
    /// * The bytes of per-sample storage the kernel of the walk declares for its library results: every linear-algebra node at its own size, each product or reduction site rolled under fold_min and form (as rw_fold_rolled), and nothing for a value the held plan keeps off the stack: a matrix of more entries than the core's held.THREAD_ELEMENTS_MAX, or a vector of more than fold_min. fold_min is NULL when the facts name no threshold (refused under form "auto"; nothing is held then).
    pub fn rw_working_set_bytes(ctx: *mut rx_ctx, walk: rx_walk, fold_min: *const i64, form: *const c_char, out: *mut i64) -> c_int;
    /// * The JSON answers below are the records of the door's declarations crate, written by the text protocol; RX_ABSENT where the answer is that there is none. * The cost of each branch of every dispatch group of the walk, in the walk's dispatch listing order: a JSON list of GroupCost records ({"branches": [BranchCost ...], "selector_reads": [[role, name] ...]}).
    pub fn rw_dispatch_costs(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The contraction the sinks commit, a Contraction record; RX_ABSENT for sinks outside the family (plain or wide writes of folds over one loop reading one or two operands). staged names the planes the caller declared staged, one per line.
    pub fn rw_contraction(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, staged: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The matrix product of the contraction the sinks commit (as rw_contraction), a GemmPlan record; RX_ABSENT when the sinks are no contraction or the strides do not state a product.
    pub fn rw_gemm_plan(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, staged: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The thread box of the kernel with the sinks, a ChosenBox record; RX_ABSENT when the kernel is not written boxed. card_lanes is the target's lanes per thread for the scalar type and group the lanes the launch compacts by.
    pub fn rw_choose_box(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, group: i64, card_lanes: i64, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The sinks with every block sum the form ("auto", "team" or "thread") does not keep made its plain sum, made in ctx, in buf; *changed is 0 when every block stays and the sinks come back as given. rolled_fold_min is the element count above which a block is big enough for a team under "auto", team_max_dim the largest extent a team works on. An answer of RX_TRUNC has made the nodes already: a caller sizes buf from the sinks it gives and their block sums.
    pub fn rw_plain_blocks(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, form: *const c_char, rolled_fold_min: i64, team_max_dim: i64, buf: *mut rx_node, cap: usize, count: *mut usize, changed: *mut c_int) -> c_int;
    /// * The boundaries the fusion cost rule cuts in a chain of kernels (boundary b is before member b), greedy from the left, in buf. The members' sinks lie back to back in sinks, member i holding member_sinks[i] of them; names holds the members' names, one per line. row is the target's FusionRow record (JSON); single is 1 for a single-precision real type. A cut is weighed at one sample count, the extent of a chain being unknown when it is built. buf must hold nmembers - 1 entries (else RX_TRUNC with *count set and nothing made).
    pub fn rw_chain_cuts(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, member_sinks: *const usize, nmembers: usize, names: *const c_char, row: *const c_char, single: c_int, buf: *mut usize, cap: usize, count: *mut usize) -> c_int;
    /// * The cut of a kernel's sinks into stages (the team stages of linear algebra, block sums and ordered scatters included), a Stages record: the whole kernel, its cut (stages, cells, keyed planes, correction planes), the refusal of an ordered accumulate the log cannot hold, or a block payload whose stages are not planned. facts is a StageFacts record (JSON). The split makes nodes in ctx on every call: on RX_TRUNC (*len set) a caller calls again with a larger buffer and reads the second call's answer.
    pub fn rw_stages(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, facts: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * The plan of the matrices of more elements than the core's held.THREAD_ELEMENTS_MAX that no stage holds on its stack. Every such value is read where it lies (an input or team plane, a placed vector, a constant table), written straight into the plane of its one reader (a team store or copy, or a store of an index form whose expression does not read that plane), computed at its readers' index or passed to a product as a view (rw_held_class: AT_READER, VIEW; no plane), or HELD: in the sample's (or the run's, or the key's) slice of a plane `hd<k>`, as a `resident` op over the value and a `table_read` lookup leaf naming the plane, made in ctx. stage->unit is what the stage the sinks belong to ranges over: RW_HELD_SAMPLE for a whole unit or a stage over the samples, RW_HELD_ONCE for a stage that runs once, RW_HELD_KEY for a stage over keys (a stage cut from a unit reads its cells at its own unit index, so its graph does not say which); every plane of the call has it, another code is refused. A held `resident` op's operands are, in order: the value, then one `table_read` lookup leaf per plane (one for a value, one per kind of plane for a factorisation, below). A carried slot of a loop is held in two planes, the carry and its next value. A factorisation made ahead of a loop that reads it, of more elements than the core's held.THREAD_ELEMENTS_MAX and of an operand that differs per sample, is held by its parts (the core's LINALG_HELD_PARTS: kind, part, plane, extent; an eigh no eigh_v reads is the kind eigh_values): one `resident` op over the factorisation and one lookup leaf per kind of plane it has a part in, in the order real (the factorisation's dtype), int32 (the status word last), work (the factorisation's dtype, read only where it is made), each plane's parts in the table's order; qr has no row and keeps the thread form. Held values share a plane only within one dtype and only when their closed intervals [made, read last] share no node, a loop counting as one node for its body. taken holds the names to avoid, one per line. made must hold nsinks nodes and planes the planes (*count and *npl are set; RX_TRUNC when either is too small, nothing made). A plane's size is the elements of one slice.
    pub fn rw_held_plan(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, stage: *const rw_held_stage, taken: *const c_char, made: *mut rx_node, cap: usize, count: *mut usize, planes: *mut rw_held_plane, pcap: usize, npl: *mut usize, frame: *mut rw_held_frame) -> c_int;
    /// * The class the held plan gives node under the sinks a writer writes (the sinks rw_held_plan made, or any sinks), in *class: RW_HELD_CLASS_UNPLANNED for a value of at most held.THREAD_ELEMENTS_MAX elements or of rank below two, whose form the writer's own rules decide; IN_MEMORY, read where it lies; STRAIGHT, written into its one reader's plane (a resident's, or the slice a store or team store of the whole value writes); AT_READER, a rank-two matrix computed at each reader's index inside the reader's element loop (an elementwise op or select, a splat, a transpose at the swapped index, an outer product of two vectors as a[r] * b[c]); VIEW, a transpose a product reads, passed to the product as its view of the operand; HELD, a value that needs a plane: on sinks rw_held_plan made, a HELD value is one no resident places, which a writer refuses; FACTOR, a factorisation the thread form keeps; FRAME, a value the stage's frame holds (see rw_held_stage), which no resident places and the writer declares as an array of the body where the value is made; SELECT_STORE, on a stage whose stores are RW_HELD_STORES_PLAIN, a product (mm or mv) whose one use is an arm of a select whose condition has one value per sample and whose other arm is a constant of its shape or a splat of a scalar constant, the select's one use an output store of the whole value (a store or an assignment, never a team store or copy) into a plane the select does not read, and that select: neither has a plane, and the writer writes the product into the store's slice when the condition picks it and the constant otherwise (rw_held_guard_of names the select, the store and the arm). stage is the stage rw_held_plan was given. A node not under the sinks is refused.
    pub fn rw_held_class(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, stage: *const rw_held_stage, node: rx_node, class: *mut i32) -> c_int;
    /// * The guard of node, a product or select of class RW_HELD_CLASS_SELECT_STORE under the sinks on the stage, in *guard: select, the select; store, the store of its value; arm, 1 when the product is the select's value on a true condition, 2 on a false one. A node of any other class is refused by name.
    pub fn rw_held_guard_of(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, stage: *const rw_held_stage, node: rx_node, guard: *mut rw_held_guard) -> c_int;
}

// raptor_wings_front.h

/// * How a placed plane is laid out.
pub const RW_LAYOUT_PLANE_MAJOR: c_int = 0;
/// `RW_LAYOUT_WARP_TILED` of raptor_wings_front.h.
pub const RW_LAYOUT_WARP_TILED: c_int = 1;
/// * One placed plane: the leaf that names it, its layout and width.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_plane_row {
    /// The member `plane` of `rw_plane_row`.
    pub plane: rx_node,
    /// The member `layout` of `rw_plane_row`.
    pub layout: c_int,
    /// The member `width` of `rw_plane_row`.
    pub width: i64,
}
/// * How the key of a run moves: PROVEN by the sample algebra of the kernel, SORTED because it is read from a plane declared sorted, TESTED by a test at run time.
pub const RW_KEY_PROVEN: c_int = 1;
/// `RW_KEY_SORTED` of raptor_wings_front.h.
pub const RW_KEY_SORTED: c_int = 2;
/// `RW_KEY_TESTED` of raptor_wings_front.h.
pub const RW_KEY_TESTED: c_int = 3;
/// * The key run of a sink, as rw_key_run_in_kernel answers it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_key_run {
    /// The member `found` of `rw_key_run`.
    pub found: c_int,
    /// The member `form` of `rw_key_run`.
    pub form: c_int,
    /// The member `width` of `rw_key_run`.
    pub width: i64,
    /// The member `block` of `rw_key_run`.
    pub block: c_int,
}
/// * How element k of a rank-1 node is read, as rw_wide_element_kind answers it: RW_ELEMENT_NONE none of the other ways; PROXY the node names a plane; INPUT it is a rank-1 input plane; PARTS it is a vec, its element k the k-th operand; SPLAT it is a splat of one value; ELEMENTWISE it is an elementwise op or select of operands of rank 1 or less, its element k the op over the elements k.
pub const RW_ELEMENT_NONE: c_int = 0;
/// `RW_ELEMENT_PROXY` of raptor_wings_front.h.
pub const RW_ELEMENT_PROXY: c_int = 1;
/// `RW_ELEMENT_INPUT` of raptor_wings_front.h.
pub const RW_ELEMENT_INPUT: c_int = 2;
/// `RW_ELEMENT_PARTS` of raptor_wings_front.h.
pub const RW_ELEMENT_PARTS: c_int = 3;
/// `RW_ELEMENT_SPLAT` of raptor_wings_front.h.
pub const RW_ELEMENT_SPLAT: c_int = 4;
/// `RW_ELEMENT_ELEMENTWISE` of raptor_wings_front.h.
pub const RW_ELEMENT_ELEMENTWISE: c_int = 5;
/// * The gather a vector of reads is, as rw_wide_gather answers it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_gather {
    /// The member `found` of `rw_gather`.
    pub found: c_int,
    /// The member `plane` of `rw_gather`.
    pub plane: rx_node,
    /// The member `base` of `rw_gather`.
    pub base: rx_node,
    /// The member `start` of `rw_gather`.
    pub start: i64,
    /// The member `step` of `rw_gather`.
    pub step: i64,
    /// The member `clamped` of `rw_gather`.
    pub clamped: c_int,
    /// The member `nlead` of `rw_gather`.
    pub nlead: usize,
    /// The member `lead` of `rw_gather`.
    pub lead: [rx_node; 8],
}
/// * The answer of rw_split_compensated_target.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rw_compensated_target {
    /// The member `found` of `rw_compensated_target`.
    pub found: c_int,
    /// The member `own_column` of `rw_compensated_target`.
    pub own_column: c_int,
}
extern "C" {
    /// * The base of an add_at chain in *base and its links as (index, value) pairs flattened into buf, in the order they were added; *n counts the nodes written (twice the links). A node that is no add_at is its own base.
    pub fn rw_slotwise_chain(ctx: *mut rx_ctx, node: rx_node, base: *mut rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * Whether the node is a vec or splat of zero literals (*out is 0 or 1).
    pub fn rw_slotwise_is_structural_zero(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The roots in slotwise form, one for one in buf: a wide value built from vec/splat becomes a vec of scalar parts with the structural zeros folded (component, sum, add/sub/neg/mul/div, select and dispatch per slot; an add_at chain over a slot-form base stays a chain and is lowered to selects where a static slot is forced). A root may be a value, a sink (rebuilt over its rewritten value) or a loop (never entered); a node with nothing to rewrite comes back as the same node. The wing kinds must be declared (rw_declare_kinds) before a dispatch is pinned to a strategy.
    pub fn rw_slotwise(ctx: *mut rx_ctx, roots: *const rx_node, nroots: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The sinks with each ordered accumulate replaced by the two log stores of its slot (the list in buf can be longer than the sinks); a site in a loop takes one slot per iteration. Refuses, with the reason, an accumulate the log cannot hold (nested loops, a step other than 1, a value that is not a scalar). The wing kinds must be declared (rw_declare_kinds).
    pub fn rw_logs_ordered(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The names a wing owns, by name, as the names protocol: SPECIAL_KINDS (the op kinds that call the math library or draw a random number), FUSED_STEPS_PLANE and FINISHED_PLANE (the reserved lookup planes). Refuses any other name.
    pub fn rw_wing_names(ctx: *mut rx_ctx, name: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The strategies a dispatch can be pinned to: "switch", then one for each wing kind that refines dispatch (<strategy>_dispatch) in the order of the wing manifests, as the names protocol.
    pub fn rw_dispatch_strategies(ctx: *mut rx_ctx, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The strategy word of each dispatch group of the walk in the walk's order ("switch", "predicated", "segmented" or "auto"), as the names protocol; the nodes are rx_dispatch_nodes', the group's name is dispatch<index>.
    pub fn rw_walk_strategies(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The dispatch groups of the walk in the walk's order as pairs (group name, name of its branch-mix slot): the second part is absent (kind 0) for a group that has no mix slot, which only an automatic group has. The two-call protocol of rx_field_pairs (*n is the count, RX_TRUNC when cap is smaller).
    pub fn rw_walk_mix_slots(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The summing sample sums of the walk in the walk's order as pairs (the sum's plane, the companion plane the walk states for it), the two-call protocol of rx_field_pairs.
    pub fn rw_walk_companions(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut rx_pair, cap: usize, n: *mut usize) -> c_int;
    /// * The names a dispatch group owns, from the group's name, as the names protocol: the offsets plane and the class plane of a segmented group, its stale mask, and the branch-mix slot of an automatic group, in that order.
    pub fn rw_group_plane_names(ctx: *mut rx_ctx, group: *const c_char, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The canonical walk of a kernel's sinks, a walk number like rx_canonical's: over declared_kt (the key text of a tuple of Slot records), the compensation slot <name>_comp of every summing sample_sum (refused, by name, when a sink already holds a plane of that role and name), the finished-count slot when a sink finishes, and the branch-mix slot <group>_mix of every dispatch group that counts its branch mix; the fused-steps plane is exempt from the access class. force_access is NULL for none.
    pub fn rw_cells_walk(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, declared_kt: *const c_char, force_access: *const c_char, out: *mut rx_walk) -> c_int;
    /// * The cell sinks that store a reduction over samples to the plane name, in buf: one for a scalar, one per component (planes name_0, name_1, ...) for a vector or matrix, or the keyed accumulates of a reduction over some sample axes.
    pub fn rw_cells_stored(ctx: *mut rx_ctx, reduction: rx_node, name: *const c_char, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The sinks with every block-sum write replaced by the per-entry accumulates of its keyed form (an all-sample block is at key 0 of 1), in buf; any other sink stays. The wing kinds must be declared (rw_declare_kinds).
    pub fn rw_blocks_expand_stores(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * The factors of a keyed-sum payload that is a sum over per-row rank-1 products: u and v, in buf (an outer product, a vector times a scalar, or the product of a transposed matrix with itself or with a vector of its rows); no node for any other payload.
    pub fn rw_block_factors(ctx: *mut rx_ctx, payload: rx_node, buf: *mut rx_node, cap: usize, n: *mut usize) -> c_int;
    /// * How many rows a sample holds of a payload that has factors (1 for an outer product or a vector times a scalar); refuses a payload that has none.
    pub fn rw_block_factor_rows(ctx: *mut rx_ctx, payload: rx_node, out: *mut i64) -> c_int;
    /// * Whether the ordered contract keeps the payload (a floating scalar or vector whose extents are all at most the limit) as one block (*out is 0 or 1). limit holds no entry (any extent) or one (the largest extent).
    pub fn rw_block_ordered_case(ctx: *mut rx_ctx, payload: rx_node, contract: *const c_char, limit: *const i64, nlimit: usize, out: *mut c_int) -> c_int;
    /// * Whether the keyed sum of the payload can be one block by its structure alone: ordered_case, or a float payload within the limit that has factors.
    pub fn rw_block_shaped(ctx: *mut rx_ctx, payload: rx_node, contract: *const c_char, limit: *const i64, nlimit: usize, out: *mut c_int) -> c_int;
    /// * The Sample node written as At reads of its plane, in *out, the node that takes its place: nearest reads at floor(x + 0.5) on each axis, linear reads at floor(x) and the next whole index and weighs the 2, 4 or 8 corners by the products of (1 - w) and w; the edge rule is the At rule of each read. Refuses a node that is not a Sample.
    pub fn rw_sample_expand(ctx: *mut rx_ctx, node: rx_node, out: *mut rx_node) -> c_int;
    /// * Whether the node places a value in a plane (*out is 0 or 1).
    pub fn rw_wide_is_resident(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * Whether the node names a scratch plane the runtime made (flat or warp-tiled), not a mutable's own (*out is 0 or 1).
    pub fn rw_wide_is_tiled(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * The placements of the given nodes (loop bodies included), one row per plane, sorted by plane name; *count is the rows needed (RX_TRUNC when cap is too small).
    pub fn rw_wide_record(ctx: *mut rx_ctx, order: *const rx_node, n: usize, rows: *mut rw_plane_row, cap: usize, count: *mut usize) -> c_int;
    /// * Whether the node is spelled as its runtime twin; fold_min is NULL when the facts name no threshold, form is "auto", "rolled" or "static" (*out is 0 or 1).
    pub fn rw_fold_rolled(ctx: *mut rx_ctx, node: rx_node, fold_min: *const i64, form: *const c_char, out: *mut c_int) -> c_int;
    /// * The key run of one keyed sink of the kernel with the given sinks: found is 0 for none; run_max and block_run are the target's sample numbers. A store with several indices (one per axis of the plane written) has a run only when every index is invariant along the run axes, so the samples of a run write one element; its form is always RW_KEY_PROVEN.
    pub fn rw_key_run_in_kernel(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, sink: rx_node, run_max: i64, block_run: i64, out: *mut rw_key_run) -> c_int;
    /// * Whether the node names a plane a placement writes (a mutable's own or a scratch plane) (*out is 0 or 1).
    pub fn rw_wide_is_scratch(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * Whether the node is the launch-start value of a vector mutable (*out is 0 or 1).
    pub fn rw_wide_is_prior(ctx: *mut rx_ctx, node: rx_node, out: *mut c_int) -> c_int;
    /// * How element k of a rank-1 node is read (*kind is one of the RW_ELEMENT_ codes), without building the whole vector.
    pub fn rw_wide_element_kind(ctx: *mut rx_ctx, node: rx_node, kind: *mut c_int) -> c_int;
    /// * Whether a vector is reads of one plane at lead.., base + start + k * step: the running index is the last one of each read and lead[0..nlead] holds the index nodes ahead of it, shared by every read of the run (none for a plane read at one index; a plane has at most eight axes). found is 0 or 1; base is UINT32_MAX when the running index has no runtime part. Reads at several indices are a run only with the same lead nodes and the same edge rule.
    pub fn rw_wide_gather(ctx: *mut rx_ctx, node: rx_node, out: *mut rw_gather) -> c_int;
    /// * The sinks with each wide value that needs a plane placed in one: a `resident` op over the value and a leaf naming the plane, made in ctx; a vector of scaled reads first becomes a scaled run. A kernel the pass leaves alone (thread_form != 0, no sinks, nothing needing a plane) comes back as given and *changed is 0. The target's facts: runtime_min (nruntime = 5) five numbers (read, slot_read, rotate, write, accum): the widest vector kept in registers when accessed at a run-time index in that pattern, wide_min the widest with only compile-time indices that stays there (the table of the build's scalar width), rolled_min and form (as rw_fold_rolled; rolled_min NULL is refused where a threshold is read), taken the plane names to avoid, one per line. buf must hold nsinks nodes (else RX_TRUNC, nothing made). Loops with placed slots are made again by the core's loop constructor. The caller takes the walk again over the result.
    pub fn rw_wide_place(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, thread_form: c_int, runtime_min: *const i64, nruntime: usize, wide_min: i64, rolled_min: *const i64, form: *const c_char, taken: *const c_char, buf: *mut rx_node, cap: usize, count: *mut usize, changed: *mut c_int) -> c_int;
    /// * For each of the nodes whether it is proven equal over every aligned run of *warp consecutive lanes in the kernel with the given sinks (flags[i] is 0 or 1; warp is NULL when the target names no run width, so only what needs no run is proven). Proven: a constant, a uniform or nsamples value, a loop index, a read at a proven index, an op (not a random one) of proven operands, and floor(y / d) or y * (1 / d) of a sample form y when d is a multiple of the warp and a run differs only in y's fastest axis, with coefficient 1. Unknown is 0. flags must hold nnodes ints.
    pub fn rw_lanes_warp_uniform(ctx: *mut rx_ctx, sinks: *const rx_node, nsinks: usize, warp: *const i64, nodes: *const rx_node, nnodes: usize, flags: *mut c_int) -> c_int;
    /// * Whether n exceeds the fold threshold (*out is 0 or 1); refused when fold_min is NULL, the facts naming no threshold. The rule is the library's: a caller never restates it.
    pub fn rw_fold_exceeds(ctx: *mut rx_ctx, n: i64, fold_min: *const i64, out: *mut c_int) -> c_int;
    /// * The matrix input planes the walk reads only through a gather, sorted, as the names protocol: their column count is the caller's, not the sample count.
    pub fn rw_walk_gather_mats(ctx: *mut rx_ctx, walk: rx_walk, buf: *mut c_char, cap: usize, len: *mut usize, count: *mut usize) -> c_int;
    /// * The target of a compensated sink: found is 0 when sink_id is not "compensated" (the name is then empty), else the target's name is written to name_buf (text protocol: *len, cap) and own_column is 0 or 1. returned_slot is NULL unless the kernel returns a typed value; output_names holds the declared output names, one per line (empty for none). The name is written before *out is set, so a RX_TRUNC answer leaves *out untouched: call again with a larger buffer. Refuses when the output names do not name exactly one target, or the target is a wide output.
    pub fn rw_split_compensated_target(ctx: *mut rx_ctx, sink_id: *const c_char, compensation: *const c_char, returned_slot: *const c_char, output_names: *const c_char, sinks: *const rx_node, nsinks: usize, out: *mut rw_compensated_target, name_buf: *mut c_char, cap: usize, len: *mut usize) -> c_int;
    /// * Declares in ctx every kind the wings declare (the base and simt manifests, embedded in this library), which the rewrites of this library make nodes of (a box store, for one). Call it once on a context before the first rewrite or before making a node of such a kind; it may be called again, and after a unit has declared the same kinds, with no effect.
    pub fn rw_declare_kinds(ctx: *mut rx_ctx) -> c_int;
}

// raptor_integers.h

/// * One integer dtype of the IR: its width in bits, 1 in is_signed for a signed type, 1 in is_plane for a plane dtype (one that never mixes with another dtype without a cast) and 0 for an index dtype.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct rx_integer_row {
    /// The member `bits` of `rx_integer_row`.
    pub bits: u32,
    /// The member `is_signed` of `rx_integer_row`.
    pub is_signed: i32,
    /// The member `is_plane` of `rx_integer_row`.
    pub is_plane: i32,
}
/// `RAPTOR_I32_BITS` of raptor_integers.h.
pub const RAPTOR_I32_BITS: c_int = 32;
/// `RAPTOR_I64_BITS` of raptor_integers.h.
pub const RAPTOR_I64_BITS: c_int = 64;
/// `RAPTOR_INT32_BITS` of raptor_integers.h.
pub const RAPTOR_INT32_BITS: c_int = 32;
/// `RAPTOR_UINT32_BITS` of raptor_integers.h.
pub const RAPTOR_UINT32_BITS: c_int = 32;
/// `RAPTOR_UINT64_BITS` of raptor_integers.h.
pub const RAPTOR_UINT64_BITS: c_int = 64;
/// * The C type of the dtype i32.
pub type raptor_i32 = i32;
/// * The C type of the dtype i64.
pub type raptor_i64 = i64;
/// * The C type of the dtype int32.
pub type raptor_int32 = i32;
/// * The C type of the dtype uint32.
pub type raptor_uint32 = u32;
/// * The C type of the dtype uint64.
pub type raptor_uint64 = u64;
extern "C" {
    /// * 0 and *row filled for an integer dtype; 1 for any other dtype name, a null name or a null row (row untouched).
    pub fn rx_integer(dtype: *const c_char, row: *mut rx_integer_row) -> c_int;
}
