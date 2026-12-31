/** The analyses the writers ask about a lowered walk. Every call returns a status (0 ok, 1 refused, 2 bad argument, 3 buffer too
   small, 4 internal failure); a refusal's text is rx_last_error(ctx) where a context is given. Text and list outputs use the
   caller-buffer protocol of raptor_ir.h (buf, cap, *len or *n: the size needed; RX_TRUNC when cap is too small). */
#ifndef RAPTOR_WINGS_H
#define RAPTOR_WINGS_H
#include <stddef.h>
#include "raptor_ir.h"
#ifdef __cplusplus
extern "C" {
#endif

/** Whether the lanes of a tile may run side by side over the walk (*out is 0 or 1). */
int rw_cpu_lane_form_access(rx_ctx* ctx, rx_walk walk, int* out);
/** The top-level loops the host runs interchanged, in walk order; a loop folding a vector longer than unroll_limit (the most trips the host compiler unrolls) is not one. */
int rw_cpu_interchanged_loops(rx_ctx* ctx, rx_walk walk, int64_t unroll_limit, rx_node* buf, size_t cap, size_t* n);
/** Whether the node is a call of a library function (*out is 0 or 1). */
int rw_cost_is_library_call(rx_ctx* ctx, rx_node node, int* out);
/** Whether the node is a linear-algebra factorisation, consumer or projection, which branches per sample (*out is 0 or 1). */
int rw_linalg_is_linalg(rx_ctx* ctx, rx_node node, int* out);
/** Whether a dispatch node renders as a switch (*out is 0 or 1). */
int rw_dispatch_switch_form(rx_ctx* ctx, rx_node node, int* out);
/** Whether the walk promotes the lookup plane of that name to a parameter cell (*out is 0 or 1). */
int rw_ir_param_plane(rx_ctx* ctx, rx_walk walk, const char* name, int* out);
/** Whether one trip of the loop is safe to run and discard for a stopped sample (no computed-index read, switch or integer division) (*out is 0 or 1). */
int rw_loops_speculative_step(rx_ctx* ctx, rx_node loop, int* out);

/** The nodes and everything inside their loop bodies, in order. */
int rw_loops_flat(rx_ctx* ctx, const rx_node* nodes, size_t n, rx_node* buf, size_t cap, size_t* count);
/** The sinks of a boxed entry: each sink once per sample of the box (lanes along sample axis `axis`, `stride` flat samples apart), as
   copies made in ctx, whose dialect must declare box_store. buf must hold nsinks * lanes nodes: otherwise RX_TRUNC with *count set
   and nothing made. A loop that moves along the axis is made once for the box, each carried slot as one carry holding the
   lanes' values (a vector of `lanes`, each lane reading its component). Every kernel rw_choose_box keeps unboxed is refused by
   name (a loop that exits, counts, commits or nests, a carry that is not a real scalar, a per-sample plane of rank one or more,
   a mutable, a dispatch, a random draw, a sink that is not a scalar write of the sample's own column). */
int rw_box_boxed_sinks(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, size_t axis, size_t lanes, int64_t stride,
                       rx_node* buf, size_t cap, size_t* count);
/** The sinks with every least-squares node (lstsq, lstsq_gram_solve, lstsq_info) lowered to a Cholesky factor of J^T J and its solve,
   or to QR when J has more columns than *max_dim; max_dim is NULL when the target states none (refused when a node needs it).
   *changed is 0 when the sinks come back as given. buf must hold nsinks nodes (else RX_TRUNC, nothing made). A least-squares node
   inside a loop body is refused (it needs the core's loop constructor). The caller takes the walk again over the result. */
int rw_lstsq_lowered(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const int64_t* max_dim, rx_node* buf, size_t cap,
                     size_t* count, int* changed);

/** The sinks of a kernel in the warp form (one warp serves a sample; every wide value is held sliced across the warp's lanes: element j of
   lane l is element j * warp + l), made in ctx, whose dialect must declare warp_lane and warp_store. A value is sliced when it is a vector
   of a whole number of warps and at least slice_min long. A kernel with a sliced value whose slice (its length / warp) is more than
   fold_min elements (the build's rolled_fold_min) is not in the form, explicit or not: *found is 0 and
   the kernel keeps the thread form, where rw_held_plan plans its wide values. *found is 0 when a node has no rule in the form, or the automatic choice (explicit
   0) declines the kernel (only run-time indexed writes, or nothing sliced wider than team_min); then nothing is returned. A commit becomes a warp
   store, a sum, dot or norm of sliced values a sum over the lanes of each lane's partial sum. buf must hold nsinks nodes (else RX_TRUNC,
   nothing made). The caller takes the walk again over the result. */
int rw_lanes_slice_sinks(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, int64_t warp, int64_t slice_min, int64_t team_min,
                         int64_t fold_min, int explicit,
                         rx_node* buf, size_t cap, size_t* count, int* found);

/** The names the nodes under the sinks carry (a caller that names a new plane must not reuse one), in the order they are found, as the names
   protocol of raptor_ir_front.h. */
int rw_names_under(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, char* buf, size_t cap, size_t* len, size_t* count);
/** The scratch planes of the ordered scatter into the plane `target`, as the names protocol: its keys, its values, its partial
   sums and its status, in that order. */
int rw_scatter_plan(rx_ctx* ctx, const char* target, char* buf, size_t cap, size_t* len, size_t* count);
/** The 64-bit floating-point operations of one trip of the walk's one top-level loop (a finishing kernel's step); RX_ABSENT when
   the walk has no such loop or more than one. */
int rw_step_fp64_ops(rx_ctx* ctx, rx_walk walk, int64_t* out);
/** The bytes of per-sample storage the kernel of the walk declares for its library results: every linear-algebra node at its own
   size, each product or reduction site rolled under fold_min and form (as rw_fold_rolled), and nothing for a value the held plan
   keeps off the stack: a matrix of more entries than the core's held.THREAD_ELEMENTS_MAX, or a vector of more than fold_min.
   fold_min is NULL when the facts name no threshold (refused under form "auto"; nothing is held then). */
int rw_working_set_bytes(rx_ctx* ctx, rx_walk walk, const int64_t* fold_min /* NULL */, const char* form, int64_t* out);

/** The JSON answers below are the records of the door's declarations crate, written by the text protocol; RX_ABSENT where the
   answer is that there is none. */
/** The cost of each branch of every dispatch group of the walk, in the walk's dispatch listing order: a JSON list of GroupCost
   records ({"branches": [BranchCost ...], "selector_reads": [[role, name] ...]}). */
int rw_dispatch_costs(rx_ctx* ctx, rx_walk walk, char* buf, size_t cap, size_t* len);
/** The contraction the sinks commit, a Contraction record; RX_ABSENT for sinks outside the family (plain or wide writes of
   folds over one loop reading one or two operands). staged names the planes the caller declared staged, one per line. */
int rw_contraction(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const char* staged, char* buf, size_t cap, size_t* len);
/** The matrix product of the contraction the sinks commit (as rw_contraction), a GemmPlan record; RX_ABSENT when the sinks are
   no contraction or the strides do not state a product. */
int rw_gemm_plan(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const char* staged, char* buf, size_t cap, size_t* len);
/** The thread box of the kernel with the sinks, a ChosenBox record; RX_ABSENT when the kernel is not written boxed. card_lanes
   is the target's lanes per thread for the scalar type and group the lanes the launch compacts by. */
int rw_choose_box(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, int64_t group, int64_t card_lanes, char* buf, size_t cap,
                  size_t* len);
/** The sinks with every block sum the form ("auto", "team" or "thread") does not keep made its plain sum, made in ctx, in buf;
   *changed is 0 when every block stays and the sinks come back as given. rolled_fold_min is the element count above which a
   block is big enough for a team under "auto", team_max_dim the largest extent a team works on. An answer of RX_TRUNC has
   made the nodes already: a caller sizes buf from the sinks it gives and their block sums. */
int rw_plain_blocks(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const char* form, int64_t rolled_fold_min,
                    int64_t team_max_dim, rx_node* buf, size_t cap, size_t* count, int* changed);
/** The boundaries the fusion cost rule cuts in a chain of kernels (boundary b is before member b), greedy from the left, in buf.
   The members' sinks lie back to back in sinks, member i holding member_sinks[i] of them; names holds the members' names, one
   per line. row is the target's FusionRow record (JSON); single is 1 for a single-precision real type. A cut is weighed at
   one sample count, the extent of a chain being unknown when it is built. buf must hold nmembers - 1 entries (else RX_TRUNC with *count set and nothing made). */
int rw_chain_cuts(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const size_t* member_sinks, size_t nmembers,
                  const char* names, const char* row, int single, size_t* buf, size_t cap, size_t* count);
/** The cut of a kernel's sinks into stages (the team stages of linear algebra, block sums and ordered scatters included), a Stages
   record: the whole kernel, its cut (stages, cells, keyed planes, correction planes), the refusal of an ordered accumulate the
   log cannot hold, or a block payload whose stages are not planned. facts is a StageFacts record (JSON). The split makes nodes
   in ctx on every call: on RX_TRUNC (*len set) a caller calls again with a larger buffer and reads the second call's answer. */
int rw_stages(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const char* facts, char* buf, size_t cap, size_t* len);
/** What a held plan's stage ranges over, in rw_held_stage.unit and rw_held_plane.unit: RW_HELD_SAMPLE a whole unit or a stage over the samples, RW_HELD_ONCE a stage that runs once, RW_HELD_KEY a stage over keys. */
enum { RW_HELD_SAMPLE = 0, RW_HELD_ONCE = 1, RW_HELD_KEY = 2 };
/** How a writer lays out a stage's held planes (rw_held_stage.layout): a slice per unit index, or element k of every index together. */
enum { RW_HELD_CONTIGUOUS = 0, RW_HELD_ELEMENT_MAJOR = 1 };
/** How a stage's writer spells its whole stores (rw_held_stage.stores): not every one as the sample's slice of its plane, or every one so. */
enum { RW_HELD_STORES_SLICED = 0, RW_HELD_STORES_PLAIN = 1 };
/** The stage the sinks belong to: the ONE tuple rw_held_plan and rw_held_class both take, so a class a writer asks is the class
   the plan placed by. unit is what the stage ranges over (above); layout is how the writer lays out the stage's held planes:
   RW_HELD_CONTIGUOUS (the default: a slice per unit index) or RW_HELD_ELEMENT_MAJOR (element k of every index together, the
   stage of a writer that runs one sample per thread). frame_bytes is what the body's frame gives the stage (0: none): a HELD
   value whose readers all lie in the loop body it lies in and whose life holds no point of a loop it does not lie in, not a
   loop's carried slot or next value nor a factorisation's part, is FRAME, its own array of the body with no resident, leaf or
   plane, taken in walk order while the values' bytes (summed with no reuse) and the structs of the stage's thread-form
   factorisations stay within frame_bytes; the value that would pass it, and every one after, is HELD in a plane. A code
   that names nothing, or frame_bytes other than 0 with RW_HELD_ELEMENT_MAJOR, is refused, by both calls alike. stores is
   how the stage's writer spells its whole stores: RW_HELD_STORES_SLICED (the default: some whole store is not written as
   the sample's slice of its plane, as a compensated sum, a group's pointer outputs or a warp or team stage writes it) or
   RW_HELD_STORES_PLAIN (every whole store is the sample's slice of its plane); only a PLAIN stage has values of class
   SELECT_STORE (see rw_held_class). A stage that holds is never boxed: a unit the thread box copies (rw_box_boxed_sinks)
   holds nothing. */
typedef struct {
  int32_t unit; /**< What the stage ranges over: RW_HELD_SAMPLE, RW_HELD_ONCE or RW_HELD_KEY. */
  int32_t layout; /**< How the writer lays out the held planes: RW_HELD_CONTIGUOUS or RW_HELD_ELEMENT_MAJOR. */
  int64_t frame_bytes; /**< The bytes the body's frame gives the stage; 0 for none. */
  int32_t stores; /**< How the writer spells whole stores: RW_HELD_STORES_SLICED or RW_HELD_STORES_PLAIN. */
} rw_held_stage;
/** The element type of a held plane (rw_held_plane.dtype): REAL is the unit's real type, then truth value, 32-bit signed, 64-bit signed, 32-bit unsigned and 64-bit unsigned integers. */
enum { RW_HELD_REAL = 0, RW_HELD_BOOL = 1, RW_HELD_INT32 = 2, RW_HELD_INT64 = 3, RW_HELD_UINT32 = 4, RW_HELD_UINT64 = 5 };
/** The size in bytes of a held plane's name with its NUL. */
enum { RW_HELD_NAME_CAP = 16 };
/** One held plane of a stage: a plane `hd<k>` that holds the slices of the values rw_held_plan placed in it. */
typedef struct {
  char name[RW_HELD_NAME_CAP]; /**< The plane's name, NUL-terminated. */
  int32_t dtype; /**< The element type: one of RW_HELD_REAL to RW_HELD_UINT64. */
  int32_t unit; /**< What one slice stands for: RW_HELD_SAMPLE, RW_HELD_ONCE or RW_HELD_KEY. */
  int64_t size; /**< The elements of one slice: the largest value the plane holds. */
} rw_held_plane;
/** What rw_held_plan put in the body's frame (see rw_held_stage), in *frame when frame is not NULL: values, the FRAME values,
   and bytes, their bytes summed with no reuse, which the stack a writer declares for them holds; and guarded, the products
   of class SELECT_STORE, which have no plane. */
typedef struct {
  size_t values; /**< How many values the frame holds (class FRAME). */
  int64_t bytes; /**< Their bytes, summed with no reuse. */
  size_t guarded; /**< How many products of class SELECT_STORE the plan found; they have no plane. */
} rw_held_frame;
/** The plan of the matrices of more elements than the core's held.THREAD_ELEMENTS_MAX that no stage holds on its stack. Every such
   value is read where it lies (an input or team plane, a placed vector, a constant table), written straight into the plane of its
   one reader (a team store or copy, or a store of an index form whose expression does not read that plane), computed at its
   readers' index or passed to a product as a view (rw_held_class: AT_READER, VIEW; no plane), or HELD: in
   the sample's (or the run's, or the key's) slice of a plane `hd<k>`, as a `resident` op over the value and a `table_read` lookup
   leaf naming the plane, made in ctx. stage->unit is what the stage the sinks belong to ranges over: RW_HELD_SAMPLE for a whole unit or
   a stage over the samples, RW_HELD_ONCE for a stage that runs once, RW_HELD_KEY for a stage over keys (a stage cut from a unit
   reads its cells at its own unit index, so its graph does not say which); every plane of the call has it, another code is
   refused. A held `resident` op's operands are, in order: the value, then one `table_read` lookup leaf per plane (one for a
   value, one per kind of plane for a factorisation, below). A carried slot of a loop is held in two planes, the carry and its next value. A factorisation made ahead of a loop
   that reads it, of more elements than the core's held.THREAD_ELEMENTS_MAX and of an operand that differs per sample, is held by its
   parts (the core's LINALG_HELD_PARTS: kind, part, plane, extent; an eigh no eigh_v reads is the kind eigh_values): one
   `resident` op over the factorisation and one lookup leaf per kind of plane it has a part in, in the order real (the
   factorisation's dtype), int32 (the status word last), work (the factorisation's dtype, read only where it is made), each
   plane's parts in the table's order; qr has no row and keeps the thread form. Held values share a plane only within
   one dtype and only when their closed intervals [made, read last] share no node, a loop counting as one node for its body. taken holds the names to avoid, one per line. made must hold nsinks nodes and planes the
   planes (*count and *npl are set; RX_TRUNC when either is too small, nothing made). A plane's size is the elements of one slice. */
int rw_held_plan(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const rw_held_stage* stage, const char* taken,
                 rx_node* made, size_t cap, size_t* count, rw_held_plane* planes, size_t pcap, size_t* npl,
                 rw_held_frame* frame);
/** The classes the held plan gives a value, as rw_held_class answers them. */
enum { RW_HELD_CLASS_UNPLANNED = 0, RW_HELD_CLASS_IN_MEMORY = 1, RW_HELD_CLASS_STRAIGHT = 2, RW_HELD_CLASS_AT_READER = 3,
       RW_HELD_CLASS_VIEW = 4, RW_HELD_CLASS_HELD = 5, RW_HELD_CLASS_FACTOR = 6, RW_HELD_CLASS_FRAME = 7,
       RW_HELD_CLASS_SELECT_STORE = 8 };
/** The class the held plan gives node under the sinks a writer writes (the sinks rw_held_plan made, or any sinks), in *class:
   RW_HELD_CLASS_UNPLANNED for a value of at most held.THREAD_ELEMENTS_MAX elements or of rank below two, whose form the writer's
   own rules decide; IN_MEMORY, read where it lies; STRAIGHT, written into its one reader's plane (a resident's, or the slice a
   store or team store of the whole value writes); AT_READER, a rank-two matrix computed at each reader's index inside the
   reader's element loop (an elementwise op or select, a splat, a transpose at the swapped index, an outer product of two
   vectors as a[r] * b[c]); VIEW, a transpose a product reads, passed to the product as its view of the operand; HELD, a value
   that needs a plane: on sinks rw_held_plan made, a HELD value is one no resident places, which a writer refuses; FACTOR, a
   factorisation the thread form keeps; FRAME, a value the stage's frame holds (see rw_held_stage), which no resident places
   and the writer declares as an array of the body where the value is made; SELECT_STORE, on a stage whose stores are
   RW_HELD_STORES_PLAIN, a product (mm or mv) whose one use is an arm of a select whose condition has one value per sample
   and whose other arm is a constant of its shape or a splat of a scalar constant, the select's one use an output store of
   the whole value (a store or an assignment, never a team store or copy) into a plane the select does not read, and that
   select: neither has a plane, and the writer writes the product into the store's slice when the condition picks it and the
   constant otherwise (rw_held_guard_of names the select, the store and the arm). stage is the stage rw_held_plan was given.
   A node not under the sinks is refused. */
int rw_held_class(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const rw_held_stage* stage, rx_node node,
                  int32_t* class);
/** The guard of a SELECT_STORE value, as rw_held_guard_of answers it. */
typedef struct {
  rx_node select; /**< The select. */
  rx_node store; /**< The store of its value. */
  int32_t arm; /**< 1 when the product is the select's value on a true condition, 2 on a false one. */
} rw_held_guard;
/** The guard of node, a product or select of class RW_HELD_CLASS_SELECT_STORE under the sinks on the stage, in *guard: select,
   the select; store, the store of its value; arm, 1 when the product is the select's value on a true condition, 2 on a false
   one. A node of any other class is refused by name. */
int rw_held_guard_of(rx_ctx* ctx, const rx_node* sinks, size_t nsinks, const rw_held_stage* stage, rx_node node,
                     rw_held_guard* guard);

#ifdef __cplusplus
}
#endif
#endif
