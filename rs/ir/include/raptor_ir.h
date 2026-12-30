/** The C door of the IR core, the BUILD half: what a front end makes a context and its nodes with (what a front end reads back is raptor_ir_front.h, what a backend asks is raptor_ir_query.h). Every call returns a status; the text of a refusal is rx_last_error(ctx).
   Text outputs use the caller-buffer protocol (buf, cap, *len): *len is the length needed, without the terminating NUL; the text is
   copied with a NUL when cap >= *len + 1, otherwise nothing is copied and the status is RX_TRUNC. A context is not thread safe. */
#ifndef RAPTOR_IR_H
#define RAPTOR_IR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/** An IR context: the arena that owns every node and walk the calls make. Made by rx_ctx_new, freed by rx_ctx_free; opaque to a caller. */
typedef struct rx_ctx rx_ctx;
/** The handle of a node: its index in the context that made it, valid only with that context. */
typedef uint32_t rx_node;
/** The handle of a canonical walk that rx_canonical or rx_canonical_like stored in a context, valid only with that context. */
typedef uint32_t rx_walk;
/** The status every call returns: RX_OK done; RX_REFUSED the request is refused, and rx_last_error says why; RX_BADARG a NULL context or
   argument, or one malformed; RX_TRUNC the caller's buffer is too small; RX_PANIC an internal failure, caught at the door; RX_ABSENT
   a valid question whose answer is that there is none, not a refusal. */
enum { RX_OK = 0, RX_REFUSED = 1, RX_BADARG = 2, RX_TRUNC = 3, RX_PANIC = 4,
       RX_ABSENT = 5 /**< a valid question whose answer is that there is none */ };

/** A new empty context, or NULL when it cannot be made. */
rx_ctx* rx_ctx_new(void);

/** Frees the context and every node and walk it holds; NULL is allowed. No handle of the context is valid afterwards. */
void rx_ctx_free(rx_ctx* ctx);

/** The text of the last refusal or failure of a call on the context, "" before any and for a NULL context. The pointer is valid until the next
   failing call on the context or rx_ctx_free. */
const char* rx_last_error(const rx_ctx* ctx);

/** The code of the last refusal, "" when it has none. A code is a promise to callers, who may match on it; the text is not. The
   codes: "derived_loop_rewrite" (rx_rebuild of a loop that commits once per iteration). */
const char* rx_last_code(const rx_ctx* ctx);

/** Declares the node classes of a dialect manifest (JSON) in this context. */
int rx_declare_dialect(rx_ctx* ctx, const char* manifest_json, size_t n, const char* first_party_kt);

/** Appends one node record and returns its handle; two equal calls give two handles. fields_kt is key text: a tuple of (name, value)
   pairs, a value being None, True, False, an int, a float, a string, a tuple, a list, a record Name(f=v, ...) or a node reference #h. */
int rx_make(rx_ctx* ctx, const char* cls, const char* dtype, const int64_t* shape, size_t rank, const char* tag /* NULL = None */,
            const rx_node* ops, size_t nops, const char* fields_kt, size_t n, rx_node* out);

/** Builds a node from constructor parameters (a tuple of (name, value) pairs; #i in a value is refs[i]): the declared program runs forward. */
int rx_new(rx_ctx* ctx, const char* cls, const char* params_kt, size_t n, const rx_node* refs, size_t nrefs, rx_node* out);

/** Builds an Op of a kind with its result type inferred from the operands; literal_kt is value text, empty for None. */
int rx_make_op(rx_ctx* ctx, const char* kind, const rx_node* ops, size_t nops, const char* literal_kt, size_t n, rx_node* out);

/** Builds an Op of a kind over the operands that carries the `literal` field of the node *like (NULL: no literal);
   the result type is inferred as rx_make_op does. */
int rx_make_op_like(rx_ctx* ctx, const char* kind, const rx_node* ops, size_t nops, const rx_node* like /* NULL */, rx_node* out);

/** The canonical walk of the sinks, stored in the context, its handle in *out: the traversal of the sinks (and of the loop bodies they
   commit), the slots the walk binds in argument order, its access class and a digest. declared_kt is the key text of a tuple of Slot records
   and one IndexWidth(bits=n) record (NULL: none); force_access raises the access class to the one named when that is higher (NULL: no
   raising); exempt_kt is a tuple of plane names (NULL: none). Refuses an empty set of roots, a root that is not a sink, and a binding
   conflict. */
int rx_canonical(rx_ctx* ctx, const rx_node* sinks, size_t n, const char* declared_kt, const char* force_access /* NULL */,
                 const char* exempt_kt, rx_walk* out);

/** The canonical walk over the sinks that keeps the slots the walk `like` binds (a sub-render of a unit binds the
   same arguments as its entry); no plane is exempt. */
int rx_canonical_like(rx_ctx* ctx, const rx_node* sinks, size_t n, rx_walk like, rx_walk* out);

/** The digest of the walk as 64 lower-case hexadecimal digits and a NUL in out65. Equal digests mean equal walks. */
int rx_digest(rx_ctx* ctx, rx_walk walk, char out65[65]);

/** Sets the context's last error text (a backend reports its own refusals through the same channel). */
int rx_set_error(rx_ctx* ctx, const char* msg, size_t n);

/** Sets the code of the last refusal (see rx_last_code), for a backend that forwards a refusal of its own context. Every call clears
   the code, so this one follows the rx_set_error it belongs to. */
int rx_set_code(rx_ctx* ctx, const char* code, size_t n);

/** Builds a Loop and computes its boundary: the free operands are not given but found, as the
   maximal loop-invariant subexpressions of the body (reads under a dispatch arm are gated first).
   carries, inits and nexts are ncarries long; exit_cond, count and dynamic are NULL for none. */
int rx_new_loop(rx_ctx* ctx, rx_node index, const rx_node* carries, size_t ncarries,
                const rx_node* inits, const rx_node* nexts, int64_t start, int64_t stop,
                int64_t step, const rx_node* body_sinks, size_t nsinks,
                const rx_node* exit_cond /* NULL */, const rx_node* exit_values, size_t nexit,
                const rx_node* count /* NULL */, int count_tail, const char* dynamic /* NULL */,
                rx_node* out);

/** The loop-invariant boundary values of the body roots, maximal and in deterministic order (two-call array protocol: *n is the
   count, RX_TRUNC when cap is smaller): the walk from the roots stops at the highest node that does not depend on the nodes in own
   (the carries and the index). A read under a dispatch or select arm that gathers stays in the body unless it is in gates. */
int rx_loop_boundary(rx_ctx* ctx, const rx_node* roots, size_t nroots, const rx_node* own, size_t nown,
                     const rx_node* gates, size_t ngates, rx_node* buf, size_t cap, size_t* n);

/** The roots with every node of the mapping (from[i] becomes to[i], by handle) replaced; an
   unchanged subtree is reused, not copied. */
int rx_substitute(rx_ctx* ctx, const rx_node* roots, size_t nroots, const rx_node* from,
                  const rx_node* to, size_t nmap, rx_node* buf, size_t cap, size_t* n);

/** The node over other operands, every other field kept (a loop is minted again by the loop
   constructor). */
int rx_rebuild(rx_ctx* ctx, rx_node node, const rx_node* operands, size_t nops, rx_node* out);

/** The text record of the graph the n roots reach, which rx_load reads back (the text protocol of this header). */
int rx_dump(rx_ctx* ctx, const rx_node* roots, size_t n, char* buf, size_t cap, size_t* len);
/** The line of the dump of the roots that each root is (the number `root|#p` of its line), in the order of roots: the number a node has in that dump. */
int rx_dump_numbers(rx_ctx* ctx, const rx_node* roots, size_t n, int64_t* buf, size_t cap, size_t* count);

/** Makes the nodes of a text written by rx_dump (n bytes, not NUL-terminated) in the context and gives the handles of its roots in
   roots: *nroots is their count, RX_TRUNC when cap is smaller. A text that is not a dump is a refusal and no node is kept. */
int rx_load(rx_ctx* ctx, const char* text, size_t n, rx_node* roots, size_t cap, size_t* nroots);

#ifdef __cplusplus
}
#endif
#endif
