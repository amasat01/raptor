/** The C door of the IR core, the FRONT-END half: what a front end may READ of the nodes it made: a node's class, operands, type
   and typed fields. The binding is generated from the build half (raptor_ir.h) and this one; a backend reads these through
   raptor_ir_query.h, which includes this header. Every call returns a status; the text of a refusal is rx_last_error(ctx). */
#ifndef RAPTOR_IR_FRONT_H
#define RAPTOR_IR_FRONT_H
#include "raptor_ir.h"
#ifdef __cplusplus
extern "C" {
#endif

/** The class name of a node (the text protocol of raptor_ir.h). */
int rx_class(rx_ctx* ctx, rx_node node, char* buf, size_t cap, size_t* len);

/** The most extents a node type holds, and the size in bytes of a tag with its NUL. */
enum { RX_MAX_RANK = 8, RX_TAG_CAP = 64 };
/** The dtype codes of rx_type: the positions in the core's dtype list. */
enum { RX_F64 = 0, RX_F32 = 1, RX_I32 = 2, RX_I64 = 3, RX_BOOL = 4, RX_INT32 = 5, RX_UINT32 = 6, RX_UINT64 = 7 };
/** The type of a node: the rank, the extents in dims (those past rank are zero), the dtype code and the tag (empty for none, NUL-terminated). */
typedef struct {
  uint32_t rank; /**< The number of extents, at most RX_MAX_RANK. */
  int64_t dims[RX_MAX_RANK]; /**< The extents; those past rank are zero. */
  int dtype; /**< The dtype code, one of RX_F64 to RX_UINT64. */
  char tag[RX_TAG_CAP]; /**< The tag, NUL-terminated; empty for none. */
} rx_type;
/** The type of a node, in *out. Refuses a rank over RX_MAX_RANK or a tag of RX_TAG_CAP bytes or more. */
int rx_ttype_of(rx_ctx* ctx, rx_node node, rx_type* out);

/** A field that holds text, copied without quotes (the text protocol). Every typed field reader answers RX_ABSENT for a field that holds
   None (a valid question, no value) and refuses a field of another kind than its own or a node without such a field. */
int rx_field_text(rx_ctx* ctx, rx_node node, const char* name, char* buf, size_t cap, size_t* len);
/** A field that holds an integer, in *out; a refusal for one that does not fit 64 bits. */
int rx_field_int(rx_ctx* ctx, rx_node node, const char* name, int64_t* out);
/** An integer field is read as its real value. */
int rx_field_real(rx_ctx* ctx, rx_node node, const char* name, double* out);
/** *out is 0 or 1. */
int rx_field_flag(rx_ctx* ctx, rx_node node, const char* name, int* out);
/** The nodes a field refers to, each distinct node once in order of first appearance, wherever they sit in the value (two-call
   array protocol: *n is the count, RX_TRUNC when cap is smaller). A field with no reference answers an empty array. */
int rx_field_nodes(rx_ctx* ctx, rx_node node, const char* name, rx_node* buf, size_t cap,
                   size_t* n);
/** The nodes a field refers to in the order they appear, a node listed as often as the field names
   it (a positional list; the same two-call array protocol). */
int rx_field_node_list(rx_ctx* ctx, rx_node node, const char* name, rx_node* buf, size_t cap,
                       size_t* n);
/** The kinds of value a field holds, as rx_field_kind answers them. */
enum {
  RX_KIND_ABSENT = 0,
  RX_KIND_TEXT = 1,
  RX_KIND_INTEGER = 2,
  RX_KIND_REAL = 3,
  RX_KIND_FLAG = 4,
  RX_KIND_NODES = 5,
  RX_KIND_NAMES = 6,
  RX_KIND_INTS = 7,
  RX_KIND_OTHER = 8
};
/** The kind of value a field holds (*out is one of the RX_KIND_ codes), so a caller picks the typed reader; a field that
   holds None answers RX_KIND_ABSENT with the status RX_OK. A list of integers is RX_KIND_INTS, of texts RX_KIND_NAMES, of
   references RX_KIND_NODES. Refuses a node without the field. */
int rx_field_kind(rx_ctx* ctx, rx_node node, const char* name, int* out);

/** A pair of parts, each absent (kind 0), a whole number (kind 1, in number) or a text shorter than RX_TAG_CAP (kind 2, in text): what a tuple of
   pairs holds, such as the kept sample axes (label, extent). An absent part is the kind, never a text that stands for it. */
typedef struct {
  int kind; /**< 0 for an absent part, 1 for a whole number (in number), 2 for a text (in text). */
  int64_t number; /**< The whole number, when kind is 1. */
  char text[RX_TAG_CAP]; /**< The text, NUL-terminated and shorter than RX_TAG_CAP, when kind is 2. */
} rx_pair_part;
/** A pair of two parts, as a tuple of pairs holds them. */
typedef struct {
  rx_pair_part first; /**< The first part of the pair. */
  rx_pair_part second; /**< The second part of the pair. */
} rx_pair;
/** A field that holds a tuple of pairs (the tuple field of kind RX_KIND_OTHER): *n is the count (RX_TRUNC when cap is smaller). A field that holds
   None answers RX_ABSENT; anything but pairs of those parts is a refusal. */
int rx_field_pairs(rx_ctx* ctx, rx_node node, const char* name, rx_pair* buf, size_t cap, size_t* n);
/** A tuple or list of integers (the two-call array protocol: *n is the count, RX_TRUNC when cap is smaller). */
int rx_field_ints(rx_ctx* ctx, rx_node node, const char* name, int64_t* buf, size_t cap, size_t* n);
/** A tuple or list of texts: *count names, each NUL-terminated, back to back in buf; *len is the
   bytes they take with their NULs (the text protocol: cap is at least *len + 1). */
int rx_field_names(rx_ctx* ctx, rx_node node, const char* name, char* buf, size_t cap,
                   size_t* len, size_t* count);

/** The operands of a node, in order (two-call array protocol: *n is the count, RX_TRUNC when cap is smaller). */
int rx_operands(rx_ctx* ctx, rx_node node, rx_node* buf, size_t cap, size_t* n);

/** The reading form of the graph the roots reach, for a person; not stable across releases (rx_dump is the record).
   words: a JSON object of word tables by category (role, tag, dtype, call, keyword), or an empty text for the IR's
   own words. Text protocol of raptor_ir.h; a refused table is RX_REFUSED with a sentence naming the key. */
int rx_reading(rx_ctx* ctx, const rx_node* roots, size_t n, const char* words, size_t nwords, char* buf, size_t cap,
               size_t* len);

#ifdef __cplusplus
}
#endif
#endif
