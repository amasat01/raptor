// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0
/* Three programs for y = x * x + 1.0, and what the digest says about each. */
#include <stdio.h>
#include <string.h>
#include "raptor_ir.h"
#include "raptor_ir_front.h"
#include "raptor_ir_query.h"

#define CHECK(call) do { if ((call) != RX_OK) { fprintf(stderr, "%s\n", rx_last_error(ctx)); return 1; } } while (0)

static const char* LEAF = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), "
                          "('wire_index', 0), ('sorted', False), ('axes', ()))";
static const char* ONE = "(('literal', 1.0),)";

/* Builds the program with the output named `out`; when `twice` is set, each use of x is its own node. */
static int build(rx_ctx* ctx, const char* out, int twice, char digest[65], size_t* nodes) {
    char fields[128];
    snprintf(fields, sizeof fields, "(('kind', 'assign'), ('role', 'mutable'), ('name', '%s'), ('axes', ()))", out);
    rx_node x1, x2, square, one, sum, y;
    if (rx_make(ctx, "Leaf", "f64", NULL, 0, NULL, NULL, 0, LEAF, strlen(LEAF), &x1) != RX_OK) return 1;
    x2 = x1;
    if (twice && rx_make(ctx, "Leaf", "f64", NULL, 0, NULL, NULL, 0, LEAF, strlen(LEAF), &x2) != RX_OK) return 1;
    rx_node both[2] = {x1, x2};
    if (rx_make_op(ctx, "mul", both, 2, "", 0, &square) != RX_OK) return 1;
    if (rx_make(ctx, "Const", "f64", NULL, 0, NULL, NULL, 0, ONE, strlen(ONE), &one) != RX_OK) return 1;
    rx_node pair[2] = {square, one};
    if (rx_make_op(ctx, "add", pair, 2, "", 0, &sum) != RX_OK) return 1;
    if (rx_make(ctx, "Assign", "f64", NULL, 0, NULL, &sum, 1, fields, strlen(fields), &y) != RX_OK) return 1;
    rx_walk walk;
    if (rx_canonical(ctx, &y, 1, NULL, NULL, NULL, &walk) != RX_OK || rx_digest(ctx, walk, digest) != RX_OK) return 1;
    rx_node order[16];
    if (rx_walk_order(ctx, walk, order, 16, nodes) != RX_OK) return 1;
    if (strcmp(out, "y") == 0 && !twice) {
        char text[1024];
        size_t len = 0;
        if (rx_reading(ctx, &y, 1, "", 0, text, sizeof text, &len) != RX_OK) return 1;
        printf("%.*s\n", (int)len, text);
    }
    return 0;
}

int main(void) {
    rx_ctx* ctx = rx_ctx_new();
    char a[65], b[65], c[65];
    size_t na, nb, nc;
    if (!ctx || build(ctx, "y", 0, a, &na) || build(ctx, "y", 1, b, &nb) || build(ctx, "z", 0, c, &nc)) {
        fprintf(stderr, "%s\n", ctx ? rx_last_error(ctx) : "no context");
        return 1;
    }
    printf("one node for x    %s (%zu walk entries)\n", a, na);
    printf("two nodes for x   %s (%zu walk entries)\n", b, nb);
    printf("output named z    %s (%zu walk entries)\n", c, nc);
    rx_ctx_free(ctx);
    return 0;
}
