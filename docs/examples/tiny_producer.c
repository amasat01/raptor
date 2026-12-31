// Copyright 2026 Alessandro Masat
// SPDX-License-Identifier: Apache-2.0
/* A producer that builds y = x * x + 1.0 through the C door of the IR, then names it. */
#include <stdio.h>
#include <string.h>
#include "raptor_ir.h"

#define CHECK(call) do { if ((call) != RX_OK) { fprintf(stderr, "%s\n", rx_last_error(ctx)); return 1; } } while (0)

int main(void) {
    rx_ctx* ctx = rx_ctx_new();
    if (!ctx) return 1;
    const char* x_fields = "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), "
                           "('wire_index', 0), ('sorted', False), ('axes', ()))";
    const char* one = "(('literal', 1.0),)";
    const char* y_fields = "(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))";
    rx_node x, square, c1, sum, y;

    CHECK(rx_make(ctx, "Leaf", "f64", NULL, 0, NULL, NULL, 0, x_fields, strlen(x_fields), &x));
    rx_node both[2] = {x, x};
    CHECK(rx_make_op(ctx, "mul", both, 2, "", 0, &square));
    CHECK(rx_make(ctx, "Const", "f64", NULL, 0, NULL, NULL, 0, one, strlen(one), &c1));
    rx_node pair[2] = {square, c1};
    CHECK(rx_make_op(ctx, "add", pair, 2, "", 0, &sum));
    CHECK(rx_make(ctx, "Assign", "f64", NULL, 0, NULL, &sum, 1, y_fields, strlen(y_fields), &y));

    char text[4096];
    size_t len = 0;
    CHECK(rx_dump(ctx, &y, 1, text, sizeof text, &len));
    printf("%.*s", (int)len, text);

    rx_walk walk;
    char digest[65];
    CHECK(rx_canonical(ctx, &y, 1, NULL, NULL, NULL, &walk));
    CHECK(rx_digest(ctx, walk, digest));
    printf("digest %s\n", digest);

    /* The dump is the record: read it into a second context and the digest is the same. */
    rx_ctx* other = rx_ctx_new();
    rx_node roots[4];
    size_t nroots = 0;
    if (rx_load(other, text, len, roots, 4, &nroots) != RX_OK || nroots != 1) return 1;
    rx_walk walk2;
    char digest2[65];
    if (rx_canonical(other, roots, 1, NULL, NULL, NULL, &walk2) != RX_OK || rx_digest(other, walk2, digest2) != RX_OK) return 1;
    printf("same digest after load: %s\n", strcmp(digest, digest2) == 0 ? "yes" : "no");
    rx_ctx_free(other);
    rx_ctx_free(ctx);
    return 0;
}
