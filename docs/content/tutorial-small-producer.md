# Tutorial: a small producer that speaks the IR

You will write a C program that makes the program `y = x * x + 1.0` through the C door of the IR, writes it as text, reads
the text back in a second context, and checks that both contexts name the program by the same digest. That is what any package
that produces or consumes the IR has to do, whatever language it is written in. It takes about ten minutes.

You need a Rust toolchain and a C compiler (`clang`). Build the library once, from the root of the repository:

```bash
cargo build --release -p raptor_ir
```

## 1. The program

```{literalinclude} ../examples/tiny_producer.c
:language: c
:caption: docs/examples/tiny_producer.c
```

Read it in four parts.

1. **A context.** `rx_ctx_new` makes the arena every node lives in. Every call returns a status, and `rx_last_error` gives the
   text of a refusal.
2. **Nodes.** `rx_make` appends a node of a class (`Leaf`, `Const`, `Assign`) with its dtype, its operands and its fields, written
   as key text. `rx_make_op` makes an operation by its kind (`mul`, `add`) and works out the result type from the operands.
3. **The dump.** `rx_dump` writes the graph the roots reach. This text is the record: it is what you store, compare and send.
4. **The name.** `rx_canonical` takes the sinks of the program and `rx_digest` turns the canonical walk into 64 hexadecimal
   characters. A sink is something the program writes: here, the `Assign` to `y`.

## 2. Build and run it

```bash
clang -std=c11 -Wall -Wextra -Werror -I rs/ir/include -o tiny_producer docs/examples/tiny_producer.c \
    target/release/libraptor_ir.a -lm
./tiny_producer
```

The first lines it prints are the dump:

```text
raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Op|f64|()|None|(#0, #0)|(('kind', 'mul'), ('literal', None))
n|Const|f64|()|None|()|(('literal', 1.0),)
n|Op|f64|()|None|(#1, #2)|(('kind', 'add'), ('literal', None))
n|Assign|f64|()|None|(#3,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))
root|#4
```

*From `elementwise.dump`.*

The last two lines are the digest and the check on the round trip:

```text
digest 900de6b3737255a8dd1c33b176b217fd51f866312caca389ba7242a301fbebdc
same digest after load: yes
```

The first line of a dump names the contract it was written for. A reader of another contract refuses the text by name, so a
stored dump never loads as something it is not.

## 3. Check it against a backend

A producer is only half of a pair. The other half is a backend library: it receives a program from the front end, and it has to
answer the same door the same way every time. The backend repository carries the kit that checks this, `ci/conformance.sh`. It
needs the raptor libraries of the checkout beside it and the source root of eagle, and it runs one entry per backend: the
manifest, the exports, the entry table through the loader, the refusal of a wrong door number and of a wrong contract, and the
data the library ships. A check that needs the backend's own machine is reported as not run, with its reason, and counted apart
from the passes.

Run the kit on a backend you build, as its page describes. A program like the one above, written in any language, is what that
backend is given.

## Where next

- [The IR as text](ir_as_text.md): the dump and the reading form line by line.
- [A worked program](example-worked-program.md): the digest, and what it does and does not tell apart.
- [The C headers](c-headers.md): every call.
