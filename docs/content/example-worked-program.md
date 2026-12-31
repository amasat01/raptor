# A worked program

The program is `y = x * x + 1.0` over one input array `x`. This page builds it three ways and shows what the canonical form and
the digest say about each. The program is `docs/examples/worked_program.c`; the [tutorial](tutorial-small-producer.md) builds and
runs a smaller one step by step.

```{literalinclude} ../examples/worked_program.c
:language: c
:caption: docs/examples/worked_program.c
```

## The program, read by a person

`rx_reading` writes the graph in the IR's own words. This is what the first program prints:

```text
    x: plane_in f64
    %1: f64 = x * x
    y = %1 + 1.0      # mutable
```

*From `elementwise.ir.txt`.*

`%1` is the `mul`, the line numbered 1 of the dump. The store to `y` is the sink the walk starts from.

## The program, as the record

The same graph as a dump, which is what you keep and compare:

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

## The digest of three builds

Running the example prints one line per build:

```text
one node for x    900de6b3737255a8dd1c33b176b217fd51f866312caca389ba7242a301fbebdc (5 walk entries)
two nodes for x   900de6b3737255a8dd1c33b176b217fd51f866312caca389ba7242a301fbebdc (5 walk entries)
output named z    07daff0a9ea18b495a6941fc3c6684794d6b6bd1ff00aad80c0c90fe36392f6a (5 walk entries)
```

- **One node for `x`, and two.** The second build makes a separate leaf for each use of `x`. The two leaves are equal, so the
  canonical walk merges them and the digest is the same. Two equal calls to `rx_make` give two handles, and one name.
- **The output named `z`.** A different array is written, so the program is a different one and the digest differs. The name of
  an array the program reads or writes is part of what the program means; the names of a loop's carried values and index are
  not (see [Concepts](concepts.md)).

So the digest is a name for the meaning of the program: building the same thing in another order, or with repeated nodes, does
not change it, and changing what is read or written does.
