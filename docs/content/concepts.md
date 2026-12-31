# Concepts

This page says what the parts of the IR are for. The exact grammar is in [the core.json languages](core-json-languages.md), and
every call is in [the C headers](c-headers.md).

## One declaration, several readers

The IR is declared once, as data, in `rs/core/data/core.json`. The file lists the kinds of node, the checks that run when a node
is made, the rules that differentiate a kind, and the vocabularies the checks use.

Rust code reads that data. At build time `rs/core/build.rs` turns it into static tables and compiled check programs, so a
library never parses the file at run time. The crate `raptor_ir` builds nodes from those tables, and `raptor_wings` adds the
analyses a backend asks. Both are reached through C headers, so a backend written in any language can use them.

## Kinds and nodes

A **kind** is a sort of node: a leaf that stands for an argument, an operation, an update that writes into an array, a loop, a
dispatch between branches. Each kind states how many operands a node has and how its type follows from them.

A kind may **refine** another. A node of a refining kind is also a node of the kind it refines, and `rx_is_a` says yes to both
names. A refining chain is at most three deep.

Nodes live in a **context**. A context is an arena: every make call appends one record and returns a handle, and two equal calls
give two handles. A context is not safe to share between threads, so each thread works in its own.

## Checks

A malformed node is refused when it is made, not later. Each kind has a construction program: a short list of steps, written
in the data, that binds names and refuses with a message when a condition holds. The message names the thing that is wrong and
says what would be accepted.

The programs are written in a small expression language, compiled into the library at build time. A misspelt name in the data
stops the build and names the row.

## Rules

A **rule** says how to differentiate a kind. For an elementwise operation the rule is a template for the derivative factor. For
others it is a small program that yields the reverse contributions (`rx_rule_vjp`) or the tangent (`rx_rule_jvp`) over the nodes
of a context. A kind with no rule is refused by name when someone tries to differentiate it, and a few are marked as left to the
transform that walks the program.

The templates are data, so adding an operation's derivative is a change to `core.json`, not to the code that runs the rules.

## Canonical form and digest

Two programs that mean the same thing should have the same name. The **canonical walk** (`rx_canonical`) takes the sinks of a
program, visits the nodes they reach, merges the nodes that are equal, and orders the argument slots. The **digest**
(`rx_digest`) is the SHA-256 of that walk, as 64 hexadecimal characters.

What makes two nodes equal is stated per kind, as its `dedup` recipe. Anything outside the recipe is left out of the digest on
purpose: the names of a loop's carried values and index are labels, so two loops that differ only in those names have one digest.
Two loops that differ in which slot a carry is read from have two. The text each value takes inside the digest is fixed by the
**key text** rules of `rcore`: one value, one text, every time.

The text the digest is taken over begins with a version tag. A context can be written out as text (`rx_dump`) and read back (`rx_load`); the dump
names the contract it was written for.

## Wings

A **wing** is a named extension of the IR. It has a manifest that declares kinds of its own, and a crate of analyses over them.
The repository has two: `base`, and `simt`, which builds on `base`. Their manifests are in `rs/wings/manifests`, and
`rw_declare_kinds` declares both in a context.

A kind has one declaring wing. Two wings that declare the same name are refused, and a wing that is not first party must prefix
its kind names with its own name. The analyses in `raptor_wings` are pure functions of a context's nodes and a walk: whether the
samples of a tile can run side by side, which loops a host interchanges, how a dispatch is spelled, and so on.

## Dialects

A **dialect** is a group of kinds declared from one manifest into a context with `rx_declare_dialect`. A wing declares a dialect;
a backend may declare one too. The manifest states each kind's operands, fields, result rule, what makes it identical to another
(`identity`), and how a writer spells it. A kind that no writer can spell is refused by name when something tries to render it.

A manifest states the IR **contract** it was written for. A build reads only its own: any other number is refused, and so is a
manifest with none.

## Feathers

A **feather** is a named property of a kind, such as "this sink stores one element per sample" or "this dispatch evaluates every
branch". The list of feathers is closed and has one line of meaning each; a kind that names an unknown feather is refused.

A reader asks a node `rx_has_feather` and never asks which kind it is. This keeps analyses from being a list of kind names that
every new kind must be added to.

## Integers

The integer types are a table in the data: their widths, their signs, and whether each is an `index` type (for positions and
counts) or a `plane` type (for values a program computes with, which never mix without a cast). The address type is 32 bits and
may be 64. The header `raptor_integers.h` is generated from the table.

## How the contracts are held

Each contract has a test that fails when the contract moves without its description:

| contract | what pins it |
|---|---|
| the key text and the digest | `rs/core/tests/keytext.rs`, and the digest tests in `rs/ir/tests` (`walk_identity.rs`, `label_identity.rs`) |
| which nodes are equal | `rs/ir/tests/declared_identity.rs`, `edge_identity.rs`, `leaf_identity.rs` |
| the feathers of every kind | `rs/ir/tests/feathers.rs` |
| the contract number a manifest and a dump state | `rs/ir/tests/versions.rs` |
| the headers match the exported symbols | the `exports` leg of the gate |
| no hardware names in the IR | the `hardware` leg of the gate |

A change to a contract changes its test and its page in the same pull request.
