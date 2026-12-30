```{raw} html
<div class="raptor-hero">
  <img class="raptor-reveal dark-light" src="_static/brand/wide_family_raptor.svg" alt="RAPTOR">
</div>
```

# raptor

raptor is the IR of the family: the language that a numerical program is written in once it leaves the front end and before a
backend turns it into code. It defines the kinds of node a program is made of, the checks that refuse a malformed node, the
rules that differentiate a node, and the canonical form and digest that identify a program.

You do not need raptor to write kernels. Kernel authors use [hawk](https://github.com/amasat01/hawk) and choose a backend there.
This site is for people who build or extend a backend library, or who want to know what the IR promises.

```{raw} html
:file: _static/ecosystem/ecosystem_cards_raptor.html
```

## What the repository holds

The IR is data, and Rust code reads the data. The repository has no Python package and no runtime of its own.

| crate | what it is |
|---|---|
| `codec` | a JSON reader and SHA-256; nothing in it is specific to the IR |
| `rcore` | the canonical form (key text), the digest, and the tables and checks generated from `rs/core/data/core.json` |
| `raptor_ir` | the IR as a library: contexts, nodes, walks, derivative rules, behind a C door |
| `raptor_wings` | the analyses and rewrites a backend asks about a lowered walk, behind a second C door |
| `raptor_door` | the C door as Rust sees it: declarations generated from the headers, and safe forms of them |
| `raptor_support` | test tooling: text forms of nodes and a pseudo-code printer. The shipped libraries export none of it |

`raptor_ir` and `raptor_wings` are built as static libraries. A backend library links them and exports its own entry points.
The C headers are in `rs/ir/include`, `rs/wings/include` and `rs/core/include`.

## Where to read next

::::{grid} 2
:gutter: 3

:::{grid-item-card} Concepts
:link: content/concepts
:link-type: doc
Kinds, checks, rules, wings, dialects and feathers: what each is for.
:::

:::{grid-item-card} The core.json languages
:link: content/core-json-languages
:link-type: doc
The grammar of the data file, and every kind, check, constant and rule it holds.
:::

:::{grid-item-card} The C headers
:link: content/c-headers
:link-type: doc
Every entry of the IR and wings doors, with the headers' own comments.
:::

:::{grid-item-card} Contributing and releasing
:link: content/contributing
:link-type: doc
Build, run the gate, and how a release is made.
:::
::::

## Build it

You need a Rust toolchain and a C compiler.

```bash
cargo build --release -p raptor_ir -p raptor_wings
```

The libraries are `libraptor_ir.a` and `libraptor_wings.a` under `target/release`. To check everything, see
[Contributing and releasing](content/contributing).

```{toctree}
:caption: Learn
:maxdepth: 1
:hidden:

content/concepts
content/tutorial-small-producer
content/example-worked-program
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

content/core-json-languages
content/c-headers
content/ir_as_text
content/glossary
```

```{toctree}
:caption: Contributing
:maxdepth: 1
:hidden:

content/principles
content/contributing
```
