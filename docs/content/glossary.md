# Glossary

The words of the RAPTOR family that someone who builds or changes a piece needs, one meaning each. The family is five
repositories: raptor (the IR, this one), [aether](https://amasat01.github.io/aether/) (device-neutral math and code text),
[eagle](https://amasat01.github.io/eagle/) (the C++ run layer), [aerie](https://amasat01.github.io/aerie/) (the backend
libraries and their Python binding) and [hawk](https://amasat01.github.io/hawk/) (the Python front end). Each word is explained
in full on one page; the line here is the short form and a link.

```{glossary}
kind
  A sort of node of the IR: its operands, parameters, type rule and construction checks. Kinds are rows of `rs/core/data/core.json`. See [Concepts](concepts.md).

node
  One value of a program in a context: a kind with its operands. Equal nodes are merged in the canonical form.

context
  The arena that nodes are made in. Every make call appends one record and returns a handle. A context is not shared between threads.

contract
  The number that states which version of the IR a manifest, a dump or a library was written for. A build reads only its own and refuses any other.

canonical form
  The walk of the nodes a program's sinks reach, with equal nodes merged and argument slots ordered. See [Concepts](concepts.md).

digest
  The SHA-256 of the canonical form, as 64 hexadecimal characters; the name of a program.

sample
  One independent item of data that a program runs on, for example one orbit. The IR has no loop over samples of its own; a backend decides how samples are run.

lane
  An execution slot of a backend: one thread of a block, one position of a vector, one member of a team. How many samples a launch holds does not change how many lanes there are.

wing
  A named extension of the IR: a manifest that declares kinds of its own, and a crate of analyses over them. This repository has two, `base` and `simt`. See [Concepts](concepts.md).

dialect
  A group of kinds declared from one manifest into a context. A wing declares one; a backend may declare one too. See [Concepts](concepts.md).

feather
  A named property of a kind, for example "this dispatch evaluates every branch". The list is closed. An analysis asks a node for a feather and never asks which kind it is. See [Concepts](concepts.md).

door
  The C interface a compiled library exports and nothing else: plain functions with a status result, no types of a language, so a library written in any language can be called. The IR and the wings each have one, in `rs/ir/include` and `rs/wings/include`; a backend library has its own, `contract/aerie.h` of the backend repository.

facts
  The data documents a backend library holds about itself and its target, as JSON files read by the library, never by the front end. The IR's own shared facts are `consts` rows of `core.json`, read in Rust through the module `facts` of `rcore`.

manifest
  A JSON document that declares things by name. A wing's manifest declares kinds. A backend's manifest names the backend, its version and its targets. Each states the contract it was written for.

backend
  A compiled library that lowers and builds programs for one kind of target. What a user types says "backend". Backends live in the backend repository.

AERIE
  The architecture word for the backend repository and its door: the libraries, the Python binding that loads them, and the conformance kit that checks them.
```
