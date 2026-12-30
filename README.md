# raptor

raptor is the IR of the family: the node kinds of a numerical program, the rules that type, check and differentiate them, and the
canonical form and digest that identify a program. The kinds, their construction checks and their rules are data
(`rs/core/data/core.json`); the code that reads that data is Rust, with C headers for the libraries that consume it. The
repository ships no Python package.

<p align="center">
  <a href="https://amasat01.github.io/"><b>The RAPTOR family</b></a><br>
  <a href="https://amasat01.github.io/hawk/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_hawk_raptor_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_hawk_raptor_light.svg" alt="hawk" width="430"></picture></a>
  <a href="https://amasat01.github.io/aerie/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_aerie_raptor_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_aerie_raptor_light.svg" alt="aerie" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/eagle/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_eagle_raptor_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_eagle_raptor_light.svg" alt="eagle" width="430"></picture></a>
  <a href="https://amasat01.github.io/aether/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_aether_raptor_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_aether_raptor_light.svg" alt="aether" width="430"></picture></a><br>
  <a href="https://amasat01.github.io/raptor/"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_raptor_raptor_dark.svg"><img src="https://raw.githubusercontent.com/amasat01/raptor/main/docs/_static/ecosystem/ecosystem_card_raptor_raptor_light.svg" alt="raptor" width="430"></picture></a>
</p>

## Layout

- `rs/core/` the dependency-free crate `rcore`: canonical form (key text), digest, manifest shape validation, and the specs generated
  from `core.json` by `build.rs`. Its data file is `rs/core/data/core.json`.
- `rs/codec/` a JSON reader and SHA-256, nothing in it specific to the IR.
- `rs/ir/` the crate `raptor_ir` and its C headers (`rs/ir/include`): the IR as a library.
- `rs/wings/` the crate `raptor_wings` and its C headers (`rs/wings/include`): the analyses a backend asks about a lowered walk.
- `rs/door/` the crate `raptor_door`: the C door as Rust sees it, declarations generated from the headers.
- `rs/support/` the crate `raptor_support`: test tooling (text forms of nodes, a pseudo-code printer); the shipped libraries export none of it.
- `docs/` the site, with the manifest format in `docs/content/core-json-languages.md`. `tools/` the maintainer's tools. `ci/` the gate legs.

## How a backend library consumes it

A backend library is a Rust crate with a path dependency on `rs/ir`, `rs/wings` and `rs/core`, and it exports the C entry points
declared in the headers. A front end (hawk) reaches the IR only through the backend's compiled library; there is no Python import of
this repository.

## Build, test, gate

    make gate-rs          # sh ci/gate_rs.sh: fmt, clippy, test, headers, exports, corelink, globals, nopython, hardware, words
    make gate-manifesto   # this repository's CONTRIBUTING.md carries the manifesto block of docs/content/principles.md
    make gate-fresh SITE_SRC=<amasat01.github.io checkout> EAGLE_SRC=<eagle checkout>   # the documented numbers and the capability map are current

`ci/gate_rs.sh LEG...` runs single legs.

## Change one thing

A fact that several crates use (a vocabulary, a version, a width) is a `consts` row of `core.json` named `group.NAME`; Rust reads it
through the module `facts` of `rcore`. To add an attribute to a kind, edit its row in `core.json`.

## The four small languages of the manifest

- kinds: a row declares a kind, its slots, parameters, dedup items and constructor steps.
- checks: `["check", expr, message]` refuses with the rendered text when the expression is true; `["let", name, expr]` binds;
  `["node", type_expr, operands_expr]` runs the base rules of every node. Named reusable checks live under `checks`.
- rules: programs that differentiate a kind, such as `"mul": [["a", ["mul", "g", "b"]], ["b", ["mul", "g", "a"]]]`.
- consts: vocabularies the checks test membership in, and facts shared by the crates.

`docs/content/core-json-languages.md` has the full grammar.

## Rules

No hardware name and no machine number in `rs/core`, `rs/ir`, `rs/support` (the `hardware` leg of the gate).
