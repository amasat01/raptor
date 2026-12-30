# raptor

raptor is the IR repository of a family of five: the IR declaration (`rs/core/data/core.json`), the Rust crates that read it, and the
C headers a backend library consumes. Every sibling declares against raptor; raptor declares nothing. The siblings are aether
(device-neutral C++ expression library), eagle (execution layer), aerie (compiled backend libraries and their Python binding) and
hawk (the Python front end, the only Python package). raptor holds no Python package.

## Layout

- `rs/core/`: crate `rcore`; the data file `data/core.json`, tests in `tests/` (frozen data in `tests/data/`), generated integer header in `include/`.
- `rs/ir/`, `rs/wings/`: C-facing crates; their headers are in `include/`.
- `rs/support/`, `rs/codec/`, `rs/door/`: the other crates of the Cargo workspace.
- `ci/`: `gate_rs.sh` (the Rust legs), `tools_test.sh`, `rs_words_allowed.txt`.
- `tools/`: maintainer scripts (manifesto check, release gate, version).
- `docs/`: Sphinx pages, `docs/schemas/` the JSON Schema files, `docs/_tools/` the page generators.

## Build and test

Needs `cargo`, `clang` and `nm` on PATH; no network.

- `sh ci/gate_rs.sh` runs every leg: fmt, clippy, test, headers, exports, corelink, globals, nopython, hardware, words.
- `sh ci/gate_rs.sh <leg> ...` runs the legs named. A leg is red when it examined nothing.
- `make gate` runs `gate-manifesto`, `gate-rs` and `gate-fresh`. `gate-fresh` needs `SITE_SRC` (a checkout of the landing site) and `EAGLE_SRC` (a checkout of eagle).
- `sh ci/tools_test.sh` tests the maintainer tools; it needs PyYAML.
- Docs: `cd docs && pip install -r requirements.txt && make strict` (zero warnings), `make linkcheck`.

## Code standards

- rustfmt: `edition = "2021"`, `max_width = 100` (`rustfmt.toml`). Check: `cargo fmt --all --check` or `sh ci/gate_rs.sh fmt`.
- clippy with `-D warnings` on the seven crates; `too-many-lines-threshold = 100` (`clippy.toml`). Check: `sh ci/gate_rs.sh clippy`.
- No Python package: nothing here installs or imports as a Python module (leg `nopython`).
- No global state (leg `globals`); no hardware names in code or comments beyond the list in `ci/rs_words_allowed.txt` (legs `hardware`, `words`; the list only shrinks).
- A fact used by several crates is one `consts` row, not a second literal. A change to a contract changes its test and its page in the same commit.

## Commits

One plain line that states what is true after the change. No trailers, no ticket ids. Every pull request to main carries one
label: `release:patch`, `release:minor`, `release:major`, `release:rc` or `release:none` (docs only); the pull request body is the release note.

## Reference of public names

`make -C docs index` writes `docs/_build/html/reference.jsonl` (one JSON object per line: name, kind, sig, summary, text, file, line)
for the C headers the C headers page lists; the tool is `docs/_tools/gen_c_headers_page.py --index <file>`. It is built, never committed.
For hawk users, `python -m hawk guide` prints the usage guide of the whole stack.

## Never

- Do not edit `rs/core/include/raptor_integers.h` by hand: it is generated from the integer table of the contract.
- Do not add a name to `ci/rs_words_allowed.txt`; the list shrinks only.
- Do not add a Python package, a global, or a second copy of a constant.
- Do not change `CONTRIBUTING.md`'s manifesto block alone: `make gate-manifesto` requires it to equal `docs/content/principles.md`.
