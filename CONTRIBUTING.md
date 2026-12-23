# Contributing

The manifesto behind [How we build](https://amasat01.github.io/raptor/content/principles.html):

<!-- manifesto:begin -->
Bloat is future technical debt.<br>
Excessive abstraction hides reality.<br>
Focus and clear boundaries promote flexibility and seamless integration.<br>
Efficiency safeguards portability and scale.<br>
Performance unlocks capabilities.<br>
Rigor earns trust.<br>
Simplicity enables discovery.
<!-- manifesto:end -->

Read [How we build](https://amasat01.github.io/raptor/content/principles.html) first: the twelve rules every pull request in the
family is read against, plus the style, release and license terms.

**This repo:** the IR declaration (`rs/core/data/core.json`), the Rust crates that read it, and the C headers a backend library
consumes. Every other repo declares raptor; raptor declares nothing.

## Build and run the gate

```bash
sh ci/gate_rs.sh        # fmt, clippy, tests, headers, exports, globals, no-python, hardware, words
```

`ci/gate_rs.sh LEG...` runs single legs. `sh ci/tools_test.sh` checks the maintainer tools (needs PyYAML).

Docs (`cd docs`; install `pip install -r requirements.txt`, or `pip install ./site` from a checkout of the landing site for the shared `raptor-docs` tooling):

```bash
make strict     # zero warnings
make linkcheck
```

## Where things live

- `rs/core/`: `rcore`, with the data file `data/core.json` and its tests in `tests/` (frozen oracle data in `tests/data/`).
- `rs/ir/`, `rs/wings/`, `rs/support/`: the other crates; their C headers are in `include/`.
- `docs/content/devguide/plugin_schema*`: the plugin schema pages; `docs/schemas/`: the JSON Schema files; `docs/content/core-json-languages.md`: the manifest format.

## What a PR here must show

- No Python package: nothing in the repository installs or imports as a Python module (the `nopython` leg of the gate).
- A fact used by several crates is a `consts` row, not a second literal.
- A change to a contract changes its test and its page in the same pull request.
- The family checklist from [How we build](https://amasat01.github.io/raptor/content/principles.html), nothing more.

## Release

Every pull request to main carries one label: `release:patch`, `release:minor`, `release:major`, `release:rc`, or `release:none` for a docs-only change. The version is the latest `vX.Y.Z` git tag plus that label; nothing in the tree holds it. The pull request body is the release note. The whole flow is in [RELEASING.md](https://github.com/amasat01/raptor/blob/main/RELEASING.md).
