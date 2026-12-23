# Changelog

This file summarizes what changed in raptor release over release, grouped by
the work that produced each change rather than a raw commit list. Consult it
when upgrading between versions, or when you are trying to work out when a
particular contract or capability first landed. raptor is the RAPTOR
family's dependency-free protocol spine — the manifest schema, the
engine/launcher/provider contracts, and the interop certification matrix
that eagle, hawk, and other downstream packages each register their own rows
against — so most entries here are about a *contract* changing, not a
runtime feature; the "why" is usually more informative than the diff itself,
and is where this file tries to spend its words.

Releases after 0.3.4 are on [GitHub](https://github.com/amasat01/raptor/releases): the notes are the pull request body.

## 0.8.0 (unreleased)

This section covers what changes from 0.7.5. raptor stops being a Python package: it is the IR of the family as a Rust library with C headers, and hawk reaches it only through a backend library.

### Breaking

- **`import raptor` is gone and nothing of raptor goes to PyPI.** There is no wheel; the tag is the release. The kinds, their construction checks and their rules are data (`rs/core/data/core.json`), read by Rust (`rcore`, `raptor_ir`, `raptor_wings`, `raptor_support`) and exposed to the libraries that consume it through C headers.
- **One `Update` element replaces the two write classes** of a stored program, with a migration of stored documents and one written-plane role. A per-sample input of any value rank has one read role, `plane_in`. Stored documents are migrated to the new forms.
- **The sidecar vocabularies and the manifest constants a front end read from the package are manifest data.** The schema vocabularies, dtypes, access ranks and the body key width are `consts` rows of `core.json`; a front end reads them from there.
- **A per-sample input is called a sample everywhere it is meant; a lane is only a hardware or launch position.** The IR contract is 3: an update and a group sum take the order `sample` (was `lane`), a function the scope `sample` (was `lane`), and a dump of contract 2 is refused by its header. The wing records say `per_sample` and `sample_fanin` for a product's extent, `{"kind": "samples"}` for the ordinary stage's space and `size` for a team plane's slice (a script reading `team_planes.<name>.per_lane` from `describe()` gets a `KeyError`); a team launch's grid stays `{"kind": "lanes"}`. The C symbol `rw_lanes_key_run_in_kernel` is `rw_key_run_in_kernel`.
- **The sidecar schema is the unit description schema v2, `docs/schemas/description-v2.schema.json`:** a team plane states `size` (was `per_lane`), and a document that states `schema_version`, a 0.7 sidecar, fails it.

### Removed

- The Python package: the binding, the Python tests, the packaging files, the `publish.yml` workflow and the wheel portability check. The gate is Rust and a freshness check of the generated files (`make gate-rs`, `make gate-fresh`).
- The raw block (a node holding source text), the `Primitive` record with its template check, the unused protocol classes, and the dispatch strategy vocabulary of the core (no `Dispatch.policy`, `SWITCH_RENDERED` or `DISPATCH_POLICIES`): the core carries no strategy word.
- The box and tile candidates of the lane facts, and the finished-count and fused-steps planes of the core: the door declares them.

### Added

- **The wings**, the declared vocabulary a backend states its support in: the lowering of ordered accumulates, the expansion of block-sum writes, the slice of a wide kernel across the lanes of a warp, the team stages of linear algebra, the composition of a chain of kernels with the place it is cut, and the least-squares lowering.
- **Branch costs of a dispatch group:** counts, critical paths, stores and selector reads of each branch, answered by the library.
- **Typed reads and constructors through the C door:** a node built over other operands, the parameter form and the typed op, each with replay proofs and refusal cases; a unit's corpus walk records the option set it was built under.
- A value is one per run when every leaf below it is a constant, a run-wide leaf or a whole-run reduction, and the library answers it.

### Fixed

- **The canonical walk keeps what builds different code apart.** An effect (a store, an accumulate, a sample sum, a tape write, a finish, a barrier, a group) is never merged with an equal one: two equal accumulates are two writes. An `Update` written with the `plain` summation and one with the automatic summation have two digests, and a leaf's `sorted`, `quantity`, `wire_index` and `axes` are part of its entry when they differ from the default. The digests of a graph that holds none of these do not move; the pinned digests of the kinds that hold a scratch plane, and of the plain accumulate, moved.
- **A sum over every sample stored to a cell carries its contract.** `SampleSum` has a `contract` slot (default `auto`, left out of the identity when `auto`), set by the cell sinks of a reduction as the keyed form already did.

## 0.7.5 (2026-11-10)

This section covers what changes from 0.7.3. The manifest schema and the certification rows are unchanged; one sidecar spelling changes.

### Changed

- **The sidecar `scalar_type` `softdouble` is now `banded`.** `raptor.schema.SCALAR_TYPES` is `("float64", "float32", "banded")`, and `np_dtype("banded")` is `float64` (user arrays stay float64; the values match float64 within the per-op ULP bound aether states, not bit for bit). Migration: nothing in the family produced `softdouble`; if you wrote a sidecar by hand, write `banded`.
- A release takes its version from the top heading of `CHANGELOG.md`; the release label is only checked against it, and a new release-gate workflow checks the label, the diff, the PR body and the heading together. `tools/next_version.py` with no arguments prints the heading's version, and nothing for `## Unreleased`.
- CI skips memo steps whose real inputs did not change, caches pips, and the sdist-install job no longer asks for a pip cache it has no checkout for.

### Added

- **The `Update` element admits `min`, `max`, `and`, `xor`, `exchange` and `compare_exchange`**, a store under `conflict = any`, and a returned old value for `exchange`, `compare_exchange` and `add`. A `compare_exchange` takes its expected value as the operand after the new one. Typing refuses by name an and, or or xor on a plane that is not an integer, a min or max on a type without an order, a returned old value on any other operation, a conflict rule on a non-store, and a compare-exchange whose expected value has another type. A plane written by min, max, and, xor or an exchange is not zeroed before the run: the caller's value is part of the result. The door answers the zeroing rule for a sink node (`rx_zeroes_plane`), so the writers no longer restate it.
- **A `Group` scope, a `Barrier`, `GroupRank`, `GroupSize`, `GroupReduce`, `GroupScan` and a `Scratch` plane.** A group is a set of lanes chosen by `count`, by named lane `axes` or by a per-lane `key`; its body is an ordered list of sinks, and a barrier or a group-wide reduce or scan ends a phase. A reduce is evaluated at the phase its operand is ready in, so independent reductions share a phase; the door states the phase of each body sink (`phases`, `phase_count`). A scratch is a plane local to its group with one axis `rank`, read by `At` and written by an `Update` of role `scratch` and op `store`. Typing refuses by name a neighbour read of a scratch in the phase that writes it (put a barrier between), a group element or a scratch outside a group, a group inside a group or a loop, a barrier, reduce or scan inside a loop, a bad membership or scratch size, and a store into another group's scratch. A body commits ordinary per-lane outputs (an `Assign`, a plain sink on `mutable`, `out` or `plane_out`) like any kernel; a `SampleSum`, a `Finish` and a `TapeWrite` are refused in a body, as they belong to the whole launch or to a loop. A `Scratch` answers structural keys as the leaf it is. `canonical` walks a group as a root, binds the planes its body reads and writes, keeps scratch out of the slots, and keys the digest on the membership, the scratch and the body. The role lists `LEAF_ROLES`, `LEAF_KINDS`, `SINK_ROLES` and `AT_ROLES` now name `scratch`, so the refusals that print them list it; `Update` takes a `role` of `plane_out` (the default, unchanged) or `scratch`.
- **A `Function` and a `Call`, with a function table.** A function has a name, parameters (`Param` nodes, each a name, a value type and an access), one result type and a scope, `lane` or `group`. Its body is traced (a sub-graph whose only leaves are the parameters) or native (a map from a target name to a text the IR carries unread), and it may hold a forward rule and one reverse rule per read, which are functions of the same table (reverse rule i gives the gradient of read i). The function table of a document is its `Function` nodes; `digest`, a computed field, names a function by everything it holds. A `Call` takes the arguments in parameter order, names its function by name and digest and has the function's result type. Typing refuses by name a wrong argument count or type, an unknown function or digest, a function that reaches itself through its calls, a group function reached outside a group, a traced body that reads a plane or holds an update, a group element or a sample reduction, a native function with no text, a rule that does not fit, a number of reverse rules other than the number of reads and a name declared twice with different bodies. The stored form carries the functions a call names; the pseudo-code renders a function and a call.
- The install page has a Best practices section: pin every family package at one release, and check what is installed.

## 0.7.3 (2026-11-05)

This section covers what changes from 0.7.2. The schema and the certification rows are unchanged; the changes are in how the family is checked and which platforms it supports.

### Added

**One public-name check for the whole family.** `raptor.conformance.public_names` checks starred `__all__` lists, each package's doors and a `--base` comparison against an earlier release, in one tool that raptor, aether, eagle and hawk all run. The portability check now expects 81 passes, the four new rows included.

**`make gate`, `make gate-gpu`, `make gate-all`.** The checks CI runs are now make targets built from the declared dependencies, so a red CI run reproduces locally with the same command.

### Changed

- CPython 3.13t is dropped. The free-threading rows, the docs and the watched wheel tags name 3.14t and 3.15t.
- CI runs on `ubuntu-24.04`, not the rolling `ubuntu-latest`, and test jobs that already passed on the same inputs are skipped until the weekly full run.
- A fresh eagle build in the GPU leg starts from empty trees, so an earlier run's wheel never joins the install.
- The `neural_block` pattern is now `graph_block`, and the `NEURAL_*` field constants are `BLOCK_*`. Schema version stays 1; the old pattern name is refused by name. The table at the end lists the names.

### Removed

| Gone | Use instead |
|---|---|
| `validate_neural_block_descriptor`, `NEURAL_BLOCK_PATTERN`, `NEURAL_REQUIRED_FIELDS`, `NEURAL_EXEC_REF_FIELDS`, `NEURAL_FORBIDDEN_FIELDS`, `NEURAL_TOP_LEVEL_KEY_ORDER` (`raptor.schema.blocks`) | `validate_block_descriptor`, `GRAPH_BLOCK_PATTERN`, `BLOCK_REQUIRED_FIELDS`, `BLOCK_EXEC_REF_FIELDS`, `BLOCK_FORBIDDEN_FIELDS`, `BLOCK_TOP_LEVEL_KEY_ORDER` |
| the pattern value `"neural_block"`; `goldens/row01_neural_block_golden.sidecar.json` | `"graph_block"` (a manifest or sidecar that says `neural_block` is refused by name); `goldens/row01_graph_block_golden.sidecar.json` |

## 0.7.2 (2026-10-29)

**The sidecar schema checks the 0.7.2 hawk fields.** `docs/schemas/sidecar-v1.schema.json` and `validate_manifest` now accept and check `launch.index_set` (`{width: 32 | 64}`, or the prefix form with its `count` plane), `launch.local_bytes`, `local_source` (`ptxas` or `ptx`) and `local_limit` (they come together), `launch.box`, `stages[k].team`, `team_planes`, the keyed record's `payload` and `index_planes` (the input planes declared `Index`). `check_launch_fields` and `check_team_fields` in `raptor.schema.manifest` do the same without `jsonschema`, and unknown keys inside these records are refused. Five new goldens built by hawk (team LU, team Gram, ordered scatter, prefix and 64-bit index sets) are checked against both.

## 0.7.0

**Lane space in the sidecar.** `launch.lane_space = {axes: [{label, extent}], group}` describes the shape of the flat sample axis: row-major, last axis fastest, only the first extent may be null (known at run time), `group` the compaction unit (a lane count, at least 1). Unknown keys inside it are refused. `raptor.schema.manifest.check_lane_space` checks the same shape without `jsonschema`, and a new test validates every golden sidecar and the refusals against the JSON schema with `jsonschema` 4 or newer. No `schema_version` bump.

**Sidecar schema matches what hawk writes.** `docs/schemas/sidecar-v1.schema.json` (same file name) now accepts `schema_version` 1 to 3 with the matching `aether_abi` tag, requires the execution axis from v2 and refuses it on v1, names the three wide/accumulate roles, accepts the `scalar`, `int32` and `uint32` mutable dtypes and `{name, dtype}` params, and types the keys a hawk sidecar carries (`arg_dtypes`, `arg_shapes`, `arg_widths`, `dispatch`, `quantities`, `plane_axes`, `sorted_inputs`, `digest`, ...). Two sidecars built by hawk (`goldens/hawk_flat.sidecar.json`, `goldens/hawk_grid.sidecar.json`) are checked against both the schema and `validate_manifest`.

**`launch.block` wording.** It is the exact number of threads per block the artifact was emitted for, an integer of at least 1, and a loader launches with it verbatim. `shmem_bytes` and `grid` stay reserved.

**Glossary.** The vocabulary the family shares now includes language, dialect, Writer, Wrapper, target, translation, entry kind, format, numerics contract, lane, lane space, fastest axis and group.

## 0.3.4 (2026-10-22)

**Host library format.** A manifest entry may name `"format": "host"` (a host shared library, a CPU plugin) beside `ptx`, `cubin` and `fatbin`; the schema, its JSON schemas and the vocabulary eagle mirrors all carry it.

**Eight new rows.** Gradients through an eagle kernel are certified: `JX-GRAD-TRANSFORMS`, `T-GRAD-AUTOGRAD`, `T-GRAD-FUNC` and `WP-GRAD-TAPE`, each against the same law in the framework alone. NumPy and CuPy hand-over get rows too: `NP-HOST-ALIAS`, `NP-IN-CPU-COPY`, `CP-IN-ALIAS` and `CP-OUT-ALIAS`. The catalogue is 51 rows.

**Upstream watch.** `tools/upstream.json` in the hawk repository records, for each framework the interop matrix certifies and each build tool (numpy, cupy, torch, jax, warp, cuda-bindings, nanobind, cibuildwheel, CPython), the tested floor and latest, the wheel tags we need, the mechanisms we rely on and the changelog. A weekly job reads PyPI, compares, and keeps one issue current; it never publishes and is not a required check.

## 0.3.3 (2026-10-20)

**Schema v3.** `MAX_SCHEMA_VERSION` is 3. v3 is v2 with `cells` replacing `sample_sums` in the sidecar (the record of reductions over samples, `{name: {op, columns}}`); the manifest shape and the ABI tag are v2's. v1 and v2 still load; v4 and newer are refused.

**The free-threading canary adapts to the machine.** `measure_loss` starts with the given shape; while the lost-update fraction is below the floor, each further attempt doubles the iterations and raises the threads to the cores the process may use (`usable_cores()`), within a time cap. The floor is never lowered, and the result reports the final shape and the number of attempts.

## 0.3.2 (2026-10-17)

**The demos moved to the packages they show.** The hybrid orbit and autodiff-against-torch examples now live in hawk; early termination and zero-copy interop live in eagle, each with its notebook, tests and benchmark card. raptor keeps only the contracts, so the `demo` extra is gone and `dependencies` stays empty.

**Four JAX FFI rows.** `JX-FFI-CPU-ALIAS`, `JX-OUT-XLA-OWNED`, `JX-JIT-INVARIANCE` and `STREAM-JAX-FFI-ORDER` certify eagle's JAX bridge: it reads XLA's buffers in place, returns XLA-owned outputs that are zero where the kernel writes nothing, gives the same answer eager, jitted, vmapped and scanned, and rides XLA's stream with no host wait. The matrix has 32 rows.

**Ten rows for framework code inside an eagle graph.** `INJ-TIER-NAMED`, `STREAM-INJECT-STREAM-ORDER`, `STREAM-INJECT-HOST-ORDER`, `T-CHILD-OWNED`, `INJ-LOOP-HOOK`, `INJ-VJP-CHAIN`, `INJ-TABLE-LIVE`, `STREAM-JAX-INJECT-ORDER`, `JX-INJECT-HOST` and `JX-LOOP-INVARIANCE` certify how eagle runs the reader's own torch or JAX code between, inside and around its launches: the tier is named, the stream fences hold, a framework graph stays alive, a per-step hook keeps the loop's answer, gradients pass through the reader's model and weights are read live. `JX-OUT-XLA-OWNED` now says that carried-state planes alias their operand. The matrix has 42 rows.

**`INJ-RUN-VJP`.** Gradients through a recorded stepping loop whose step runs the reader's model before the kernel, through the reader's vjp, match pure torch autograd. The matrix has 43 rows.

**A row now has legs, and the gate checks that its tests ran.** `RowDecl.legs` names the platforms a row must pass on (`cpu`, `cuda`; both by default), and `register_row(row_id, leg=...)` says which one a test covers. `assert_rows_complete(owner, ran=True)`, now the default, counts a row only if its test ran and passed on every declared leg, as recorded by the new `raptor.conformance.pytest_rows` plugin. Before, a row counted as soon as its module was imported, so a run that deselected or skipped every row still passed. Load the plugin from `conftest.py` and mark the gate test `rows_gate`; `ran=False` keeps the old import-time check. The portability check now pins 71 passes and 29 `repo_local` tests.

## 0.3.1 (2026-10-16)

**JAX is certified.** Five rows cover JAX arrays in the interop matrix: `JX-IN-CUDA-ALIAS`, `JX-IN-WRITE-REFUSED`, `JX-OUT-CUDA-ALIAS`, `JX-IN-CPU-COPY` and `STREAM-JAX-PRODUCER-ORDER`. JAX moves from the roadmap to the certified list in the docs, and eagle registers against the rows.

**SPDX licence metadata.** `pyproject.toml` declares `license = "Apache-2.0"` and `license-files`, the form current packaging tools expect.

**docs-fresh tells its failures apart.** `tools/docs_fresh.sh` exits with a different code for stale docs, a missing card and a missing tool, so a CI log says which one went wrong. Tests that need eagle are marked `cross_repo`, and the wheel leg of the docs-fresh tests runs without skips.

**Portability check.** Test markers are registered for the out-of-repo copy of the suite, and the check pins its pass count at 59.

**Docs.** The pages are regrouped into shorter sections, with a family glossary. The Colab and Kaggle setup cell installs the CUDA 12 or 13 extras, can test a release candidate and upgrades the family's own packages. Pages actions moved to the Node 24 releases.

## 0.3.0 (2026-10-09)

**Free-threaded CPython support, and the harness that certifies it
(2026-10-09).** The family now states one threading contract (README
"Threading", `docs/threading.md`) and raptor hosts the harness every package
tests it with: `raptor.conformance.freethreading` offers
`require_free_threaded()`, `hammer()`, `assert_gil_free()` and a planted-race
canary that turns a run which cannot expose a known race into a red, vacuous
result instead of a green one. The gate refuses to run under `-X gil=...` or
`PYTHON_GIL`, because forcing the GIL state hides a missing declaration. raptor
itself is pure Python and needs no declaration. Additive; the harness is
standard library only and `dependencies` stays empty.

## 0.2.0 (first public release)

raptor is the RAPTOR family's protocol spine: the manifest schema, the
engine/launcher/provider contracts, and the interop certification matrix
other packages register against.

**Documentation, NVIDIA Warp certification, and contribution terms
(2026-10-01).** Added the documentation site: tutorials, examples, the
interoperability reference, and the full Python API. Certified NVIDIA
Warp in the interop certification matrix (23 rows). Contributions are
welcome under Apache-2.0 with a DCO sign-off, matching the rest of the family.

**Licence and worked example (2026-09-23).** Licensed under Apache-2.0.
`examples/two_body_hybrid.py` added: a hand-written two-body
kernel with a torch-trained drag correction, traced by hawk and run by eagle
as one replayed CUDA graph, with the manifest validated by this package's
schema. The `demo` extra lists what the example needs beyond raptor itself.

**Packaging and CI finalization (2026-07-31).** The distribution name
changed to `raptor-core`; the import name stays `raptor`. This followed a
PyPI namespace check that found `raptor` already taken by an unrelated
package, resolved by prefixing the family's *distribution* names only,
leaving every `import` statement in downstream code unchanged. See the
`raptor-` naming comment at the top of `pyproject.toml` for the exact
reasoning.

**Packaging infrastructure (2026-07-30).** Version drift between
`pyproject.toml` and the installed package now fails loudly instead of
silently shipping a stale number, `py.typed` was added so type checkers pick
up raptor's stubs, and the wheel/sdist build was extended with a round-trip
check (build an sdist, build a wheel from that sdist, confirm the two
wheels match) so a packaging regression cannot slip through unnoticed.

**JVP full compatibility (2026-07-29).** Forward-mode automatic
differentiation (JVP — propagating a tangent direction through a
computation, the counterpart to the reverse-mode VJP everything before this
point supported) reached parity with the reverse-mode path across every
surface raptor's certification matrix tracks. This closed the last open
exception in the family's design record.

**Compatibility for a new downstream package, torch interop (2026-07-28).**
Extended the manifest/interop contracts to accommodate a new downstream
runtime package and its torch-tensor interop path, ahead of that
package's own first release.

**Downstream compatibility and completed untangling (2026-07-23).** raptor
itself was extracted in this window as the dependency-free foundation the
rest of the family declares against, splitting apart what had previously
been entangled directly between two of the other repos.

**Initial commit (2026-07-23).** raptor's first commit: the manifest schema,
the engine/launcher/provider contracts, and the row declarations every other
family repo's certification tests register against.
