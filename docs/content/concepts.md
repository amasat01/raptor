# Concepts

A short map of why raptor is shaped the way it is. Unfamiliar words (manifest, sidecar, kernel and so on) are explained in the [glossary](/content/glossary).

## One declaration, several readers

The IR is declared once, as data (`rs/core/data/core.json`): the kinds of node, their construction checks, their rules and the
vocabularies they use. The dependency-free crate `rcore` reads it and provides canonical form, digest and manifest validation. The digest does not cover labels: the name of a loop's carried value or index (a `labels` list on its kind) names it in text only. Nor does it depend on whether a loop captures one value used twice or two equal values. The
crates `raptor_ir`, `raptor_wings` and `raptor_support` build the IR, the declared vocabulary and the shared checks on top, and C
headers expose them. A backend library depends on those crates by path and exports the C entry points; a front end reaches the IR
through that library only.

## Schema versions are a transition bridge, not a replacement

`schema_version` 1 and 2 both load today (3 is the highest this era writes). A v1 manifest is legacy: whole-view, single-device,
exactly the behavior that predates the execution axis. A v2 manifest adds three flat top-level keys (`exec_targets`,
`exec_access`, `exec_op`) that declare which execution structures may run a body and how it touches sample-local versus
cross-sample data. Absence of a required v2 key is a load refused, never a guessed default; the exact rules are in the
[execution axis](/content/devguide/plugin_schema/execution_axis) page.

## For contributors

Each contract has a test that fails when the contract moves without its description.

| Contract | What pins it |
|---|---|
| Manifest shape and execution axis | `rs/core/tests/manifest.rs` enumerates the valid and invalid execution-axis cases |
| Sidecars | `rs/core/tests/sidecars.rs` validates every golden sidecar and a table of refused edits |
| Canonical key text | `rs/core/tests/keytext.rs` against recorded reference output |
| No hardware names | the `hardware` leg of `ci/gate_rs.sh` |

A change to a contract changes the test and the page in the same pull request.

## Where to read next

- [Plugin schema](/content/devguide/plugin_schema) is the file-format reference.
- [Glossary](/content/glossary) explains the family's shared words.
