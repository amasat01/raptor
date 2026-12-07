```{raw} html
<div class="raptor-hero">
  <img class="raptor-reveal dark-light" src="_static/brand/wide_family_raptor.svg" alt="RAPTOR">
</div>
```

# raptor

raptor is the IR of the family: the node kinds of a numerical program, the rules that type, check and differentiate them, and the
canonical form and digest that identify a program. It is declared as data and read by Rust crates with C headers, so a backend
library such as [eagle](https://github.com/amasat01/eagle)'s can build on it and a front end such as
[hawk](https://github.com/amasat01/hawk) reaches it through that library.

```{raw} html
:file: _static/ecosystem/ecosystem_cards_raptor.html
```

```{image} _static/capmap.svg
:alt: Which tool has a documented way to do each block of work, on the CPU and the GPU
:class: only-light
```

```{image} _static/capmap-dark.svg
:alt: ""
:class: only-dark
```

raptor has no benchmarks of its own. [The family comparison](https://amasat01.github.io/compare.html) shows eagle running hawk kernels that follow raptor's manifest, next to the other tools.

A kernel's manifest, as the plugin schema defines it:

```json
{
  "schema_version": 2,
  "pattern": "pure",
  "aether_abi": "aether-abi/2",
  "exec_targets": ["host", "device"],
  "exec_access": "sample_local",
  "plugins": [{"id": "two_body_step", "order": 0, "enabled": true, "artifact": "two_body_step.ptx",
               "sidecar": "two_body_step.json", "format": "ptx"}]
}
```

| key | meaning |
|---|---|
| `schema_version` | which rules this document follows |
| `pattern` | which kind of kernel this is; `pure` = no side effects |
| `aether_abi` | the binary-format tag paired with `schema_version` (e.g. `"aether-abi/2"` for v2) |
| `exec_targets` | host / device: where this kernel may run |
| `exec_access` | how it touches per-sample vs. cross-sample data |
| `plugins` | the compiled artifact(s) this manifest describes (`ptx` = NVIDIA's GPU assembly format) |

## Where raptor sits

```text
aether (numerics core) ---> eagle (execution) <--- raptor (shared contracts) ---> hawk (kernel authoring)
```

aether is the family's C++ numerics core (not covered on this page) that
eagle runs on; raptor depends on nothing in the family, and hawk and eagle
both declare it instead. hawk authors and compiles kernels; eagle launches,
captures and **marshals** them (marshals = converts an array into exactly
the layout a compiled call expects). Downstream packages wire kernels into
trainable programs. Each works alone; a companion adds speed, derivatives or a
deployment route (hawk's kernels and manifest loading need eagle to run).

::::{grid} 2
:gutter: 3

:::{grid-item-card} {octicon}`book` Plugin schema
:link: content/devguide/plugin_schema
:link-type: doc
The manifest and sidecar file formats, with the machine-readable JSON Schema files.
:::

:::{grid-item-card} {octicon}`light-bulb` Concepts
:link: content/concepts
:link-type: doc
One declaration, several readers; what pins each contract.
:::
::::

```{toctree}
:caption: Explanation
:maxdepth: 1
:hidden:

content/explanation
```

```{toctree}
:caption: Reference
:maxdepth: 1
:hidden:

content/devguide/plugin_schema
MANIFEST
content/glossary
```

```{toctree}
:caption: Contributing
:maxdepth: 1
:hidden:

content/principles
content/contributing
```
