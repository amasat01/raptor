# Contributing and releasing

This page is for someone changing raptor. Read [How we build](principles.md) first: it holds the rules every pull request in
the family is read against.

## What a pull request here must show

- No Python package. Nothing in the repository installs or imports as a Python module. The `nopython` leg of the gate checks
  the dependency tree.
- A fact that several crates use is a `consts` row in `rs/core/data/core.json`, named `group.NAME`, not a second literal.
- No hardware name and no machine number in `rs/core`, `rs/ir` or `rs/support`. The `hardware` leg checks it.
- A change to a contract changes its test and its page in the same pull request.

## Build and run the gate

You need a Rust toolchain, a C compiler (`clang`) and `nm`.

```bash
make gate
```

`make gate` runs three gates: `gate-manifesto`, `gate-rs` and `gate-fresh`. Each is also a target of its own.

### gate-rs

`make gate-rs` runs `sh ci/gate_rs.sh`. Each leg prints what it examined, and a leg that examined nothing is red. To run
one leg, or several, name them:

```bash
sh ci/gate_rs.sh headers exports
```

| leg | what it checks |
|---|---|
| `fmt` | `cargo fmt --check` over every Rust file |
| `clippy` | clippy with warnings as errors, on the seven packages |
| `test` | the tests of the seven packages |
| `headers` | every header compiles as C with warnings as errors |
| `exports` | every prototype in the headers has an exported symbol in the libraries, and every exported `rx_` or `rw_` symbol has a prototype |
| `corelink` | the core crate defines no C symbol, so two libraries can be linked into one program |
| `globals` | no global mutable state in the three source trees |
| `nopython` | no Python crate in the dependency tree |
| `hardware` | no hardware name in the core, the IR or the support crate |
| `words` | the words of the front end and of target code stay at or below the list in `ci/rs_words_allowed.txt`, which may only shrink |

Cargo runs with two jobs by default; set `GATE_JOBS` (or `JOBS` for the script) to change it.

### gate-manifesto

`make gate-manifesto` checks that the manifesto in `CONTRIBUTING.md` is the same text as on the principles page.

### gate-fresh

`make gate-fresh` checks that the documented numbers and the capability map match the committed cards. It needs two checkouts,
named on the command line: `SITE_SRC` is the landing site (`amasat01.github.io`) and `EAGLE_SRC` is eagle.

```bash
make gate-fresh SITE_SRC=../amasat01.github.io EAGLE_SRC=../eagle
```

`make gate` stops at this gate when they are missing, after the Rust legs have run.

## The documentation

The pages are in `docs/`. Two of them are generated and are never edited by hand, and a third has its excerpts filled in:

```bash
python docs/_tools/gen_core_json_page.py       # docs/content/core-json-languages.md, from rs/core/data/core.json
python docs/_tools/gen_c_headers_page.py       # docs/content/c-headers.md, from the C headers
python docs/_tools/gen_ir_text_page.py         # the excerpts of ir_as_text.md and of the tutorial and worked-example pages, from rs/ir/tests/data/reading
```

Add `--check` to any of them to see whether the committed page is current; it exits 1 when it is not. Change the data or a header,
run the script without `--check`, and commit the page with the change.

To build the site with warnings as errors:

```bash
make -C docs strict
```

The build needs the shared documentation tooling listed in `docs/requirements.txt`.

## Releasing

raptor ships as source. A release is an annotated tag on `main`; the backend repository builds from that tag.

Every release is one pull request to `main`:

1. Head `CHANGELOG.md` with `## X.Y.Z (date)`. `## Unreleased` is a development build.
2. Give the pull request exactly one label: `release:patch`, `release:minor`, `release:major`, `release:rc`, or an exact
   `release:X.Y.Z`. A change that touches only `docs/`, `LICENSE`, `NOTICE` or Markdown files takes `release:none` and has
   no release heading.
3. Write the pull request body. It becomes the notes of the release.
4. Wait for the checks. The release gate refuses a missing or doubled label, a heading that does not agree with the label, an
   empty body, and a version whose tag exists. The documentation site is built with warnings as errors, and the compiled
   gate runs.
5. Merge. The tag workflow creates the annotated tag `vX.Y.Z` on the merged commit and a GitHub release with the body as its
   notes. It first checks that the site built for this exact tree carries the heading's version. The documentation site is
   then deployed from that same build.

To see the version a heading or a label gives, run `python tools/next_version.py` or `python tools/next_version.py release:patch`.
The label is only a check: the version is the heading.
