# Releasing

raptor ships as source. A release is an annotated tag `vX.Y.Z` on `main`; the backend repository builds from that tag. The
repository publishes no package and no wheel.

## What a release is

The version is the top heading of `CHANGELOG.md` (`## X.Y.Z (date)`; `## Unreleased` is a development build). Every pull
request to `main` carries exactly one label, which only has to agree with the heading:

- `release:patch`, `release:minor`, `release:major`: the heading is the next version from the latest tag. On a release candidate, `patch` is the candidate's own release.
- `release:rc`: the heading is the next release candidate (`X.Y.ZrcN`).
- `release:none`: docs only (`docs/`, any `*.md`, `LICENSE`, `NOTICE`), no release heading; nothing is released. Any other diff needs a bump label, and a docs-only diff needs `none`.

The `release-gate` workflow (the only one that reacts to labels) refuses a missing or inconsistent label or heading, an empty pull request body and a version whose tag exists.
`python tools/next_version.py` prints the heading's version; `python tools/next_version.py release:patch` the version a label gives.

## Steps

1. Head `CHANGELOG.md` with `## X.Y.Z (date)`.
2. Open the pull request to `main`, add the release label and write the body: the body is the GitHub Release notes.
3. Wait for the checks: the compiled gate (`ci.yml`) and the release workflow, which builds the documentation site with warnings as errors.
4. Merge.

## What happens by itself

- The tag workflow checks that the site built for this exact tree carries the heading's version, then tags the merged commit `vX.Y.Z` and creates the GitHub Release with the pull request body as its notes.
- The documentation site is deployed from that same build.
