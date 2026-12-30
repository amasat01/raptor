#!/bin/sh
# The CI tool this repository keeps, under test: tools/ci_publish_subset.py (publish and deploy workflows may only fetch,
# verify and upload).
# Usage: sh ci/tools_test.sh   env: PYTHON (an interpreter with PyYAML; default python3). Prints each case; red on the first failure.
cd "$(dirname "$0")/.." || exit 2
PYTHON=${PYTHON:-python3}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/tools_test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
n=0
pass() { n=$((n + 1)); echo "PASS $1"; }
fail() { echo "FAIL $1"; exit 1; }

# the workflows of this repository pass the guard
"$PYTHON" tools/ci_publish_subset.py >/dev/null || fail "current publish and docs workflows"
pass "current publish and docs workflows are clean"

# a step that builds, installs, tests or documents source is red, and so is a toolchain setup
for run in "python -m build --outdir dist" "python -m pip install --quiet -e ." "pip install ." "python -m pytest -q" \
  "make -C docs strict" "sphinx-build docs out"; do
  printf 'jobs:\n  j:\n    steps:\n      - name: s\n        run: %s\n' "$run" >"$tmp/w.yml"
  if "$PYTHON" tools/ci_publish_subset.py "$tmp/w.yml" >/dev/null; then fail "guard accepted: $run"; fi
  pass "guard refuses: $run"
done
printf 'jobs:\n  j:\n    steps:\n      - uses: actions/setup-python@v7\n' >"$tmp/w.yml"
if "$PYTHON" tools/ci_publish_subset.py "$tmp/w.yml" >/dev/null; then fail "guard accepted setup-python"; fi
pass "guard refuses setup-python"

# The reference index the C headers page reader writes: its own unit tests.
"$PYTHON" -m unittest discover --start-directory docs/_tools --pattern "test_gen_c_headers_index.py" >/dev/null 2>&1 || fail "the C headers index tests"
pass "the C headers index tests"

echo "examined: $n cases"
