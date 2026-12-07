#!/bin/sh
# The two CI tools this repository keeps, under test: tools/ci_publish_subset.py (publish and deploy workflows may only fetch,
# verify and upload) and tools/upstream_watch.py with its manifest tools/upstream.json (the weekly upstream diff).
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

# the upstream manifest is complete and consistent, wheel tags are read right and the findings read canned PyPI documents
"$PYTHON" - <<'PY' || fail "upstream watch"
import importlib.util, json, pathlib
spec = importlib.util.spec_from_file_location("upstream_watch", pathlib.Path("tools/upstream_watch.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
fields = {"pypi", "floor", "tested_latest", "wheel_tags", "known_gaps", "mechanisms", "changelog", "sources"}
ups = json.loads(pathlib.Path("tools/upstream.json").read_text())["upstreams"]
for name, up in ups.items():
    assert fields <= set(up), name
    assert up["mechanisms"] and up["sources"] and up["changelog"].startswith("https://"), name
    assert set(up["known_gaps"]) | set(up.get("unverified_gaps", {})) <= set(up["wheel_tags"]), name
    assert not set(up["known_gaps"]) & set(up.get("unverified_gaps", {})), name
    assert all(up.get("unverified_gaps", {}).values()), name + ": an unverified gap states its reason"
    assert w.vkey(up["floor"]) <= w.vkey(up["tested_latest"] or up["floor"]), name
assert w.wheel_tags("numpy-2.1.3-cp312-cp312-manylinux_2_17_x86_64.whl") == {"cp312"}
assert w.wheel_tags("torch-2.14.1-cp314-cp314t-manylinux_2_28_x86_64.whl") == {"cp314t"}
assert w.wheel_tags("warp_lang-1.18.0-py3-none-manylinux_2_28_x86_64.whl") == {"py3"}
assert {"cp39", "cp314"} <= w.wheel_tags("x-1-cp39-abi3-manylinux_2_17_x86_64.whl")
assert w.wheel_tags("x-1.tar.gz") == set()


def doc(version, *files):
    return {"info": {"version": version}, "urls": [{"filename": f} for f in files]}


manifest = {"upstreams": {
    "cupy": {"pypi": "cupy", "floor": "13.6", "tested_latest": "14.0.1", "wheel_tags": ["cp314", "cp315"], "known_gaps": [],
             "unverified_gaps": {"cp315": "assumed"}, "changelog": "https://c"},
    "cibuildwheel": {"pypi": "cibuildwheel", "floor": "3.4.1", "tested_latest": "3.4.1", "ceiling": "4", "wheel_tags": ["py3"],
                     "known_gaps": [], "changelog": "https://b"},
    "numpy": {"pypi": "numpy", "floor": "1.26", "tested_latest": "2.1.3", "wheel_tags": ["cp314"], "known_gaps": [],
              "changelog": "https://n"},
    "cpython": {"pypi": None, "floor": "3.9", "tested_latest": "3.14", "wheel_tags": [], "known_gaps": [], "changelog": "https://p"},
}}
pypi = {
    "cupy": doc("14.1.0", "cupy-14.1.0-cp314-cp314-manylinux_2_17_x86_64.whl", "cupy-14.1.0-cp315-cp315-manylinux_2_17_x86_64.whl"),
    "cibuildwheel": doc("4.0.0", "cibuildwheel-4.0.0-py3-none-any.whl"),
    "numpy": doc("2.1.3", "numpy-2.1.3-cp315-cp315-manylinux_2_17_x86_64.whl"),
}
text = "\n".join(w.findings(manifest, pypi))
assert "cupy: new 14.1.0" in text
assert "cupy: to confirm: 14.1.0 ships cp315 (manifest assumed a gap: assumed)" in text
assert "now ships" not in text
assert "cibuildwheel: 4.0.0 is outside the range" in text
assert "numpy: 2.1.3 has no cp314 wheel we need" in text
assert "cpython: new 3.15" in text
pypi["cupy"] = doc("14.0.1", "cupy-14.0.1-cp314-cp314-manylinux_2_17_x86_64.whl")
assert "cupy: to confirm: 14.0.1 has no cp315" in "\n".join(w.findings(manifest, pypi))
assert w.render([]).count("\n- ") == 0
print("upstream manifest:", len(ups), "entries")
PY
pass "upstream manifest, wheel tags and findings"
echo "examined: $n cases"
