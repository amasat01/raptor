# raptor: the stateless gate of the IR repository, which is compiled code only (Rust crates under rs/, C headers, JSON data).
#   make gate            gate-manifesto, gate-rs, gate-fresh: what CI runs
#   make gate-manifesto  the contributing page's manifesto copy equals the principles page
#   make gate-rs         the Rust legs (fmt, clippy, tests, headers, exports, no global state, no python crate, no hardware names, words);
#                        `sh ci/gate_rs.sh <leg>` runs one. Each leg prints what it examined and is red when that is nothing.
#   make gate-fresh      the documented numbers and the capability map match the committed cards
# GATE_DIR (default build/gate, gitignored) holds the throwaway venv of gate-fresh; PYTHON makes it; GATE_JOBS is cargo's parallelism.
# Siblings are inputs, never guessed: SITE_SRC (a checkout of amasat01.github.io, the docs tools) and EAGLE_SRC (the README numbers).

PYTHON ?= python3
GATE_DIR ?= build/gate
GATE_JOBS ?= 2
SITE_SRC ?=
EAGLE_SRC ?=

gate_venv = $(GATE_DIR)/venv
gate_py   = $(CURDIR)/$(gate_venv)/bin/python

.PHONY: gate gate-manifesto gate-rs gate-fresh
gate: gate-manifesto gate-rs gate-fresh

gate-manifesto:
	MANIFESTO_SOURCE=docs/content/principles.md bash tools/manifesto_check.sh CONTRIBUTING.md

gate-rs:
	JOBS=$(GATE_JOBS) sh ci/gate_rs.sh

gate-fresh:
	[ -n "$(SITE_SRC)" ] && [ -n "$(EAGLE_SRC)" ] || { echo "gate: set SITE_SRC (amasat01.github.io) and EAGLE_SRC (README numbers)"; exit 1; }
	rm -rf $(gate_venv)
	mkdir -p $(GATE_DIR)
	$(PYTHON) -m venv $(gate_venv)
	$(gate_py) -m pip install --quiet --disable-pip-version-check "$(abspath $(SITE_SRC))"
	RAPTOR_EAGLE_ROOT="$(abspath $(EAGLE_SRC))" $(gate_py) -m raptor_docs.fresh --check --site "$(abspath $(SITE_SRC))"

# Special target that causes whole recipe to be run in one shell, failing fast
.ONESHELL:
.SHELLFLAGS := -ec
