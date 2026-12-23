# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Writes docs/content/core-json-languages.md, the page on the four small languages of rs/core/data/core.json.

The grammar is stated here by hand, once; the lists (kinds, checks, constants, facts, rules, integer types, feathers) are read
from core.json, so the page cannot drift from the data.

usage: python docs/_tools/gen_core_json_page.py            write the page
       python docs/_tools/gen_core_json_page.py --check    exit 1 when the committed page differs from what would be written
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = ROOT / "rs" / "core" / "data" / "core.json"
PAGE = ROOT / "docs" / "content" / "core-json-languages.md"

# The keys of a kind row that the Rust code reads, each with its meaning. A key of the data that is missing here is listed on the
# page as carried but unread, so a new key shows up in the page's diff.
ROW_KEYS = {
    "name": "the kind's name, as `rx_is_a` and a dialect's `refines` write it",
    "class": "the class's name in the library; a row with a `class` is a core kind",
    "family": "`expr` (a value), or `sink` (something a program writes)",
    "refines": "the kind this one is a special case of, or null; a node of the refining kind is also a node of this one",
    "operands": "`{min, max}`: how many operands a node has; `max` is a number or `\"many\"`",
    "result": "how the node's type follows from its operands; one of the four forms below. Without it the node states its own type",
    "dedup": "what, besides its kind and operands, makes two nodes the same one; see the dedup items below",
    "slots": "the names of the class's own stored members",
    "binding": "`\"slot\"` when a node of the class binds a value to a slot of a walk",
    "watch": "`\"all\"` when the access and dispatch analyses must look at the node",
    "feathers": "the named properties the kind states (see Feathers)",
    "params": "the constructor's signature: its parameter names and defaults",
    "assigns": "the members the constructor fills, in order, after its checks pass",
    "from": "how the constructor's parameters are read back from an existing node, so that it can be rebuilt",
    "state": "the members that make up the node's identity state when `dedup` is the default",
    "ctor": "the construction program: `{steps, out}`; see Checks",
}

RESULT_FORMS = [
    ("`same_as(i)`", "the type of operand `i`"),
    ("`scalar_of(i)`", "a rank-0 value of the dtype of operand `i`"),
    ("`fixed(dtype, shape)`", "exactly that type"),
    ("`carried`", "the node states its own type when it is made"),
]

DEDUP_ITEMS = [
    ("`k`", "the operand count minus one"),
    ("`f:field`", "the value of a field"),
    ("`r:field`", "the key text of a field's value, as a string"),
    ("`s:text`", "a fixed text"),
    ("`fx:field:v1,v2`", "the field's value, left out when it is one of the listed strings"),
    ("`names:field`", "the names of the elements a field holds"),
    ("`skeys:field`", "the (kind, role, name) of each sink a field holds"),
    ("`body`", "the structural digest of a loop body"),
    ("`skey:field`", "the structural digest of the nodes a node-valued field reaches; left out when the field is unset"),
    ("`litif:text:field`", "the fixed text, only when the field is set"),
    ("`fieldif:field:gate`", "the field's value, only when the gate field is set"),
]

BUILTINS = (
    "len isinstance tt width_of rem int tuple cat opt head first_ne_ttype first_not_node coalesce orelse name_of bool trip "
    "first_mismatch first_not_instance carry_fault index_fault sample_fault group_fault reduce_fault data_read_fault "
    "loop_group_fault function_fault call_fault call_result axis_fault axes_fault store_index_fault address_of expected_of "
    "ttype_fault literal_fault"
).split()

TOP_LEVEL = {
    "name": "the extension's name",
    "contract": "the number of the IR's meaning: kinds, dtypes, fields and rules. A whole number from 1; the build refuses anything else",
    "dialect": "the dialect the core kinds belong to",
    "integers": "the integer types and the width of the address type",
    "consts": "vocabularies the checks test membership in, and the facts shared by the crates",
    "checks": "named checks a construction program can call",
    "op_feathers": "feathers stated per operation name; empty today and read by no code",
    "kinds": "one row per kind",
    "rules": "the derivative templates",
}


def cell(text):
    return str(text).replace("|", "\\|")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(cell(c) for c in r) + " |" for r in rows]
    return out


def operands_text(row):
    o = row["operands"]
    if o["min"] == o["max"]:
        return f"exactly {o['min']}"
    return f"{o['min']} to {o['max']}"


def result_text(row):
    r = row.get("result")
    if r is None:
        return "carried"
    return f"{r[0]}({', '.join(json.dumps(x) for x in r[1:])})"


def kinds_section(d):
    rows = []
    for k in d["kinds"]:
        rows.append((f"`{k['name']}`", f"`{k['class']}`", k["family"], f"`{k['refines']}`" if k["refines"] else "none",
                     operands_text(k), result_text(k), ", ".join(f"`{f}`" for f in k.get("feathers", [])) or "none"))
    unread = sorted({key for k in d["kinds"] for key in k} - set(ROW_KEYS))
    out = ["## The kinds", "",
           f"The file declares {len(d['kinds'])} kinds, in this order. A kind refines one declared before it.", ""]
    out += table(["kind", "class", "family", "refines", "operands", "result", "feathers"], rows)
    out += ["", "A row may carry keys no Rust code reads. In this file they are: "
            + ", ".join(f"`{u}`" for u in unread) + ".", ""]
    return out


def checks_section(d):
    rows = [(f"`{n}`", ", ".join(f"`{p}`" for p in c["params"]), len(c["steps"])) for n, c in d["checks"].items()]
    out = ["## Named checks", "", "These checks are declared under `checks` and called by a construction program with `call`.", ""]
    return out + table(["check", "parameters", "steps"], rows) + [""]


def consts_section(d):
    lists, strings, facts = [], [], {}
    for name, v in d["consts"].items():
        if "." in name:
            facts.setdefault(name.split(".")[0], []).append(name)
        elif isinstance(v, list):
            lists.append((f"`{name}`", len(v)))
        else:
            strings.append((f"`{name}`", f"`{json.dumps(v)}`"))
    out = ["## Constants and facts", "",
           f"`consts` holds {len(d['consts'])} names. A name without a dot is a constant: a list of strings, or one string. "
           "A name written `group.NAME` is a fact: one value, an integer, a string or a list of strings, that the library "
           "compiles into the module `facts` of the core crate and reads from there. A check reads a constant by its name.", "",
           f"### List constants ({len(lists)})", ""]
    out += table(["name", "entries"], lists) + [""]
    if strings:
        out += [f"### String constants ({len(strings)})", ""] + table(["name", "value"], strings) + [""]
    out += [f"### Facts, by group ({sum(len(v) for v in facts.values())})", ""]
    out += table(["group", "facts"], [(f"`{g}`", ", ".join(f"`{n.split('.')[1]}`" for n in ns)) for g, ns in sorted(facts.items())])
    return out + [""]


def feathers_section(d):
    out = ["## Feathers", "",
           "A feather is a named property a kind states. The list is closed: it is the constant `KIND_FEATHERS`, one line of meaning "
           "each, and a declaration that names another feather is refused by name. A reader asks a node with `rx_has_feather` "
           "and never asks which kind it is; a refining kind has the feathers of the kind it refines.", ""]
    for line in d["consts"]["KIND_FEATHERS"]:
        name, meaning = line.split(": ", 1)
        out.append(f"- `{name}`: {meaning}")
    return out + [""]


def rules_section(d):
    rules = d["rules"]
    rows = [(f"`{t}`", len(v)) for t, v in rules.items()]
    return (["## Rules", "",
             "`rules` holds the templates that differentiate a kind. `unary_d` gives the derivative of each unary operation as a "
             "template over its operand `x` and its result `n`; `bin_vjp` and `bin_jvp` do the same for the binary operations. "
             "`core`, `linalg` and `rays` hold programs, with their operands, local definitions (`lets`) and a `vjp` or `jvp` "
             "part, that the library runs over the nodes of a context. `defs` holds named definitions the templates share. "
             "`modes` lists the kinds that have no derivative (`zero`) and the kinds left to the transform that walks the "
             "program (`walker`).", ""]
            + table(["table", "entries"], rows)
            + ["", "A template is a name bound in scope, or one of `[\"c\", x]` (a constant), `[\"let\", name, expr, body]`, "
               "`[\"zero_like\", e]`, `[\"sel\", cond, a, b]`, `[\"ramp\", c, like]`, `[\"entrywise\", kind, e...]`, "
               "`[\"abs_d\", x]`, or `[kind, e...]`, which makes an operation of that kind.", ""])


def integers_section(d):
    ints = d["integers"]
    rows = [(f"`{r['dtype']}`", r["bits"], "signed" if r["signed"] else "unsigned", r["arithmetic"]) for r in ints["dtypes"]]
    a = ints["address"]
    return (["## Integer types", "",
             "`index` types are for positions and counts; `plane` types are values a program computes with, and never mix without a cast.", ""]
            + table(["dtype", "bits", "sign", "arithmetic"], rows)
            + ["", f"The address type is {a['bits']} bits by default and may take the width {a['wide_bits']}; it is "
               + ("signed" if a["signed"] else "unsigned") + ". Nothing else is accepted.", ""])


def grammar_section():
    out = ["## Kind rows", "", "Keys of a kind row that the Rust code reads:", ""]
    out += table(["key", "meaning"], [(f"`{k}`", v) for k, v in ROW_KEYS.items()])
    out += ["", "`result` takes one of these forms:", ""]
    out += table(["form", "meaning"], RESULT_FORMS)
    out += ["", "`dedup` is `[\"none\"]` (kind and operands only), `[\"py\"]` (the class's own state, the default), "
            "`[\"one\", item]` or `[\"tup\", item, ...]`. The items:", ""]
    out += table(["item", "yields"], DEDUP_ITEMS)
    out += ["", "A dialect's kind declares fewer keys than a core row; see Dialect manifests below.", "",
            "## Checks", "",
            "A construction program is a list of steps, run in order when a node is made. A step is one of:", "",
            "- `[\"let\", name, expr]` binds a name.",
            "- `[\"check\", expr, template]` refuses with the rendered template when the expression is true.",
            "- `[\"node\", type_expr, operands_expr]` sets the node's type and operands and runs the base checks.",
            "- `[\"call\", name, arg...]` runs a named check with that many arguments; a wrong count is refused when the library is built.", "",
            "An expression has literals (`None`, `True`, `False`, a decimal integer, a string in single quotes, a tuple in "
            "parentheses), names (parameters, earlier `let`s, constants, class names), `.attr` and `[index]`, the operators "
            "`not`, `and`, `or`, `==`, `!=`, `<`, `>`, `in`, `not in`, `is` and `is not`, and calls of the built-in functions below. "
            "A template is text in which `{expr}` is replaced by the value and `{expr!r}` by its quoted form. An unknown name "
            "or function stops the build of the library, naming the row.", "",
            "Built-in functions: " + ", ".join(f"`{b}`" for b in BUILTINS) + ".", "",
            "## Dialect manifests", "",
            "A backend extends the IR with a manifest of its own, passed to `rx_declare_dialect`. A manifest may state "
            "`family`, `name`, `parent`, `contract`, `reads`, `dialect`, `kinds`, `entries`, `emission_modules`, "
            "`runtime_modules` and `vocabulary`; any other member is refused by name, and so is a `contract` that is missing or is not the core's number. "
            "A kind of a manifest may state `name`, `dialect`, `ext`, `family`, `refines`, `wire`, `operands`, `fields`, `result`, "
            "`identity`, `spelling`, `diff`, `no_writer` and `feathers`; a refined chain is at most three deep. "
            "The field types are `int`, `float`, `bool`, `str`, `none` and `tuple`, and the names `name`, `role`, `kind`, "
            "`ttype`, `operands` and `decl` are reserved.", ""]
    return out


def page():
    d = json.loads(SOURCE.read_text())
    lines = ["# The core.json languages", "",
             "<!-- Generated by docs/_tools/gen_core_json_page.py from rs/core/data/core.json. Do not edit by hand. -->", "",
             "`rs/core/data/core.json` declares the IR as data. This page is the grammar of that file, and then the lists "
             "it holds. Read [the concepts page](concepts.md) first for what the parts are for.", "",
             f"The file is named `{d['name']}`, its contract number is {d['contract']}.", "",
             "## The members", ""]
    lines += table(["member", "holds", "meaning"],
                   [(f"`{k}`", len(v) if hasattr(v, "__len__") and not isinstance(v, str) else "one value",
                     TOP_LEVEL.get(k, "")) for k, v in d.items()])
    lines += [""] + grammar_section()
    lines += kinds_section(d) + checks_section(d) + feathers_section(d) + consts_section(d) + rules_section(d) + integers_section(d)
    return "\n".join(lines).rstrip("\n") + "\n"


def main(argv):
    text = page()
    if argv[1:] == ["--check"]:
        if not PAGE.exists() or PAGE.read_text() != text:
            print(f"stale: {PAGE.relative_to(ROOT)} differs from what {pathlib.Path(__file__).name} writes; run it without --check")
            return 1
        print(f"current: {PAGE.relative_to(ROOT)}")
        return 0
    if argv[1:]:
        print(__doc__)
        return 2
    PAGE.write_text(text)
    print(f"wrote {PAGE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
