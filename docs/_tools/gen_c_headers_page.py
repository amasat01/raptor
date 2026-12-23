# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Writes docs/content/c-headers.md, the reference of every entry in the C headers of the IR and the wings.

The page is the headers' own comments and declarations, in the order the headers state them, so it cannot drift from them.

usage: python docs/_tools/gen_c_headers_page.py            write the page
       python docs/_tools/gen_c_headers_page.py --check    exit 1 when the committed page differs from what would be written
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "content" / "c-headers.md"
HEADERS = [
    ("rs/ir/include/raptor_ir.h", "Build: what a front end makes a context and its nodes with."),
    ("rs/ir/include/raptor_ir_front.h", "Read: what a front end reads back of the nodes it made."),
    ("rs/ir/include/raptor_ir_query.h", "Query: what a backend asks of a built context."),
    ("rs/wings/include/raptor_wings.h", "Wings: the analyses and rewrites a backend asks about a lowered walk."),
    ("rs/wings/include/raptor_wings_front.h", "Wings, front end: the analyses a front end asks about nodes it made."),
    ("rs/core/include/raptor_integers.h", "Integers: the integer types of the IR, generated from the integer table. The address type is `raptor_address_t`: 32 bits unless `RAPTOR_ADDRESS_BITS` is 64, which is why it is declared twice below."),
]
NAME = re.compile(r"\b((?:rx|rw|RX|RW|raptor|RAPTOR)_[A-Za-z0-9_]+(?:\.h)?)")
SKIPPED_LINE = re.compile(r'^\s*(#\s*(ifndef|ifdef|ifn?def|endif|include|else|if|elif|error)\b.*|extern "C" \{|\}\s*)$')
SKIPPED_FIRST = re.compile(r"^#\s*(ifndef|define)\s+RAPTOR_[A-Z_]+_H\s*$")


def items(text):
    """The comments and declarations of a header, in order, as ("comment", text) and ("decl", text)."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
        elif text.startswith("/*", i):
            j = text.index("*/", i)
            out.append(("comment", text[i + 2:j]))
            i = j + 2
        elif text[i] == "#":
            j = text.find("\n", i)
            line = text[i:n if j < 0 else j]
            if re.match(r"#\s*define\b", line) and not SKIPPED_FIRST.match(line):
                out.append(("decl", line))
            i = n if j < 0 else j + 1
        else:
            j, depth = i, 0
            while j < n:
                c = text[j]
                depth += (c in "({") - (c in ")}")
                if c == ";" and depth == 0:
                    break
                if text.startswith("/*", j):
                    j = text.index("*/", j) + 1
                j += 1
            chunk = text[i:j + 1].strip()
            if chunk.startswith("extern") or chunk == "}" or chunk.startswith("}"):
                i = text.find("\n", i) + 1 or n
                continue
            out.append(("decl", chunk))
            i = j + 1
    return out


def prose(comment):
    """A comment as one markdown paragraph run: lines joined, identifiers in code spans, other asterisks escaped."""
    text = " ".join(line.strip() for line in comment.strip().splitlines())
    text = re.sub(r"\s+", " ", text)
    parts = re.split(r"(`[^`]*`)", text)
    done = []
    for k, part in enumerate(parts):
        if k % 2 == 0:
            part = part.replace("*", "\\*").replace("<", "&lt;")
            part = NAME.sub(lambda m: f"`{m.group(1)}`", part)
        done.append(part)
    return "".join(done)


def title_of(decl):
    """The name a declaration is listed under: a function's name, a type's name, a macro's name, or the enumerators of an enum."""
    if decl.startswith("#define"):
        return decl.split()[1].split("(")[0]
    if decl.startswith("enum"):
        names = re.findall(r"\b([A-Z][A-Z0-9_]+)\s*=", decl)
        return ", ".join(names[:3]) + (", ..." if len(names) > 3 else "")
    head = decl.split("(")[0] if "(" in decl else decl.rstrip(";")
    if "(" not in decl or decl.startswith("typedef"):
        return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", decl.split("{")[-1] if "}" in decl else decl)[-1]
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", head)[-1]


def section(path, role):
    text = (ROOT / path).read_text()
    parts = items(text)
    lines = [f"## `{path.rsplit('/', 1)[1]}`", "", f"{role} In the tree: `{path}`.", ""]
    first = True
    pending = None
    count = 0

    def flush(comment):
        if comment:
            lines.extend([prose(comment), ""])

    for kind, body in parts:
        if kind == "comment":
            if first:
                flush(body)
            else:
                flush(pending)
                pending = body
            first = False
            continue
        first = False
        count += 1
        lines.extend([f"### `{title_of(body)}`", ""])
        flush(pending)
        pending = None
        lines.extend(["```c", body, "```", ""])
    flush(pending)
    return lines, count


def page():
    body, counts = [], []
    for path, role in HEADERS:
        lines, count = section(path, role)
        body += lines
        counts.append((path.rsplit("/", 1)[1], count))
    head = ["# The C headers of the IR and the wings", "",
            "<!-- Generated by docs/_tools/gen_c_headers_page.py from the headers. Do not edit by hand. -->", "",
            "This is every entry of the headers a backend library or a front end includes. The comments are the headers' own. "
            "Every call returns a status (`RX_OK` is 0); the text of a refusal is read with `rx_last_error`. Text and list "
            "outputs follow one protocol: the caller gives a buffer and its capacity, the call reports the size needed, and "
            "nothing is copied when the buffer is too small (`RX_TRUNC`). A context is not safe to share between threads.", "",
            "| header | declarations |", "|---|---|"]
    head += [f"| `{name}` | {count} |" for name, count in counts]
    return "\n".join(head + [""] + body).rstrip("\n") + "\n"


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
