# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Writes docs/content/c-headers.md, the reference of every entry in the C headers of the IR and the wings.

The page is the headers' own comments and declarations, in the order the headers state them, so it cannot drift from them.

usage: python docs/_tools/gen_c_headers_page.py            write the page
       python docs/_tools/gen_c_headers_page.py --check    exit 1 when the committed page differs from what would be written
       python docs/_tools/gen_c_headers_page.py --index F  write the reference index to F: one JSON object per line for every
                                                           function, struct, field, typedef, define and enumerator of the
                                                           headers; exit 1, writing nothing, naming file:line of any entry
                                                           whose text is empty
"""
import json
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


IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
MEMBER_COMMENT = re.compile(r"/\*\*<?(.*?)\*/", re.S)
TRAILING_COMMENT = re.compile(r"\s*/\*\*<(.*?)\*/", re.S)


def items(text):
    """The comments and declarations of a header, in order, as ("comment", text, offset) and ("decl", text, offset)."""
    out, i, n = [], 0, len(text)
    while i < n:
        if text[i].isspace():
            i += 1
        elif text.startswith("/*", i):
            j = text.index("*/", i)
            out.append(("comment", text[i + 2:j], i))
            i = j + 2
        elif text[i] == "#":
            j = text.find("\n", i)
            line = text[i:n if j < 0 else j]
            if re.match(r"#\s*define\b", line) and not SKIPPED_FIRST.match(line):
                out.append(("decl", line, i))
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
            out.append(("decl", chunk, i))
            i = j + 1
    return out


def prose(comment):
    """A comment as one markdown paragraph run: the opening asterisk of "/**" dropped, lines joined, identifiers in code spans, other asterisks escaped."""
    text = " ".join(line.strip() for line in re.sub(r"^\*+", "", comment.strip()).splitlines())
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


def walk(parts):
    """The parts of a header as the page states them: ("prose", comment, None, 0) for a comment that describes no
    declaration (the opening one, and one followed by another comment) and ("decl", comment or None, text, offset) for a
    declaration with the comment just before it."""
    first = True
    pending = None
    for kind, body, at in parts:
        if kind == "comment":
            if first:
                yield "prose", body, None, 0
            else:
                if pending:
                    yield "prose", pending, None, 0
                pending = body
            first = False
            continue
        first = False
        yield "decl", pending, body, at
        pending = None
    if pending:
        yield "prose", pending, None, 0


def section(path, role):
    text = (ROOT / path).read_text()
    lines = [f"## `{path.rsplit('/', 1)[1]}`", "", f"{role} In the tree: `{path}`.", ""]
    count = 0

    def flush(comment):
        if comment:
            lines.extend([prose(comment), ""])

    for kind, comment, body, _ in walk(items(text)):
        if kind == "prose":
            flush(comment)
            continue
        count += 1
        lines.extend([f"### `{title_of(body)}`", ""])
        flush(comment)
        lines.extend(["```c", body, "```", ""])
    return lines, count


def blank_comments(text):
    """The text with every comment turned into spaces (newlines kept), so offsets and lines stay those of the original."""
    return re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group()), text, flags=re.S)


def plain(comment):
    """A comment as plain text: its doc-comment marker dropped, whitespace collapsed."""
    return " ".join((comment or "").lstrip("*<").split())


def first_sentence(text):
    found = re.match(r".*?[.!?](?=\s|$)", text, re.S)
    return found.group() if found else text


def member_segments(masked, separator):
    """(start, end) of each piece of a struct or enum body between separators; the end is the separator's offset."""
    out, start = [], 0
    for found in re.finditer(re.escape(separator), masked):
        out.append((start, found.start()))
        start = found.end()
    out.append((start, len(masked)))
    return out


def member_records(inner, base, separator, lead, make):
    """The records of the fields of a struct body or the enumerators of an enum body (`lead` is the text of an enumerator with none of its own)."""
    masked = blank_comments(inner)
    for start, end in member_segments(masked, separator):
        segment = masked[start:end]
        if not IDENT.search(segment):
            continue
        previous = TRAILING_COMMENT.match(inner, start) if start else None
        own = MEMBER_COMMENT.search(inner, previous.end() if previous else start, end) or TRAILING_COMMENT.match(inner, end + 1)
        text = own.group(1) if own else lead
        if separator == ";":
            name = IDENT.findall(re.sub(r"\[.*?\]", "", segment))[-1]
        else:
            name = IDENT.search(segment).group()
        make(name, " ".join(segment.split()), text, base + start + re.search(rf"\b{name}\b", segment).start())


def decl_records(lead, body, at, make):
    """Calls make(name, kind, sig, comment, offset) for each entry a declaration states."""
    masked = blank_comments(body)
    if body.startswith("#define"):
        name = title_of(body)
        make(name, "define", " ".join(body.split()), lead, at + body.index(name))
        return
    brace = masked.find("{")
    if brace < 0:
        name = title_of(body)
        kind = "typedef" if body.startswith("typedef") else "function"
        make(name, kind, " ".join(masked.split()).rstrip(";"), lead, at + re.search(rf"\b{name}\b", masked).start())
        return
    close = masked.rindex("}")
    head, tail = masked[:brace], masked[close + 1:]
    keyword = "enum" if re.search(r"\benum\b", head) else "struct"
    tag = [w for w in IDENT.findall(head) if w not in ("typedef", keyword)]
    named = IDENT.findall(tail)
    name = (named or tag or [None])[-1]
    if name:
        where = at + close + 1 + tail.rindex(name) if named else at + head.index(name)
        make(name, keyword, f"{keyword} {name}", lead, where)
    inner, base = body[brace + 1:close], at + brace + 1
    if keyword == "enum":
        member_records(inner, base, ",", lead, lambda n, sig, text, off: make(n, "enumvalue", sig, text, off))
    else:
        member_records(inner, base, ";", None,
                       lambda n, sig, text, off: make(f"{name}.{n}", "field", sig, text, off))


def index_records(path):
    """The reference entries of one header, as dicts in the key order of the index, unsorted."""
    text = (ROOT / path).read_text()
    out = []

    def make(name, kind, sig, comment, offset):
        full = plain(comment)
        out.append({"name": name, "kind": kind, "sig": sig, "summary": first_sentence(full), "text": full,
                    "file": path, "line": text.count("\n", 0, offset) + 1})

    for kind, comment, body, at in walk(items(text)):
        if kind == "decl":
            decl_records(comment, body, at, make)
    return out


def index_lines():
    """(the sorted JSON lines of the index, the "file:line: name" of every entry without a text)."""
    records = [r for path, _ in HEADERS for r in index_records(path)]
    records.sort(key=lambda r: (r["name"], r["file"], r["line"]))
    missing = [f"{r['file']}:{r['line']}: no text for {r['name']}" for r in records if not r["text"]]
    return [json.dumps(r) for r in records], missing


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
    if argv[1:2] == ["--index"] and len(argv) == 3:
        lines, missing = index_lines()
        if missing:
            print("\n".join(missing))
            return 1
        pathlib.Path(argv[2]).write_text("\n".join(lines) + "\n")
        print(f"wrote {len(lines)} entries to {argv[2]}")
        return 0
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
