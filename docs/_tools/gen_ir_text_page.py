# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Fills the excerpts of the pages of docs/content that show test data of the IR from the files they name.

Every fenced block of such a page that is followed by a caption "*From `name`.*" holds the text of rs/ir/tests/data/reading/<name>,
so the page shows what the files say today. The prose around the blocks is written by hand.

usage: python docs/_tools/gen_ir_text_page.py            write the excerpts into the page
       python docs/_tools/gen_ir_text_page.py --check    exit 1 when an excerpt differs from its file
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "rs" / "ir" / "tests" / "data" / "reading"
CONTENT = ROOT / "docs" / "content"
PAGES = [CONTENT / "ir_as_text.md", CONTENT / "tutorial-small-producer.md", CONTENT / "example-worked-program.md"]

EXCERPT = re.compile(r"(```text\n)((?:(?!```).)*?)(\n```\n\n\*From `([^`]+)`\.\*)", re.DOTALL)


def fill(page, text):
    """Returns the page with every captioned block replaced by its file, and the number of blocks."""
    count = 0

    def one(match):
        nonlocal count
        count += 1
        source = DATA / match.group(4)
        if not source.is_file():
            raise SystemExit(f"{page.relative_to(ROOT)}: the caption names {match.group(4)}, which is not in {DATA.relative_to(ROOT)}")
        return match.group(1) + source.read_text().rstrip("\n") + match.group(3)

    return EXCERPT.sub(one, text), count


def main(argv):
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    stale = 0
    for page in PAGES:
        text = page.read_text()
        filled, count = fill(page, text)
        if count == 0:
            print(f"{page.relative_to(ROOT)}: no captioned block found")
            return 1
        if argv[1:] == ["--check"]:
            if filled != text:
                print(f"stale: {page.relative_to(ROOT)} differs from the files it cites; run {pathlib.Path(__file__).name} without --check")
                stale = 1
            else:
                print(f"current: {page.relative_to(ROOT)} ({count} excerpts)")
        else:
            page.write_text(filled)
            print(f"wrote {page.relative_to(ROOT)} ({count} excerpts)")
    return stale


if __name__ == "__main__":
    sys.exit(main(sys.argv))
