# Copyright 2026 Alessandro Masat
# SPDX-License-Identifier: Apache-2.0
"""Tests of the reference index the C headers page generator writes.

Run: python -m unittest discover -s docs/_tools -p "test_gen_c_headers_index.py"
"""

import contextlib
import io
import json
import pathlib
import tempfile
import unittest

import gen_c_headers_page as gen

KEYS = ["name", "kind", "sig", "summary", "text", "file", "line"]
PLANTED = """/** A planted header. */
#ifndef RAPTOR_PLANTED_H
#define RAPTOR_PLANTED_H

/** The colors. */
enum { RAPTOR_RED = 0, RAPTOR_GREEN = 1, RAPTOR_BLUE = 2 };
/** Adds one. */
int raptor_add_one(int value);
%s
#endif
"""


def run_index(root, header_text, out_name="index.jsonl"):
    """Runs the index mode on a header made in `root`; returns (exit code, printed text, output path)."""
    (root / "planted.h").write_text(header_text)
    out = root / out_name
    saved = gen.ROOT, gen.HEADERS
    gen.ROOT, gen.HEADERS = root, [("planted.h", "Planted.")]
    try:
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = gen.main(["gen", "--index", str(out)])
    finally:
        gen.ROOT, gen.HEADERS = saved
    return code, printed.getvalue(), out


def tree_records():
    lines, missing = gen.index_lines()
    return [json.loads(line) for line in lines], missing


class IndexTest(unittest.TestCase):
    def test_every_record_has_the_keys_in_the_stated_order(self):
        lines, _ = gen.index_lines()
        self.assertTrue(lines)
        for line in lines:
            self.assertEqual(list(json.loads(line)), KEYS)

    def test_records_are_sorted_by_name_file_and_line(self):
        records, _ = tree_records()
        keys = [(r["name"], r["file"], r["line"]) for r in records]
        self.assertEqual(keys, sorted(keys))

    def test_each_enumerator_is_a_record_of_its_own(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, out = run_index(pathlib.Path(tmp), PLANTED % "")
            self.assertEqual(code, 0)
            records = [json.loads(line) for line in out.read_text().splitlines()]
        values = [r["name"] for r in records if r["kind"] == "enumvalue"]
        self.assertEqual(values, ["RAPTOR_BLUE", "RAPTOR_GREEN", "RAPTOR_RED"])

    def test_a_declaration_without_a_comment_exits_1_naming_its_file_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            planted = PLANTED % "int raptor_no_text(int value);"
            code, printed, out = run_index(pathlib.Path(tmp), planted)
            self.assertEqual(code, 1)
            self.assertIn("planted.h:9:", printed)
            self.assertIn("raptor_no_text", printed)
            self.assertFalse(out.exists())

    def test_no_file_is_an_absolute_path(self):
        records, _ = tree_records()
        self.assertFalse([r["file"] for r in records if r["file"].startswith("/")])

    def test_every_line_holds_the_name_of_its_record(self):
        records, _ = tree_records()
        for record in records:
            header = (gen.ROOT / record["file"]).read_text().splitlines()
            member = record["name"].split(".")[-1]
            self.assertIn(member, header[record["line"] - 1], record)

    def test_the_committed_headers_have_no_entry_without_a_text(self):
        _, missing = tree_records()
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
