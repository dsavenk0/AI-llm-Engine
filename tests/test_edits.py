"""harness/edits.py and harness/guard.py: an edit that forgives a small model's whitespace slips, errors it can act
on, and the streak that stops an agent retrying the same failing call.

    .venv/bin/python -m unittest tests.test_edits -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import edits, guard  # noqa: E402

HTML = """<div class="card">
  <ul>
    <li>Deauth</li>
    <li>Karma</li>
  </ul>
</div>
"""


class TestApply(unittest.TestCase):
    def test_an_exact_unique_snippet_is_replaced_as_before(self):
        out, how = edits.apply(HTML, "<li>Karma</li>", "<li>Karma (beta)</li>")
        self.assertIn("    <li>Karma (beta)</li>\n", out)
        self.assertEqual(how, "")

    def test_wrong_indentation_still_matches_and_the_new_text_takes_the_files(self):
        # the model's snippet has 2-space indentation where the file has 4 (the loop in the bug report)
        out, how = edits.apply(HTML, "  <li>Deauth</li>\n  <li>Karma</li>", "  <li>Deauth</li>\n  <li>Evil Portal</li>")
        self.assertIn("    <li>Deauth</li>\n    <li>Evil Portal</li>\n", out)
        self.assertIn("whitespace", how)

    def test_tabs_and_trailing_spaces_are_forgiven(self):
        out, _ = edits.apply(HTML, "\t<li>Karma</li>   ", "\t<li>Karma!</li>")
        self.assertIn("    <li>Karma!</li>\n", out)

    def test_line_numbers_copied_from_read_file_are_dropped(self):
        out, how = edits.apply(HTML, "    4      <li>Karma</li>", "    4      <li>K</li>")
        self.assertIn("    <li>K</li>\n", out)
        self.assertIn("line numbers", how)

    def test_windows_line_endings_are_kept(self):
        crlf = HTML.replace("\n", "\r\n")
        out, _ = edits.apply(crlf, "<li>Karma</li>\n  </ul>", "<li>Karma</li>\n    <li>New</li>\n  </ul>")
        self.assertIn("<li>New</li>\r\n", out)
        self.assertNotIn("\r\r", out)
        self.assertEqual(out.count("\n"), out.count("\r\n"))

    def test_an_ambiguous_snippet_names_the_lines(self):
        with self.assertRaises(edits.EditError) as ctx:
            edits.apply("a\nx\nb\nx\n", "x", "y")
        self.assertIn("2 times", str(ctx.exception))
        self.assertIn("lines 2, 4", str(ctx.exception))
        with self.assertRaises(edits.EditError) as ctx:
            edits.apply("  x\n    x\n", "x ", "y")                # only the loose match is ambiguous
        self.assertIn("2 places", str(ctx.exception))

    def test_a_missing_snippet_shows_the_real_lines_nearby(self):
        with self.assertRaises(edits.EditError) as ctx:
            edits.apply(HTML, "<li>Karmaa</li>", "<li>K</li>", "index.html")
        msg = str(ctx.exception)
        self.assertIn("not in index.html", msg)
        self.assertIn("    4      <li>Karma</li>", msg)              # numbered exactly as read_file numbers it

    def test_nothing_similar_says_to_read_again_and_empty_is_refused(self):
        with self.assertRaises(edits.EditError) as ctx:
            edits.apply(HTML, "completely unrelated text here", "x")
        self.assertIn("read_file it again", str(ctx.exception))
        with self.assertRaises(edits.EditError):
            edits.apply(HTML, "", "x")


class TestGuard(unittest.TestCase):
    def test_failures_on_one_target_count_and_a_success_resets(self):
        f = guard.Failures()
        self.assertEqual([f.record("edit_file", {"path": "a"}, True) for _ in range(3)], [1, 2, 3])
        self.assertEqual(f.record("edit_file", {"path": "b"}, True), 1)          # another file starts over
        self.assertEqual(f.record("edit_file", {"path": "b"}, False), 0)
        self.assertEqual(f.record("edit_file", {"path": "b"}, True), 1)
        self.assertIn("failure 3 in a row", guard.Failures.note("edit_file", "a", 3))

    def test_os_errors_say_what_they_mean(self):
        self.assertIn("is a folder", guard.explain(IsADirectoryError("build/root-squashfs")))
        self.assertIn("list_dir", guard.explain(FileNotFoundError("docs/missing.md")))
        self.assertIn("is a file", guard.explain(NotADirectoryError("x.txt")))
        self.assertEqual(guard.explain(PermissionError("path is outside the project")), "path is outside the project")


if __name__ == "__main__":
    unittest.main()


class TestWhatTheModelIsTold(unittest.TestCase):
    def test_placeholders_that_would_delete_code_are_caught_and_ordinary_comments_are_not(self):
        for bad in ("// ... rest of the code ...", "# existing code here", "<!-- rest of the file unchanged -->",
                    "    // ...", "/* remaining methods stay the same */", "// same as before", "# keep existing code"):
            self.assertTrue(edits.lazy(f"def f():\n{bad}\n    return 1\n"), bad)
        for fine in ("x = rest_of_code()", "# Rest API client", "return v  # previous code", "# keep the existing handlers",
                     "# other functions below are helpers", "// existing users are migrated in v2", "print('...')"):
            self.assertEqual(edits.lazy(fine), "", fine)
        self.assertEqual(edits.lazy("# ... rest of the code ...", old="# ... rest of the code ..."), "")  # was there
        self.assertIn("placeholder", edits.lazy_error("// ... existing code ...", "", "a.js"))

    def test_the_changed_place_is_shown_numbered_even_when_reindented(self):
        before = "def f():\n    a = 1\n    b = 2\n    return a\n"
        after, _ = edits.apply(before, "  b = 2", "  b = 3\n  c = 4")             # forgiven: re-indented to 4
        place = edits.changed_region(before, after)
        self.assertIn("    3      b = 3", place)
        self.assertIn("    4      c = 4", place)
        self.assertIn("    2      a = 1", place)                                   # context around it

    def test_a_syntax_error_the_change_brings_is_reported_not_one_that_was_there(self):
        ok = "def f():\n    return 1\n"
        self.assertIn("syntax errors", edits.report("a.py", ok, "def f(:\n    return 1\n"))
        self.assertEqual(edits.syntax_report("a.py", "def f(:\n", "def f(:\n  x = 1\n"), "")      # already broken
        self.assertIn("'{' is never closed", edits.report("a.js", "f();\n", "function f() {\n"))
        self.assertIn("went from 2 to 3 lines", edits.report("a.py", ok, ok + "x = 1\n", whole=True))


class TestIndentation(unittest.TestCase):
    """Every way a model copies an indented line must leave the file's indentation right."""

    BEFORE = "def f():\n    a = 1\n    b = 2\n    return a\n"
    WANT = "def f():\n    a = 1\n    b = 3\n    c = 4\n    return a\n"

    def test_every_copy_of_an_indented_line_keeps_python_valid(self):
        for old, new in (("  b = 2", "  b = 3\n  c = 4"),               # partial indentation, consistent inside
                         ("b = 2", "b = 3\n    c = 4"),                 # from its first letter, next lines absolute
                         ("    b = 2", "    b = 3\n    c = 4"),         # exact
                         ("\tb = 2", "\tb = 3\n\tc = 4"),               # a tab where the file has spaces
                         ("    2      b = 2", "    2      b = 3\n    3      c = 4")):   # read_file's numbers copied
            with self.subTest(old=old):
                out, _ = edits.apply(self.BEFORE, old, new)
                self.assertEqual(out, self.WANT)
                compile(out, "f.py", "exec")
