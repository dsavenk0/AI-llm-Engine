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
