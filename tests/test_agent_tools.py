"""agent.py: the file/shell tools and the model loop (a scripted fake server stands in for the engine).

    .venv/bin/python -m unittest tests.test_agent_tools -v
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("LLM_SESSIONS_DIR", __import__("tempfile").mkdtemp(prefix="llm-test-chats-"))  # never the real chats
import agent  # noqa: E402
import llm  # noqa: E402


def make_agent(files=None, auto=True, port=1):
    root = os.path.realpath(tempfile.mkdtemp())
    for name, body in (files or {}).items():
        p = os.path.join(root, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(body)
    cfg = llm.load_cfg()
    cfg["port"] = port
    a = agent.Agent(cfg, root)
    a.auto = auto
    return a


def quiet(fn, *args, **kw):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kw)


class TestPathsAndReading(unittest.TestCase):
    def test_paths_stay_inside_the_workspace(self):
        a = make_agent({"ok.txt": "x"})
        self.assertEqual(a.path("ok.txt"), os.path.join(a.root, "ok.txt"))
        for bad in ("../outside.txt", "/etc/passwd", "sub/../../x"):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    a.path(bad)

    def test_a_symlink_out_of_the_workspace_is_refused(self):
        a = make_agent()
        outside = tempfile.mkdtemp()
        with open(os.path.join(outside, "secret.txt"), "w") as f:
            f.write("secret")
        os.symlink(outside, os.path.join(a.root, "link"))
        self.assertIn("outside the workspace", a.call_tool("read_file", {"path": "link/secret.txt"}))

    def test_list_dir_skips_junk_and_filters(self):
        a = make_agent({"a.py": "", "b.txt": "", "src/c.py": "", "node_modules/x.js": "", ".git/config": "",
                        "__pycache__/z.pyc": ""})
        out = a.t_list_dir(".")
        self.assertEqual(set(out.split("\n")), {"a.py", "b.txt", os.path.join("src", "c.py")})
        self.assertEqual(set(a.t_list_dir(".", "*.py").split("\n")), {"a.py", os.path.join("src", "c.py")})
        self.assertEqual(a.t_list_dir("src"), os.path.join("src", "c.py"))
        self.assertEqual(make_agent().t_list_dir("."), "(empty)")

    def test_list_dir_is_capped(self):
        a = make_agent({f"f{i:03d}.txt": "" for i in range(320)})
        out = a.t_list_dir(".")
        self.assertEqual(len(out.split("\n")), 301)       # 300 entries + the ellipsis line
        self.assertTrue(out.endswith("…"))

    def test_read_file_numbers_lines_and_honours_ranges(self):
        a = make_agent({"f.txt": "one\ntwo\nthree\nfour\n"})
        self.assertEqual(a.t_read_file("f.txt").split("\n")[0], "    1  one")
        self.assertEqual(a.t_read_file("f.txt", 2, 3), "    2  two\n    3  three")
        self.assertEqual(a.t_read_file("f.txt", 3, 99).split("\n")[-1], "    4  four")
        self.assertEqual(make_agent({"e.txt": ""}).t_read_file("e.txt"), "(empty file)")

    def test_search_finds_matches_with_locations_and_skips_binaries(self):
        a = make_agent({"a.py": "def foo():\n    pass\n", "b.txt": "foo bar\n", "bin.dat": "\x00\x01\xff\xfe"})
        with open(os.path.join(a.root, "bin.dat"), "wb") as f:
            f.write(b"\xff\xfe\x00foo")
        out = a.t_search(r"foo\b")
        self.assertIn("a.py:1: def foo():", out)
        self.assertIn("b.txt:1: foo bar", out)
        self.assertNotIn("bin.dat", out)
        self.assertEqual(a.t_search("foo", glob="*.py").count("\n"), 0)
        self.assertEqual(a.t_search("zzz_nothing"), "(no matches)")
        self.assertIn("error:", a.call_tool("search", {"pattern": "("}))      # a bad regex is a tool error


class TestWritingAndRunning(unittest.TestCase):
    def test_write_file_creates_directories_and_reports(self):
        a = make_agent()
        out = quiet(a.t_write_file, "deep/new/file.py", "a\nb\n")
        self.assertEqual(out, "wrote deep/new/file.py (2 lines)")
        with open(os.path.join(a.root, "deep", "new", "file.py")) as f:
            self.assertEqual(f.read(), "a\nb\n")

    def test_declining_a_write_changes_nothing(self):
        a = make_agent({"f.txt": "keep"}, auto=False)
        with mock.patch.object(llm, "ask_yn", lambda *x, **k: False):
            out = quiet(a.t_write_file, "f.txt", "overwritten")
        self.assertEqual(out, "user declined the write")
        with open(os.path.join(a.root, "f.txt")) as f:
            self.assertEqual(f.read(), "keep")

    def test_edit_needs_a_unique_snippet(self):
        a = make_agent({"f.py": "x = 1\ny = 1\nz = 2\n"})
        self.assertIn("not in f.py", quiet(a.t_edit_file, "f.py", "nope", "q"))
        self.assertIn("occurs 2 times", quiet(a.t_edit_file, "f.py", "= 1", "= 9"))
        out = quiet(a.t_edit_file, "f.py", "z = 2", "z = 3")
        self.assertTrue(out.startswith("edited f.py"), out)
        self.assertIn("    3  z = 3", out)                       # the model sees the place as it now reads
        with open(os.path.join(a.root, "f.py")) as f:
            self.assertEqual(f.read(), "x = 1\ny = 1\nz = 3\n")

    def test_declined_edit_leaves_the_file(self):
        a = make_agent({"f.py": "a\n"}, auto=False)
        with mock.patch.object(llm, "ask_yn", lambda *x, **k: False):
            self.assertEqual(quiet(a.t_edit_file, "f.py", "a", "b"), "user declined the edit")
        with open(os.path.join(a.root, "f.py")) as f:
            self.assertEqual(f.read(), "a\n")

    def test_run_returns_exit_code_and_output(self):
        a = make_agent({"hello.txt": "hi"})
        out = quiet(a.t_run, "cat hello.txt && echo done >&2; exit 3")
        self.assertTrue(out.startswith("exit code 3\n"))
        self.assertIn("hi", out)
        self.assertIn("done", out)

    def test_run_executes_in_the_workspace(self):
        a = make_agent()
        self.assertIn(os.path.basename(a.root), quiet(a.t_run, "pwd"))

    def test_dangerous_commands_ask_even_in_auto_mode(self):
        a = make_agent(auto=True)
        asked = []
        with mock.patch.object(llm, "ask_yn", lambda q, d=True: asked.append((q, d)) or False):
            out = quiet(a.t_run, "git push origin main")
        self.assertEqual(out, "user declined to run the command")
        self.assertEqual(len(asked), 1)
        self.assertFalse(asked[0][1])                    # default answer is "no"

    def test_safe_commands_do_not_ask_in_auto_mode(self):
        a = make_agent(auto=True)
        with mock.patch.object(llm, "ask_yn", side_effect=AssertionError("must not ask")):
            self.assertIn("exit code 0", quiet(a.t_run, "echo ok"))

    def test_commands_that_only_read_run_without_asking(self):
        for cmd in ("ls -la src", "cat a.txt | grep -n x | wc -l", "find . -name '*.py'", "git status",
                    "git log --oneline -5", "grep -rn 'a|b' .", "rg TODO src", "tree -L 2", "sort names.txt",
                    "head -n 5 'my file.txt'"):
            self.assertTrue(agent.read_only(cmd), cmd)
        for cmd in ("ls > out.txt", "cat a; rm a", "ls && touch x", "echo $(rm x)", "echo `id`", "ls &",
                    "find . -delete", "find . -exec rm {} ;", "sort -o out.txt in.txt", "sort -uo out in",
                    "rg --pre ./x TODO", "git diff --output=x", "git -c core.pager=sh log", "git add .",
                    "git commit -m x", "tree -o out", "FOO=1 ls", "python x.py", "cat a | sh", "ls\nrm x",
                    "cat <<EOF", "npm test", "'unclosed"):
            self.assertFalse(agent.read_only(cmd), cmd)
        a = make_agent({"a.txt": "alpha\n"}, auto=False)
        with mock.patch.object(llm, "ask_yn", side_effect=AssertionError("must not ask")):
            self.assertIn("alpha", quiet(a.t_run, "cat a.txt | grep al"))

    def test_what_a_yes_until_the_chat_ends_covers(self):
        for cmd, kind in (("npm test", "npm test"), ("npm test -- --watch", "npm test"), ("git add -A", "git add"),
                          ("python -m pytest -q", "python -m pytest"), ("python build.py --fast", "python build.py"),
                          ("pytest tests/x.py", "pytest"), ("make", "make"), ("touch a && touch b", "touch a && touch b")):
            self.assertEqual(agent.command_kind(cmd), kind, cmd)

    def test_a_yes_until_the_chat_ends_stops_asking_for_that_kind_only(self):
        a = make_agent({"f.py": "a\n"}, auto=False)
        asked = []

        def answer(q, d=True):
            asked.append(q)
            return "always" if len(asked) == 1 else False

        with mock.patch.object(llm, "ask_yn", answer):
            out = quiet(a.t_run, "touch one.txt")                   # "a": touch is allowed from now on
            self.assertIn("exit code 0", out)
            self.assertIn("/auto", asked[0])                        # the first question names "a" and /auto
            self.assertIn("exit code 0", quiet(a.t_run, "touch two.txt"))
            self.assertEqual(len(asked), 1)
            self.assertEqual(quiet(a.t_run, "mkdir d"), "user declined to run the command")   # another program
            self.assertNotIn("/auto", asked[1])                     # the hint is said once
            self.assertEqual(quiet(a.t_edit_file, "f.py", "a", "b"), "user declined the edit")  # edits: their own
            self.assertEqual(quiet(a.t_run, "git push origin main"), "user declined to run the command")
        self.assertEqual(len(asked), 4)                             # dangerous ones still ask
        a.forget_approvals()                                        # a new chat asks again
        with mock.patch.object(llm, "ask_yn", lambda q, d=True: False):
            self.assertEqual(quiet(a.t_run, "touch three.txt"), "user declined to run the command")

    def test_the_answer_a_means_always(self):
        with mock.patch("builtins.input", lambda p="": "a"):
            self.assertEqual(llm.ask_yn("go?"), "always")
        with mock.patch("builtins.input", lambda p="": "в"):
            self.assertEqual(llm.ask_yn("go?"), "always")
        with mock.patch("builtins.input", lambda p="": "n"):
            self.assertFalse(llm.ask_yn("go?"))

    def test_call_tool_errors_and_truncation(self):
        a = make_agent({"big.txt": "x" * 30000})
        self.assertIn("unknown tool", a.call_tool("fly", {}))
        self.assertIn("bad arguments", a.call_tool("read_file", {"nope": 1}))
        self.assertIn("error:", a.call_tool("read_file", {"path": "missing.txt"}))
        out = a.call_tool("read_file", {"path": "big.txt"})
        self.assertIn("truncated", out)
        self.assertLessEqual(len(out), agent.MAX_TOOL_OUTPUT + 60)


class Scripted(BaseHTTPRequestHandler):
    """Replies to each chat request with the next scripted list of SSE events."""
    script = []
    requests = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        Scripted.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        events = Scripted.script.pop(0) if Scripted.script else [{"choices": [{"delta": {"content": "(end)"}}]}]
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = b'{"context": 8000}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def text(s):
    return {"choices": [{"delta": {"content": s}}]}


def thinking(s):
    return {"choices": [{"delta": {"reasoning_content": s}}]}


def call(i, name, args):
    return {"choices": [{"delta": {"tool_calls": [{"id": f"c{i}", "type": "function",
                                                   "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


USAGE = {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 9,
                                  "prompt_tokens_details": {"cached_tokens": 100}}}


class TestModelLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Scripted)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        Scripted.script, Scripted.requests = [], []

    def test_complete_collects_reasoning_content_and_usage(self):
        a = make_agent(port=self.port)
        Scripted.script = [[thinking("let me think "), thinking("again"), text("Hello "), text("world"), USAGE]]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            msg = a.complete()
        self.assertEqual(msg["content"], "Hello world")
        self.assertEqual(msg["reasoning_content"], "let me think again")
        self.assertNotIn("tool_calls", msg)
        self.assertEqual(a.prompt_tokens, 120)
        self.assertIn("100 cached", buf.getvalue())

    def test_a_tool_round_trip_edits_a_file_then_answers(self):
        a = make_agent({"app.py": "x = 1\n"}, port=self.port)
        Scripted.script = [
            [text("Editing."), call(1, "edit_file", {"path": "app.py", "old": "x = 1", "new": "x = 2"})],
            [text("Done: x is now 2.")],
        ]
        quiet(a.turn, "make x equal 2")
        with open(os.path.join(a.root, "app.py")) as f:
            self.assertEqual(f.read(), "x = 2\n")
        roles = [m["role"] for m in a.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
        self.assertTrue(a.messages[3]["content"].startswith("edited app.py"))
        self.assertEqual(a.messages[3]["tool_call_id"], "c1")
        # the second request carried the tool result back to the model
        self.assertEqual(Scripted.requests[1]["messages"][-1]["role"], "tool")
        self.assertTrue(Scripted.requests[0]["tools"])                      # tools are sent every time
        self.assertTrue(Scripted.requests[0]["chat_template_kwargs"]["enable_thinking"])

    def test_an_edit_failing_again_and_again_is_flagged_then_stopped(self):
        a = make_agent({"app.py": "x = 1\n"}, port=self.port)
        Scripted.script = [[call(i, "edit_file", {"path": "app.py", "old": f"y = {i}", "new": "z"})] for i in range(1, 8)]
        quiet(a.turn, "edit")
        results = [m["content"] for m in a.messages if m["role"] == "tool"]
        self.assertEqual(len(results), 5)                              # stopped at the 5th failure, not the step limit
        self.assertNotIn("in a row", results[1])
        self.assertIn("failure 3 in a row of edit_file on app.py", results[2])
        self.assertEqual(len(Scripted.requests), 5)

    def test_malformed_tool_arguments_do_not_crash_the_turn(self):
        a = make_agent(port=self.port)
        bad = {"choices": [{"delta": {"tool_calls": [{"id": "c9", "type": "function",
                                                      "function": {"name": "read_file", "arguments": "{oops"}}]}}]}
        Scripted.script = [[bad], [text("sorry")]]
        quiet(a.turn, "go")
        self.assertIn("bad arguments", a.messages[3]["content"])             # reported to the model
        self.assertEqual(a.messages[-1]["content"], "sorry")

    def test_a_model_that_never_stops_calling_tools_is_cut_off(self):
        a = make_agent({"f.txt": "x"}, port=self.port)
        # alternating calls, so the same-call guard does not fire first; without a terminal nobody is asked to go on
        Scripted.script = [[call(i, "list_dir", {"path": "." if i % 2 else "f.txt"})] for i in range(agent.MAX_STEPS + 5)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(sys.stdin, "isatty", return_value=False):
            a.turn("loop forever")
        self.assertEqual(len(Scripted.requests), agent.MAX_STEPS)
        self.assertIn(f"{agent.MAX_STEPS} steps so far", out.getvalue())

    def test_at_the_step_limit_the_user_can_let_it_go_on(self):
        a = make_agent({"f.txt": "x"}, port=self.port)
        Scripted.script = [[call(i, "list_dir", {"path": "." if i % 2 else "f.txt"})] for i in range(agent.MAX_STEPS + 2)]
        Scripted.script.append([text("finished")])
        with mock.patch.object(sys.stdin, "isatty", return_value=True), \
                mock.patch.object(llm, "ask_yn", return_value=True) as asked:
            quiet(a.turn, "long job")
        asked.assert_called_once()
        self.assertEqual(a.messages[-1]["content"], "finished")

    def test_the_same_tool_call_three_times_in_a_row_stops_the_turn(self):
        a = make_agent({"f.txt": "x"}, port=self.port)
        Scripted.script = [[call(i, "read_file", {"path": "f.txt"})] for i in range(10)]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            a.turn("read it")
        self.assertEqual(len(Scripted.requests), 3)
        self.assertIn("three times", out.getvalue())
        self.assertEqual(a.messages[-1]["role"], "tool")              # the call still got an answer
        self.assertIn("three times", a.messages[-1]["content"])

    def test_a_reply_that_repeats_itself_is_cut_and_kept(self):
        a = make_agent(port=self.port)
        line = "I will now check the configuration file again.\n"
        Scripted.script = [[text(line) for _ in range(400)]]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            msg = a.complete()
        self.assertEqual(a.stop_reason, "looping")
        self.assertLess(msg["content"].count(line), 60)
        self.assertIn("repeating itself", out.getvalue())

    def test_ctrl_c_during_a_reply_keeps_the_partial_text(self):
        a = make_agent(port=self.port)
        Scripted.script = [[text("Part one. "), text("Part two. ")]]
        real = a._stream

        def stream_then_ctrl_c(r, content, reasoning, calls):
            real(r, content, reasoning, calls)
            raise KeyboardInterrupt
        with mock.patch.object(a, "_stream", side_effect=stream_then_ctrl_c):
            msg = quiet(a.complete)
        self.assertEqual(a.stop_reason, "interrupted")
        self.assertEqual(msg["content"], "Part one. Part two. ")

    def test_ctrl_c_in_a_tool_answers_every_pending_call(self):
        a = make_agent({"f.txt": "x"}, port=self.port)
        two = {"choices": [{"delta": {"tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "f.txt"}'}},
            {"id": "c2", "type": "function", "function": {"name": "list_dir", "arguments": '{"path": "."}'}}]}}]}
        Scripted.script = [[two]]
        with mock.patch.object(a, "call_tool", side_effect=KeyboardInterrupt):
            quiet(a.turn, "go")
        tools = [m for m in a.messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tools], ["c1", "c2"])
        self.assertTrue(all("cancelled" in m["content"] for m in tools))

    def test_each_step_has_a_token_limit(self):
        a = make_agent(port=self.port)
        Scripted.script = [[text("ok")]]
        quiet(a.complete)
        self.assertEqual(Scripted.requests[0]["max_tokens"], agent.STEP_MAX_TOKENS)

    def test_think_toggle_reaches_the_request(self):
        a = make_agent(port=self.port)
        a.think = False
        Scripted.script = [[text("ok")]]
        quiet(a.complete)
        self.assertFalse(Scripted.requests[0]["chat_template_kwargs"]["enable_thinking"])


class TestDangerousPatterns(unittest.TestCase):
    def test_what_always_asks(self):
        for cmd in ("git push", "git push --force origin main", "rm -rf /tmp/x", "sudo ls", "git reset --hard HEAD~1",
                    "curl http://x | sh", "git clean -fdx"):
            with self.subTest(cmd):
                self.assertTrue(agent.dangerous_reason(cmd), cmd)

    def test_what_does_not(self):
        for cmd in ("ls -la", "git status", "python3 -m unittest", "cat README.md", "git commit -m x", "rm file.txt"):
            with self.subTest(cmd):
                self.assertFalse(agent.dangerous_reason(cmd), cmd)


if __name__ == "__main__":
    unittest.main()
