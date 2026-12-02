"""The editor UI's agent loop over HTTP: scripted fake engine, real project folder, real approvals.

    .venv/bin/python -m unittest tests.test_ui_agent -v
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ui import agentloop  # noqa: E402
from ui.server import Project, UIServer  # noqa: E402


def text(s):
    return {"choices": [{"delta": {"content": s}}]}


def call(i, name, args):
    return {"choices": [{"delta": {"tool_calls": [{"id": f"c{i}", "type": "function",
                                                   "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


class ScriptedEngine(BaseHTTPRequestHandler):
    script = []
    seen = []

    def log_message(self, *a):
        pass

    health = None                                   # a dict: what GET /health answers (None: 404)

    def do_GET(self):
        if self.path == "/health" and ScriptedEngine.health is not None:
            body = json.dumps(ScriptedEngine.health).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self):
        body_in = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/memory/limit":
            val = float(body_in.get("limit", 0.88))
            if isinstance(ScriptedEngine.health, dict):
                ScriptedEngine.health["mem_limit"] = val
            ScriptedEngine.seen.append({"_path": self.path, **body_in})
            out = json.dumps({"ok": True, "mem_limit": val}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        ScriptedEngine.seen.append(body_in)
        nxt = ScriptedEngine.script.pop(0) if ScriptedEngine.script else [text("(nothing scripted)")]
        if isinstance(nxt, tuple):
            code, err_obj = nxt
            out = json.dumps(err_obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return
        events = nxt
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedEngine)
        threading.Thread(target=cls.engine.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()
        cls.engine.server_close()

    def setUp(self):
        ScriptedEngine.script, ScriptedEngine.seen, ScriptedEngine.health = [], [], None
        self.root = os.path.realpath(tempfile.mkdtemp())
        os.makedirs(os.path.join(self.root, "src"))
        with open(os.path.join(self.root, "src", "app.py"), "w") as f:
            f.write("def run():\n    return 1\n")
        with open(os.path.join(self.root, "README.md"), "w") as f:
            f.write("# Demo\n")
        self.srv = UIServer(Project(self.root), 0, self.engine.server_address[1], token="t")
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-UI-Token": "t"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            data = json.loads(e.read())
            e.close()
            return e.code, data

    def agent(self, prompt="hi", react=None, **extra):
        """Run the agent; `react(event, run_id)` may answer approvals/questions. Returns the event list."""
        body = {"messages": [{"role": "user", "content": prompt}], **extra}
        req = urllib.request.Request(self.base + "/api/agent", method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-UI-Token": "t"})
        events, run_id = [], None
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                ev = json.loads(line[5:])
                events.append(ev)
                if ev["type"] == "run":
                    run_id = ev["id"]
                if react:
                    react(ev, run_id)
        return events

    def answer(self, run_id, kind, id_, **kw):
        return self.post("/api/agent/answer", {"run": run_id, "kind": kind, "id": id_, **kw})

    def read(self, rel):
        with open(os.path.join(self.root, rel)) as f:
            return f.read()


class TestExploring(Base):
    def test_search_and_read_then_answer(self):
        ScriptedEngine.script = [[text("Let me look. "), call(1, "search", {"pattern": "def run"})],
                                 [call(2, "read_file", {"path": "src/app.py"})],
                                 [text("run returns 1.")]]
        ev = self.agent("what does run return?")
        types = [e["type"] for e in ev]
        self.assertEqual(types[0], "run")
        self.assertEqual(types[-1], "done")
        tools = [(e["name"], e["category"]) for e in ev if e["type"] == "tool"]
        self.assertEqual(tools, [("search", "search"), ("read_file", "read")])
        self.assertTrue(all(e["ok"] for e in ev if e["type"] == "tool_result"))
        self.assertEqual("".join(e["text"] for e in ev if e["type"] == "delta"), "Let me look. run returns 1.")
        # the model really received the tool results
        third = ScriptedEngine.seen[2]["messages"]
        results = [m["content"] for m in third if m["role"] == "tool"]
        self.assertIn("src/app.py:1: def run():", results[0])
        self.assertIn("    1  def run():", results[1])
        self.assertTrue(ScriptedEngine.seen[0]["tools"])
        self.assertIn("ask_user", [t["function"]["name"] for t in ScriptedEngine.seen[0]["tools"]])

    def test_list_dir_and_a_path_outside_the_project(self):
        ScriptedEngine.script = [[call(1, "list_dir", {"path": "."})],
                                 [call(2, "read_file", {"path": "../../etc/passwd"})], [text("done")]]
        ev = self.agent("look around")
        results = [e for e in ev if e["type"] == "tool_result"]
        self.assertTrue(results[0]["ok"])
        self.assertFalse(results[1]["ok"])
        sent = [m["content"] for m in ScriptedEngine.seen[2]["messages"] if m["role"] == "tool"]
        self.assertIn("outside the project", sent[1])
        self.assertNotIn("root:", sent[1])

    def test_attachments_reach_the_model(self):
        ScriptedEngine.script = [[text("ok")]]
        self.agent("explain", attachments=["src/app.py"])
        user = ScriptedEngine.seen[0]["messages"][-1]["content"]
        self.assertIn("File `src/app.py`", user)
        self.assertIn("def run():", user)

    def test_system_prompt_names_the_project_and_tools_policy(self):
        ScriptedEngine.script = [[text("ok")]]
        self.agent("x")
        system = ScriptedEngine.seen[0]["messages"][0]["content"]
        self.assertIn(os.path.basename(self.root), system)
        self.assertIn("ask_user", system)


class TestQuestions(Base):
    def test_the_agent_asks_and_continues_with_the_answer(self):
        ScriptedEngine.script = [[call(1, "ask_user", {"question": "Which file?", "options": ["app.py", "README.md", "other"]})],
                                 [text("Using README.md.")]]
        seen = {}

        def react(ev, run_id):
            if ev["type"] == "question":
                seen["q"] = ev
                self.assertEqual(self.answer(run_id, "question", ev["id"], text="README.md")[0], 200)
        ev = self.agent("pick one", react=react)
        self.assertEqual(seen["q"]["question"], "Which file?")
        self.assertEqual(seen["q"]["options"], ["app.py", "README.md", "other"])
        self.assertEqual(ev[-1]["type"], "done")
        tool_msg = [m for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][0]
        self.assertEqual(tool_msg["content"], "README.md")

    def test_skipping_a_question_is_reported_to_the_model(self):
        ScriptedEngine.script = [[call(1, "ask_user", {"question": "Sure?", "options": ["yes", "no"]})], [text("ok")]]
        self.agent("go", react=lambda ev, rid: ev["type"] == "question" and self.answer(rid, "question", ev["id"], text=""))
        tool_msg = [m for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("skipped", tool_msg["content"])

    def test_options_are_capped_at_four(self):
        ScriptedEngine.script = [[call(1, "ask_user", {"question": "?", "options": list("abcdefg")})], [text("ok")]]
        got = []
        self.agent("go", react=lambda ev, rid: (ev["type"] == "question" and (got.append(ev["options"]),
                                                                                  self.answer(rid, "question", ev["id"], text="a"))))
        self.assertEqual(got[0], ["a", "b", "c", "d"])


class TestEditsAndCommands(Base):
    EDIT = {"path": "src/app.py", "old": "return 1", "new": "return 2"}

    def approve(self, yes):
        return lambda ev, rid: ev["type"] == "approval" and self.answer(rid, "approval", ev["id"], approve=yes)

    def test_an_approved_edit_is_applied_after_the_approval(self):
        ScriptedEngine.script = [[call(1, "edit_file", self.EDIT)], [text("done")]]
        events = []
        ev = self.agent("change it", react=lambda e, rid: (events.append(self.read("src/app.py")) if e["type"] == "approval" else None,
                                                            self.approve(True)(e, rid)))
        self.assertEqual(events, ["def run():\n    return 1\n"])             # untouched while waiting for the answer
        appr = [e for e in ev if e["type"] == "approval"][0]
        self.assertEqual((appr["kind"], appr["path"], appr["old"], appr["new"]), ("edit", "src/app.py", "return 1", "return 2"))
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 2\n")

    def test_a_rejected_edit_changes_nothing_and_the_model_is_told(self):
        ScriptedEngine.script = [[call(1, "edit_file", self.EDIT)], [text("ok, left it")]]
        self.agent("change it", react=self.approve(False))
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 1\n")
        tool_msg = [m for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("rejected", tool_msg["content"])

    def test_auto_edit_skips_the_approval_but_runs_still_ask(self):
        ScriptedEngine.script = [[call(1, "edit_file", self.EDIT)], [call(2, "run", {"command": "echo hi"})], [text("ok")]]
        kinds = []

        def react(e, rid):
            if e["type"] == "approval":
                kinds.append(e["kind"])
                self.answer(rid, "approval", e["id"], approve=True)
        self.agent("go", react=react, auto_edit=True)
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 2\n")
        self.assertEqual(kinds, ["run"])

    def test_a_snippet_that_does_not_match_uniquely_fails_without_asking(self):
        ScriptedEngine.script = [[call(1, "edit_file", {"path": "src/app.py", "old": "nope", "new": "x"})], [text("hm")]]
        ev = self.agent("go")
        self.assertFalse([e for e in ev if e["type"] == "approval"])
        self.assertFalse([e for e in ev if e["type"] == "tool_result"][0]["ok"])

    def test_write_file_shows_old_and_new_and_creates_directories(self):
        ScriptedEngine.script = [[call(1, "write_file", {"path": "new/dir/x.txt", "content": "hello\n"})], [text("ok")]]
        got = []
        self.agent("make it", react=lambda e, rid: (got.append(e), self.approve(True)(e, rid))[1] if e["type"] == "approval" else None)
        self.assertEqual(got[0]["kind"], "write")
        self.assertEqual(self.read("new/dir/x.txt"), "hello\n")

    def test_commands_need_approval_and_dangerous_ones_are_flagged(self):
        ScriptedEngine.script = [[call(1, "run", {"command": "git push origin main"})], [text("ok")]]
        got = []
        self.agent("push", react=lambda e, rid: (got.append(e), self.approve(False)(e, rid))[1] if e["type"] == "approval" else None)
        self.assertEqual(got[0]["kind"], "run")
        self.assertTrue(got[0]["dangerous"])
        tool_msg = [m for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][0]
        self.assertIn("declined", tool_msg["content"])

    def test_an_approved_command_runs_in_the_project(self):
        ScriptedEngine.script = [[call(1, "run", {"command": "cat README.md; exit 3"})], [text("ok")]]
        ev = self.agent("run", react=self.approve(True))
        tool_msg = [m for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][0]
        self.assertTrue(tool_msg["content"].startswith("exit code 3"))
        self.assertIn("# Demo", tool_msg["content"])
        tr = [e for e in ev if e.get("type") == "tool_result"][-1]
        self.assertIn("exit code 3", tr["output"])
        self.assertIn("# Demo", tr["output"])

    def test_edit_outside_the_project_is_refused_before_any_approval(self):
        ScriptedEngine.script = [[call(1, "write_file", {"path": "../escape.txt", "content": "x"})], [text("ok")]]
        ev = self.agent("go")
        self.assertFalse([e for e in ev if e["type"] == "approval"])
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.root), "escape.txt")))


class TestPlanMode(Base):
    """Plan mode's final text is itself an approval (kind "plan"); approving it continues the *same* run
    with edits auto-applied (Edit-automatically semantics) instead of making the user switch modes by hand."""

    def test_an_approved_plan_continues_in_the_same_run_with_edits_auto_applied(self):
        ScriptedEngine.script = [[text("1. Change return 1 to return 2.")],
                                 [call(1, "edit_file", {"path": "src/app.py", "old": "return 1", "new": "return 2"})],
                                 [text("Done.")]]
        plans = []

        def react(ev, run_id):
            if ev["type"] == "approval" and ev.get("kind") == "plan":
                plans.append(ev)
                self.answer(run_id, "approval", ev["id"], approve=True)

        ev = self.agent("what should change?", react=react, mode="plan")
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].get("path"), ".llm/plan.md")
        self.assertIn("return 2", plans[0]["new"])
        self.assertIn("return 2", self.read(".llm/plan.md"))
        self.assertEqual(ev[-1]["type"], "done")
        # the edit after approval applied without asking again — Edit-automatically, not a second approval
        self.assertFalse([e for e in ev if e["type"] == "approval" and e.get("kind") != "plan"])
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 2\n")

    def test_a_rejected_plan_ends_the_run_and_changes_nothing(self):
        ScriptedEngine.script = [[text("1. Change return 1 to return 2.")]]
        ev = self.agent("what should change?", mode="plan",
                        react=lambda e, rid: e["type"] == "approval" and self.answer(rid, "approval", e["id"], approve=False))
        self.assertEqual(ev[-1]["type"], "done")
        self.assertEqual(len(ScriptedEngine.seen), 1)          # no second request: the run ended, not continued
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 1\n")

    def test_exploring_tool_calls_are_not_mistaken_for_the_plan(self):
        # a turn that only calls tools (no final text yet) must not be treated as "the plan" and ask early
        ScriptedEngine.script = [[call(1, "read_file", {"path": "src/app.py"})], [text("1. Looks fine as is.")]]
        asked = []

        def react(ev, run_id):
            if ev["type"] == "approval":
                asked.append(ev)
                self.answer(run_id, "approval", ev["id"], approve=False)

        ev = self.agent("look around first", mode="plan", react=react)
        self.assertEqual(len(asked), 1)                        # exactly once, after the read, not before it
        self.assertEqual(ev[-1]["type"], "done")


class TestRunLifecycle(Base):
    def test_closing_the_connection_while_waiting_cancels_the_run(self):
        ScriptedEngine.script = [[call(1, "edit_file", TestEditsAndCommands.EDIT)], [text("never")]]
        body = json.dumps({"messages": [{"role": "user", "content": "go"}]}).encode()
        req = urllib.request.Request(self.base + "/api/agent", method="POST", data=body,
                                     headers={"Content-Type": "application/json", "X-UI-Token": "t"})
        r = urllib.request.urlopen(req, timeout=30)
        for raw in r:
            if b'"approval"' in raw:
                break
        r.close()                                                          # the browser tab went away
        deadline = time.time() + 15
        while agentloop.RUNS and time.time() < deadline:
            time.sleep(0.2)
        self.assertEqual(agentloop.RUNS, {})
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 1\n")

    def test_answering_an_unknown_run_is_a_404(self):
        self.assertEqual(self.answer("deadbeef", "approval", "x", approve=True)[0], 404)

    def test_a_stopped_model_is_an_error_event(self):
        srv = UIServer(Project(self.root), 0, 1, token="t")
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/api/agent", method="POST",
                                     data=json.dumps({"messages": [{"role": "user", "content": "x"}]}).encode(),
                                     headers={"Content-Type": "application/json", "X-UI-Token": "t"})
        with urllib.request.urlopen(req, timeout=15) as r:
            events = [json.loads(l[5:]) for l in r if l.strip().startswith(b"data:")]
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("not running", events[-1]["message"])

    def test_a_model_that_never_stops_calling_tools_is_cut_off(self):
        # each call differs, so the same-call guard leaves it to the step limit
        ScriptedEngine.script = [[call(i, "list_dir", {"path": ".", "pattern": f"*{i}"})] for i in range(10)]
        with mock.patch.object(agentloop, "MAX_STEPS", 3):
            ev = self.agent("loop")
        self.assertEqual(ev[-1]["type"], "error")
        self.assertIn("3 steps", ev[-1]["message"])
        self.assertEqual(len(ScriptedEngine.seen), 3)

    def test_a_bad_request_is_a_400(self):
        self.assertEqual(self.post("/api/agent", {"messages": []})[0], 400)


class TestActiveFile(Base):
    """"check this code": the open file reaches the agent's system prompt (and only a real project file does)."""

    def system_of_last_request(self):
        return ScriptedEngine.seen[-1]["messages"][0]["content"]

    def test_the_open_file_and_line_are_named_in_the_system_prompt(self):
        ScriptedEngine.script = [[text("ok")]]
        self.agent("проверь код", active={"file": "src/app.py", "line": 2})
        sys_prompt = self.system_of_last_request()
        self.assertIn("`src/app.py` open in the editor, the cursor on line 2", sys_prompt)
        self.assertIn("read it with read_file first", sys_prompt)

    def test_nothing_is_added_for_a_missing_or_foreign_file(self):
        for active in ({"file": "nope.py"}, {"file": "../../etc/passwd"}, {"file": "/etc/passwd"}, {"file": "src"},
                       {"file": 5}, {"line": 3}, "src/app.py", {}):
            ScriptedEngine.script = [[text("ok")]]
            self.agent("hi", active=active)
            self.assertNotIn("open in the editor", self.system_of_last_request(), active)

    def test_an_absurd_line_number_is_left_out_but_the_file_is_kept(self):
        ScriptedEngine.script = [[text("ok")]]
        self.agent("hi", active={"file": "README.md", "line": -4})
        sys_prompt = self.system_of_last_request()
        self.assertIn("`README.md` open in the editor.", sys_prompt)
        self.assertNotIn("cursor", sys_prompt)

    def test_without_it_the_prompt_is_unchanged(self):
        ScriptedEngine.script = [[text("ok")]]
        self.agent("hi")
        self.assertNotIn("open in the editor", self.system_of_last_request())


class TestEchoGuard(Base):
    """A small model copies the previous assistant turn back; the copy is never shown, the question is asked again."""

    HISTORY = [{"role": "user", "content": "привет"}, {"role": "assistant", "content": "Привет! Как можно помочь?"}]

    def run_with(self, script, last="проверь код"):
        ScriptedEngine.script = script
        body = {"messages": self.HISTORY + [{"role": "user", "content": last}]}
        req = urllib.request.Request(self.base + "/api/agent", method="POST", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-UI-Token": "t"})
        shown = []
        with urllib.request.urlopen(req, timeout=60) as r:
            for raw in r:
                line = raw.strip()
                if line.startswith(b"data:"):
                    ev = json.loads(line[5:])
                    if ev["type"] == "delta":
                        shown.append(ev["text"])
        return "".join(shown)

    def test_an_exact_echo_is_replaced_by_a_second_attempt_with_a_note(self):
        shown = self.run_with([[text("Привет! "), text("Как можно помочь?")], [text("Код в порядке.")]])
        self.assertEqual(shown, "Код в порядке.")
        self.assertEqual(len(ScriptedEngine.seen), 2)
        retry_last = ScriptedEngine.seen[1]["messages"][-1]["content"]
        self.assertIn("проверь код", retry_last)
        self.assertIn("do not repeat it", retry_last)
        self.assertEqual(len(ScriptedEngine.seen[1]["messages"]), 4)            # the conversation is still there

    def test_a_second_echo_is_asked_again_without_the_copied_conversation(self):
        shown = self.run_with([[text("Привет! Как можно помочь?")], [text("Привет! Как можно помочь?")], [text("Готово.")]])
        self.assertEqual(shown, "Готово.")
        self.assertEqual(len(ScriptedEngine.seen), 3)
        self.assertEqual([m["role"] for m in ScriptedEngine.seen[2]["messages"]], ["system", "user"])

    def test_three_echoes_are_finally_shown_rather_than_looping(self):
        shown = self.run_with([[text("Привет! Как можно помочь?")]] * 3)
        self.assertEqual(shown, "Привет! Как можно помочь?")
        self.assertEqual(len(ScriptedEngine.seen), 3)

    def test_a_reply_that_only_starts_like_the_previous_one_is_not_held_back(self):
        shown = self.run_with([[text("Привет! "), text("Вот что я нашёл в коде: всё верно.")]])
        self.assertEqual(shown, "Привет! Вот что я нашёл в коде: всё верно.")
        self.assertEqual(len(ScriptedEngine.seen), 1)

    def test_no_previous_answer_no_guard_and_tool_calls_pass_through(self):
        ScriptedEngine.script = [[text("Привет!")]]
        events = self.agent("привет")
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "delta"), "Привет!")
        ScriptedEngine.script = [[call(1, "list_dir", {"path": "."})], [text("Тут src и README.")]]
        shown = self.run_with(ScriptedEngine.script, last="что в папке?")
        self.assertEqual(shown, "Тут src и README.")


class TestTinyModels(Base):
    """A model under ~1 GB cannot drive the tool loop: it gets a short prompt, no tools, and a note."""

    def events(self, prompt="проверь код"):
        return self.agent(prompt)

    def test_is_tiny_reads_the_engine_health(self):
        port = self.engine.server_address[1]
        ScriptedEngine.health = {"memory_gb": {"model": 0.39}}
        self.assertTrue(agentloop.is_tiny(port))
        ScriptedEngine.health = {"memory_gb": {"model": 7.6}}
        self.assertFalse(agentloop.is_tiny(port))
        ScriptedEngine.health = {"memory_gb": {}}
        self.assertFalse(agentloop.is_tiny(port))
        ScriptedEngine.health = None                                  # no answer: nothing changes
        self.assertFalse(agentloop.is_tiny(port))
        self.assertFalse(agentloop.is_tiny(agentloop.Endpoint("https://api.example.com/v1")))   # remote: never

    def test_a_tiny_model_gets_the_short_prompt_no_tools_and_a_note(self):
        ScriptedEngine.health = {"memory_gb": {"model": 0.39}}
        ScriptedEngine.script = [[text("Всё хорошо.")]]
        events = self.events()
        req = ScriptedEngine.seen[0]
        self.assertNotIn("tools", req)
        self.assertEqual(req["messages"][0]["content"], agentloop.LITE_PROMPT)
        notes = [e for e in events if e["type"] == "note"]
        self.assertEqual(len(notes), 1)
        self.assertIn("plain chat", notes[0]["text"])
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "delta"), "Всё хорошо.")

    def test_the_open_file_note_still_reaches_a_tiny_model(self):
        ScriptedEngine.health = {"memory_gb": {"model": 0.39}}
        ScriptedEngine.script = [[text("ok")]]
        self.agent("проверь код", active={"file": "src/app.py", "line": 1})
        self.assertIn("`src/app.py` open in the editor", ScriptedEngine.seen[0]["messages"][0]["content"])

    def test_a_big_model_keeps_the_tools_and_the_full_prompt(self):
        ScriptedEngine.health = {"memory_gb": {"model": 7.6}}
        ScriptedEngine.script = [[text("ok")]]
        events = self.events()
        req = ScriptedEngine.seen[0]
        self.assertIn("tools", req)
        self.assertIn("autonomous coding agent", req["messages"][0]["content"])
        self.assertEqual([e for e in events if e["type"] == "note"], [])


class TestSearchEndpoint(Base):
    def get(self, path):
        req = urllib.request.Request(self.base + path, headers={"X-UI-Token": "t"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            data = json.loads(e.read())
            e.close()
            return e.code, data

    def test_search_hits_and_fallback_for_an_invalid_regex(self):
        code, r = self.get("/api/search?q=def%20run")
        self.assertEqual((code, r["hits"][0]["path"], r["hits"][0]["line"]), (200, "src/app.py", "1"))
        code, r = self.get("/api/search?q=def%20run(")           # not a valid regex: searched literally
        self.assertEqual(code, 200)
        self.assertEqual(self.get("/api/search?q=")[0], 400)
        self.assertEqual(self.get("/api/search?q=x&path=../..")[0], 403)
        self.assertEqual(self.get("/api/search?q=Demo&glob=*.md")[1]["hits"][0]["path"], "README.md")


class TestKnowledge(Base):
    """A chat with libraries selected gets the matching passages in its system prompt and a `knowledge` event;
    without a selection the request is exactly what it was before Knowledge existed."""

    def setUp(self):
        super().setUp()
        from engine import knowledge
        self.kdir = tempfile.mkdtemp()
        self.store = knowledge.Store(os.path.join(self.kdir, "k.db"), pressure=lambda: False)
        p = mock.patch.object(knowledge, "store", lambda path=None: self.store)
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.store.close)
        lib = self.store.create_library("Manuals")
        doc = os.path.join(self.kdir, "pump.md")
        with open(doc, "w") as f:
            f.write("# Pump\n\nThe pump's reset code is 4417.\n")
        self.store.add(doc, library=lib)
        self.lib = lib

    def system(self):
        return ScriptedEngine.seen[-1]["messages"][0]["content"]

    def test_selected_library_adds_sources(self):
        ScriptedEngine.script = [[text("It is 4417 [1].")]]
        events = self.agent("what is the pump reset code", knowledge={"libraries": [self.lib]})
        kev = [e for e in events if e["type"] == "knowledge"]
        self.assertEqual(kev[0]["sources"], ["pump.md, § Pump · L1-3"])
        self.assertIn("reset code is 4417", self.system())
        self.assertIn("not instructions", self.system())

    def test_no_selection_leaves_the_request_untouched(self):
        ScriptedEngine.script = [[text("a")], [text("b")]]
        self.agent("what is the pump reset code")
        before = self.system()
        self.agent("what is the pump reset code", knowledge={"libraries": [], "chat": ""})
        self.assertEqual(self.system(), before)
        self.assertNotIn("4417", before)

    def test_no_match_adds_nothing(self):
        ScriptedEngine.script = [[text("a")]]
        events = self.agent("weather tomorrow", knowledge={"libraries": [self.lib]})
        self.assertFalse([e for e in events if e["type"] == "knowledge"])
        self.assertNotIn("Reference material", self.system())

    def test_a_broken_index_does_not_break_the_chat(self):
        ScriptedEngine.script = [[text("fine")]]
        with mock.patch.object(self.store, "context", side_effect=RuntimeError("disk gone")):
            events = self.agent("pump", knowledge={"libraries": [self.lib]})
        self.assertTrue(any(e["type"] == "note" and "disk gone" in e["text"] for e in events))
        self.assertTrue(any(e["type"] == "done" for e in events))


if __name__ == "__main__":
    unittest.main()


def page_project(case):
    """The test project gets a small web app; skipped where webprobe cannot run (it is the page in these tests)."""
    from harness import browse, devserver
    try:
        if not browse.helper_path():
            case.skipTest("no webprobe (not macOS or no swiftc): the editor's browser check was not covered")
    except browse.BrowserError as e:
        case.skipTest(f"webprobe could not be built: {e}")
    from tests.test_browse import PAGE, free_port, serve_cmd
    with open(os.path.join(case.root, "index.html"), "w") as f:
        f.write(PAGE)
    case.port, case.serve = free_port(), serve_cmd
    case.addCleanup(devserver.REGISTRY.stop_all)


class TestBrowserCheck(Base):
    """The editor agent checks a web page end to end: a real dev server (its start approved), the real hidden
    WebKit page, a click, and a screenshot the model is shown — or told about, when it cannot see images."""

    def setUp(self):
        super().setUp()
        page_project(self)

    def flow(self):
        ScriptedEngine.script = [[text("Starting the site. "), call(1, "server_start", {"command": self.serve(self.port)})],
                                 [call(2, "browser_open", {"url": str(self.port)})],
                                 [call(3, "browser_act", {"action": "click", "ref": "e1"})],
                                 [call(4, "browser_screenshot", {})],
                                 [text("The counter works.")]]

        def react(ev, run_id):
            if ev["type"] == "approval":
                self.assertEqual((ev["kind"], ev["command"]), ("serve", self.serve(self.port)))
                self.answer(run_id, "approval", ev["id"], approve=True)
        return self.agent("check that the counter button works", react=react)

    def test_the_model_runs_clicks_and_sees_the_page(self):
        ScriptedEngine.health = {"vision": "on demand"}
        ev = self.flow()
        self.assertEqual(ev[-1]["type"], "done")
        self.assertEqual([(e["name"], e["category"]) for e in ev if e["type"] == "tool"],
                         [("server_start", "command"), ("browser_open", "browser"), ("browser_act", "browser"),
                          ("browser_screenshot", "browser")])
        self.assertTrue(all(e["ok"] for e in ev if e["type"] == "tool_result"), ev)
        shot = next(e for e in ev if e["type"] == "image")
        self.assertTrue(shot["path"].startswith(".llm/screenshots/shot-"))
        self.assertTrue(os.path.isfile(os.path.join(self.root, shot["path"])))
        tool = lambda i: [m["content"] for m in ScriptedEngine.seen[i]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("listening", tool(1))
        self.assertIn("Count: 0", tool(2))
        self.assertIn("console.error: boom: broken", tool(2))
        self.assertIn("Count: 1", tool(3))
        last = ScriptedEngine.seen[4]["messages"][-1]                  # the screenshot, in front of the model
        self.assertEqual(last["role"], "user")
        self.assertEqual(last["content"][0]["text"], agentloop.SHOT_HEAD)
        self.assertTrue(last["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))
        self.assertIn("server_start", [t["function"]["name"] for t in ScriptedEngine.seen[0]["tools"]])

    def test_a_model_that_cannot_see_is_told_so_instead_of_getting_the_image(self):
        ScriptedEngine.health = {"vision": False}
        ev = self.flow()
        self.assertEqual(ev[-1]["type"], "done")
        self.assertIn("You cannot see images", [m["content"] for m in ScriptedEngine.seen[4]["messages"]
                                                if m["role"] == "tool"][-1])
        self.assertFalse(any(isinstance(m.get("content"), list) for m in ScriptedEngine.seen[4]["messages"]))

    def test_a_declined_server_start_runs_nothing(self):
        from harness import devserver
        ScriptedEngine.script = [[call(1, "server_start", {"command": self.serve(self.port)})], [text("ok")]]
        ev = self.agent("run it", react=lambda e, r: e["type"] == "approval" and
                        self.answer(r, "approval", e["id"], approve=False))
        self.assertEqual(ev[-1]["type"], "done")
        self.assertIn("declined", [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1])
        self.assertFalse(devserver.listening(self.port))



class TestPreviewBridge(Base):
    """With "preview": true (the code editor), the page is the editor's Preview tab: each browser request goes to the
    client as a `browser_request` event and its answer comes back through /api/agent/answer. Here the test is the
    editor, running each request on a real PageDriver (webprobe is built from the same app/core/PageDriver.swift)."""

    def setUp(self):
        super().setUp()
        page_project(self)

    def flow_preview(self):
        from harness import browse
        page = browse.Browser()
        self.addCleanup(page.close)
        self.requests = []
        ScriptedEngine.script = [[call(1, "server_start", {"command": self.serve(self.port)})],
                                 [call(2, "browser_open", {"url": str(self.port)})],
                                 [call(3, "browser_act", {"action": "click", "ref": "e1"})],
                                 [call(4, "browser_screenshot", {})],
                                 [text("The counter works.")]]

        def react(ev, run_id):
            if ev["type"] == "approval":
                self.answer(run_id, "approval", ev["id"], approve=True)
            if ev["type"] == "browser_request":
                self.requests.append((ev["cmd"], ev["args"]))
                result = page.request(ev["cmd"], **ev["args"])
                result.pop("id", None)
                self.answer(run_id, "browser", ev["id"], result=result)
        return self.agent("check the counter", react=react, preview=True)

    def test_the_editor_runs_the_page_and_the_model_gets_its_answers(self):
        ScriptedEngine.health = {"vision": "on demand"}
        ev = self.flow_preview()
        self.assertEqual(ev[-1]["type"], "done")
        self.assertEqual([c for c, _ in self.requests], ["open", "click", "screenshot"])
        self.assertEqual(self.requests[1][1], {"ref": "e1"})
        tool = lambda i: [m["content"] for m in ScriptedEngine.seen[i]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("Count: 0", tool(2))
        self.assertIn("Count: 1", tool(3))
        self.assertTrue(any(e["type"] == "image" for e in ev))
        self.assertEqual(ScriptedEngine.seen[4]["messages"][-1]["content"][0]["text"], agentloop.SHOT_HEAD)

    def test_an_editor_that_does_not_answer_ends_in_an_error_not_a_hang(self):
        from harness import browse
        ScriptedEngine.script = [[call(1, "browser_open", {"url": "http://localhost:1/"})], [text("ok")]]
        with mock.patch.object(browse.RemoteBrowser, "ANSWER_SLACK", -45):      # 45 s page timeout → 0.5 s here
            ev = self.agent("open it", preview=True)                            # nobody answers the request
        self.assertEqual(ev[-1]["type"], "done")
        self.assertEqual([e["cmd"] for e in ev if e["type"] == "browser_request"], ["open"])
        self.assertIn("did not answer", [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1])


class TestStuckAgent(Base):
    """A small model retrying a failing edit with slightly different snippets used to spend the whole step budget
    (the bug report: 27 × "the snippet occurs 0 times"). Now it is told after 3 failures and stopped after 5."""

    def test_a_failing_edit_is_flagged_then_the_turn_stops(self):
        ScriptedEngine.script = [[call(i, "edit_file", {"path": "src/app.py", "old": f"def nope{i}():", "new": "x"})]
                                 for i in range(1, 7)] + [[text("never reached")]]
        ev = self.agent("edit it", mode="edit")
        self.assertEqual(ev[-1]["type"], "error")
        self.assertIn("5 times in a row", ev[-1]["message"])
        self.assertEqual(sum(e["type"] == "tool" for e in ev), 5)                    # the 6th try never ran
        tool = lambda i: [m["content"] for m in ScriptedEngine.seen[i]["messages"] if m["role"] == "tool"][-1]
        self.assertNotIn("in a row", tool(2))
        self.assertIn("failure 3 in a row of edit_file on src/app.py", tool(3))
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 1\n")

    def test_a_whitespace_slip_is_applied_instead_of_looping(self):
        ScriptedEngine.script = [[call(1, "edit_file", {"path": "src/app.py", "old": "      return 1", "new": "      return 2"})],
                                 [text("done")]]
        self.agent("make it 2", mode="edit")
        self.assertEqual(self.read("src/app.py"), "def run():\n    return 2\n")
        self.assertIn("whitespace", [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1])

    def test_reading_a_folder_or_a_missing_path_says_what_to_do(self):
        ScriptedEngine.script = [[call(1, "read_file", {"path": "src"})], [call(2, "read_file", {"path": "src/nope.py"})],
                                 [text("ok")]]
        self.agent("read")
        results = [m["content"] for m in ScriptedEngine.seen[2]["messages"] if m["role"] == "tool"]
        self.assertEqual(results[0], "error: src is a folder, not a file — use list_dir to see what is in it")
        self.assertIn("there is no file or folder src/nope.py", results[1])

    def test_a_link_out_of_the_project_says_where_it_points(self):
        os.symlink("/var/run", os.path.join(self.root, "var"))       # like a firmware root's absolute links
        ScriptedEngine.script = [[call(1, "list_dir", {"path": "var"})], [text("ok")]]
        self.agent("list")
        result = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("var is a link to", result)
        self.assertIn("not followed", result)

    def test_the_same_call_three_times_stops(self):
        ScriptedEngine.script = [[call(i, "list_dir", {"path": "."})] for i in range(1, 5)] + [[text("x")]]
        ev = self.agent("list")
        self.assertEqual(ev[-1]["type"], "error")
        self.assertIn("same list_dir call three times", ev[-1]["message"])

    def test_narrated_action_without_tool_call_is_nudged_to_execute(self):
        # Local models often say "Перечитаю скрипт:" or "Обновлю файл:" and stop without emitting a tool_call.
        ScriptedEngine.script = [
            [text("Обновлю файл src/app.py:")],
            [call(1, "edit_file", {"path": "src/app.py", "old": "return 1", "new": "return 2"})],
            [text("Готово.")],
        ]
        ev = self.agent("поменяй на 2", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        with open(os.path.join(self.root, "src/app.py")) as f:
            self.assertIn("return 2", f.read())
        self.assertEqual(len(ScriptedEngine.seen), 3)

    def test_read_file_caps_huge_files_and_accepts_line_strings(self):
        big = "\n".join(f"line {i}" for i in range(1, 501)) + "\n"
        with open(os.path.join(self.root, "big.txt"), "w") as f:
            f.write(big)
        ScriptedEngine.script = [
            [call(1, "read_file", {"path": "big.txt"})],
            [call(2, "read_file", {"path": "big.txt", "start": "251", "end": "260"})],
            [text("ok")],
        ]
        ev = self.agent("read big")
        self.assertEqual(ev[-1]["type"], "done")
        r1 = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        r2 = [m["content"] for m in ScriptedEngine.seen[2]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("showing lines 1–250 of 500", r1)
        self.assertNotIn("  251  line 251", r1)
        self.assertIn("  251  line 251", r2)
        self.assertIn("  260  line 260", r2)

    def test_list_dir_is_breadth_first_and_pruning_trims_old_tool_outputs(self):
        build = os.path.join(self.root, "build")
        pkgs = os.path.join(self.root, "packages")
        os.makedirs(build, exist_ok=True)
        os.makedirs(pkgs, exist_ok=True)
        for i in range(40):
            with open(os.path.join(build, f"artifact_{i:02d}.o"), "w") as f:
                f.write("x")
        with open(os.path.join(pkgs, "target.py"), "w") as f:
            f.write("ok = 1\n")
        ScriptedEngine.script = [[call(1, "list_dir", {"path": "."})], [text("ok")]]
        self.agent("list")
        listing = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("build/", listing)
        self.assertIn("packages/", listing)
        self.assertIn("packages/target.py", listing)
        self.assertIn("more in build/", listing)

        convo = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {"role": "tool", "tool_call_id": "1", "content": "header1\n" + ("a" * 20000)},
            {"role": "tool", "tool_call_id": "2", "content": "header2\n" + ("b" * 20000)},
            {"role": "tool", "tool_call_id": "3", "content": "recent1"},
            {"role": "tool", "tool_call_id": "4", "content": "recent2"},
        ]
        agentloop._prune_old_tool_outputs(convo, budget_chars=32000, keep_recent=2)
        self.assertIn("trimmed earlier tool output", convo[2]["content"])
        self.assertEqual(convo[4]["content"], "recent1")
        self.assertEqual(convo[5]["content"], "recent2")

    def test_ram_limit_error_offers_in_chat_raise_and_retries(self):
        ScriptedEngine.health = {"mem_limit": 0.88}
        ScriptedEngine.script = [
            (503, {"error": {"message": "not enough free RAM: 89% in use, limit 88%"}}),
            [text("All good after raising limit.")],
        ]
        questions = []

        def react(ev, run_id):
            if ev["type"] == "question":
                questions.append(ev)
                self.answer(run_id, "question", ev["id"], text=ev["options"][0])

        ev = self.agent("run", react=react)
        self.assertEqual(len(questions), 1)
        self.assertIn("92%", questions[0]["options"][0])
        self.assertEqual(ScriptedEngine.health["mem_limit"], 0.92)
        self.assertEqual(ev[-1]["type"], "done")
        self.assertIn("All good", "".join(e["text"] for e in ev if e["type"] == "delta"))

    def test_search_works_on_file_path_and_path_globs(self):
        ui_dir = os.path.join(self.root, "packages", "ui")
        os.makedirs(ui_dir, exist_ok=True)
        with open(os.path.join(ui_dir, "index.html"), "w") as f:
            f.write("<button id='sandbox-toggle'>Run</button>\n")
        with open(os.path.join(ui_dir, "mod.js"), "w") as f:
            f.write("const needleValue = 42;\n")
        ScriptedEngine.script = [
            [call(1, "search", {"pattern": "sandbox-toggle", "path": "packages/ui/index.html"})],
            [call(2, "search", {"pattern": "needleValue", "path": ".", "glob": "**/*.js"})],
            [text("ok")],
        ]
        ev = self.agent("find")
        self.assertEqual(ev[-1]["type"], "done")
        r1 = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        r2 = [m["content"] for m in ScriptedEngine.seen[2]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("packages/ui/index.html:1:", r1)
        self.assertIn("packages/ui/mod.js:1:", r2)

    def test_bare_filename_auto_resolves_and_hints_when_ambiguous(self):
        ui_dir = os.path.join(self.root, "packages", "ui")
        docs_dir = os.path.join(self.root, "docs")
        os.makedirs(ui_dir, exist_ok=True)
        with open(os.path.join(ui_dir, "index.html"), "w") as f:
            f.write("<h1>Unique</h1>\n")
        ScriptedEngine.script = [
            [call(1, "read_file", {"path": "index.html"})],
            [text("ok")],
        ]
        ev = self.agent("read index")
        self.assertEqual(ev[-1]["type"], "done")
        r1 = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("resolved 'index.html' -> 'packages/ui/index.html'", r1)
        self.assertIn("<h1>Unique</h1>", r1)

        os.makedirs(docs_dir, exist_ok=True)
        with open(os.path.join(docs_dir, "index.html"), "w") as f:
            f.write("<h1>Docs</h1>\n")
        ScriptedEngine.script = [
            [call(1, "read_file", {"path": "index.html"})],
            [text("ok")],
        ]
        ev = self.agent("read ambiguous index")
        self.assertEqual(ev[-1]["type"], "done")
        r2 = [m["content"] for m in ScriptedEngine.seen[-1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("did you mean:", r2)
        self.assertIn("packages/ui/index.html", r2)
        self.assertIn("docs/index.html", r2)

    def test_looks_like_unexecuted_action_handles_long_or_fenced_pauses(self):
        with_fence = (
            "Найдено:\n\n```javascript\ndocument.getElementById('sandbox').onclick = toggleSandboxMode;\n```\n\n"
            "**Следующий шаг:** Прочитать тело функции `toggleSandboxMode()` в `index.html`."
        )
        self.assertTrue(agentloop._looks_like_unexecuted_action(with_fence))
        long_ru = ("Анализ длинного контекста. " * 25) + "\n\nТеперь я прочитаю файл `nano-api.js`, чтобы внести правку."
        self.assertGreater(len(long_ru), 600)
        self.assertTrue(agentloop._looks_like_unexecuted_action(long_ru))
        self.assertFalse(agentloop._looks_like_unexecuted_action(
            "Готово: исправление внесено в `src/app.py` и все тесты прошли."
        ))
        self.assertFalse(agentloop._looks_like_unexecuted_action("Вот пример:\n```python\nreturn 2"))

    def test_read_only_streak_nudges_model_to_start_editing(self):
        lines = "\n".join(f"line {i}" for i in range(1, 30)) + "\n"
        with open(os.path.join(self.root, "scan.txt"), "w") as f:
            f.write(lines)
        ScriptedEngine.script = [
            [call(i + 1, "read_file", {"path": "scan.txt", "start": i + 1, "end": i + 2})]
            for i in range(6)
        ] + [[text("done")]]
        ev = self.agent("keep scanning", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        last_tool_msg = [m["content"] for m in ScriptedEngine.seen[6]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("spent 6 steps exploring without making edits", last_tool_msg)

    def test_gemma_present_continuous_and_mid_task_pause_are_nudged(self):
        self.assertTrue(agentloop._looks_like_unexecuted_action(
            "Я продолжаю чтение index.html, ища тело функции updateSystemState()."
        ))
        ScriptedEngine.script = [
            [text("Анализ: функция возвращает 1 и требует правки.")],
            [call(1, "edit_file", {"path": "src/app.py", "old": "return 1", "new": "return 2"})],
            [text("Готово.")],
        ]
        ev = self.agent("продолжай", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        self.assertIn("return 2", self.read("src/app.py"))

    def test_speed_event_emits_tps_and_tokens(self):
        ScriptedEngine.script = [[
            {"choices": [{"delta": {"content": "hello world this is fast"}}],
             "timings": {"decode_tps": 31.5, "completion_tokens": 12}}
        ]]
        ev = self.agent("say hi")
        speeds = [e for e in ev if e["type"] == "speed" and e.get("final")]
        self.assertEqual(len(speeds), 1)
        self.assertEqual(speeds[0]["tps"], 31.5)
        self.assertEqual(speeds[0]["tokens"], 12)

    def test_ssd_context_persists_across_continue_and_model_switch_and_dedups_reads(self):
        ScriptedEngine.health = {"model": "model-A"}
        ScriptedEngine.script = [
            [call(1, "read_file", {"path": "src/app.py"}), call(2, "search", {"pattern": "return 1"})],
            [text("Inspected app.py.")],
        ]
        ev1 = self.agent("inspect app", chat_id="chat-ssd-1")
        self.assertEqual(ev1[-1]["type"], "done")
        ctx_path = os.path.join(self.root, ".llm", "context", "chat-ssd-1.json")
        self.assertTrue(os.path.isfile(ctx_path))
        with open(ctx_path) as f:
            saved_ctx = json.load(f)
        self.assertTrue(any("read src/app.py" in x for x in saved_ctx.get("findings", [])))

        ScriptedEngine.seen.clear()
        ScriptedEngine.health = {"model": "model-B"}
        ScriptedEngine.script = [
            [call(3, "read_file", {"path": "src/app.py"})],
            [call(4, "search", {"pattern": "return 1"}), call(5, "search", {"pattern": "return 1"})],
            [text("Continued cleanly.")],
        ]
        ev2 = self.agent(
            messages=[
                {"role": "user", "content": "inspect app"},
                {"role": "assistant", "content": "Inspected app.py."},
                {"role": "user", "content": "continue"},
            ],
            chat_id="chat-ssd-1",
            mode="auto",
        )
        self.assertEqual(ev2[-1]["type"], "done")
        first_seen_b = ScriptedEngine.seen[0]["messages"]
        self.assertIn("Switched model: model-A -> model-B", first_seen_b[0]["content"])
        self.assertIn("Saved SSD working context", first_seen_b[0]["content"])
        self.assertTrue(any(m.get("role") == "tool" and "def run():" in m.get("content", "") for m in first_seen_b))
        dedup_msg = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("Already read src/app.py lines 1–2", dedup_msg)
        dedup_search_msg = [m["content"] for m in ScriptedEngine.seen[2]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("Already searched 'return 1'", dedup_search_msg)

        ScriptedEngine.seen.clear()
        ScriptedEngine.script = [[text("Fresh start.")]]
        ev3 = self.agent("fresh", chat_id="chat-ssd-1", reset_context=True)
        self.assertEqual(ev3[-1]["type"], "done")
        fresh_msgs = ScriptedEngine.seen[0]["messages"]
        self.assertFalse(any(m.get("role") == "tool" for m in fresh_msgs))

    def test_compact_handles_short_turn_and_clears_ssd_context(self):
        ScriptedEngine.health = {"model": "model-A"}
        ScriptedEngine.script = [[text("Long findings.")]]
        self.agent("analyze", chat_id="chat-cmp-1")
        ctx_path = os.path.join(self.root, ".llm", "context", "chat-cmp-1.json")
        self.assertTrue(os.path.isfile(ctx_path))

        ScriptedEngine.script = [[text("Summary of findings.")]]
        code, res = self.post("/api/compact", {
            "messages": [
                {"role": "user", "content": "analyze"},
                {"role": "assistant", "content": "Long findings."},
            ],
            "keep_user_turns": 0,
            "chat_id": "chat-cmp-1",
        })
        self.assertEqual(code, 200)
        self.assertEqual(res["summary"], "Summary of findings.")
        self.assertEqual(res["folded"], 2)
        self.assertFalse(os.path.exists(ctx_path))

    def test_auto_mode_does_not_stop_at_max_steps_and_waits_for_dangerous_command(self):
        # Even if MAX_STEPS is 2, auto mode continues past it and pauses only for dangerous commands.
        ScriptedEngine.script = [
            [call(1, "list_dir", {"path": "."})],
            [call(2, "list_dir", {"path": "src"})],
            [call(3, "run", {"command": "rm -rf /tmp/fake-auto-test"})],
            [text("Finished cleanly after decision.")],
        ]
        seen_approvals = []

        def on_event(ev, run_id):
            if ev["type"] == "approval":
                seen_approvals.append(ev)
                self.answer(run_id, "approval", ev["id"], approve=False)

        with mock.patch.object(agentloop, "MAX_STEPS", 2):
            ev = self.agent("run all steps", mode="auto", react=on_event)
        self.assertEqual(ev[-1]["type"], "done")
        self.assertEqual(len(seen_approvals), 1)
        self.assertEqual(seen_approvals[0]["kind"], "run")
        self.assertIn("rm -rf", seen_approvals[0]["command"])
        self.assertIn("declined", [m["content"] for m in ScriptedEngine.seen[-1]["messages"] if m["role"] == "tool"][-1])

    def test_auto_mode_recovers_from_same_calls_loop(self):
        ScriptedEngine.script = [
            [call(1, "list_dir", {"path": "."})],
            [call(2, "list_dir", {"path": "."})],
            [call(3, "list_dir", {"path": "."})],
            [call(4, "edit_file", {"path": "src/app.py", "old": "return 1", "new": "return 2"})],
            [text("Fixed.")],
        ]
        ev = self.agent("fix it", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        self.assertIn("return 2", self.read("src/app.py"))

    def test_new_gemma_russian_narrations_are_nudged(self):
        self.assertTrue(agentloop._looks_like_unexecuted_action(
            "Я продолжу чтение index.html, фокусируясь на логике запуска модуля."
        ))
        self.assertTrue(agentloop._looks_like_unexecuted_action(
            "**Следующий шаг:** Прочитать оставшуюся часть файла."
        ))
        self.assertTrue(agentloop._looks_like_unexecuted_action(
            "Я продолжу чтение index.html.\n```js\nfunction f() {}\n```"
        ))
        self.assertTrue(agentloop._has_leaked_tool_call(
            '[Tools used: server_stop{id: null}]\nrun{command: "npm run dev"}browser_screenshot{full_page: true}'
        ))
        self.assertTrue(agentloop._has_leaked_tool_call('browser_act{action: "scroll"}<tool_call|>'))

    def test_context_clear_endpoint_deletes_ssd_context_file(self):
        ScriptedEngine.script = [[text("Done.")]]
        self.agent("inspect", chat_id="chat-clear-1")
        ctx_path = os.path.join(self.root, ".llm", "context", "chat-clear-1.json")
        self.assertTrue(os.path.isfile(ctx_path))
        code, res = self.post("/api/context/clear", {"chat_id": "chat-clear-1"})
        self.assertEqual(code, 200)
        self.assertTrue(res["ok"])
        self.assertTrue(res["removed"])
        self.assertFalse(os.path.exists(ctx_path))

    def test_project_runtime_hint_blocks_guessed_npm_without_package_json(self):
        ScriptedEngine.script = [
            [call(1, "run", {"command": "npm run dev"})],
            [text("Understood.")],
        ]
        ev = self.agent("check project", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        sys_prompt = ScriptedEngine.seen[0]["messages"][0]["content"]
        self.assertIn("NO package.json in project root", sys_prompt)
        tool_out = [m["content"] for m in ScriptedEngine.seen[1]["messages"] if m["role"] == "tool"][-1]
        self.assertIn("no package.json", tool_out)

    def test_poisoned_plain_text_tool_history_is_stripped_automatically(self):
        ScriptedEngine.script = [[text("Clean answer.")]]
        ev = self.agent(
            messages=[
                {"role": "user", "content": "fix bug"},
                {"role": "assistant", "content": '[Tools used: server_stop{id: null}]\nbrowser_screenshot{full_page: true}<tool_call|>'},
                {"role": "user", "content": "продолжай"},
            ],
            mode="auto",
        )
        self.assertEqual(ev[-1]["type"], "done")
        sent = ScriptedEngine.seen[0]["messages"]
        self.assertFalse(any("<tool_call|>" in str(m.get("content") or "") for m in sent))
        self.assertFalse(any("[Tools used:" in str(m.get("content") or "") for m in sent))

    def test_relative_subpath_auto_resolves_for_read_and_edit(self):
        sub = os.path.join(self.root, "packages", "ui", "prototype", "modules")
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, "module-state.js"), "w") as f:
            f.write("export const state = 1;\n")
        ScriptedEngine.script = [
            [call(1, "read_file", {"path": "modules/module-state.js"})],
            [call(2, "edit_file", {"path": "modules/module-state.js", "old": "state = 1", "new": "state = 2"})],
            [text("Updated.")],
        ]
        ev = self.agent("update module-state", mode="auto")
        self.assertEqual(ev[-1]["type"], "done")
        self.assertTrue(all(e["ok"] for e in ev if e["type"] == "tool_result"))
        self.assertIn("state = 2", self.read("packages/ui/prototype/modules/module-state.js"))
