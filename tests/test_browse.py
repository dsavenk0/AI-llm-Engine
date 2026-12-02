"""The agent's dev servers (harness/devserver.py) and hidden browser (harness/browse.py, app/webprobe).

The WebKit part runs a real page — a small app served from a temporary folder — and skips where the helper
cannot run (not macOS, or no swiftc to build it): the log then says the page checks were not covered.

    .venv/bin/python -m unittest tests.test_browse -v
"""
import json
import os
import platform
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness import browse, devserver  # noqa: E402

PAGE = """<!doctype html><html><head><title>Counter</title></head><body>
<h1>Counter app</h1><p id="count">Count: 0</p>
<button id="inc">Increment</button> <button disabled>Nope</button>
<form id="f"><label for="name">Your name</label> <input id="name" placeholder="name"><button type="submit">Send</button></form>
<p id="greet"></p><div style="display:none"><button>Hidden</button></div>
<a href="two.html">Second page</a>
<script>
let n = 0; document.getElementById('inc').onclick = () => { document.getElementById('count').textContent = 'Count: ' + (++n); };
document.getElementById('f').onsubmit = e => { e.preventDefault();
  document.getElementById('greet').textContent = 'Hello, ' + document.getElementById('name').value + '!'; };
console.error('boom: broken'); fetch('/missing.json');
</script></body></html>"""
TWO = "<!doctype html><title>Two</title><h2>Second</h2><script>notDefined()</script>"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def site():
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "index.html"), "w") as f:
        f.write(PAGE)
    with open(os.path.join(d, "two.html"), "w") as f:
        f.write(TWO)
    return d


def serve_cmd(port):
    code = (
        f"import http.server, socketserver; "
        f"S = type('S', (http.server.ThreadingHTTPServer,), {{'daemon_threads': True, 'server_bind': lambda self: ("
        f"socketserver.TCPServer.server_bind(self), setattr(self, 'server_name', '127.0.0.1'), "
        f"setattr(self, 'server_port', self.server_address[1]))}}); "
        f"s = S(('127.0.0.1', {port}), http.server.SimpleHTTPRequestHandler); "
        f"print('Serving HTTP on 127.0.0.1 port {port} (http://127.0.0.1:{port}/) ...', flush=True); "
        f"s.serve_forever()"
    )
    return f"{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}"


class TestDevServer(unittest.TestCase):
    def setUp(self):
        self.reg = devserver.Registry()
        self.addCleanup(self.reg.stop_all)
        self.dir = site()

    def test_it_waits_for_the_announced_port_reuses_and_stops(self):
        port = free_port()
        s, note = self.reg.start(serve_cmd(port), self.dir, ready_timeout=20)
        self.assertEqual((note, s.port), ("listening", port))       # the port came from the server's own output
        self.assertTrue(devserver.listening(port))
        again, note = self.reg.start(serve_cmd(port), self.dir)
        self.assertIs(again, s)
        self.assertIn("reused", note)
        self.reg.stop(s)
        time.sleep(0.3)
        self.assertFalse(devserver.listening(port))

    def test_a_server_that_dies_at_start_says_so_with_its_output(self):
        s, note = self.reg.start("echo 'Error: cannot find module'; exit 3", self.dir, ready_timeout=5)
        self.assertIn("exited with code 3", note)
        self.assertEqual(s.tail(), ["Error: cannot find module"])

    def test_a_busy_port_and_too_many_servers_are_refused(self):
        port = free_port()
        self.reg.start(serve_cmd(port), self.dir, ready_timeout=20)
        with self.assertRaises(RuntimeError):
            self.reg.start("sleep 30", self.dir, port=port)
        for i in range(devserver.MAX_SERVERS - 1):
            self.reg.start(f"sleep 3{i}", self.dir, ready_timeout=0.3)
        with self.assertRaises(RuntimeError) as ctx:
            self.reg.start("sleep 99", self.dir, ready_timeout=0.3)
        self.assertIn("stop one first", str(ctx.exception))

    def test_an_unused_server_is_stopped_one_in_use_is_kept(self):
        from unittest import mock
        old, used = (self.reg.start(f"sleep 4{i}", self.dir, ready_timeout=0.2)[0] for i in range(2))
        old.used = used.used = time.time() - 120
        self.reg.touch(self.dir)                     # e.g. a browser_act on the project's page
        old.used = time.time() - 120
        with mock.patch.object(devserver, "IDLE_STOP", 60):
            self.reg._reap()
        self.assertEqual(list(self.reg.servers), [used.id])
        self.assertFalse(old.running)

    def test_the_server_ends_when_its_starter_is_killed_outright(self):
        port = free_port()
        code = (f"import sys; sys.path.insert(0, {ROOT!r}); from harness import devserver as D; "
                f"print(D.REGISTRY.start({serve_cmd(port)!r}, {self.dir!r}, ready_timeout=20)[1], flush=True); "
                f"import time; time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        self.assertEqual(p.stdout.readline().strip(), "listening")
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        p.stdout.close()
        deadline = time.time() + 8
        while devserver.listening(port) and time.time() < deadline:
            time.sleep(0.2)
        self.assertFalse(devserver.listening(port), "the watchdog left the dev server running")


class TestAddresses(unittest.TestCase):
    def test_what_counts_as_this_mac(self):
        root = tempfile.mkdtemp()
        for url in ("http://localhost:3000/", "http://127.0.0.1:8000", "http://[::1]:5000/", "http://app.localhost/",
                    "https://localhost:8443/x", "file://" + os.path.join(os.path.realpath(root), "index.html")):
            self.assertTrue(browse.is_local(url, root), url)
        for url in ("https://example.com/", "http://192.168.1.5:3000/", "http://localhost.evil.com/",
                    "file:///etc/passwd", "javascript:alert(1)", "ftp://localhost/"):
            self.assertFalse(browse.is_local(url, root), url)

    def test_short_forms_become_urls(self):
        root = site()
        self.assertEqual(browse.normalize_url("3000"), "http://localhost:3000/")
        self.assertEqual(browse.normalize_url(":5173"), "http://localhost:5173/")
        self.assertEqual(browse.normalize_url("localhost:8080/app"), "http://localhost:8080/app")
        self.assertTrue(browse.normalize_url("index.html", root).startswith("file://"))
        self.assertEqual(browse.normalize_url("example.com"), "https://example.com")
        # a project path written as if absolute (the bug report: file:///packages/…/index.html)
        self.assertEqual(browse.normalize_url("file:///index.html", root),
                         "file://" + os.path.join(os.path.realpath(root), "index.html"))
        self.assertEqual(browse.normalize_url("file:///etc/hosts", root), "file:///etc/hosts")   # a real path stays


class TestFormatting(unittest.TestCase):
    def test_a_page_reads_as_text_elements_and_reported_errors(self):
        r = {"ok": True, "status": 200, "covered_by": "div#cookie",
             "page": {"url": "http://localhost:3000/", "title": "Shop", "text": "Welcome",
                      "scroll": {"y": 0, "height": 2400, "viewport": 800},
                      "elements": [{"ref": "e1", "role": "button", "name": "Buy", "disabled": True},
                                   {"ref": "e2", "role": "textbox", "name": "Email", "value": "a@b.c"},
                                   {"ref": "e3", "role": "checkbox", "name": "Agree", "checked": False}]},
             "events": [{"kind": "console.error", "text": "TypeError: x is undefined"}]}
        text = browse.format_page(r)
        self.assertIn("Page: Shop — http://localhost:3000/ (HTTP 200)", text)
        self.assertIn("Scrolled 0 of 2400 px", text)
        self.assertIn("div#cookie", text)
        self.assertIn('e1 button "Buy" disabled', text)
        self.assertIn('e2 textbox "Email" value="a@b.c"', text)
        self.assertIn('e3 checkbox "Agree" checked=no', text)
        self.assertIn("- console.error: TypeError: x is undefined", text)

    def test_a_failure_is_an_error_line(self):
        self.assertTrue(browse.format_page({"ok": False, "error": "HTTP 404 for x"}).startswith("error: HTTP 404"))


class FakeBrowser:
    def __init__(self):
        self.calls = []

    def request(self, cmd, timeout=60, **args):
        self.calls.append((cmd, args))
        return {"ok": True, "url": args.get("url", ""), "page": {"url": args.get("url", ""), "title": "T", "text": "",
                                                                  "elements": []}, "events": []}

    def close(self):
        pass


class TestSessionRules(unittest.TestCase):
    def session(self, command_ok=True, url_ok=False):
        self.asked = []
        root = site()
        return browse.Session(root, approve_command=lambda c: (self.asked.append(c), command_ok)[1],
                              approve_url=lambda u: (self.asked.append(u), url_ok)[1],
                              registry=devserver.Registry(), browser=FakeBrowser())

    def test_a_server_starts_only_with_a_yes(self):
        s = self.session(command_ok=False)
        self.assertIn("declined", s.server_start("npm run dev"))
        self.assertEqual(self.asked, ["npm run dev"])

    def test_local_pages_open_freely_others_ask_once_per_host(self):
        s = self.session(url_ok=True)
        s.browser_open("3000")
        self.assertEqual(self.asked, [])
        s.browser_open("https://example.com/a")
        s.browser_open("https://example.com/b")
        self.assertEqual(self.asked, ["https://example.com/a"])        # one yes covers the host for the session
        self.assertEqual([c for c, _ in s.browser.calls], ["open", "open", "open"])

    def test_a_no_or_a_file_outside_the_project_does_not_open(self):
        s = self.session(url_ok=False)
        self.assertIn("declined", s.browser_open("https://example.com"))
        self.assertIn("inside the project", s.browser_open("file:///etc/hosts"))
        self.assertEqual(s.browser.calls, [])

    def test_actions_are_checked_before_they_reach_the_page(self):
        s = self.session()
        self.assertIn("needs the ref", s.browser_act("click"))
        self.assertIn("needs a key", s.browser_act("press"))
        self.assertIn("must be one of", s.browser_act("hover", ref="e1"))
        self.assertEqual(s.browser.calls, [])
        s.browser_act("type", ref="e2", text="hi", submit=True)
        self.assertEqual(s.browser.calls, [("type", {"ref": "e2", "text": "hi", "submit": True})])


HELPER = None
if platform.system() == "Darwin":
    try:
        HELPER = browse.helper_path()
    except browse.BrowserError:
        HELPER = None


@unittest.skipUnless(HELPER, "no webprobe here (not macOS, or no swiftc to build app/webprobe): real pages were not checked")
class TestRealPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = site()
        cls.reg = devserver.Registry()
        cls.port = free_port()
        cls.shots = []
        cls.s = browse.Session(cls.root, approve_command=lambda c: True, registry=cls.reg,
                               on_screenshot=lambda p, u: cls.shots.append((p, u)) or "attached")
        out = cls.s.server_start(serve_cmd(cls.port))
        assert "listening" in out, out

    @classmethod
    def tearDownClass(cls):
        cls.s.close()
        cls.reg.stop_all()

    def ref(self, text, name):
        line = next(l for l in text.splitlines() if f'"{name}"' in l)
        return line.split()[0]

    def test_a_user_flow_reads_clicks_types_and_reports_page_errors(self):
        page = self.s.browser_open(str(self.port))
        self.assertIn("Page: Counter", page)
        self.assertIn("(HTTP 200)", page)
        self.assertIn("console.error: boom: broken", page)
        self.assertIn("404", page)                                       # the failed fetch
        self.assertNotIn('"Hidden"', page)                               # a hidden element is not offered
        self.assertIn('"Nope" disabled', page)
        page = self.s.browser_act("click", ref=self.ref(page, "Increment"))
        page = self.s.browser_act("click", ref=self.ref(page, "Increment"))
        self.assertIn("Count: 2", page)
        page = self.s.browser_act("type", ref=self.ref(page, "Your name"), text="Ada", submit=True)
        self.assertIn("Hello, Ada!", page)
        self.assertIn("disabled", self.s.browser_act("click", ref=self.ref(page, "Nope")))
        page = self.s.browser_act("click", ref=self.ref(page, "Second page"))
        self.assertIn("Page: Two", page)
        self.assertIn("notDefined", page)                                # the uncaught exception
        self.assertIn("Page: Counter", self.s.browser_act("back"))
        self.assertIn("take a new snapshot", self.s.browser_act("click", ref="e999"))

    def test_a_screenshot_is_a_real_png_at_css_pixels_and_full_page_grows(self):
        self.s.browser_open(str(self.port))
        out = self.s.browser_screenshot()
        self.assertIn("(1280x800)", out)
        path, url = self.shots[-1]
        with open(path, "rb") as f:
            self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
        self.assertTrue(path.startswith(os.path.join(os.path.realpath(self.root), ".llm", "screenshots")))
        self.s.browser_open(str(self.port), width=390, height=300)
        self.assertIn("(390x", self.s.browser_screenshot(full_page=True))

    def test_a_page_that_does_not_load_is_an_error(self):
        self.assertIn("did not load", self.s.browser_open(str(free_port())))
        self.assertIn("HTTP 404", self.s.browser_open(f"http://localhost:{self.port}/nope.html"))


class TestEditorAgentWiring(unittest.TestCase):
    """ui/agentloop.py: the tools appear, plan mode keeps them read-only, the newest screenshot alone stays."""

    def tools(self, mode="manual"):
        from ui import agentloop
        P = type("P", (), {"root": site(), "rel": lambda self, p: os.path.relpath(p, self.root)})()
        return agentloop.Tools(P, agentloop.Run(), lambda ev: None, mode=mode, browser=True)

    def test_the_tools_are_offered_and_plan_mode_leaves_only_looking(self):
        names = {t["function"]["name"] for t in self.tools().schemas()}
        self.assertTrue({"server_start", "browser_open", "browser_act", "browser_screenshot"} <= names)
        plan = {t["function"]["name"] for t in self.tools("plan").schemas()}
        self.assertTrue({"browser_open", "browser_screenshot", "server_logs"} <= plan)
        self.assertFalse({"server_start", "server_stop", "browser_act"} & plan)

    def test_only_the_newest_screenshot_stays_in_the_conversation(self):
        from ui import agentloop
        d = tempfile.mkdtemp()
        a, b = os.path.join(d, "a.png"), os.path.join(d, "b.png")
        for p in (a, b):
            with open(p, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake")
        convo = [{"role": "user", "content": [{"type": "text", "text": "Screenshot of my app, see"},
                                              {"type": "image_url", "image_url": {"url": "data:,x"}}]}]
        agentloop._show_shots(convo, [a])
        agentloop._show_shots(convo, [b])
        self.assertIsInstance(convo[0]["content"], list)                 # the user's own picture is untouched
        self.assertEqual(convo[1]["content"], agentloop.SHOT_GONE)
        self.assertEqual(convo[2]["content"][0]["text"], agentloop.SHOT_HEAD)
        self.assertTrue(convo[2]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))


class TestTerminalAgent(unittest.TestCase):
    """agent.py (the terminal chat) has the same tools once a project is attached: a scripted model starts the
    server (asked, answered yes), opens and clicks the page and takes a screenshot it is shown by file path."""

    @classmethod
    def setUpClass(cls):
        if not HELPER:
            raise unittest.SkipTest("no webprobe here: the terminal agent's page checks were not covered")
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        class Model(BaseHTTPRequestHandler):
            script, requests, health = [], [], {}

            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"context": 8000, **Model.health}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                Model.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                events = Model.script.pop(0) if Model.script else [{"choices": [{"delta": {"content": "(end)"}}]}]
                body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        cls.Model = Model
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        os.environ.setdefault("LLM_SESSIONS_DIR", tempfile.mkdtemp(prefix="llm-test-chats-"))
        import agent
        import llm
        self.Model.script, self.Model.requests, self.Model.health = [], [], {}
        self.addCleanup(devserver.REGISTRY.stop_all)
        cfg = llm.load_cfg()
        cfg["port"] = self.srv.server_address[1]
        self.asked = []
        self.a = agent.Agent(cfg, site())
        self.a.auto = False
        self.a.ask = lambda q, default=True: (self.asked.append(q), self.answer)[1]
        self.a.say = lambda *a, **k: None
        self.addCleanup(lambda: self.a._browse and self.a._browse.close())
        self.port = free_port()

    @staticmethod
    def call(i, name, args):
        return {"choices": [{"delta": {"tool_calls": [{"id": f"c{i}", "type": "function",
                                                       "function": {"name": name, "arguments": json.dumps(args)}}]}}]}

    def flow(self):
        self.Model.script = [[self.call(1, "server_start", {"command": serve_cmd(self.port)})],
                             [self.call(2, "browser_open", {"url": str(self.port)})],
                             [self.call(3, "browser_act", {"action": "click", "ref": "e1"})],
                             [self.call(4, "browser_screenshot", {})],
                             [{"choices": [{"delta": {"content": "It works."}}]}]]
        self.a.turn("check the counter")
        return [m["content"] for m in self.a.messages if m["role"] == "tool"]

    def test_the_terminal_shows_one_line_per_page_step(self):
        import agent
        page = browse.format_page({"ok": True, "status": 200, "page": {
            "url": "http://localhost:3000/", "title": "Shop", "text": "hi",
            "elements": [{"ref": "e1", "role": "button", "name": "Buy"}, {"ref": "e2", "role": "link", "name": "Home"}]},
            "events": [{"kind": "console.error", "text": "x"}, {"kind": "request", "text": "404 /a"}]})
        self.assertEqual(agent.page_brief(page), "Shop — http://localhost:3000/ (HTTP 200) · 2 elements · ⚠ 2 errors from the page")
        self.assertEqual(agent.page_brief("error: no element e9"), "error: no element e9")
        self.assertTrue(agent.page_brief("Screenshot of x (1280x800) saved as a.png.").startswith("📷 Screenshot of"))

    def test_the_tools_come_with_a_project(self):
        import agent
        import llm
        names = {t["function"]["name"] for t in self.a.tool_schemas()}
        self.assertTrue({"server_start", "browser_open", "browser_act", "browser_screenshot"} <= names)
        self.assertIn("browser_open", self.a.system_prompt())
        bare = agent.Agent(llm.load_cfg(), None)
        self.assertFalse({t["function"]["name"] for t in bare.tool_schemas()} & {"server_start", "browser_open"})

    def test_a_model_that_sees_gets_the_screenshot_by_path(self):
        self.Model.health, self.answer = {"vision": "on demand"}, True
        out = self.flow()
        self.assertEqual(len(self.asked), 1)                              # the server start, nothing else
        self.assertIn("listening", out[0])
        self.assertIn("Count: 0", out[1])
        self.assertIn("Count: 1", out[2])
        shot = self.Model.requests[4]["messages"][-1]
        from ui.agentloop import SHOT_HEAD
        self.assertEqual((shot["role"], shot["content"][0]["text"]), ("user", SHOT_HEAD))
        path = shot["content"][1]["image_url"]["url"]
        self.assertTrue(path.startswith(os.path.join(self.a.root, ".llm", "screenshots")) and os.path.isfile(path))

    def test_a_model_that_cannot_see_is_told_and_a_no_starts_nothing(self):
        self.Model.health, self.answer = {"vision": False}, True
        out = self.flow()
        self.assertIn("You cannot see images", out[3])
        self.assertFalse(any(isinstance(m.get("content"), list) for m in self.a.messages))
        devserver.REGISTRY.stop_all()
        self.answer = False
        self.Model.script = [[self.call(1, "server_start", {"command": serve_cmd(self.port)})],
                             [{"choices": [{"delta": {"content": "ok"}}]}]]
        self.a.turn("start it")
        self.assertIn("declined", [m["content"] for m in self.a.messages if m["role"] == "tool"][-1])
        self.assertFalse(devserver.listening(self.port))


if __name__ == "__main__":
    unittest.main()
