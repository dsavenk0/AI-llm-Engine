"""Check a web interface like a user would: start the dev server, open the page, read it, click, type, look.

The page runs in `webprobe` (app/webprobe), a hidden WebKit view — no browser window, nothing on screen. This
module starts it, speaks its JSON-lines protocol, and turns what it returns into text a model can act on:
the page's visible text, its interactive elements as short refs (e1, e2…), and what the page reported (console
errors, uncaught exceptions, failed requests). A screenshot is saved as a PNG; the agent shows it to a model that
can see images, and describes it with the on-device OCR helper to one that cannot.

`tools(...)` returns {name: (schema, callable)} for an agent's tool loop (ui/agentloop.py, agent.py):
server_start / server_logs / server_stop (harness/devserver.py) and browser_open / browser_act /
browser_screenshot. Pages on this Mac (localhost, 127.0.0.1, *.localhost, a file of the project) open freely;
any other address goes through `approve_url` first.
"""
import ipaddress
import json
import os
import platform
import re
import select
import shutil
import subprocess
import threading
import time
import urllib.parse

from harness import devserver

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repo root, or Resources/llm in the app
SOURCES = [os.path.join(HERE, "app", "webprobe", "main.swift"), os.path.join(HERE, "app", "core", "PageDriver.swift")]
SOURCE = SOURCES[0]
TEXT_BUDGET = 3000          # characters of page text in a tool result
MAX_ELEMENTS = 80           # elements listed in a tool result
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "[::1]"}


class BrowserError(RuntimeError):
    pass


def helper_path(build=True):
    """The webprobe binary: $LLM_WEBPROBE, else bin/webprobe next to the code (the app ships it). In a source
    checkout without it, it is compiled once from app/webprobe when swiftc is there. None if unavailable."""
    p = os.environ.get("LLM_WEBPROBE")
    if p and os.access(p, os.X_OK):
        return p
    out = os.path.join(HERE, "bin", "webprobe")
    newest = max((os.path.getmtime(s) for s in SOURCES if os.path.exists(s)), default=0)
    if os.access(out, os.X_OK) and os.path.getmtime(out) >= newest:
        return out
    if not build or not os.path.exists(SOURCE) or not shutil.which("swiftc"):
        return out if os.access(out, os.X_OK) else None
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run(["swiftc", "-O", "-target", f"{platform.machine()}-apple-macos13.0", "-o", out, *SOURCES],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise BrowserError("could not build the page helper: " + (r.stderr or r.stdout)[-400:])
    return out


def is_local(url, root=None):
    """A page on this Mac: http(s) to localhost / a loopback address / *.localhost, or a file inside `root`."""
    u = urllib.parse.urlsplit(url)
    if u.scheme == "file":
        path = os.path.realpath(urllib.parse.unquote(u.path))
        return bool(root) and (path == os.path.realpath(root) or path.startswith(os.path.realpath(root) + os.sep))
    if u.scheme not in ("http", "https"):
        return False
    host = (u.hostname or "").lower()
    if host in LOCAL_HOSTS or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def normalize_url(url, root=None):
    """"3000" or ":3000" → http://localhost:3000/; "localhost:5173/x" → http://…; a project path → file://."""
    url = str(url or "").strip()
    if not url:
        raise BrowserError("a URL is required")
    if url.isdigit() or (url.startswith(":") and url[1:].isdigit()):
        return f"http://localhost:{url.lstrip(':')}/"
    if url.startswith("file://") and root:           # file:///packages/x.html meaning the project's packages/x.html
        path = urllib.parse.unquote(url[len("file://"):])
        inside = os.path.join(root, path.lstrip("/"))
        if not os.path.exists(path) and os.path.exists(inside):
            return "file://" + urllib.parse.quote(os.path.realpath(inside))
    if "://" not in url:
        if root and os.path.exists(os.path.join(root, url)):
            return "file://" + urllib.parse.quote(os.path.realpath(os.path.join(root, url)))
        return ("http://" if url.split("/")[0].split(":")[0] in LOCAL_HOSTS | {"localhost"} or
                url.split("/")[0].split(":")[0].endswith(".localhost") else "https://") + url
    return url


class Browser:
    """One hidden page, driven over webprobe's stdin/stdout. Started on first use; restarted if it died."""

    def __init__(self, path=None):
        self.path = path
        self.proc = None
        self._n = 0
        self._lock = threading.Lock()

    def _start(self):
        path = self.path or helper_path()
        if not path:
            raise BrowserError("the page helper is not available (it needs macOS with the Xcode command-line tools "
                               "to build app/webprobe, or the LLMBar app, which ships it)")
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        hello = self._readline(20)
        if not hello or not json.loads(hello).get("ready"):
            self.close()
            raise BrowserError("the page helper did not start")

    def _readline(self, timeout):
        fd = self.proc.stdout.fileno()
        buf = b""
        deadline = time.time() + timeout
        while not buf.endswith(b"\n"):
            left = deadline - time.time()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                return None
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            buf += chunk
        return buf.decode("utf-8", "replace")

    def request(self, cmd, timeout=60, **args):
        with self._lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            self._n += 1
            line = json.dumps({"id": self._n, "cmd": cmd, **args}) + "\n"
            try:
                self.proc.stdin.write(line.encode())
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                self.close()
                raise BrowserError("the page helper stopped; try again")
            raw = self._readline(timeout)
            if raw is None:
                self.close()             # a page that hangs the helper: start a fresh one next time
                raise BrowserError(f"the page did not respond within {timeout} s")
            return json.loads(raw)

    def close(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(2)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        p.stdout.close()


class RemoteBrowser:
    """The editor's Preview tab as the page: each request goes to the editor as a `browser_request` event, runs on
    the page the user watches (app/core/PageDriver.swift, the same driver as webprobe) and comes back through the
    run's answers — the way approvals do (ui/agentloop.py Run.wait)."""

    ANSWER_SLACK = 15           # seconds over the page's own timeout: the editor may first open the tab

    def __init__(self, run, emit):
        self.run, self.emit = run, emit
        self._n = 0

    def request(self, cmd, timeout=60, **args):
        self._n += 1
        rid = f"b{self._n}"
        self.emit({"type": "browser_request", "id": rid, "cmd": cmd, "args": args})
        wait = max(0.5, timeout + self.ANSWER_SLACK)
        reply = self.run.wait("browser:" + rid, timeout=wait)
        if reply is None:
            raise BrowserError("the editor's Preview did not answer" + (" (the run was stopped)" if self.run.cancelled
                                                                         else f" within {wait:g} s"))
        return reply

    def close(self):
        pass


def _events(events):
    lines = []
    for e in events or []:
        lines.append(f"- {e.get('kind', 'event')}: {e.get('text', '')}")
    return lines


def format_page(r, budget=TEXT_BUDGET, elements=MAX_ELEMENTS):
    """A webprobe answer as the text a model reads."""
    out = []
    if not r.get("ok"):
        out.append("error: " + str(r.get("error") or "the page action failed"))
    page = r.get("page")
    if page:
        status = f" (HTTP {r['status']})" if r.get("status") else ""
        out.append(f"Page: {page.get('title') or '(no title)'} — {page.get('url') or r.get('url', '')}{status}")
        sc = page.get("scroll") or {}
        if sc.get("height", 0) > sc.get("viewport", 0) + 10:
            out.append(f"Scrolled {sc.get('y', 0)} of {sc.get('height')} px (window {sc.get('viewport')} px high)")
        if r.get("covered_by"):
            out.append(f"Note: another element ({r['covered_by']}) lies over the clicked one — a user could not click it.")
        text = page.get("text") or ""
        out.append("Text:\n" + (text[:budget] + (" …" if len(text) > budget or page.get("truncated") else "") or "(none)"))
        els = page.get("elements") or []
        if els:
            out.append("Elements (use the ref to act on one):")
            for e in els[:elements]:
                bits = [e["ref"], e.get("role", ""), json.dumps(e.get("name", ""), ensure_ascii=False)]
                for k in ("type", "value", "placeholder", "href"):
                    if e.get(k):
                        bits.append(f"{k}={json.dumps(e[k], ensure_ascii=False)}")
                for k in ("checked", "expanded"):
                    if k in e:
                        bits.append(f"{k}={'yes' if e[k] else 'no'}")
                if e.get("disabled"):
                    bits.append("disabled")
                if e.get("offscreen"):
                    bits.append("(scrolled out of view)")
                out.append("  " + " ".join(bits))
            if len(els) > elements:
                out.append(f"  … {len(els) - elements} more")
        else:
            out.append("Elements: none")
    ev = _events(r.get("events"))
    if ev:
        out.append("The page reported:\n" + "\n".join(ev))
    elif page:
        out.append("The page reported no errors.")
    return "\n".join(out)


ACTIONS = ("click", "type", "press", "scroll", "back", "reload")

SCHEMAS = {
    "server_start": {
        "description": "Start a long-running local server in the background and wait until it listens. Check "
                       "package.json or project files first — never guess 'npm run dev' if there is no package.json "
                       "(for static HTML files, prefer browser_open(path) directly or 'python3 -m http.server 8000'). "
                       "A running server with the same command is reused. Stop it when done.",
        "properties": {"command": {"type": "string"},
                       "port": {"type": "integer", "description": "the port it serves on, if known"}},
        "required": ["command"]},
    "server_logs": {
        "description": "The latest output lines of a server started with server_start (errors, requests, rebuilds).",
        "properties": {"id": {"type": "string", "description": "server id; default: the latest"},
                       "lines": {"type": "integer", "description": "how many lines, default 40"}},
        "required": []},
    "server_stop": {
        "description": "Stop a server started with server_start (with no id: all of this project's).",
        "properties": {"id": {"type": "string"}}, "required": []},
    "browser_open": {
        "description": "Open a page in Preview/WebKit — a project HTML file (e.g. path/to/index.html) or an actually "
                       "running local server URL — and read its visible text, interactive element refs (e1, e2…) for "
                       "browser_act, and console/JS errors. If the page requires login credentials you do not have, "
                       "do not guess logins — edit source code directly or ask_user. Optional width/height emulate a viewport.",
        "properties": {"url": {"type": "string"}, "width": {"type": "integer"}, "height": {"type": "integer"}},
        "required": ["url"]},
    "browser_act": {
        "description": "Act on the open page like a user, then read it again: click a ref, type text into a ref "
                       "(submit=true presses Enter), press a key (Enter, Tab, Escape, ArrowDown, PageDown…), scroll "
                       "(dy pixels, or to a ref), go back, or reload. Refs come from the latest page reading.",
        "properties": {"action": {"type": "string", "enum": list(ACTIONS)},
                       "ref": {"type": "string"}, "text": {"type": "string"}, "key": {"type": "string"},
                       "submit": {"type": "boolean"}, "dy": {"type": "integer"}},
        "required": ["action"]},
    "browser_screenshot": {
        "description": "Take a screenshot of the open page to check how it looks (layout, overlap, colours, "
                       "empty or broken areas). full_page=true captures the whole scrollable page.",
        "properties": {"full_page": {"type": "boolean"}}, "required": []},
}


def schema(name):
    s = SCHEMAS[name]
    return {"type": "function", "function": {"name": name, "description": s["description"],
                                             "parameters": {"type": "object", "properties": s["properties"],
                                                            "required": s["required"]}}}


def describe_image(path):
    """Text a model without vision can use for a screenshot: the on-device OCR helper's text and labels."""
    try:
        from engine import documents
        tool = documents.ocr_tool()
        if not tool:
            return ""
        r = subprocess.run([tool, "--describe", path], capture_output=True, text=True, timeout=60)
        info = json.loads((r.stdout or "{}").splitlines()[0])
        parts = []
        if info.get("labels"):
            parts.append("looks like: " + ", ".join(info["labels"][:8]))
        if info.get("text"):
            parts.append("text read from the image:\n" + info["text"][:2000])
        return "\n".join(parts)
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return ""


class Session:
    """The browser tools of one agent: its project, its page, its servers, and how it asks the user."""

    def __init__(self, root, approve_command, approve_url=None, on_screenshot=None, shot_dir=None,
                 registry=None, browser=None):
        self.root = os.path.realpath(root) if root else None
        self.approve_command = approve_command        # (command) -> bool
        self.approve_url = approve_url or (lambda url: False)
        self.on_screenshot = on_screenshot            # (path, url) -> str note for the model, or None
        self.shot_dir = shot_dir or (os.path.join(self.root, ".llm", "screenshots") if self.root else None)
        self.registry = registry or devserver.REGISTRY
        self.browser = browser or Browser()
        self.allowed_hosts = set()                    # non-local hosts the user said yes to, for this session
        self.shots = 0

    def close(self):
        self.browser.close()

    # ── servers ──
    def server_start(self, command, port=None, **_):
        command = str(command or "").strip()
        if not command:
            return "error: a command is required"
        if not self.approve_command(command):
            return "the user declined to start this server"
        if (self.root and re.match(r"^(?:npm|npx|yarn|pnpm)\b", command)
                and "--prefix" not in command and " -C " not in command
                and not os.path.isfile(os.path.join(self.root, "package.json"))):
            return ("error: no package.json in project root — cannot run npm/yarn/pnpm here. "
                    "Inspect project files with list_dir, open a static HTML file directly with browser_open(path), "
                    "or serve static files with 'python3 -m http.server 8000'.")
        try:
            s, note = self.registry.start(command, self.root, port=port)
        except RuntimeError as e:
            return f"error: {e}"
        head = s.describe() + f"\n{note}"
        log = s.tail(15)
        out = head + ("\nOutput:\n" + "\n".join(log) if log else "")
        if note.startswith("exited"):
            if s.proc.returncode == 127:                    # the shell's "command not found"
                out += ("\nExit code 127 means a command in it was not found. On macOS Python is `python3` (there is "
                        "no `python`); check that the tool (npm, node, …) is installed and spelled as here.")
            return "error: " + out
        if s.port:
            out += f"\nOpen it with browser_open(\"{s.url}\")."
        return out

    def server_logs(self, id=None, lines=40, **_):
        s = self.registry.find(id, self.root)
        if s is None:
            return "error: no server is running for this project (start one with server_start)"
        n = max(1, min(int(lines or 40), 200))
        return s.describe() + "\n" + ("\n".join(self.registry.logs(s, n)) or "(no output yet)")

    def server_stop(self, id=None, **_):
        if id:
            s = self.registry.find(id, self.root)
            if s is None:
                return f"error: no server {id}"
            self.registry.stop(s)
            return f"stopped {s.describe()}"
        own = self.registry.listed(self.root)
        for s in own:
            self.registry.stop(s)
        return "stopped " + ", ".join(f"[{s.id}] {s.command}" for s in own) if own else "no server was running"

    # ── the page ──
    def browser_open(self, url, width=None, height=None, **_):
        try:
            url = normalize_url(url, self.root)
        except BrowserError as e:
            return f"error: {e}"
        if not is_local(url, self.root):
            host = urllib.parse.urlsplit(url).hostname or url
            if url.startswith("file:"):
                return "error: only files inside the project can be opened"
            if host not in self.allowed_hosts:
                if not self.approve_url(url):
                    return f"the user declined opening {url} (pages on this Mac open freely; others need a yes)"
                self.allowed_hosts.add(host)
        args = {"url": url}
        if width and height:
            args.update(width=int(width), height=int(height))
        return self._ask("open", timeout=45, **args)

    def browser_act(self, action, ref=None, text=None, key=None, submit=False, dy=None, **_):
        if action not in ACTIONS:
            return f"error: action must be one of {', '.join(ACTIONS)}"
        args = {}
        if ref:
            args["ref"] = str(ref).strip()
        if action in ("click", "type") and not ref:
            return f"error: {action} needs the ref of an element from the latest page reading"
        if action == "type":
            args.update(text=str(text or ""), submit=bool(submit))
        if action == "press":
            if not key:
                return "error: press needs a key (Enter, Tab, Escape, ArrowDown, PageDown, …)"
            args["key"] = str(key)
        if action == "scroll" and not ref:
            args["dy"] = int(dy if dy is not None else 600)
        return self._ask(action, timeout=45, **args)

    def browser_screenshot(self, full_page=False, **_):
        if not self.shot_dir:
            return "error: there is no project folder to save the screenshot in"
        os.makedirs(self.shot_dir, exist_ok=True)
        self.shots += 1
        path = os.path.join(self.shot_dir, time.strftime("shot-%Y%m%d-%H%M%S") + f"-{self.shots}.png")
        try:
            r = self.browser.request("screenshot", timeout=45, path=path, full=bool(full_page))
        except BrowserError as e:
            return f"error: {e}"
        if not r.get("ok"):
            return "error: " + str(r.get("error") or "the screenshot failed")
        rel = os.path.relpath(path, self.root) if self.root else path
        note = f"Screenshot of {r.get('url', '')} ({r.get('width')}x{r.get('height')}) saved as {rel}."
        extra = self.on_screenshot(path, r.get("url", "")) if self.on_screenshot else None
        ev = _events(r.get("events"))
        return note + ("\n" + extra if extra else "") + ("\nThe page reported:\n" + "\n".join(ev) if ev else "")

    def _ask(self, cmd, timeout=45, **args):
        self.registry.touch(self.root)                # a server whose page is in use is not idle
        try:
            r = self.browser.request(cmd, timeout=timeout, **args)
        except BrowserError as e:
            return f"error: {e}"
        return format_page(r)

    def tools(self):
        return {name: (schema(name), getattr(self, name)) for name in SCHEMAS}


_AVAILABLE = None


def available():
    """Can pages be opened here at all (macOS, and the helper is built or can be)? Asked on every model step, so
    the answer is kept for the process."""
    global _AVAILABLE
    if _AVAILABLE is None:
        _AVAILABLE = _available()
    return _AVAILABLE


def _available():
    if platform.system() != "Darwin":
        return False
    try:
        return bool(helper_path(build=False)) or (os.path.exists(SOURCE) and bool(shutil.which("swiftc")))
    except BrowserError:
        return False
