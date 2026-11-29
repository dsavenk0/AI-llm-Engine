"""Long-running commands an agent starts and keeps — a dev server it then opens in harness/browse.py (stdlib only).

`harness/shell.run` is for commands that finish: a dev server never does, so it would either hold the agent until
the timeout or die with it. Here a command runs in the background, in its own process group: `start` waits until
it listens (on the port it names, or the one its output announces), its output is kept as a short log, and
`stop` ends the whole group. A watchdog process ends the group too when the process that started it goes away —
even killed outright — so a dev server never outlives the editor or the chat that asked for it.
"""
import collections
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time

MAX_SERVERS = 3             # running at once, per process
LOG_LINES = 400             # lines of output kept per server
IDLE_STOP = 30 * 60         # a server nobody used for this long (no start, log, page action) is stopped

# "http://localhost:5173/", "Local: http://127.0.0.1:8000", "listening on port 3000", "0.0.0.0:8080"
_URL = re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\]|[\w.-]+\.localhost)(?::(\d{2,5}))?", re.I)
_PORT = re.compile(r"(?:port|listening on|running on|serving on)[^\d\n]{0,20}(\d{2,5})\b|(?:0\.0\.0\.0|127\.0\.0\.1):(\d{2,5})", re.I)
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07]*\x07")

# The watchdog: it outlives nothing — when the starter (argv[1]) or the group (argv[2]) is gone, it ends the group.
_WATCH = """
import os, signal, sys, time
parent, group = int(sys.argv[1]), int(sys.argv[2])
def alive(pid):
    try: os.kill(pid, 0); return True
    except PermissionError: return True
    except OSError: return False
while alive(parent):
    try: os.killpg(group, 0)
    except OSError: sys.exit(0)
    time.sleep(1.0)
for sig in (signal.SIGTERM, signal.SIGKILL):
    try: os.killpg(group, sig)
    except OSError: sys.exit(0)
    time.sleep(2.0)
"""


class Server:
    def __init__(self, sid, command, cwd, proc):
        self.id, self.command, self.cwd, self.proc = sid, command, cwd, proc
        self.started = self.used = time.time()
        self.port = None
        self.log = collections.deque(maxlen=LOG_LINES)
        self.lines = 0                       # lines seen in all, so `logs` can say what is new
        self.watchdog = None

    @property
    def url(self):
        return f"http://localhost:{self.port}/" if self.port else ""

    @property
    def running(self):
        return self.proc.poll() is None

    def tail(self, n=40):
        return list(self.log)[-n:]

    def describe(self):
        state = "running" if self.running else f"exited with code {self.proc.returncode}"
        where = f" at {self.url}" if self.port else ""
        return f"[{self.id}] {self.command}  — {state}{where}"


def _read(server):
    """Collect the server's output (stdout and stderr merged) into its log, and spot the port it announces."""
    for raw in iter(server.proc.stdout.readline, b""):
        line = _ANSI.sub("", raw.decode("utf-8", "replace")).rstrip()
        if not line:
            continue
        server.log.append(line)
        server.lines += 1
        if server.port is None:
            m = _URL.search(line)
            port = m and m.group(1)
            if not port:
                m = _PORT.search(line)
                port = m and (m.group(1) or m.group(2))
            if port and 0 < int(port) < 65536:
                server.port = int(port)
    try:
        server.proc.stdout.close()
    except OSError:
        pass


def listening(port, host="127.0.0.1", timeout=0.3):
    for h in (host, "::1"):
        try:
            with socket.create_connection((h, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _env():
    env = dict(os.environ)
    # no colours in the log, no browser tab popping up on the user's screen, no interactive prompts
    env.update({"NO_COLOR": "1", "FORCE_COLOR": "0", "BROWSER": "none", "CI": env.get("CI", "1"),
                "PYTHONUNBUFFERED": "1"})
    return env


class Registry:
    """The servers one process (the editor's backend, a terminal chat) has started."""

    def __init__(self):
        self.servers = {}
        self._n = 0
        self._lock = threading.Lock()
        self._sweeper = None

    def _sweep(self):
        """Once a minute while servers run: stop the ones that exited or sat unused for IDLE_STOP."""
        while True:
            time.sleep(60)
            with self._lock:
                self._reap()
                if not self.servers:
                    self._sweeper = None
                    return

    def touch(self, cwd=None):
        """The agent is using this project's pages: its servers are not idle."""
        now = time.time()
        for s in self.listed(cwd):
            s.used = now

    def _reap(self):
        for s in list(self.servers.values()):
            if not s.running or time.time() - s.used > IDLE_STOP:
                self._end(s)
                del self.servers[s.id]

    def find(self, sid=None, cwd=None):
        """A server by id; with no id, the only one (or the latest) of `cwd`."""
        with self._lock:
            if sid:
                return self.servers.get(str(sid))
            own = [s for s in self.servers.values() if cwd is None or s.cwd == cwd]
            return own[-1] if own else None

    def listed(self, cwd=None):
        return [s for s in self.servers.values() if cwd is None or s.cwd == cwd]

    def start(self, command, cwd, port=None, ready_timeout=60):
        """Start `command` in `cwd` (or return the running server with the same command there) and wait until it
        listens: on `port` when given, else on the port its output announces. Returns (server, note)."""
        with self._lock:
            self._reap()
            for s in self.servers.values():
                if s.command == command and s.cwd == cwd and s.running:
                    s.used = time.time()
                    if port and not s.port:
                        s.port = int(port)
                    return s, "already running — reused"
            if len(self.servers) >= MAX_SERVERS:
                raise RuntimeError(f"{MAX_SERVERS} servers are running already; stop one first: "
                                   + "; ".join(s.describe() for s in self.servers.values()))
            if port and listening(int(port)):
                raise RuntimeError(f"port {port} is already in use by another program; pick another port or open "
                                   f"http://localhost:{port}/ directly if that is the app")
            proc = subprocess.Popen(command, shell=True, cwd=cwd, env=_env(), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
            self._n += 1
            s = Server(str(self._n), command, cwd, proc)
            if port:
                s.port = int(port)
            self.servers[s.id] = s
            if self._sweeper is None:
                self._sweeper = threading.Thread(target=self._sweep, daemon=True)
                self._sweeper.start()
        threading.Thread(target=_read, args=(s,), daemon=True).start()
        try:
            s.watchdog = subprocess.Popen([sys.executable, "-c", _WATCH, str(os.getpid()), str(proc.pid)],
                                          stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, start_new_session=True)
        except OSError:
            pass
        deadline = time.time() + ready_timeout
        while time.time() < deadline:
            if not s.running:
                return s, f"exited with code {s.proc.returncode} before listening"
            if s.port and listening(s.port):
                return s, "listening"
            time.sleep(0.25)
        if s.port:
            return s, f"started, but nothing listens on port {s.port} after {ready_timeout} s"
        return s, (f"started, but its output named no port within {ready_timeout} s — pass `port` "
                   f"if it serves on a known one")

    def logs(self, server, n=40):
        server.used = time.time()
        return server.tail(n)

    def _end(self, s):
        if s.running:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(s.proc.pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
                try:
                    s.proc.wait(3)
                    break
                except subprocess.TimeoutExpired:
                    continue
        if s.watchdog and s.watchdog.poll() is None:
            try:
                s.watchdog.kill()
                s.watchdog.wait(3)
            except (OSError, subprocess.TimeoutExpired):
                pass

    def stop(self, server):
        with self._lock:
            self._end(server)
            self.servers.pop(server.id, None)

    def stop_all(self):
        with self._lock:
            for s in list(self.servers.values()):
                self._end(s)
            self.servers.clear()


REGISTRY = Registry()

import atexit  # noqa: E402

atexit.register(REGISTRY.stop_all)
