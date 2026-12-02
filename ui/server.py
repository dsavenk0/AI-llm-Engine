"""`./llm ui` backend: a small localhost HTTP server for the code-editor UI (stdlib only).

    python -m ui.server --root <project> [--port 0] [--engine-port 8090] [--open]

Everything is confined to the project folder; the API needs the random token printed at start, and
requests must come from localhost (Host/Origin checked, so a web page cannot drive it).
"""
import argparse
import json
import os
import re
import secrets
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
from ui import agentloop, codeinfo, diagnostics  # noqa: E402

SKIP_DIRS = {".git", ".llm", "node_modules", "__pycache__", ".venv", "venv", ".build", "DerivedData", ".idea",
             ".DS_Store"}
MAX_FILE = 2_000_000          # larger files are opened as a read-only head, never saved from the editor
HEAD_BYTES = 256_000          # how much of a larger file is shown
HEAD_LIMIT = 512_000_000      # beyond this size not even a head is offered
MAX_ATTACH_TOTAL = 200_000    # bytes of attachments inlined into one prompt
MAX_BODY = 40_000_000         # images arrive inline (base64) with the request
MAX_IMAGES = 6
MAX_IMAGE_BYTES = 10_000_000
GIT_TIMEOUT = 60


class Project:
    """The workspace root and every filesystem/git operation on it."""

    skip = SKIP_DIRS
    max_file = MAX_FILE

    def __init__(self, root):
        self.root = os.path.realpath(root)

    SEARCH_SECONDS = 10           # a search that has run this long returns what it has

    def search(self, pattern, rel=".", glob=None, limit=200):
        """path:line: text for lines matching a regex (a plain substring when it is not a valid regex)."""
        return [f"{p}:{n}: {t}" for p, n, t in self.search_hits(pattern, rel, glob, limit)]

    @staticmethod
    def _glob_match(name, rel_path, glob):
        import fnmatch
        if not glob:
            return True
        if fnmatch.fnmatch(name, glob) or fnmatch.fnmatch(rel_path, glob):
            return True
        if glob.startswith("**/"):
            sub = glob[3:]
            return fnmatch.fnmatch(rel_path, sub) or fnmatch.fnmatch(name, sub)
        return False

    def search_hits(self, pattern, rel=".", glob=None, limit=200):
        """[(path, line, text)] — structured, so a path that contains a colon is not cut in the wrong place."""
        # a quantified group that itself holds a quantifier — (a+)+ , (.*)* , (\\w+\\s*)* — is the classic shape of
        # catastrophic backtracking, and the pattern usually comes from a model: such a pattern is searched for
        # literally instead of being able to hold this server's thread for minutes
        nested = re.search(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,?\d*\})", pattern) \
            or re.search(r"\((?:[^()\\]|\\.)*\|(?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,?\d*\})", pattern)   # (a|aa)+
        try:
            rx = re.compile(re.escape(pattern) if nested else pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
        out = []
        deadline = time.time() + self.SEARCH_SECONDS

        def _scan_file(full):
            if self.escapes(full):
                return False
            try:
                if os.path.getsize(full) > MAX_FILE:
                    return False
                with open(full, encoding="utf-8") as fh:
                    for n, line in enumerate(fh, 1):
                        if rx.search(line[:4000]):          # a minified file's one huge line is not scanned whole
                            out.append((self.rel(full), n, line.rstrip()[:200]))
                            if len(out) >= limit:
                                return True
            except (UnicodeDecodeError, OSError):
                return False
            return False

        target = self.resolve(rel)
        if os.path.isfile(target):
            _scan_file(target)
            return out
        for d, dirs, files in os.walk(target):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
            for f in sorted(files):
                if time.time() > deadline:
                    return out
                full = os.path.join(d, f)
                if not self._glob_match(f, self.rel(full), glob):
                    continue
                if _scan_file(full):
                    return out
        return out

    def find_by_name(self, name, limit=5):
        """Find relative paths matching bare filename `name`, preferring source files over build/dist outputs."""
        base = os.path.basename(str(name or "").strip())
        if not base or base in (".", ".."):
            return []
        found = []
        deadline = time.time() + 1.5
        for d, dirs, files in os.walk(self.root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
            for f in files:
                if time.time() > deadline:
                    break
                if f == base:
                    full = os.path.join(d, f)
                    if not self.escapes(full):
                        found.append(self.rel(full))
                        if len(found) >= 30:
                            break
            if time.time() > deadline or len(found) >= 30:
                break
        found.sort(key=lambda p: (1 if p.startswith(("build/", "dist/")) else 0, len(p), p))
        return found[:limit]

    # ---- paths
    def resolve(self, rel, must_exist=True):
        raw = str(rel or ".")
        full = os.path.realpath(os.path.join(self.root, raw))
        # Local models sometimes append a trailing space or newline to a path argument ("packages\n").
        if must_exist and not os.path.exists(full) and raw.strip() != raw:
            raw = raw.strip() or "."
            full = os.path.realpath(os.path.join(self.root, raw))
        if full != self.root and not full.startswith(self.root + os.sep):
            inside = os.path.normpath(os.path.join(self.root, raw))
            if inside == self.root or inside.startswith(self.root + os.sep):       # a link inside points out
                raise PermissionError(f"{raw} is a link to {full}, outside the project (in a firmware root that is "
                                      f"normal: it points into the device's own file system) — it is not followed")
            raise PermissionError("path is outside the project")
        parts = os.path.relpath(full, self.root).split(os.sep)
        if ".git" in parts:
            raise PermissionError("the .git folder is not accessible")
        if must_exist and not os.path.exists(full):
            raise FileNotFoundError(raw)
        return full

    def rel(self, full):
        return os.path.relpath(full, self.root)

    def escapes(self, full):
        """True for a symlink whose target is outside the project: listed or searched, it would show
        content that read() and the attachments refuse."""
        if not os.path.islink(full):
            return False
        real = os.path.realpath(full)
        return not (real == self.root or real.startswith(self.root + os.sep)) or ".git" in real.split(os.sep)

    # ---- tree / files
    def tree(self, rel=""):
        base = self.resolve(rel)
        if not os.path.isdir(base):
            raise NotADirectoryError(rel)
        out = []
        for name in sorted(os.listdir(base), key=lambda n: (not os.path.isdir(os.path.join(base, n)), n.lower())):
            if name in SKIP_DIRS:
                continue
            p = os.path.join(base, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out.append({"name": name, "path": self.rel(p), "type": "dir" if os.path.isdir(p) else "file",
                        "size": st.st_size})
        return out

    def list_files(self, limit=5000):
        """Every file path under the project (for quick-open), respecting the skip list."""
        out = []
        for d, dirs, files in os.walk(self.root):
            dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith("."))
            for f in sorted(files):
                if not f.startswith(".") and not self.escapes(os.path.join(d, f)):
                    out.append(self.rel(os.path.join(d, f)))
                    if len(out) >= limit:
                        return out
        return out

    def read(self, rel):
        full = self.resolve(rel)
        if os.path.isdir(full):
            raise IsADirectoryError(rel)
        st = os.stat(full)
        if st.st_size > HEAD_LIMIT:
            return {"path": self.rel(full), "too_large": True, "size": st.st_size}
        big = st.st_size > MAX_FILE
        with open(full, "rb") as f:
            raw = f.read(HEAD_BYTES) if big else f.read()
        if big:
            cut = raw.rfind(b"\n")                      # end on a whole line, and never inside a UTF-8 sequence
            raw = raw[:cut + 1] if cut > 0 else raw
            if b"\x00" in raw[:8192]:
                return {"path": self.rel(full), "binary": True, "size": st.st_size}
            text = raw.decode("utf-8", "ignore")
            return {"path": self.rel(full), "text": text, "language": codeinfo.detect_language(full, text),
                    "mtime": st.st_mtime_ns, "size": st.st_size, "truncated": True, "shown_bytes": len(raw),
                    "outline": [], "spans": []}
        if b"\x00" in raw[:8192]:
            return {"path": self.rel(full), "binary": True, "size": st.st_size}
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {"path": self.rel(full), "not_utf8": True, "size": st.st_size}
        lang = codeinfo.detect_language(full, text)
        return {"path": self.rel(full), "text": text, "language": lang, "mtime": st.st_mtime_ns,
                "size": st.st_size, "outline": codeinfo.outline(text, lang),
                "spans": codeinfo.highlight(text, lang) if len(text) < 400_000 else []}

    def write(self, rel, text, expected_mtime=None):
        full = self.resolve(rel, must_exist=False)
        if os.path.isdir(full):
            raise IsADirectoryError(rel)
        if os.path.exists(full) and os.path.getsize(full) > MAX_FILE:
            # such a file is only ever shown as a head: saving that head would cut the file
            raise ValueError(f"{rel} is too large to save from the editor")
        if expected_mtime is not None and os.path.exists(full) and os.stat(full).st_mtime_ns != int(expected_mtime):
            raise FileExistsError("the file changed on disk since it was opened")
        os.makedirs(os.path.dirname(full), exist_ok=True)
        tmp = full + ".ui-tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(text)
            if os.path.exists(full):
                shutil.copymode(full, tmp)          # a saved script stays executable
            os.replace(tmp, full)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return os.stat(full).st_mtime_ns

    # ---- git
    def git(self, *args, timeout=GIT_TIMEOUT, check=False):
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0", LC_ALL="C")
        p = subprocess.run(["git", "-C", self.root, *args], capture_output=True, text=True, timeout=timeout, env=env)
        if check and p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip() or f"git {args[0]} failed")
        return p

    def is_repo(self):
        return self.git("rev-parse", "--is-inside-work-tree").stdout.strip() == "true"

    def git_status(self):
        if not self.is_repo():
            return {"repo": False}
        # -uall: a new folder is listed file by file (like VS Code), not as one "packages/" whose diff is empty —
        # unless that is thousands of files (a build folder nobody ignored): then folders stay folders
        p = self.git("status", "--porcelain=v1", "-z", "-b", "-uall", check=True)
        if p.stdout.count("\0?? ") > self.MAX_UNTRACKED:
            p = self.git("status", "--porcelain=v1", "-z", "-b", check=True)
        lines, items = [], p.stdout.split("\0")
        i = 0
        while i < len(items):
            entry = items[i]
            i += 1
            if not entry:
                continue
            if entry[:1] in "RC" or entry[1:2] in "RC":       # a rename/copy is followed by its source path
                i += 1
            lines.append(entry)
        head = lines[0][3:] if lines else ""
        branch, ahead, behind, upstream = head, 0, 0, None
        m = re.match(r"(.+?)\.\.\.(\S+)(?: \[(.*)\])?$", head)
        if m:
            branch, upstream = m.group(1), m.group(2)
            for part in (m.group(3) or "").split(","):
                part = part.strip()
                if part.startswith("ahead "):
                    ahead = int(part[6:])
                elif part.startswith("behind "):
                    behind = int(part[7:])
        elif head.startswith("No commits yet on "):
            branch = head[len("No commits yet on "):]
        files = []
        for line in lines[1:]:
            code, path = line[:2], line[3:]
            files.append({"path": path, "index": code[0], "worktree": code[1],
                          "status": "untracked" if code == "??" else "modified" if "M" in code else
                          "added" if "A" in code else "deleted" if "D" in code else "renamed" if "R" in code else code})
        remotes = self.git("remote").stdout.split()
        return {"repo": True, "branch": branch, "upstream": upstream, "ahead": ahead, "behind": behind,
                "files": files, "remotes": remotes}

    MAX_DIFF = 2_000_000
    MAX_UNTRACKED = 2000

    def git_diff(self, rel):
        self.resolve(rel, must_exist=False)
        p = self.git("diff", "HEAD", "--", rel)
        if not p.stdout.strip() and os.path.isfile(os.path.join(self.root, rel)):
            # a new file: diffed from the project folder with a relative path, so the header reads a/x b/x and not
            # the whole path on disk
            p = self.git("diff", "--no-index", "--", os.devnull, rel)
        out = p.stdout
        if len(out) > self.MAX_DIFF:
            out = out[:self.MAX_DIFF] + f"\n… {len(out) - self.MAX_DIFF} more characters of diff not shown\n"
        return out

    @staticmethod
    def _paths(paths):
        """A list of non-empty path strings — a bare string would be walked character by character, and "." among
        the characters of "a.txt" stages the whole repository."""
        if paths is None:
            return []
        if not isinstance(paths, list) or not all(isinstance(x, str) and x for x in paths):
            raise ValueError("paths must be a list of file paths")
        return paths

    def git_commit(self, message, paths=None, all_changes=False):
        message = (message or "").strip()
        if not message:
            raise ValueError("a commit message is required")
        if not self.is_repo():
            raise RuntimeError("not a git repository")
        paths = self._paths(paths)
        only = []
        if all_changes:
            self.git("add", "-A", check=True)
        elif paths:
            for rel in paths:
                self.resolve(rel, must_exist=False)
            self.git("add", "--", *paths, check=True)
            only = ["--", *paths]                   # not whatever else happens to be staged already
        else:
            raise ValueError("choose files to commit (or all changes)")
        if not self.git("diff", "--cached", "--name-only", *only).stdout.strip():
            raise RuntimeError("nothing staged to commit")
        self.git("commit", "-m", message, *only, check=True)
        return self.git("log", "-1", "--format=%h %s").stdout.strip()

    def git_discard(self, paths=None, all_changes=False):
        """Throw away uncommitted work: tracked files go back to HEAD (index and working tree), untracked ones
        are deleted, files added to the index are removed. Returns the paths that were discarded.
        Nothing here can be undone — the caller has already asked the person."""
        st = self.git_status()
        if not st.get("repo"):
            raise RuntimeError("not a git repository")
        changed = {f["path"]: f for f in st["files"]}
        wanted = list(changed) if all_changes else self._paths(paths)
        if not wanted:
            raise ValueError("choose files to discard (or all changes)")
        for rel in wanted:
            self.resolve(rel, must_exist=False)
            if rel not in changed:
                raise ValueError(f"{rel} has no uncommitted changes")
            if changed[rel]["status"] == "renamed":
                raise ValueError(f"{rel} is a rename: undo it in the terminal (git restore --staged / git mv)")
        restore, remove, untracked = [], [], []
        for rel in wanted:
            f = changed[rel]
            if f["status"] == "untracked":
                untracked.append(rel)
            elif f["index"] == "A":
                remove.append(rel)
            else:
                restore.append(rel)
        if restore:
            self.git("restore", "--source=HEAD", "--staged", "--worktree", "--", *restore, check=True)
        if remove:
            self.git("rm", "-f", "-q", "--", *remove, check=True)
        if untracked:
            self.git("clean", "-f", "-d", "-q", "--", *untracked, check=True)
            # a new folder is listed file by file (-uall): the folders those files leave empty go too, as they would
            # have when it was one "tmp/" entry
            for rel in untracked:
                d = os.path.dirname(os.path.join(self.root, rel))
                while d != self.root and d.startswith(self.root + os.sep):
                    try:
                        os.rmdir(d)                       # only an empty folder can be removed
                    except OSError:
                        break
                    d = os.path.dirname(d)
        return wanted

    def git_push(self, remote=None, branch=None):
        st = self.git_status()
        if not st.get("repo"):
            raise RuntimeError("not a git repository")
        if not st["remotes"]:
            raise RuntimeError("no remote configured (git remote add origin <url>)")
        remote = remote or ("origin" if "origin" in st["remotes"] else st["remotes"][0])
        if remote not in st["remotes"]:
            raise ValueError(f"unknown remote {remote!r}")
        branch = branch or st["branch"]
        if branch.startswith("-") or self.git("check-ref-format", "--branch", branch).returncode != 0:
            raise ValueError(f"not a branch name: {branch!r}")
        args = ["push", remote, branch] if st["upstream"] else ["push", "-u", remote, branch]
        p = self.git(*args)
        out = (p.stdout + p.stderr).strip()
        if p.returncode != 0:
            raise RuntimeError(out or "git push failed")
        return out or "pushed"

    # ---- GitHub (through the `gh` CLI: its login, its credentials — nothing of ours is stored)
    def gh(self, *args, timeout=60):
        exe = shutil.which("gh")
        if not exe:
            raise RuntimeError("GitHub CLI not found — install it with: brew install gh")
        env = dict(os.environ, GH_PROMPT_DISABLED="1", NO_COLOR="1", GH_NO_UPDATE_NOTIFIER="1")
        return subprocess.run([exe, *args], cwd=self.root, capture_output=True, text=True, timeout=timeout, env=env)

    def github_status(self):
        out = {"installed": bool(shutil.which("gh")), "authenticated": False, "user": None, "repo": None, "remote": None}
        if self.is_repo():
            url = self.git("remote", "get-url", "origin").stdout.strip()
            out["remote"] = url or None
            m = re.search(r"github\.com[:/]([^/\s]+)/([^/\s]+?)(?:\.git)?$", url)
            if m:
                out["repo"] = f"{m.group(1)}/{m.group(2)}"
        if out["installed"]:
            who = self.gh("api", "user", "--jq", ".login", timeout=20)
            if who.returncode == 0 and who.stdout.strip():
                out.update(authenticated=True, user=who.stdout.strip())
        return out

    def github_prs(self):
        p = self.gh("pr", "list", "--limit", "20", "--json", "number,title,headRefName,url,isDraft,author")
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip() or "gh pr list failed")
        return json.loads(p.stdout or "[]")

    def github_pr(self, title, body="", base=None, draft=False):
        title = (title or "").strip()
        if not title:
            raise ValueError("a title is required")
        args = ["pr", "create", "--title", title, "--body", body or ""]
        if base:
            if base.startswith("-") or self.git("check-ref-format", "--branch", base).returncode != 0:
                raise ValueError(f"not a branch name: {base!r}")
            args += ["--base", base]
        if draft:
            args.append("--draft")
        p = self.gh(*args, timeout=120)
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip() or "gh pr create failed")
        return p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""

    def github_create_repo(self, name, private=True):
        name = (name or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,100}", name):
            raise ValueError("a repository name may contain letters, digits, '.', '_' and '-'")
        if self.git("remote", "get-url", "origin").returncode == 0:
            raise ValueError("this project already has a remote named origin")
        p = self.gh("repo", "create", name, "--private" if private else "--public", "--source=.", "--remote=origin",
                    "--push", timeout=180)
        if p.returncode != 0:
            raise RuntimeError((p.stderr or p.stdout).strip() or "gh repo create failed")
        return (p.stdout + p.stderr).strip().splitlines()[-1]

    # ---- branches
    def branches(self):
        if not self.is_repo():
            return {"repo": False, "current": None, "local": [], "remote": []}
        cur = self.git("branch", "--show-current").stdout.strip()
        local = self.git("for-each-ref", "--format=%(refname:short)", "refs/heads").stdout.split()
        remote = [r for r in self.git("for-each-ref", "--format=%(refname:short)", "refs/remotes").stdout.split()
                  if not r.endswith("/HEAD")]
        return {"repo": True, "current": cur or None, "local": sorted(local), "remote": sorted(remote)}

    def checkout(self, branch, create=False):
        """Switch (or create and switch to) a branch. git refuses when local changes would be lost, and its
        message is passed on; nothing is forced."""
        branch = (branch or "").strip()
        if not branch or branch.startswith("-") or self.git("check-ref-format", "--branch", branch).returncode != 0:
            raise ValueError(f"not a branch name: {branch!r}")
        if not self.is_repo():
            raise RuntimeError("not a git repository")
        info = self.branches()
        if create:
            if branch in info["local"]:
                raise ValueError(f"branch {branch!r} already exists")
            self.git("checkout", "-b", branch, check=True)
        elif branch in info["local"]:
            self.git("checkout", branch, check=True)
        elif branch in info["remote"]:                  # origin/x: a local branch that tracks it
            self.git("checkout", "--track", branch, check=True)
        else:
            raise ValueError(f"no such branch: {branch!r}")
        return self.branches()

    # ---- prompt attachments
    def inline_attachments(self, items):
        """Files that are not in the project (picked from anywhere on disk by the editor): [(name, text)]."""
        out, total = [], 0
        for it in items or []:
            name, text = str(it.get("name") or "attachment"), it.get("text")
            if not isinstance(text, str):
                raise ValueError(f"{name}: no text")
            total += len(text.encode("utf-8"))
            if total > MAX_ATTACH_TOTAL:
                raise ValueError(f"attachments exceed {MAX_ATTACH_TOTAL // 1000} KB; attach fewer or smaller files")
            out.append((os.path.basename(name), text))
        return out

    @staticmethod
    def images(items):
        """['data:image/png;base64,…', …] after checking type and size."""
        import base64
        urls = []
        for it in items or []:
            url = it.get("data") if isinstance(it, dict) else None
            if not isinstance(url, str) or not re.match(r"data:image/(png|jpeg|jpg|gif|webp);base64,", url):
                raise ValueError(f"{(it or {}).get('name', 'image')}: not a PNG/JPEG/GIF/WebP image")
            try:
                size = len(base64.b64decode(url.split(",", 1)[1], validate=False))
            except Exception:
                raise ValueError("the image data is not valid base64")
            if size > MAX_IMAGE_BYTES:
                raise ValueError(f"{(it or {}).get('name', 'image')} is larger than {MAX_IMAGE_BYTES // 1_000_000} MB")
            urls.append(url)
        if len(urls) > MAX_IMAGES:
            raise ValueError(f"at most {MAX_IMAGES} images per message")
        return urls
    def attachments(self, paths):
        """Files inlined into a prompt: [(path, text)], refusing anything outside the project, binary or huge."""
        out, total = [], 0
        for rel in paths or []:
            full = self.resolve(rel)
            if os.path.isdir(full):
                raise ValueError(f"{rel} is a folder")
            if os.path.getsize(full) > MAX_FILE:
                raise ValueError(f"{rel} is too large to attach")
            with open(full, "rb") as f:
                raw = f.read()
            if b"\x00" in raw[:8192]:
                raise ValueError(f"{rel} is a binary file")
            total += len(raw)
            if total > MAX_ATTACH_TOTAL:
                raise ValueError(f"attachments exceed {MAX_ATTACH_TOTAL // 1000} KB; attach fewer or smaller files")
            out.append((self.rel(full), raw.decode("utf-8", errors="replace")))
        return out


def user_content(text, images):
    """A user message's content: plain text, or text plus image parts when images are attached."""
    if not images:
        return text
    return [{"type": "text", "text": text}] + [{"type": "image_url", "image_url": {"url": u}} for u in images]


def _message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def knowledge_context(body, messages):
    """The knowledge block for this request, or None. Knowledge is off unless the request names libraries or
    its chat has its own documents (`"knowledge": {"libraries": [ids], "chat": "<chat id>"}`) — then, and only
    then, the index module is imported and searched for the last user message. Any failure here leaves the
    request as it was (None), with the reason in "error"."""
    k = body.get("knowledge")
    if not isinstance(k, dict):
        return None
    libs = [x for x in (k.get("libraries") or []) if isinstance(x, (int, str)) and not isinstance(x, bool)][:32]
    chat = str(k.get("chat") or "")[:64]
    if not libs and not chat:
        return None
    query = next((_message_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
    try:
        from engine import knowledge
        budget = k.get("budget") if isinstance(k.get("budget"), int) else knowledge.DEFAULT_BUDGET
        return knowledge.store().context(query[:2000], knowledge.Scope(libraries=libs, chat=chat),
                                         budget=max(1000, min(budget, 40_000)))
    except Exception as e:                    # the chat goes on without it
        return {"error": f"knowledge search failed: {e}"}


def knowledge_event(ctx):
    """What the editor shows for the sources a reply was given: labels like "manual.pdf, p. 3"."""
    return {"type": "knowledge",
            "sources": [s["name"] + (f", {s['anchor']}" if s["anchor"] else "") for s in ctx["sources"]]}


def attachment_block(items):
    parts = []
    for path, text in items:
        fence = "````" if "```" in text else "```"
        lang = codeinfo.detect_language(path, text)
        parts.append(f"File `{path}`:\n{fence}{'' if lang == 'plaintext' else lang}\n{text.rstrip()}\n{fence}")
    return "\n\n".join(parts)


# ───────────────────────────── HTTP ─────────────────────────────
class Handler(BaseHTTPRequestHandler):
    server_version = "llm-ui"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    # ---- helpers
    def _headers(self, code, ctype, length=None, extra=None):
        self._sent = True
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self._headers(code, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _error(self, code, message):
        self._json(code, {"error": message})

    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if host not in ("127.0.0.1", "localhost", "::1"):
            return False
        origin = self.headers.get("Origin")
        if origin:
            o = urllib.parse.urlsplit(origin)
            if (o.hostname or "") not in ("127.0.0.1", "localhost", "::1") or o.port != self.server.server_address[1]:
                return False
        return True

    def _authed(self):
        tok = self.headers.get("X-UI-Token") or urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("token", [""])[0]
        return secrets.compare_digest(tok or "", self.server.token)

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ValueError("bad Content-Length")
        if n < 0:
            raise ValueError("bad Content-Length")
        if n > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(n) if n else b""
        return json.loads(raw) if raw else {}

    # ---- routing
    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_PUT(self):
        self._route("PUT")

    def _route(self, method):
        self._sent = False
        if not self._host_ok():
            return self._error(403, "requests must come from localhost")
        u = urllib.parse.urlsplit(self.path)
        path, q = u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        if method == "GET" and path == "/":
            body = b"AI-llm-Engine editor backend. Use the native editor app (./llm ui).\n"
            self._headers(200, "text/plain; charset=utf-8", len(body))
            return self.wfile.write(body)
        if not path.startswith("/api/"):
            return self._error(404, "not found")
        if not self._authed():
            return self._error(401, "missing or wrong token")
        P = self.server.project
        try:
            body = self._body() if method in ("POST", "PUT") else {}
            handler = getattr(self, "api_" + path[5:].replace("/", "_"), None)
            if handler is None:
                return self._error(404, f"unknown endpoint {path}")
            return handler(P, q, body)
        except PermissionError as e:
            return self._error(403, str(e))
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError) as e:
            return self._error(404, f"not found: {e}")
        except FileExistsError as e:
            return self._error(409, str(e))
        except (ValueError, json.JSONDecodeError) as e:
            return self._error(400, str(e))
        except subprocess.TimeoutExpired:
            return self._error(504, "git timed out")
        except RuntimeError as e:
            return self._error(500, str(e))
        except (KeyError, TypeError, AttributeError, IndexError) as e:     # a malformed request body
            if self._sent:
                self.close_connection = True
                return None
            return self._error(400, f"bad request: {type(e).__name__}: {e}")

    # ---- API
    def _engine_info(self):
        try:
            ep = self.server.endpoint
            if ep.remote:                         # a remote server: the OpenAI model list is all there is to ask
                req = urllib.request.Request(ep.base + "/models", headers=ep.headers())
                with urllib.request.urlopen(req, timeout=4) as r:
                    listing = json.load(r)
                ids = [m.get("id") for m in listing.get("data", [])]
                return {"model": ep.model if ep.model != "local" else (ids[0] if ids else "remote"),
                        "state": "remote", "context": None, "vision": False, "vision_capable": False}
            with urllib.request.urlopen(ep.health_url, timeout=1.5) as r:
                h = json.load(r)
            return {"model": h.get("model"), "state": h.get("state"), "context": h.get("context"),
                    "vision": bool(h.get("vision")), "vision_capable": bool(h.get("vision_capable")),
                    "efforts": [e for e in (h.get("efforts") or []) if isinstance(e, str)],
                    "thinking_supported": h.get("thinking_supported", True) is not False,
                    "progress": h.get("progress"), "busy": bool(h.get("busy")),
                    "mem_limit": h.get("mem_limit")}
        except (OSError, ValueError):
            return None

    def api_info(self, P, q, body):
        eng = self._engine_info()
        return self._json(200, {"root": P.root, "name": os.path.basename(P.root), "engine": eng,
                                "git": P.git_status(), "remote": self.server.endpoint.remote,
                                "endpoint": self.server.endpoint.base if self.server.endpoint.remote else None})

    def api_engine(self, P, q, body):
        """Lightweight engine health poll (no git status) — used every second while a reply is in flight."""
        return self._json(200, {"engine": self._engine_info()})

    def api_memory_limit(self, P, q, body):
        ep = self.server.endpoint
        if ep.remote:
            return self._error(400, "cannot change RAM limit of a remote server")
        url = ep.health_url.rsplit("/health", 1)[0] + "/v1/memory/limit"
        req = urllib.request.Request(url, method="POST",
                                     data=json.dumps({"limit": body.get("limit")}).encode(),
                                     headers={"Content-Type": "application/json", **ep.headers()})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return self._json(200, json.load(r))
        except urllib.error.HTTPError as e:
            detail = e.read(300).decode("utf-8", "replace")
            e.close()
            return self._error(e.code, detail)
        except (OSError, ValueError) as e:
            return self._error(502, str(e))

    def api_endpoint(self, P, q, body):
        """GET: where the model is. PUT {url, key, model, confirm} points the assistant at another server
        (the key stays in memory of this process; the editor keeps it in the Keychain); PUT {reset: true}
        returns to the engine on this Mac."""
        srv = self.server
        if self.command == "GET":
            ep = srv.endpoint
            return self._json(200, {"remote": ep.remote, "url": ep.base if ep.remote else "", "model": ep.model,
                                    "has_key": bool(ep.key)})
        if body.get("reset"):
            srv.endpoint = agentloop.Endpoint.local(srv.engine_port)
            return self._json(200, {"remote": False})
        url = str(body.get("url") or "").strip()
        parts = urllib.parse.urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("the address must start with http:// or https://")
        if parts.scheme == "http" and parts.hostname not in ("127.0.0.1", "localhost", "::1") and body.get("key"):
            raise ValueError("a key is not sent over plain http to another computer — use https://")
        if body.get("confirm") is not True:         # your messages and attached files will go to that server
            return self._error(400, "pointing the assistant at another server needs an explicit confirmation")
        srv.endpoint = agentloop.Endpoint(url.rstrip("/"), body.get("key") or "", body.get("model") or "local")
        return self._json(200, {"remote": srv.endpoint.remote, "url": srv.endpoint.base})

    def api_tree(self, P, q, body):
        return self._json(200, {"path": q.get("path", ""), "entries": P.tree(q.get("path", ""))})

    def api_files(self, P, q, body):
        return self._json(200, {"files": P.list_files()})

    def api_file(self, P, q, body):
        if self.command == "GET":
            return self._json(200, P.read(q.get("path", "")))
        if self.command == "PUT":
            mtime = P.write(body.get("path", ""), body.get("text", ""), body.get("expected_mtime"))
            return self._json(200, {"ok": True, "mtime": mtime})
        return self._error(405, "method not allowed")

    def api_analyze(self, P, q, body):
        text = body.get("text", "")
        if len(text) > MAX_FILE:
            raise ValueError("text too large to analyze")
        lang = body.get("language") or codeinfo.detect_language(body.get("path", ""), text)
        return self._json(200, {"language": lang, "spans": codeinfo.highlight(text, lang),
                                "outline": codeinfo.outline(text, lang),
                                "diagnostics": diagnostics.diagnose(text, lang)})

    def api_diagnostics(self, P, q, body):
        """The language's own parser (swiftc/node/bash…) when installed — slower, so asked for separately."""
        text = body.get("text", "")
        if len(text) > MAX_FILE:
            raise ValueError("text too large to check")
        lang = body.get("language") or codeinfo.detect_language(body.get("path", ""), text)
        found = diagnostics.diagnose(text, lang)
        deep = diagnostics.deep_check(text, lang) if body.get("deep", True) else []
        seen, merged = set(), []
        for d in found + deep:                       # the same problem from two tiers is shown once
            key = (d["line"], d["message"])
            if key not in seen:
                seen.add(key)
                merged.append(d)
        return self._json(200, {"language": lang, "diagnostics": merged, "deep": diagnostics.available(lang)})

    def api_search(self, P, q, body):
        pattern = q.get("q", "")
        if not pattern:
            raise ValueError("empty query")
        hits = P.search_hits(pattern, q.get("path", "."), q.get("glob"), limit=200)
        # `line` stays a string: the editor app decodes it as one (a number here broke its search panel)
        return self._json(200, {"hits": [{"path": p, "line": str(n), "text": t} for p, n, t in hits]})

    def api_agent_answer(self, P, q, body):
        run = agentloop.RUNS.get(body.get("run", ""))
        if run is None:
            return self._error(404, "no such run (it may have finished)")
        kind = body.get("kind")
        if kind == "browser":                 # a Preview page request's result (harness/browse.py RemoteBrowser)
            result = body.get("result")
            run.answer("browser:" + str(body.get("id", "")),
                       result if isinstance(result, dict) else {"ok": False, "error": "the editor sent no result"})
            return self._json(200, {"ok": True})
        key = ("approval:" if kind == "approval" else "question:") + str(body.get("id", ""))
        run.answer(key, {"approve": bool(body.get("approve")), "text": body.get("text", "")})
        return self._json(200, {"ok": True})

    def _skill_answer(self, text):
        """A skill command answered without the model, as the same event stream a run sends."""
        self._headers(200, "text/event-stream; charset=utf-8", extra={"Connection": "close"})
        self.close_connection = True
        for ev in ({"type": "delta", "text": text}, {"type": "done"}):
            self.wfile.write(b"data: " + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def api_agent(self, P, q, body):
        messages = body.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("the last message must be from the user")
        items = P.attachments(body.get("attachments")) + P.inline_attachments(body.get("inline"))
        pictures = P.images(body.get("images"))
        from harness import memory as _mem_clean
        msgs = _mem_clean.repair_convo([{"role": m["role"], "content": m["content"]} for m in messages])
        if not msgs or msgs[-1].get("role") != "user":
            msgs = [{"role": m["role"], "content": m["content"]} for m in messages[-1:]]
        # saved skills (harness/skills.py): "/skills", "/skill …" are answered here; "$name" puts a skill in the turn
        skill_reply, skill_used = None, []
        if isinstance(msgs[-1]["content"], str):
            from harness import skills
            try:
                handled = skills.command(msgs[-1]["content"], P.root)
            except skills.SkillError as e:
                handled = (str(e), None)
            if handled is not None:
                skill_reply, follow = handled
                if follow:
                    msgs[-1]["content"] = follow
                else:
                    return self._skill_answer(skill_reply)
            else:
                msgs[-1]["content"], skill_used = skills.expand(msgs[-1]["content"], P.root)
        if items:
            msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{attachment_block(items)}"
        if pictures:
            msgs[-1]["content"] = user_content(msgs[-1]["content"], pictures)
        knowledge = knowledge_context(body, messages)

        def alive():
            try:                                  # an orderly close shows up as an empty peek
                return self.connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) != b""
            except BlockingIOError:
                return True
            except OSError:
                return False

        write_lock = threading.Lock()
        self._headers(200, "text/event-stream; charset=utf-8", extra={"Connection": "close"})
        self.close_connection = True

        def emit(ev):
            try:
                with write_lock:
                    self.wfile.write(b"data: " + json.dumps(ev, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                run.cancel()

        def send_keepalive():
            try:
                with write_lock:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                run.cancel()

        run = agentloop.Run(alive, keepalive=send_keepalive)
        agentloop.RUNS[run.id] = run

        try:
            emit({"type": "run", "id": run.id})
            extra = ""
            try:
                from harness import memory
                extra = memory.system_block(P.root)
            except Exception:
                pass
            if skill_reply:
                emit({"type": "note", "text": skill_reply})
            if skill_used:
                emit({"type": "note", "text": "Skill: " + ", ".join(skill_used)})
            effort = body.get("effort")
            extra += agentloop.active_note(P, body.get("active"))
            if knowledge and knowledge.get("error"):
                emit({"type": "note", "text": knowledge["error"]})
            elif knowledge:
                extra += "\n\n" + knowledge["text"]
                emit(knowledge_event(knowledge))
            chat_id = str(body.get("chat_id") or "").strip()
            reset_context = bool(body.get("reset_context"))
            initial_convo = None
            initial_seen_reads = None
            initial_findings = None
            on_save = None
            if chat_id:
                from harness import memory as _mem
                if reset_context:
                    _mem.clear_context(P.root, chat_id)
                cur_model = str((self._engine_info() or {}).get("model") or "")
                in_users = sum(1 for m in msgs if m.get("role") == "user")
                saved = None if reset_context else _mem.load_context(P.root, chat_id)
                if saved and saved.get("convo") and in_users >= int(saved.get("user_count") or 0):
                    repaired = _mem.repair_convo(saved["convo"])
                    last_u = dict(msgs[-1])
                    if not (repaired and repaired[-1].get("role") == "user"
                            and repaired[-1].get("content") == last_u.get("content")
                            and in_users == int(saved.get("user_count") or 0)):
                        repaired.append(last_u)
                    initial_convo = repaired
                    initial_seen_reads = saved.get("seen_reads") or []
                    initial_findings = saved.get("findings") or []
                    extra += _mem.context_findings_block(saved, cur_model=cur_model)
                on_save = lambda c, seen, fr, fe, fn=(): _mem.save_context(
                    P.root, chat_id, c, model=cur_model, user_count=in_users,
                    seen_reads=seen, files_read=fr, files_edited=fe, findings=fn,
                )
            finished = agentloop.run_agent(P, self.server.endpoint, msgs, emit, run, think=bool(body.get("think")),
                                           auto_edit=bool(body.get("auto_edit")), system_extra=extra,
                                           web=bool(body.get("web")), mode=body.get("mode"),
                                           effort=effort if re.fullmatch(r"[a-z]{2,10}", str(effort or "")) else None,
                                           lite=agentloop.is_tiny(self.server.endpoint),
                                           preview=bool(body.get("preview")),
                                           initial_convo=initial_convo,
                                           initial_seen_reads=initial_seen_reads,
                                           initial_findings=initial_findings,
                                           on_save=on_save)
            if finished:
                emit({"type": "done"})
        except RuntimeError as e:
            emit({"type": "error", "message": str(e)})
        finally:
            run.cancel()
            cb = getattr(run, "on_finish", None)
            if cb:
                cb()                                  # close any MCP servers connected for this run
            agentloop.RUNS.pop(run.id, None)

    def api_git_status(self, P, q, body):
        return self._json(200, P.git_status())

    def api_git_diff(self, P, q, body):
        return self._json(200, {"diff": P.git_diff(q.get("path", ""))})

    def api_git_branches(self, P, q, body):
        return self._json(200, P.branches())

    def api_git_checkout(self, P, q, body):
        info = P.checkout(body.get("branch"), bool(body.get("create")))
        return self._json(200, {"ok": True, "branches": info, "git": P.git_status()})

    def api_github_status(self, P, q, body):
        return self._json(200, P.github_status())

    def api_github_prs(self, P, q, body):
        return self._json(200, {"prs": P.github_prs()})

    def api_github_pr(self, P, q, body):
        if body.get("confirm") is not True:               # opening a PR is public: never implicit
            return self._error(400, "creating a pull request needs an explicit confirmation")
        url = P.github_pr(body.get("title"), body.get("body", ""), body.get("base"), bool(body.get("draft")))
        return self._json(200, {"ok": True, "url": url})

    def api_github_create_repo(self, P, q, body):
        if body.get("confirm") is not True:
            return self._error(400, "creating a repository needs an explicit confirmation")
        url = P.github_create_repo(body.get("name"), bool(body.get("private", True)))
        return self._json(200, {"ok": True, "url": url, "git": P.git_status()})

    def api_git_commit(self, P, q, body):
        summary = P.git_commit(body.get("message"), body.get("paths"), bool(body.get("all")))
        return self._json(200, {"ok": True, "commit": summary, "git": P.git_status()})

    def api_git_discard(self, P, q, body):
        if body.get("confirm") is not True:           # destroys work that git cannot bring back
            return self._error(400, "discarding changes needs an explicit confirmation")
        done = P.git_discard(body.get("paths"), bool(body.get("all")))
        return self._json(200, {"ok": True, "discarded": done, "git": P.git_status()})

    # ---- Assistant tools over MCP (catalog, install, enable; safe launch only on confirmation).
    # The editor manages only the workspace .llm/mcp.json (never the global ~/.llm one): a per-project
    # file keeps a server from silently starting in every project, and the agent uses exactly this file.
    def _mcp_list(self, P):
        from harness import mcp, trust
        path = mcp.workspace_config_path(P.root)
        servers = []
        for name, spec in mcp.load_config(P.root, path).items():
            import re as _re
            env = sorted(set(_re.findall(r"\$\{(\w+)\}", json.dumps(spec))))
            servers.append({
                "name": name,
                "enabled": bool(spec.get("enabled", True)),
                "kind": "http" if spec.get("url") else ("stdio" if spec.get("command") else "incomplete"),
                "summary": (f"connects to {spec['url']}" if spec.get("url")
                            else f"runs {spec['command']} {' '.join(map(str, spec.get('args') or []))}".strip()
                            if spec.get("command") else "incomplete"),
                "env": env,
                "tools_off": sorted(k for k, v in (spec.get("tools") or {}).items() if v is False),
            })
        return {"servers": servers, "presets": sorted(mcp.PRESETS),
                "trusted": trust.is_trusted(path, P.root), "configPath": path}

    def api_mcp_servers(self, P, q, body):
        return self._json(200, self._mcp_list(P))

    def api_mcp_add(self, P, q, body):
        from harness import mcp, trust
        if body.get("confirm") is not True:           # may start a program / send secrets on next use
            return self._error(400, "adding an MCP server needs an explicit confirmation")
        path = mcp.workspace_config_path(P.root)
        try:
            preset = body.get("preset")
            if preset:
                mcp.add_preset(P.root, str(preset), path)
            else:
                spec = {}
                if body.get("url"):
                    spec["url"] = str(body["url"])
                    if isinstance(body.get("headers"), dict):
                        spec["headers"] = {str(k): str(v) for k, v in body["headers"].items()}
                elif body.get("command"):
                    spec["command"] = str(body["command"])
                    if isinstance(body.get("args"), list):
                        spec["args"] = [str(a) for a in body["args"]]
                    if isinstance(body.get("env"), dict):
                        spec["env"] = {str(k): str(v) for k, v in body["env"].items()}
                mcp.set_server(P.root, body.get("name"), spec, path)
        except ValueError as e:
            return self._error(400, str(e))
        trust.remember(path)                           # the person added it in the app: trust this exact file
        return self._json(200, self._mcp_list(P))

    def api_mcp_remove(self, P, q, body):
        from harness import mcp, trust
        path = mcp.workspace_config_path(P.root)
        mcp.remove_server(P.root, body.get("name"), path)
        if os.path.isfile(path):
            trust.remember(path)
        return self._json(200, self._mcp_list(P))

    def api_mcp_enable(self, P, q, body):
        from harness import mcp, trust
        path = mcp.workspace_config_path(P.root)
        try:
            mcp.set_enabled(P.root, body.get("name"), bool(body.get("enabled")), path)
        except ValueError as e:
            return self._error(400, str(e))
        trust.remember(path)
        return self._json(200, self._mcp_list(P))

    def api_mcp_tool(self, P, q, body):
        from harness import mcp, trust
        path = mcp.workspace_config_path(P.root)
        try:
            mcp.set_tool(P.root, body.get("name"), body.get("tool"), bool(body.get("enabled")), path)
        except ValueError as e:
            return self._error(400, str(e))
        trust.remember(path)
        return self._json(200, self._mcp_list(P))

    def api_mcp_probe(self, P, q, body):
        from harness import mcp, trust
        if body.get("confirm") is not True:           # starts the program / contacts the address
            return self._error(400, "testing an MCP server needs an explicit confirmation")
        path = mcp.workspace_config_path(P.root)
        try:
            r = mcp.probe(P.root, body.get("name"), path)
        except ValueError as e:
            return self._error(404, str(e))
        trust.remember(path)
        return self._json(200, r)

    def api_git_push(self, P, q, body):
        if body.get("confirm") is not True:           # a push leaves the machine: never implicit
            return self._error(400, "push needs an explicit confirmation")
        out = P.git_push(body.get("remote"), body.get("branch"))
        return self._json(200, {"ok": True, "output": out, "git": P.git_status()})

    def api_compact(self, P, q, body):
        """{messages: [{role, content}…], keep_user_turns, chat_id} → {summary, folded}: a note that replaces
        everything before the last N user turns (the same logic the terminal agent uses, harness/compact.py)."""
        from harness import compact
        history = [{"role": m["role"], "content": str(m.get("content") or "")} for m in (body.get("messages") or [])
                   if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        raw_keep = body.get("keep_user_turns")
        keep = compact.KEEP_USER_TURNS if raw_keep is None else max(0, min(6, int(raw_keep)))
        msgs = [{"role": "system", "content": "-"}] + history
        cut = len(msgs) if keep == 0 else compact._tail_start(msgs, keep)
        if cut <= 1:
            return self._json(200, {"summary": "", "folded": 0})
        summary = agentloop.complete(self.server.endpoint, [
            {"role": "user", "content": compact.SUMMARY_PROMPT + compact.transcript(msgs[1:cut])}], max_tokens=900)
        if body.get("chat_id"):
            from harness import memory as _mem
            _mem.clear_context(P.root, str(body["chat_id"]))
        return self._json(200, {"summary": summary, "folded": cut - 1})

    def api_context_clear(self, P, q, body):
        """{chat_id?, all?} → {ok, removed}: removes persistent SSD working context for a chat (or all chats)."""
        from harness import memory as _mem
        if body.get("all"):
            return self._json(200, {"ok": True, "removed": _mem.clear_all_contexts(P.root)})
        chat_id = str(body.get("chat_id") or "").strip()
        if not chat_id:
            raise ValueError("chat_id is required")
        return self._json(200, {"ok": True, "removed": _mem.clear_context(P.root, chat_id)})

    def api_chat(self, P, q, body):
        messages = body.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("the last message must be from the user")
        items = P.attachments(body.get("attachments")) + P.inline_attachments(body.get("inline"))
        pictures = P.images(body.get("images"))
        msgs = [dict(m) for m in messages]
        if items:
            msgs[-1]["content"] = f"{msgs[-1]['content']}\n\n{attachment_block(items)}"
        if pictures:
            msgs[-1]["content"] = user_content(msgs[-1]["content"], pictures)
        system = self.server.system_prompt()
        knowledge = knowledge_context(body, messages)
        if knowledge and not knowledge.get("error"):
            system += "\n\n" + knowledge["text"]
        msgs.insert(0, {"role": "system", "content": system})
        ep = self.server.endpoint
        req = urllib.request.Request(ep.chat_url, data=json.dumps(ep.payload(msgs, bool(body.get("think", False)))).encode(),
                                     headers=ep.headers())
        try:
            r = urllib.request.urlopen(req, timeout=3600)
        except urllib.error.HTTPError as e:
            return self._error(e.code, e.read(300).decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError):
            return self._error(502, "the model is not running — start it first (./llm start)")
        self._headers(200, "text/event-stream; charset=utf-8", extra={"Connection": "close"})
        self.close_connection = True
        try:
            for line in r:
                self.wfile.write(line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            r.close()


class UIServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def __init__(self, project, port=0, engine_port=8090, token=None):
        super().__init__(("127.0.0.1", port), Handler)
        self.project = project
        self.engine_port = engine_port
        self.endpoint = agentloop.Endpoint.local(engine_port)
        self.token = token or secrets.token_urlsafe(18)

    def system_prompt(self):
        sys.path.insert(0, ROOT_DIR)
        try:
            from harness import memory
            extra = memory.system_block(self.project.root)
        except Exception:
            extra = ""
        return ("You are a coding assistant inside a code editor, working on the project "
                f"{os.path.basename(self.project.root)}. Files the user attached are quoted in their message. "
                "Answer concisely; show code in fenced blocks and say which file it belongs to." + extra)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}/?token={self.token}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--engine-port", type=int, default=8090)
    ap.add_argument("--open", action="store_true", help="open the browser")
    ap.add_argument("--exit-with-parent", type=int, nargs="?", const=0, default=None, metavar="PID",
                    help="stop when process PID is gone (the editor app passes its own); without a PID: "
                         "when the starting process is")
    args = ap.parse_args(argv)
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    srv = UIServer(Project(root), args.port, args.engine_port)
    if args.exit_with_parent is not None:
        parent = args.exit_with_parent or os.getppid()

        def gone():
            try:
                os.kill(parent, 0)
                return False
            except ProcessLookupError:
                return True
            except PermissionError:
                return False

        def watch():
            while not gone() and (args.exit_with_parent or os.getppid() == parent):
                time.sleep(1)
            os._exit(0)              # the app crashed or was killed: no orphan with a live token
        threading.Thread(target=watch, daemon=True).start()
    print(f"Editor UI for {root}\n  {srv.url}\n  (Ctrl+C to stop)", flush=True)
    if args.open:
        threading.Timer(0.4, lambda: subprocess.run(["open", srv.url])).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
