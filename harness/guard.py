"""Keeping an agent turn from running away: a reply that loops on itself, a tool called the same way again and again.

A small local model can fall into a loop — the same line written over and over, or the same tool call repeated —
and without a limit that looks like a hung agent. These checks are cheap, look only at the tail of what was
produced, and stay conservative: real output (a table, a list of similar files) must not be cut off.
"""
import json

LINE_REPEATS = 5          # the same non-trivial line this many times among the last lines written
TAIL = 160                # characters of the reply's end that must recur …
TAIL_REPEATS = 4          # … this many times in the last WINDOW characters
WINDOW = 4000
SAME_CALLS = 3            # the same tool call (name and arguments) this many times in a row


def looping(text):
    """True when the end of `text` repeats itself: one line many times among the recent ones, or the last
    TAIL characters several times over in the recent window."""
    if not text or len(text) < TAIL * TAIL_REPEATS:
        return False
    recent = text[-WINDOW:]
    lines = [l.strip() for l in recent.splitlines() if len(l.strip()) > 12]
    last = lines[-(LINE_REPEATS * 3):]
    if last and any(last.count(l) >= LINE_REPEATS for l in set(last)):
        return True
    tail = recent[-TAIL:]
    return len(tail.strip()) > 40 and recent.count(tail) >= TAIL_REPEATS


def call_key(name, args):
    """A comparable form of one tool call."""
    try:
        return name + json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return name + repr(args)


WARN_FAILS = 3            # the same tool failing on the same target this many times in a row: tell the model to stop
STOP_FAILS = 5            # … this many: end the turn and hand it back to the user


class Failures:
    """Failures of the same tool on the same target in a row — an edit whose snippet keeps not matching, a path
    that keeps not existing. Each attempt differs a little, so `same_calls` never sees them; a small model then
    retries for the whole step budget without noticing. `record` returns how many such failures are in a row."""

    def __init__(self):
        self.key, self.count = None, 0

    def record(self, name, args, failed):
        target = next((str(args.get(k)) for k in ("path", "command", "url", "ref") if args.get(k)), "")
        key = (name, target)
        if not failed:
            if key == self.key:
                self.key, self.count = None, 0
            return 0
        self.count = self.count + 1 if key == self.key else 1
        self.key = key
        return self.count

    @staticmethod
    def note(name, target, count):
        """What the model is told on top of the error after WARN_FAILS failures in a row."""
        return (f"\n\n[This is failure {count} in a row of {name} on {target or 'the same target'}. Do not try it "
                f"again the same way: read the exact lines (read_file with start/end) or list the folder first, then "
                f"try once — or ask the user with ask_user. After {STOP_FAILS} failures in a row the turn ends.]")


def explain(e, path=""):
    """A tool's OSError as a sentence a model can act on (some carry nothing but the path)."""
    where = path or getattr(e, "filename", None) or (e.args[0] if e.args else "")
    if isinstance(e, IsADirectoryError):
        return f"{where} is a folder, not a file — use list_dir to see what is in it"
    if isinstance(e, NotADirectoryError):
        return f"{where} is a file, not a folder — use read_file to read it"
    if isinstance(e, FileNotFoundError):
        return f"there is no file or folder {where} — list_dir its parent folder to see the real names"
    return str(e)


def same_calls(history, key):
    """True when `key` would be the SAME_CALLS-th identical call in a row, or completes an A-B-A-B cycle."""
    if len(history) >= SAME_CALLS - 1 and all(k == key for k in history[-(SAME_CALLS - 1):]):
        return True
    if len(history) >= 3 and history[-2] == key and history[-1] == history[-3] and history[-1] != key:
        return True
    return False
