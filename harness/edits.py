"""Applying an agent's edit: replace one snippet of a file with new text (stdlib only).

The snippet must occur exactly once. A small local model often gets it *almost* right — the indentation off by a
space, a tab where the file has spaces, trailing blanks, Windows line endings, or the "  309  " line numbers that
read_file prints copied in — and an exact-only match then fails the same way again and again while the model
guesses at whitespace. So, as the agents of Cline and Aider do, a snippet that matches only when that whitespace is
ignored is still applied — when it matches exactly one place — with the new text re-indented to the file's. When
nothing matches, the error shows the file's real lines closest to the snippet, with their numbers, so the next
attempt copies them instead of guessing.
"""
import difflib
import re

NUMBERED = re.compile(r"^ *\d+  ")          # read_file's prefix: the line number, right-aligned, then two spaces
SHOW_AROUND = 2                             # lines of context shown around the closest match


class EditError(ValueError):
    pass


def _strip_numbers(s):
    """read_file's line numbers removed, when every non-empty line carries one (else `s` unchanged)."""
    lines = s.split("\n")
    body = [l for l in lines if l.strip()]
    if not body or not all(NUMBERED.match(l) for l in body):
        return s
    return "\n".join(NUMBERED.sub("", l, count=1) for l in lines)


def _indent(line):
    return line[:len(line) - len(line.lstrip(" \t"))]


def _occurrences(text, old):
    """1-based line numbers where `old` starts in `text`."""
    out, i = [], text.find(old)
    while i >= 0 and len(out) < 6:
        out.append(text.count("\n", 0, i) + 1)
        i = text.find(old, i + 1)
    return out


def _loose(lines, old_lines):
    """Start indexes of the windows of `lines` equal to `old_lines` when each line's surrounding whitespace is
    ignored (blank lines must still be blank)."""
    want = [l.strip() for l in old_lines]
    if not any(want):
        return []
    n = len(want)
    return [i for i in range(len(lines) - n + 1) if all(lines[i + k].strip() == want[k] for k in range(n))]


def _reindent(new_lines, old_lines, file_lines):
    """The new text with the snippet's indentation swapped for the file's (first non-blank line of each)."""
    old_first = next((l for l in old_lines if l.strip()), "")
    file_first = next((l for l in file_lines if l.strip()), "")
    have, want = _indent(old_first), _indent(file_first)
    if have == want:
        return new_lines
    return [want + l[len(have):] if l.startswith(have) else l for l in new_lines]


def _closest(lines, old_lines):
    """A block of the file's real lines nearest the snippet, numbered as read_file numbers them — or ""."""
    first = next((l.strip() for l in old_lines if l.strip()), "")
    if not first or not lines:
        return ""
    best, at = 0.0, -1
    for i, line in enumerate(lines):
        m = difflib.SequenceMatcher(None, first, line.strip())
        if m.quick_ratio() > best:                    # (an upper bound: the exact ratio only where it could win)
            r = m.ratio()
            if r > best:
                best, at = r, i
    if best < 0.6:
        return ""
    s, e = max(0, at - SHOW_AROUND), min(len(lines), at + len(old_lines) + SHOW_AROUND)
    return "\n".join(f"{i + 1:5d}  {lines[i]}" for i in range(s, e))


def apply(text, old, new, path="the file"):
    """-> (updated text, how) where `how` is "" for an exact match, else what was forgiven. Raises EditError with a
    message for the model when the snippet is empty, ambiguous or not found."""
    if not old:
        raise EditError("`old` is empty; give the exact snippet to replace")
    crlf = "\r\n" in text and "\r\n" not in old
    t = text.replace("\r\n", "\n") if crlf else text

    def done(updated, how):
        return (updated.replace("\n", "\r\n") if crlf else updated), how

    n = t.count(old)
    if n == 1:
        i = t.find(old)
        inside_indent = t[t.rfind("\n", 0, i) + 1:i]
        # a snippet that starts inside a line's indentation ("  b = 2" in "    b = 2"): replaced as text, the first
        # new line would get the file's extra spaces and the next ones not — broken indentation. Whole lines then.
        # (only when the snippet itself starts with spaces: one copied from its first letter keeps the old behaviour,
        # as its next lines are then written with the file's own indentation)
        if not (inside_indent and not inside_indent.strip() and old[:1] in " \t" and "\n" in new):
            return done(t.replace(old, new, 1), "line endings" if crlf else "")
    if n > 1:
        at = ", ".join(str(x) for x in _occurrences(t, old))
        raise EditError(f"the snippet occurs {n} times in {path} (lines {at}); add a neighbouring line to `old` so it "
                        f"names one place")

    if _strip_numbers(old) != old:                   # the snippet was copied with read_file's line numbers
        old, new = _strip_numbers(old), _strip_numbers(new)
        if t.count(old) == 1:
            return done(t.replace(old, new, 1), "read_file's line numbers")

    lines = t.split("\n")
    old_lines = old.split("\n")
    new_lines = new.split("\n")
    while len(old_lines) > 1 and not old_lines[-1].strip():          # a trailing newline in the snippet
        old_lines.pop()
        if len(new_lines) > 1 and not new_lines[-1].strip():
            new_lines.pop()
    hits = _loose(lines, old_lines)
    if len(hits) == 1:
        i = hits[0]
        window = lines[i:i + len(old_lines)]
        replaced = lines[:i] + _reindent(new_lines, old_lines, window) + lines[i + len(old_lines):]
        return done("\n".join(replaced), "whitespace (indentation, trailing spaces)")
    if len(hits) > 1:
        at = ", ".join(str(h + 1) for h in hits[:6])
        raise EditError(f"the snippet matches {len(hits)} places in {path} (lines {at}); add a neighbouring line to "
                        f"`old` so it names one place")

    near = _closest(lines, old_lines)
    if near:
        raise EditError(f"the snippet is not in {path}, even ignoring whitespace. The closest lines in the file are "
                        f"below — the text differs, not just the spaces. Copy `old` from them (without the line "
                        f"numbers), or read_file the range again:\n{near}")
    raise EditError(f"the snippet is not in {path}, and nothing in it looks similar — the file may have changed: "
                    f"read_file it again before editing")


# ───────────────────────── what a small model gets wrong besides the snippet ─────────────────────────
# A placeholder where code should be: "// ... rest of the code ...", "# existing code here", "<!-- unchanged -->".
# Written into a file, it silently deletes everything it stands for.
LAZY = re.compile(
    r"^\s*(?:#|//|/\*+|<!--|--|;|\*)\s*(?:\.\.\.|…)?\s*(?:"
    r"(?:the\s+)?(?:rest|remainder)\s+of\s+(?:the\s+)?(?:code|file|function|class|component|implementation|methods?"
    r"|content|script|page|html|styles?)"
    r"|(?:existing|unchanged|previous|original|remaining)\s+(?:code|content|implementation|methods?|functions?"
    r"|lines?|html|markup|styles?)\b"
    r"|(?:same|unchanged)\s+as\s+(?:before|above)"
    r"|(?:keep|keeping)\s+(?:the\s+)?(?:existing|rest\s+of\s+the|remaining)\s+code\b"
    r")", re.I | re.M)      # only a line that is nothing but such a comment
LAZY_DOTS = re.compile(r"^\s*(?:#|//|/\*|<!--)\s*(?:\.\.\.|…)\s*(?:\*/|-->)?\s*$", re.M)   # a comment of just "..."


def lazy(new, old=""):
    """The first placeholder line in `new` that `old` does not have, or ""."""
    for rx in (LAZY, LAZY_DOTS):
        for m in rx.finditer(new):
            line = new[new.rfind("\n", 0, m.start()) + 1:new.find("\n", m.end()) if "\n" in new[m.end():] else len(new)]
            if line.strip() and line.strip() not in old:
                return line.strip()
    return ""


def lazy_error(new, old="", path="the file"):
    """An error for a placeholder that would replace real code, or ""."""
    line = lazy(new, old)
    if not line:
        return ""
    return (f"the new text for {path} contains a placeholder instead of code: “{line[:120]}”. Writing it would delete "
            f"the code it stands for. Give the complete text — or change only the lines that differ with edit_file")


def changed_region(before, after, around=2, cap=40):
    """The edited place in `after` as read_file shows it (numbered, with context): the lines between what the two
    texts share at the start and at the end — found by comparison, so a re-indented insert is found too."""
    a, b = before.split("\n"), after.split("\n")
    start = 0
    while start < len(a) and start < len(b) and a[start] == b[start]:
        start += 1
    end_a, end_b = len(a), len(b)
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a, end_b = end_a - 1, end_b - 1
    if start == end_b and start == end_a:
        return ""
    s, e = max(0, start - around), min(len(b), max(end_b, start + 1) + around)
    e = min(e, s + cap)
    return "\n".join(f"{n + 1:5d}  {b[n]}" for n in range(s, e))


def syntax_report(path, before, after):
    """New syntax errors the change brought, from the editor's built-in checks (ui/diagnostics.py), or ""."""
    try:
        from ui import codeinfo, diagnostics
        lang = codeinfo.detect_language(path, after)
        was = [d for d in diagnostics.diagnose(before, lang) if d["severity"] == "error"] if before else []
        now = [d for d in diagnostics.diagnose(after, lang) if d["severity"] == "error"]
    except Exception:
        return ""
    if len(now) <= len(was):
        return ""
    shown = "; ".join(f"line {d['line']}: {d['message']}" for d in now[:3])
    return f"warning: the file has syntax errors after this change ({lang}) — {shown}. Fix them before going on."


def report(path, before, after, whole=False):
    """What a tool says after a successful edit or write: the changed place as it now reads (not for a whole new
    file) and any syntax error the change brought."""
    parts = []
    if not whole:
        place = changed_region(before, after)
        if place:
            parts.append("The changed place now reads:\n" + place)
    elif before:
        parts.append(f"The file went from {len(before.splitlines())} to {len(after.splitlines())} lines.")
    broken = syntax_report(path, before, after)
    if broken:
        parts.append(broken)
    return ("\n" + "\n".join(parts)) if parts else ""
