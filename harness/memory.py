"""Project memory: standing instructions the agent should always have in front of it.

Read (first match wins) from the workspace:  .llm/memory.md  →  AGENTS.md  →  CLAUDE.md
`/remember <text>` appends a line to .llm/memory.md (created on demand, never elsewhere).
"""
import os

CANDIDATES = (".llm/memory.md", "AGENTS.md", "CLAUDE.md")
MAX_CHARS = 6000          # a standing prompt must stay small; the tail of a long file is cut
WRITABLE = ".llm/memory.md"


def find(root):
    for rel in CANDIDATES:
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return None


def load(root):
    """(relative_path, text) of the project's instructions, or (None, "")."""
    p = find(root)
    if not p:
        return None, ""
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        return None, ""
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS].rsplit("\n", 1)[0] + "\n… (truncated)"
    return os.path.relpath(p, root), text


def remember(root, note):
    """Append one note to .llm/memory.md; returns the path written."""
    note = " ".join(note.split())
    if not note:
        raise ValueError("nothing to remember")
    p = os.path.join(root, WRITABLE)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"- {note}\n")
    return p


def system_block(root):
    rel, text = load(root)
    if not text:
        return ""
    return f"\n\nProject instructions (from {rel}) — follow them:\n{text}"


# ───────────────────────── session notes (written by the agent itself) ─────────────────────────
SESSION = ".llm/session.md"
SESSION_MAX = 3000


def load_session(root):
    p = os.path.join(root, SESSION)
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        return ""
    return text[:SESSION_MAX].rsplit("\n", 1)[0] + "\n…" if len(text) > SESSION_MAX else text


def save_session(root, text):
    text = text.strip()
    if not text:
        return None
    p = os.path.join(root, SESSION)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.replace(tmp, p)
    return p


def session_block(root):
    text = load_session(root)
    if not text:
        return ""
    return ("\n\nNotes you saved at the end of the previous session (they may be outdated — verify "
            "against the files before relying on them):\n" + text)


# ───────────────────────── implementation plan (written by Plan mode) ─────────────────────────
PLAN = ".llm/plan.md"
PLAN_MAX = 4000


def load_plan(root):
    p = os.path.join(root, PLAN)
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        return ""
    return text[:PLAN_MAX].rsplit("\n", 1)[0] + "\n…" if len(text) > PLAN_MAX else text


def save_plan(root, text):
    text = str(text or "").strip()
    if not text:
        return None
    p = os.path.join(root, PLAN)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    os.replace(tmp, p)
    return p


def plan_block(root):
    text = load_plan(root)
    if not text:
        return ""
    return "\n\nCurrent implementation plan saved in .llm/plan.md:\n" + text


# ───────────────────────── persistent SSD working context ─────────────────────────
CONTEXT_DIR = ".llm/context"
CONTEXT_MAX_BYTES = 48_000
CONTEXT_MAX_MSGS = 40


def _context_path(root, chat_id):
    import re
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(chat_id or "").strip())[:100]
    if not safe:
        return None
    return os.path.join(root, CONTEXT_DIR, safe + ".json")


_POISONED_TOOL_TEXT_RE = None


def is_poisoned_tool_text(text):
    """True when an assistant text message contains leaked pseudo-tool-call syntax that would
    corrupt in-context function calling on subsequent turns."""
    global _POISONED_TOOL_TEXT_RE
    if not isinstance(text, str) or not text:
        return False
    if _POISONED_TOOL_TEXT_RE is None:
        import re
        _POISONED_TOOL_TEXT_RE = re.compile(
            r"(?:\[Tools used:|<tool_call\|>|<\|call>|"
            r"\b(?:read_file|edit_file|write_file|search|list_dir|run|ask_user|"
            r"server_start|server_stop|server_logs|browser_open|browser_act|browser_screenshot)\s*\{)",
            re.IGNORECASE,
        )
    return bool(_POISONED_TOOL_TEXT_RE.search(text))


def repair_convo(convo):
    """Ensure every assistant tool_calls block is matched by tool results, drop orphaned tool rows,
    and strip plain-text leaked tool-call turns so saved working context can safely move across
    MLX, GGUF (llama.cpp), and remote APIs without poisoning function calling."""
    raw = [dict(m) for m in (convo or []) if isinstance(m, dict) and m.get("role") in ("user", "assistant", "tool")]
    out = []
    i = 0
    while i < len(raw):
        m = raw[i]
        role = m.get("role")
        if role == "tool":
            # Orphaned tool message without a preceding assistant tool_calls block — skip.
            i += 1
            continue
        if role == "assistant" and not m.get("tool_calls") and is_poisoned_tool_text(m.get("content")):
            # Drop corrupted plain-text tool-call echoes so models don't keep imitating them.
            i += 1
            continue
        if role == "assistant" and isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
            tcs = [tc for tc in m["tool_calls"] if isinstance(tc, dict) and tc.get("id")]
            if not tcs:
                m2 = {k: v for k, v in m.items() if k != "tool_calls"}
                if m2.get("content"):
                    out.append(m2)
                i += 1
                continue
            out.append(dict(m, tool_calls=tcs))
            expected = [tc["id"] for tc in tcs]
            by_id = {}
            j = i + 1
            while j < len(raw) and raw[j].get("role") == "tool":
                tid = raw[j].get("tool_call_id")
                if tid:
                    by_id[tid] = raw[j]
                j += 1
            for tid in expected:
                if tid in by_id:
                    out.append(by_id[tid])
                else:
                    out.append({"role": "tool", "tool_call_id": tid,
                                "content": "error: tool call interrupted before result was recorded"})
            i = j
            continue
        out.append(m)
        i += 1
    return out


def load_context(root, chat_id):
    import json
    p = _context_path(root, chat_id)
    if not p or not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(data.get("convo"), list):
            return None
        data["convo"] = repair_convo(data["convo"])
        return data
    except (OSError, ValueError):
        return None


def save_context(root, chat_id, convo, model="", user_count=0, seen_reads=(), files_read=(), files_edited=(),
                 findings=()):
    import json, time
    p = _context_path(root, chat_id)
    if not p:
        return None
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cleaned = repair_convo(convo)
    if len(cleaned) > CONTEXT_MAX_MSGS:
        cleaned = repair_convo(cleaned[-CONTEXT_MAX_MSGS:])
    payload = {
        "chat_id": str(chat_id),
        "model": str(model or ""),
        "user_count": int(user_count or 0),
        "updated": time.time(),
        "seen_reads": [list(x) for x in list(seen_reads)[-120:]],
        "files_read": list(files_read)[-60:],
        "files_edited": list(files_edited)[-60:],
        "findings": [str(x)[:220] for x in list(findings)[-25:]],
        "convo": cleaned,
    }
    raw = json.dumps(payload, ensure_ascii=False)
    while len(raw.encode("utf-8")) > CONTEXT_MAX_BYTES and len(payload["convo"]) > 2:
        # Trim oldest turn/tool message cleanly, preserving tool_calls invariants.
        payload["convo"] = repair_convo(payload["convo"][1:])
        raw = json.dumps(payload, ensure_ascii=False)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(raw)
    os.replace(tmp, p)
    return p


def context_findings_block(saved, cur_model=""):
    """Compact summary of saved SSD findings & files for the system prompt across 'continue' and model switches."""
    if not isinstance(saved, dict):
        return ""
    prev_model = str(saved.get("model") or "")
    files_read = [str(x) for x in (saved.get("files_read") or []) if x]
    files_edited = [str(x) for x in (saved.get("files_edited") or []) if x]
    findings = [str(x) for x in (saved.get("findings") or []) if x][-15:]
    if not (files_read or files_edited or findings or (prev_model and cur_model and prev_model != cur_model)):
        return ""
    lines = ["\n\n[Saved SSD working context from earlier steps:"]
    if prev_model and cur_model and prev_model != cur_model:
        lines.append(f"- Switched model: {prev_model} -> {cur_model}")
    if files_read:
        lines.append("- Already inspected files: " + ", ".join(files_read[:20]))
    if files_edited:
        lines.append("- Already edited files: " + ", ".join(files_edited[:20]))
    if findings:
        lines.append("- Key findings:\n  " + "\n  ".join(findings))
    lines.append("Reuse these saved findings and the conversation history instead of re-scanning unchanged files, and proceed directly with edits.]")
    text = "\n".join(lines)
    return text[:1800] if len(text) > 1800 else text


def clear_context(root, chat_id):
    p = _context_path(root, chat_id)
    if p and os.path.exists(p):
        try:
            os.remove(p)
            return True
        except OSError:
            pass
    return False


def clear_all_contexts(root):
    folder = os.path.join(root, CONTEXT_DIR)
    if not os.path.isdir(folder):
        return 0
    removed = 0
    for name in os.listdir(folder):
        if name.endswith(".json"):
            try:
                os.remove(os.path.join(folder, name))
                removed += 1
            except OSError:
                pass
    return removed
