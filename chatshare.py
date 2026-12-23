#!/usr/bin/env python3
"""chatshare: share a chat from one AI coding harness with another model.

Reads local transcripts (Codex, Claude Code), turns a session into a portable
Markdown "packet", and frames it as a second-opinion prompt. Usable as a CLI
(copies the prompt to the clipboard) or as a stdio MCP server so any
MCP-capable tool can pull chats directly.

Single file, standard library only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import secrets as _secrets
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

VERSION = "0.1.0"
HOME = Path.home()
CHATSHARE_HOME = Path(os.environ.get("CHATSHARE_HOME", HOME / ".chatshare")).expanduser()
MAX_MSG_CHARS = 20_000      # a single message longer than this is cut in the middle
DEFAULT_MAX_CHARS = 60_000  # whole packet budget; earliest turns are dropped first
SCAN_LIMIT = 300            # most recent transcript files considered per source


# --------------------------------------------------------------------------- model

@dataclass
class Turn:
    user: str
    assistant: list[str] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)

    @property
    def answer(self) -> str:
        return "\n\n".join(a for a in self.assistant if a.strip())


@dataclass
class Session:
    source: str
    id: str
    path: Path
    mtime: float
    title: str = ""
    cwd: str = ""
    model: str = ""
    turns: list[Turn] = field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.source}:{self.id}"


# --------------------------------------------------------------------------- cleaning

# Blocks the harness injects into the user's turn; removed with their content.
NOISE_TAGS = [
    "system-reminder", "environment_context", "user_instructions", "permissions instructions",
    "local-command-stdout", "local-command-stderr", "local-command-caveat", "command-message",
    "turn_aborted", "user_shell_command", "ide_opened_file", "ide_selection",
]
_NOISE_RE = re.compile(
    "|".join(rf"<{re.escape(t)}\b[^>]*>.*?</{re.escape(t)}>" for t in NOISE_TAGS), re.S)
_CMD_RE = re.compile(r"<command-name>(.*?)</command-name>\s*(?:<command-args>(.*?)</command-args>)?", re.S)
_WRAPPER_PREFIXES = ("# AGENTS.md instructions", "<INSTRUCTIONS>", "[Request interrupted", "Caveat: The messages below")


def clean_user_text(text: str) -> str:
    text = _NOISE_RE.sub("", text)
    text = _CMD_RE.sub(lambda m: f"{m.group(1).strip()} {(m.group(2) or '').strip()}".strip(), text)
    text = re.sub(r"</?pasted_content[^>]*>", "", text)
    text = text.strip()
    if text.startswith(_WRAPPER_PREFIXES):
        return ""
    return text


def clip_middle(text: str, limit: int = MAX_MSG_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n\n[... {len(text) - limit} characters cut ...]\n\n{text[-half:]}"


def tool_summary(name: str, payload) -> str:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except (ValueError, TypeError):
            pass
    if isinstance(payload, dict):
        for key in ("command", "cmd", "file_path", "path", "pattern", "query", "url", "description"):
            if key in payload and payload[key]:
                val = payload[key]
                if isinstance(val, list):
                    val = " ".join(map(str, val))
                payload = val
                break
        else:
            payload = json.dumps(payload, ensure_ascii=False)
    s = " ".join(str(payload).split())
    return f"{name}: {s[:100]}{'…' if len(s) > 100 else ''}" if s else name


# --------------------------------------------------------------------------- readers

def _jsonl(path: Path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _recent(paths, limit=SCAN_LIMIT):
    stats = []
    for p in paths:
        try:
            stats.append((os.path.getmtime(p), Path(p)))
        except OSError:
            pass
    stats.sort(key=lambda x: x[0], reverse=True)
    return stats[:limit]


class CodexReader:
    source = "codex"

    def files(self):
        root = Path(os.environ.get("CODEX_HOME", HOME / ".codex")) / "sessions"
        return _recent(glob.glob(str(root / "**" / "rollout-*.jsonl"), recursive=True))

    def read(self, path: Path, mtime: float) -> Session:
        sid = path.stem.split("-", 6)[-1] if path.stem.count("-") >= 6 else path.stem
        s = Session(self.source, sid, path, mtime)
        turn = None
        for o in _jsonl(path):
            t, p = o.get("type"), o.get("payload") or {}
            if t == "session_meta":
                s.id = p.get("id") or s.id
                s.cwd = p.get("cwd") or s.cwd
            elif t == "turn_context" and p.get("model"):
                s.model = p["model"]
            elif t == "event_msg" and p.get("type") == "thread_settings_applied":
                s.model = (p.get("thread_settings") or {}).get("model") or s.model
            elif t == "response_item":
                pt = p.get("type")
                if pt == "message" and p.get("role") == "user":
                    text = clean_user_text("\n".join(c.get("text", "") for c in p.get("content", [])))
                    if text:
                        turn = Turn(text)
                        s.turns.append(turn)
                elif pt == "message" and p.get("role") == "assistant" and turn:
                    text = "\n".join(c.get("text", "") for c in p.get("content", [])).strip()
                    if text:
                        turn.assistant.append(text)
                elif pt in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call") and turn:
                    name = p.get("name") or pt.replace("_call", "")
                    turn.tools.append(tool_summary(name, p.get("arguments") or p.get("input") or p.get("action") or ""))
        s.title = s.turns[0].user if s.turns else ""
        return s


class ClaudeCodeReader:
    source = "claude-code"

    def files(self):
        root = Path(os.environ.get("CLAUDE_CONFIG_DIR", HOME / ".claude")) / "projects"
        return _recent(glob.glob(str(root / "*" / "*.jsonl")))

    def read(self, path: Path, mtime: float) -> Session:
        s = Session(self.source, path.stem, path, mtime)
        custom_title = ""
        turn = None
        for o in _jsonl(path):
            t = o.get("type")
            if t == "custom-title":
                custom_title = o.get("customTitle") or custom_title
                continue
            if t not in ("user", "assistant") or o.get("isSidechain") or o.get("isMeta"):
                continue
            s.cwd = s.cwd or o.get("cwd", "")
            msg = o.get("message") or {}
            content = msg.get("content")
            if t == "user":
                if isinstance(content, str):
                    parts = [content]
                else:
                    parts = [c.get("text", "") for c in content or [] if c.get("type") == "text"]
                text = clean_user_text("\n".join(parts))
                if text:
                    turn = Turn(text)
                    s.turns.append(turn)
            elif turn:
                if msg.get("model") and not msg["model"].startswith("<"):
                    s.model = msg["model"]
                for c in content or []:
                    if c.get("type") == "text" and c.get("text", "").strip():
                        turn.assistant.append(c["text"].strip())
                    elif c.get("type") == "tool_use":
                        turn.tools.append(tool_summary(c.get("name", "tool"), c.get("input")))
        s.title = custom_title or (s.turns[0].user if s.turns else "")
        return s


def _pb_fields(buf: bytes) -> dict:
    """Minimal protobuf decoder: field number -> list of ints / bytes. Raises on malformed input."""
    out: dict = {}
    i, n = 0, len(buf)

    def varint():
        nonlocal i
        shift = result = 0
        while True:
            b = buf[i]
            i += 1
            result |= (b & 0x7F) << shift
            if b < 0x80:
                return result
            shift += 7

    while i < n:
        key = varint()
        num, wire = key >> 3, key & 7
        if wire == 0:
            val = varint()
        elif wire == 1:
            val, i = buf[i:i + 8], i + 8
        elif wire == 2:
            ln = varint()
            val, i = buf[i:i + ln], i + ln
        elif wire == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError("unsupported wire type")
        if i > n:
            raise ValueError("truncated")
        out.setdefault(num, []).append(val)
    return out


def _pb_get(buf: bytes, *path: int):
    """All values at a nested field path, e.g. _pb_get(b, 20, 7) -> list of submessages."""
    vals = [buf]
    for num in path:
        nxt = []
        for v in vals:
            if isinstance(v, bytes):
                try:
                    nxt += _pb_fields(v).get(num, [])
                except (ValueError, IndexError):
                    pass
        vals = nxt
    return vals


def _pb_str(buf: bytes, *path: int) -> str:
    for v in _pb_get(buf, *path):
        if isinstance(v, bytes):
            try:
                return v.decode("utf-8")
            except UnicodeDecodeError:
                pass
    return ""


class AntigravityReader:
    """Best effort: Antigravity's step records are undocumented protobuf.

    Layout seen in Antigravity 2026-12: step_type 14 = user message (field 19.2);
    step_type 15 = model turn (reply text 20.1, tool calls 20.7 with name .2, JSON args .3).
    """
    source = "antigravity"
    USER, MODEL = 14, 15
    _MODEL_RE = re.compile(rb"\b((?:gemini|claude|gpt)-[a-z0-9][a-z0-9.\-]*[a-z0-9])\b", re.I)

    def __init__(self):
        self._summaries = None

    def root(self) -> Path:
        return HOME / ".gemini" / "antigravity"

    def files(self):
        self._summaries = None  # re-read titles on each listing
        return _recent(glob.glob(str(self.root() / "conversations" / "*.db")))

    def _connect(self, path: Path):
        # mode=ro fails on Antigravity's live WAL databases, so open normally and forbid writes.
        import sqlite3
        db = sqlite3.connect(str(path), timeout=2)
        db.execute("PRAGMA query_only = 1")
        return db

    def summaries(self) -> dict:
        if self._summaries is None:
            self._summaries = {}
            db_path = self.root() / "conversation_summaries.db"
            if db_path.exists():
                try:
                    with self._connect(db_path) as db:
                        for cid, title, ws in db.execute(
                                "select conversation_id, title, workspace_uris from conversation_summaries"):
                            self._summaries[cid] = (title or "", ws or "")
                except Exception:
                    pass
        return self._summaries

    def read(self, path: Path, mtime: float) -> Session:
        s = Session(self.source, path.stem, path, mtime)
        title, ws = self.summaries().get(path.stem, ("", ""))
        s.cwd = ws.split(",")[0].replace("file://", "") if ws else ""
        turn = None
        db = self._connect(path)
        try:
            for step_type, payload in db.execute(
                    "select step_type, step_payload from steps where step_type in (?, ?) order by idx",
                    (self.USER, self.MODEL)):
                payload = payload or b""
                if step_type == self.USER:
                    text = clean_user_text(_pb_str(payload, 19, 2))
                    if text:
                        turn = Turn(text)
                        s.turns.append(turn)
                elif turn:
                    text = _pb_str(payload, 20, 1).strip()
                    if text:
                        turn.assistant.append(text)
                    for call in _pb_get(payload, 20, 7):
                        turn.tools.append(tool_summary(_pb_str(call, 2) or "tool", _pb_str(call, 3)))
            # Each generation records its model at field 1.19; later rows can also list the
            # models subagents may use, so don't just grep for the first model-like string.
            for (data,) in db.execute("select data from gen_metadata order by idx desc limit 1"):
                model = _pb_str(data or b"", 1, 19)
                if self._MODEL_RE.fullmatch(model.encode()):
                    s.model = model
        finally:
            db.close()
        s.title = title or (s.turns[0].user if s.turns else "")
        return s


class ChatroomReader:
    """Group chats from chatroom.py (~/.chatshare/rooms/*.json). Each turn's answer
    holds every agent's replies, labelled by name."""
    source = "chatroom"
    NAMES = {"claude": "Claude", "codex": "Codex", "gemini": "Gemini"}

    def files(self):
        return _recent(glob.glob(str(CHATSHARE_HOME / "rooms" / "*.json")))

    def read(self, path: Path, mtime: float) -> Session:
        data = json.loads(path.read_text(encoding="utf-8"))
        s = Session(self.source, data.get("id", path.stem), path, mtime,
                    title=data.get("name", ""), cwd=data.get("cwd", ""))
        turn = None
        seen = set()
        for m in data.get("messages", []):
            if m.get("kind") == "import" and turn:   # a chat shared into the room: point to it, don't copy it
                turn.user += f"\n\n[Shared chat: {m.get('title', '')} ({m.get('ref', '')})]"
                continue
            if m.get("kind") != "message":
                continue
            if m["author"] == "you":
                turn = Turn(m["text"])
                s.turns.append(turn)
            elif turn:
                name = self.NAMES.get(m["author"], m["author"])
                seen.add(name)
                turn.assistant.append(f"**{name}:** {m['text']}")
        s.model = ", ".join(sorted(seen))
        return s


READERS = {r.source: r for r in (CodexReader(), ClaudeCodeReader(), AntigravityReader(), ChatroomReader())}


def iter_sessions(source: str | None = None, query: str | None = None, limit: int = 20):
    """Most recent sessions with at least one real user message, newest first."""
    if source and source not in READERS:
        raise ChatshareError(f"Unknown source {source!r}. Known: {', '.join(READERS)}")
    candidates = []
    for name, reader in READERS.items():
        if source and name != source:
            continue
        candidates += [(m, p, reader) for m, p in reader.files()]
    candidates.sort(key=lambda x: x[0], reverse=True)
    q = query.lower() if query else None
    out = []
    for mtime, path, reader in candidates:
        if q:
            try:
                if q not in path.read_text(encoding="utf-8", errors="replace").lower():
                    continue
            except OSError:
                continue
        try:
            s = reader.read(path, mtime)
        except Exception:  # a malformed transcript should not break listing
            continue
        if not s.turns:
            continue
        if q and not any(q in x.lower() for t in s.turns for x in [t.user, *t.assistant]) and q not in s.title.lower():
            continue
        out.append(s)
        if len(out) >= limit:
            break
    return out


def find_session(ref: str) -> Session:
    """Resolve 'source:id', 'source:id-prefix', a bare id prefix, or 'last[:source]'."""
    ref = ref.strip()
    if ref == "last" or ref.startswith("last:"):
        src = ref.partition(":")[2] or None
        found = iter_sessions(src, limit=1)
        if not found:
            raise ChatshareError("No sessions found.")
        return found[0]
    source, _, sid = ref.rpartition(":")
    sources = [source] if source else list(READERS)
    matches = []
    for name in sources:
        reader = READERS.get(name)
        if not reader:
            raise ChatshareError(f"Unknown source {name!r}. Known: {', '.join(READERS)}")
        for mtime, path in reader.files():
            if sid in path.stem:
                s = reader.read(path, mtime)
                if s.id.startswith(sid) or sid in path.stem:
                    matches.append(s)
    if not matches:
        raise ChatshareError(f"No session matches {ref!r}. Run `chatshare list` to see refs.")
    if len({m.ref for m in matches}) > 1:
        raise ChatshareError(f"{ref!r} is ambiguous: " + ", ".join(m.ref for m in matches[:5]))
    return matches[0]


# --------------------------------------------------------------------------- redaction

_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{40,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"xox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
]
_ASSIGN_RE = re.compile(
    r"(?P<key>\b[A-Za-z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY)[A-Za-z0-9_]*)"
    r"(?P<sep>\s*[=:]\s*)(?P<q>[\"']?)(?P<val>[^\s\"'`]{8,})(?P=q)", re.I)
_BEARER_RE = re.compile(r"(?P<pre>\bBearer\s+)(?P<val>[A-Za-z0-9_\-\.=]{20,})")


def redact(text: str, seen: set) -> str:
    def sub(m):
        seen.add(m.group(0))
        return "[REDACTED]"

    for pat in _SECRET_PATTERNS:
        text = pat.sub(sub, text)

    def assign(m):
        if m.group("val") == "[REDACTED]":
            return m.group(0)
        seen.add(m.group("val"))
        return f"{m.group('key')}{m.group('sep')}{m.group('q')}[REDACTED]{m.group('q')}"

    text = _ASSIGN_RE.sub(assign, text)

    def bearer(m):
        seen.add(m.group("val"))
        return f"{m.group('pre')}[REDACTED]"

    return _BEARER_RE.sub(bearer, text)


# --------------------------------------------------------------------------- packets

MODES = ("anon", "named", "blind")
_U, _A, _T = "<!-- chatshare:user -->", "<!-- chatshare:assistant -->", "<!-- chatshare:tools -->"


@dataclass
class Packet:
    id: str
    meta: dict
    turns: list[Turn]

    def to_markdown(self) -> str:
        lines = ["---"]
        for k, v in self.meta.items():
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
        lines.append("---\n")
        for i, t in enumerate(self.turns, 1):
            lines += [f"## Turn {i}", _U, t.user, _A, t.answer]
            if t.tools:
                lines += [_T, "\n".join(t.tools)]
            lines.append("")
        return "\n".join(lines)

    @classmethod
    def from_markdown(cls, text: str) -> "Packet":
        m = re.match(r"---\n(.*?)\n---\n", text, re.S)
        if not m:
            raise ChatshareError("Not a chatshare packet (missing frontmatter).")
        meta = {}
        for line in m.group(1).splitlines():
            k, _, v = line.partition(": ")
            try:
                meta[k] = json.loads(v)
            except ValueError:
                meta[k] = v
        turns = []
        for chunk in text[m.end():].split(_U)[1:]:
            user, _, rest = chunk.partition(_A)
            answer, _, tools = rest.partition(_T)
            answer = re.sub(r"\n## Turn \d+\s*$", "", answer.strip()).strip()
            tools = re.sub(r"\n## Turn \d+\s*$", "", tools.strip()).strip()
            turns.append(Turn(user.strip(), [answer] if answer else [], tools.splitlines() if tools else []))
        return cls(meta.get("id", ""), meta, turns)


class FolderStore:
    """put/get/list over a folder of .md packets. Swap for a remote store later."""

    def __init__(self, root: Path = CHATSHARE_HOME / "packets"):
        self.root = root

    def put(self, packet: Packet) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{packet.id}.md"
        path.write_text(packet.to_markdown(), encoding="utf-8")
        return path

    def _path(self, pid: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9._\-]+", pid or ""):
            raise ChatshareError(f"Invalid packet id {pid!r}.")
        exact = self.root / f"{pid}.md"
        if exact.exists():
            return exact
        hits = sorted(self.root.glob(f"{pid}*.md")) if self.root.exists() else []
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ChatshareError(f"No packet {pid!r}. Run `chatshare packets`.")
        raise ChatshareError(f"{pid!r} is ambiguous: " + ", ".join(h.stem for h in hits[:5]))

    def get(self, pid: str) -> Packet:
        return Packet.from_markdown(self._path(pid).read_text(encoding="utf-8"))

    def list(self, limit: int = 20) -> list[Packet]:
        if not self.root.exists():
            return []
        paths = sorted(self.root.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
        out = []
        for p in paths:
            try:
                out.append(Packet.from_markdown(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return out


STORE = FolderStore()


def select_turns(turns: list[Turn], spec: str | None) -> list[Turn]:
    if not spec or spec == "all":
        return turns
    if spec == "last":
        return turns[-1:]
    try:
        n = int(spec)
    except ValueError:
        raise ChatshareError(f"--turn must be 'all', 'last' or a number, got {spec!r}")
    if not 1 <= n <= len(turns):
        raise ChatshareError(f"Turn {n} out of range (session has {len(turns)} turns).")
    return [turns[n - 1]]


def device_id() -> str:
    """A stable, anonymous id for this computer, so packets from different machines can be told apart."""
    import hashlib
    return "device-" + hashlib.sha256(socket.gethostname().split(".")[0].encode()).hexdigest()[:8]


def home_relative(path: str) -> str:
    home = str(Path.home())
    if path == home or path.startswith(home + os.sep):
        return "~" + path[len(home):]
    return path


def make_packet(session: Session, mode: str = "anon", turn: str | None = None,
                max_chars: int = DEFAULT_MAX_CHARS) -> tuple[Packet, int]:
    if mode not in MODES:
        raise ChatshareError(f"mode must be one of {', '.join(MODES)}")
    chosen = select_turns(session.turns, turn)
    seen: set = set()
    turns = [Turn(redact(clip_middle(t.user), seen),
                  [redact(clip_middle(t.answer), seen)] if t.answer else [],
                  [redact(x, seen) for x in t.tools]) for t in chosen]
    dropped = 0
    while len(turns) > 1 and sum(len(t.user) + len(t.answer) for t in turns) > max_chars:
        turns.pop(0)
        dropped += 1
    now = dt.datetime.now().astimezone()
    pid = f"{now:%Y%m%d-%H%M%S}-{session.source}-{_secrets.token_hex(2)}"
    # The header is redacted like the body: the title is usually the first message, even when
    # that turn wasn't shared. The computer's name becomes a stable id, and the home folder ~.
    title = session.title.splitlines()[0][:120] if session.title else ""
    meta = {
        "id": pid,
        "created": now.isoformat(timespec="seconds"),
        "device": device_id(),
        "source": session.source,
        "session": session.ref,
        "title": redact(title, seen),
        "model": session.model,
        "cwd": redact(home_relative(session.cwd), seen),
        "mode": mode,
        "turns": len(turns),
        "turns_dropped": dropped,
        "redactions": len(seen),
    }
    return Packet(pid, meta, turns), len(seen)


# --------------------------------------------------------------------------- prompts

def _label(packet: Packet, mode: str) -> str:
    if mode == "named" and packet.meta.get("model"):
        return packet.meta["model"]
    return "another AI model"


def render_prompt(packet: Packet, mode: str | None = None, tools: bool = False) -> str:
    mode = mode or packet.meta.get("mode", "anon")
    turns = packet.turns
    dropped = packet.meta.get("turns_dropped", 0)
    if mode == "blind":
        if len(turns) == 1:
            body = turns[0].user
        else:
            body = "\n\n".join(f"**Message {i}:**\n{t.user}" for i, t in enumerate(turns, 1))
        return (
            "I'm collecting independent opinions on the following. Please answer it yourself, "
            "from scratch.\n\n"
            f"<question>\n{body}\n</question>\n\n"
            "Afterwards I'll show you another model's answer to compare, so commit to your own view.\n"
            f"(packet {packet.id})"
        )
    label = _label(packet, mode)
    speaker = label if mode == "named" else "Other model"
    if packet.meta.get("source") == "chatroom":  # several models replied, each already labelled
        label = f"a group of AI models ({packet.meta['model']})" if mode == "named" and packet.meta.get("model") \
            else "a group of other AI models"
        speaker = "Them"
    parts = []
    if dropped:
        parts.append(f"_(the earliest {dropped} turn(s) were omitted for length)_")
    for t in turns:
        parts.append(f"**Me:**\n{t.user}")
        answer = t.answer or "_(no text reply)_"
        if t.tools and tools:
            answer += "\n\n_Tool calls:_\n" + "\n".join(f"- {x}" for x in t.tools)
        elif t.tools:
            answer += f"\n\n_({len(t.tools)} tool calls omitted)_"
        parts.append(f"**{speaker}:**\n{answer}")
    convo = "\n\n".join(parts)
    return (
        f"I asked {label} the following. Here's the conversation:\n\n"
        f"<conversation>\n{convo}\n</conversation>\n\n"
        "What do you think? Give your own view. Point out where you disagree and why; "
        "don't summarize their answer. If you agree, say what you'd verify first.\n"
        f"(packet {packet.id})"
    )


def render_reveal(packet: Packet, named: bool = False) -> str:
    label = packet.meta.get("model") if named and packet.meta.get("model") else "another AI model"
    if len(packet.turns) == 1:
        answer = packet.turns[0].answer or "_(no text reply)_"
    else:
        answer = "\n\n".join(f"**Reply to message {i}:**\n{t.answer or '_(no text reply)_'}"
                             for i, t in enumerate(packet.turns, 1))
    return (
        f"Here's what {label} answered to the same question:\n\n"
        f"<their_answer>\n{answer}\n</their_answer>\n\n"
        "Compare it with your answer. Where do you disagree, who is right and why, "
        "and what did either of you miss?"
    )


# --------------------------------------------------------------------------- helpers

class ChatshareError(Exception):
    pass


def copy_to_clipboard(text: str) -> bool:
    if sys.platform == "darwin":
        cmds = [["pbcopy"]]
    elif os.name == "nt":
        # clip.exe reads the console code page; UTF-16LE with BOM is read correctly.
        try:
            subprocess.run(["clip.exe"], input=b"\xff\xfe" + text.encode("utf-16-le"), check=True)
            return True
        except (OSError, subprocess.CalledProcessError):
            return False
    else:
        cmds = [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    for cmd in cmds:
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True)
                return True
            except (OSError, subprocess.CalledProcessError):
                continue
    return False


def ago(ts: float) -> str:
    d = dt.datetime.now().timestamp() - ts
    for unit, secs in (("d", 86400), ("h", 3600), ("m", 60)):
        if d >= secs:
            return f"{int(d // secs)}{unit} ago"
    return "just now"


def one_line(s: str, n: int = 70) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def session_rows(sessions):
    return [{
        "ref": s.ref,
        "source": s.source,
        "updated": dt.datetime.fromtimestamp(s.mtime).astimezone().isoformat(timespec="minutes"),
        "title": one_line(s.title, 100),
        "model": s.model,
        "turns": len(s.turns),
        "cwd": s.cwd,
    } for s in sessions]


# --------------------------------------------------------------------------- CLI

def cmd_list(a):
    sessions = iter_sessions(a.source, a.query, a.n)
    if a.json:
        print(json.dumps(session_rows(sessions), indent=2, ensure_ascii=False))
        return
    if not sessions:
        print("No sessions found.")
        return
    for i, s in enumerate(sessions, 1):
        print(f"{i:>2}. {s.source:<11} {ago(s.mtime):>8}  {one_line(s.title, 60):<60}  "
              f"{len(s.turns)}t  {s.source}:{s.id if len(s.id) <= 20 else s.id[:8]}")


def pick_session(a) -> Session:
    if a.ref:
        return find_session(a.ref)
    if a.last:
        found = iter_sessions(a.source, limit=1)
        if not found:
            raise ChatshareError("No sessions found.")
        return found[0]
    sessions = iter_sessions(a.source, a.query, 15)
    if not sessions:
        raise ChatshareError("No sessions found.")
    if not sys.stdin.isatty():
        raise ChatshareError("Give a ref or --last when not running interactively.")
    for i, s in enumerate(sessions, 1):
        print(f"{i:>2}. {s.source:<11} {ago(s.mtime):>8}  {one_line(s.title, 60)}")
    choice = input("Share which? [1] ").strip() or "1"
    try:
        return sessions[int(choice) - 1]
    except (ValueError, IndexError):
        raise ChatshareError(f"Not a valid choice: {choice!r}")


def deliver(text: str, a):
    if a.print or not copy_to_clipboard(text):
        print(text)
        if not a.print:
            print("\n(clipboard unavailable; printed instead)", file=sys.stderr)
    else:
        print("Prompt copied to clipboard.", file=sys.stderr)


def cmd_share(a):
    s = pick_session(a)
    packet, n_red = make_packet(s, a.mode, a.turn, a.max_chars)
    path = STORE.put(packet)
    print(f"Saved packet {packet.id} ({packet.meta['turns']} turn(s), mode {a.mode}"
          f"{f', {n_red} secret(s) redacted' if n_red else ''}) -> {path}", file=sys.stderr)
    deliver(render_prompt(packet, a.mode, a.tools), a)
    if a.mode == "blind":
        print(f"After it answers, run: chatshare reveal {packet.id}", file=sys.stderr)


def cmd_reveal(a):
    deliver(render_reveal(STORE.get(a.id), a.named), a)


def cmd_packets(a):
    packets = STORE.list(a.n)
    if a.json:
        print(json.dumps([p.meta for p in packets], indent=2, ensure_ascii=False))
        return
    if not packets:
        print(f"No packets yet in {STORE.root}.")
        return
    for p in packets:
        m = p.meta
        print(f"{p.id:<36} {m.get('mode', ''):<6} {m.get('model', '') or '?':<18} {one_line(m.get('title', ''), 50)}")


def cmd_get(a):
    packet = STORE.get(a.id)
    if a.raw:
        print(packet.to_markdown())
    else:
        deliver(render_prompt(packet, a.mode, a.tools), a)


def cmd_show(a):
    s = find_session(a.ref)
    print(f"{s.ref}  model={s.model or '?'}  cwd={s.cwd}\n")
    for i, t in enumerate(s.turns, 1):
        print(f"--- turn {i} ---\n> {t.user}\n\n{t.answer}\n")
        if t.tools:
            print(f"({len(t.tools)} tool calls)\n")


# --------------------------------------------------------------------------- MCP server (stdio)

MCP_TOOLS = [
    {
        "name": "list_recent_chats",
        "description": ("List recent chat sessions from local AI coding tools (Codex, Claude Code), newest first. "
                        "Use the returned ref with get_chat."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string", "enum": list(READERS), "description": "Only this tool's chats."},
                "query": {"type": "string", "description": "Only chats containing this text (case-insensitive)."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 15},
            },
        },
    },
    {
        "name": "get_chat",
        "description": ("Fetch a chat as a second-opinion prompt (secrets redacted) and save it as a packet. "
                        "ref is from list_recent_chats, or 'last' / 'last:codex'. mode: anon (default; the other "
                        "model is unnamed), named, or blind (question only; call reveal_answer after answering). "
                        "Form your own view before reading the other model's answer."),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "mode": {"type": "string", "enum": list(MODES), "default": "anon"},
                "turn": {"type": "string", "description": "'all' (default), 'last', or a turn number."},
                "include_tools": {"type": "boolean", "default": False,
                                  "description": "Include one-line summaries of tool calls."},
            },
            "required": ["ref"],
        },
    },
    {
        "name": "reveal_answer",
        "description": "For a blind packet: show the original model's answer so you can compare it with yours.",
        "inputSchema": {"type": "object", "properties": {"packet_id": {"type": "string"}},
                        "required": ["packet_id"]},
    },
    {
        "name": "list_packets",
        "description": "List saved chatshare packets (chats that were shared earlier), newest first.",
        "inputSchema": {"type": "object",
                        "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20}}},
    },
    {
        "name": "get_packet",
        "description": "Get a saved packet as a second-opinion prompt.",
        "inputSchema": {
            "type": "object",
            "properties": {"packet_id": {"type": "string"},
                           "mode": {"type": "string", "enum": list(MODES)}},
            "required": ["packet_id"],
        },
    },
]


def _require(args: dict, key: str):
    val = args.get(key)
    if val in (None, ""):
        raise ChatshareError(f"Missing required argument '{key}'.")
    return val


def mcp_call(name: str, args: dict) -> str:
    if name == "list_recent_chats":
        sessions = iter_sessions(args.get("source"), args.get("query"), int(args.get("limit") or 15))
        return json.dumps(session_rows(sessions), indent=1, ensure_ascii=False) if sessions else "No sessions found."
    if name == "get_chat":
        mode = args.get("mode") or "anon"
        packet, _ = make_packet(find_session(_require(args, "ref")), mode, args.get("turn"))
        STORE.put(packet)
        return render_prompt(packet, mode, bool(args.get("include_tools")))
    if name == "reveal_answer":
        return render_reveal(STORE.get(_require(args, "packet_id")))
    if name == "list_packets":
        packets = STORE.list(int(args.get("limit") or 20))
        return json.dumps([p.meta for p in packets], indent=1, ensure_ascii=False) if packets else "No packets yet."
    if name == "get_packet":
        packet = STORE.get(_require(args, "packet_id"))
        return render_prompt(packet, args.get("mode"))
    raise ChatshareError(f"Unknown tool {name!r}.")


def mcp_handle(msg: dict):
    mid, method = msg.get("id"), msg.get("method")
    if mid is None:  # notification
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    if method == "initialize":
        version = (msg.get("params") or {}).get("protocolVersion") or "2025-06-18"
        return ok({"protocolVersion": version, "capabilities": {"tools": {}},
                   "serverInfo": {"name": "chatshare", "version": VERSION}})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": MCP_TOOLS})
    if method == "tools/call":
        params = msg.get("params") or {}
        try:
            text, err = mcp_call(params.get("name", ""), params.get("arguments") or {}), False
        except ChatshareError as e:
            text, err = f"Error: {e}", True
        except Exception as e:  # never crash the server on one bad call
            text, err = f"Error: {type(e).__name__}: {e}", True
        return ok({"content": [{"type": "text", "text": text}], "isError": err})
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def cmd_mcp(_a):
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                  "error": {"code": -32700, "message": "Parse error"}}) + "\n")
            out.flush()
            continue
        batch = msg if isinstance(msg, list) else [msg]
        replies = [r for r in (mcp_handle(m) for m in batch if isinstance(m, dict)) if r]
        if replies:
            out.write(json.dumps(replies if isinstance(msg, list) else replies[0], ensure_ascii=False) + "\n")
            out.flush()


# --------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(prog="chatshare", description="Share AI chats between harnesses for a second opinion.")
    ap.add_argument("--version", action="version", version=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="recent sessions across tools")
    p.add_argument("-s", "--source", choices=list(READERS))
    p.add_argument("-q", "--query")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("share", help="make a packet and copy a second-opinion prompt")
    p.add_argument("ref", nargs="?", help="session ref from `list` (prefix ok); omit to pick")
    p.add_argument("--last", action="store_true", help="most recent session (with -s: from that tool)")
    p.add_argument("-s", "--source", choices=list(READERS))
    p.add_argument("-q", "--query")
    p.add_argument("-m", "--mode", choices=MODES, default="anon")
    p.add_argument("-t", "--turn", help="all (default), last, or a turn number")
    p.add_argument("--tools", action="store_true", help="include one-line tool call summaries")
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("-p", "--print", action="store_true", help="print instead of copying")
    p.set_defaults(fn=cmd_share)

    p = sub.add_parser("reveal", help="after a blind share: the original answer, for comparison")
    p.add_argument("id")
    p.add_argument("--named", action="store_true", help="say which model it was")
    p.add_argument("-p", "--print", action="store_true")
    p.set_defaults(fn=cmd_reveal)

    p = sub.add_parser("packets", help="saved packets")
    p.add_argument("-n", type=int, default=20)
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_packets)

    p = sub.add_parser("get", help="re-use a saved packet")
    p.add_argument("id")
    p.add_argument("-m", "--mode", choices=MODES)
    p.add_argument("--tools", action="store_true")
    p.add_argument("--raw", action="store_true", help="print the packet file itself")
    p.add_argument("-p", "--print", action="store_true")
    p.set_defaults(fn=cmd_get)

    p = sub.add_parser("show", help="print a session's cleaned transcript")
    p.add_argument("ref")
    p.set_defaults(fn=cmd_show)

    p = sub.add_parser("mcp", help="run as an MCP server on stdio")
    p.set_defaults(fn=cmd_mcp)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except ChatshareError as e:
        print(f"chatshare: {e}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
