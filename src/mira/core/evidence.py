"""Evidence the agentic reviewer gathered, kept addressable for the critic.

The agentic loop already fetches files and grep results while it reviews, but
they only live in the conversation. This module records each tool result as an
``EvidenceEntry`` and, for a given draft finding, selects the results that bear
on it so the critic can grade cross-file claims against what the reviewer read.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

DEFAULT_EVIDENCE_MAX_BYTES = 8_192

# A read counts as "near" a finding when its window comes within this many
# lines of the cited lines.
_NEAR_LINES = 40
# Smallest excerpt worth spending budget on.
_MIN_EXCERPT_BYTES = 200
_TRIM_MARKER = "\n… [excerpt trimmed to fit the evidence cap]"

_SKIPPED_OUTPUT_PREFIXES = ("[duplicate call", "[tool budget exhausted", "[error")

_NUMBERED_LINE = re.compile(r"^\s*(\d+)  ")
_GREP_HIT_PATH = re.compile(r"^(\S+?):\d+: ", re.MULTILINE)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_BACKTICKED = re.compile(r"`([^`\n]{1,120})`")
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]{2,})\(")
_FILE_REF = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w/])")

# Words that appear in backticks everywhere and anchor nothing.
_STOP_ANCHORS = frozenset(
    {
        "none", "null", "true", "false", "self", "this", "cls", "str", "int", "float",
        "bool", "list", "dict", "set", "tuple", "the", "and", "for", "not", "def",
        "class", "return", "async", "await", "try", "except", "else", "elif", "with",
        "import", "from", "len", "any", "all", "print", "super", "new", "var", "let",
        "const", "undefined", "error", "exception",
    }
)  # fmt: skip


@dataclass
class EvidenceEntry:
    """One tool call the reviewer made and what came back."""

    tool: str
    args: dict
    output: str
    paths: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    start_line: int | None = None
    end_line: int | None = None
    truncated: bool = False
    empty: bool = False
    capped: bool = False
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> EvidenceEntry:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @property
    def label(self) -> str:
        """Source label, e.g. ``read_file a.py:10-40`` or ``grep_repo "x" (truncated)``."""
        if self.tool == "read_file":
            path = self.args.get("path") or (self.paths[0] if self.paths else "?")
            span = ""
            if self.start_line is not None and self.end_line is not None:
                span = f":{self.start_line}-{self.end_line}"
            text = f"read_file {path}{span}"
        else:
            text = f'{self.tool} "{self.args.get("pattern") or ""}"'
            glob = self.args.get("path_glob")
            if glob:
                text += f" in {glob}"
        flags = []
        if self.empty:
            flags.append("empty")
        if self.truncated:
            flags.append("truncated")
        if self.capped:
            flags.append("result cap hit")
        if flags:
            text += f" ({', '.join(flags)})"
        return text


def record_tool_result(
    log: list[EvidenceEntry], name: str, args: dict | None, output: str
) -> EvidenceEntry | None:
    """Append the tool call's result to ``log``; skip results that carry no evidence."""
    if not isinstance(output, str) or output.startswith(_SKIPPED_OUTPUT_PREFIXES):
        return None
    if name not in ("read_file", "grep_repo"):
        return None
    args = dict(args or {})
    entry = EvidenceEntry(tool=name, args=args, output=output)
    if name == "read_file":
        path = str(args.get("path") or "")
        entry.paths = [path] if path else []
        numbers = [int(m.group(1)) for r in output.split("\n") if (m := _NUMBERED_LINE.match(r))]
        if numbers:
            entry.start_line, entry.end_line = numbers[0], numbers[-1]
        entry.truncated = "[truncated:" in output
        # Not-found / failed / out-of-range reads come back as a bracketed note.
        entry.empty = output.startswith("[")
    else:
        entry.symbols = _symbols_in(str(args.get("pattern") or ""))
        entry.empty = output.startswith(("[no content matches", "[no path matches"))
        entry.capped = "showing first" in output
        entry.truncated = "more files not scanned" in output
        entry.paths = list(dict.fromkeys(_GREP_HIT_PATH.findall(output)))
    log.append(entry)
    return entry


def _symbols_in(text: str) -> list[str]:
    return list(
        dict.fromkeys(m for m in _IDENT.findall(text or "") if m.lower() not in _STOP_ANCHORS)
    )


@dataclass
class Anchors:
    path: str
    symbols: list[str]
    files: list[str]

    @property
    def terms(self) -> list[str]:
        return [*self.symbols, *self.files]


def extract_anchors(path: str, title: str, body: str) -> Anchors:
    """Identifiers and file references from a finding's title and body.

    ``path`` is the finding's own file; it is kept on the result but is not a
    search term, since every result in that file would match it.
    """
    text = f"{title or ''}\n{body or ''}"
    symbols: dict[str, None] = {}
    files: dict[str, None] = {}

    def _add_symbol(raw: str) -> None:
        raw = raw.strip().rstrip("()").strip()
        if len(raw) < 3 or " " in raw or raw.lower() in _STOP_ANCHORS:
            return
        if _IDENT.search(raw):
            symbols.setdefault(raw, None)

    def _add_file(raw: str) -> None:
        if raw and raw != path:
            files.setdefault(raw, None)

    for inner in (m.strip() for m in _BACKTICKED.findall(text)):
        call = re.match(r"([A-Za-z_][\w.]*)\s*\(", inner)
        if call:
            _add_symbol(call.group(1))
        elif "/" in inner and _FILE_REF.fullmatch(inner):
            _add_file(inner)
        else:
            _add_symbol(inner)
    for m in _CALL.findall(text):
        _add_symbol(m)
    for m in _FILE_REF.findall(text):
        _add_file(m)
    # `a.b.c` also anchors on its last segment, which is what a grep would use.
    for s in list(symbols):
        if "." in s:
            tail = s.rsplit(".", 1)[1]
            if len(tail) >= 3 and tail.lower() not in _STOP_ANCHORS:
                symbols.setdefault(tail, None)
    return Anchors(path=path, symbols=list(symbols), files=list(files))


@dataclass
class Excerpt:
    label: str
    text: str
    entry: EvidenceEntry

    @property
    def size(self) -> int:
        return len(self.label.encode()) + len(self.text.encode())


def _mentions(entry: EvidenceEntry, terms: list[str]) -> int:
    """How many distinct anchor terms appear in the entry's arguments or output."""
    haystack = " ".join(str(v) for v in entry.args.values()) + "\n" + entry.output
    return sum(1 for t in terms if t in haystack)


def _near(entry: EvidenceEntry, line: int, end: int) -> bool:
    if entry.start_line is None or entry.end_line is None:
        return False
    return entry.start_line - _NEAR_LINES <= end and line <= entry.end_line + _NEAR_LINES


def _distance(entry: EvidenceEntry, line: int) -> int:
    if entry.start_line is None or entry.end_line is None:
        return 0
    if entry.start_line <= line <= entry.end_line:
        return 0
    return min(abs(line - entry.start_line), abs(line - entry.end_line))


def _clip(text: str, limit: int) -> str:
    """Trim ``text`` to ``limit`` bytes on a line boundary where possible."""
    raw = text.encode()
    if len(raw) <= limit:
        return text
    room = max(0, limit - len(_TRIM_MARKER.encode()))
    cut = raw[:room].decode(errors="ignore")
    if "\n" in cut:
        cut = cut[: cut.rindex("\n")]
    return cut + _TRIM_MARKER


def _read_window(entry: EvidenceEntry, line: int, end: int, limit: int) -> str:
    """The part of a read's numbered output nearest the cited lines, within ``limit`` bytes."""
    if len(entry.output.encode()) <= limit:
        return entry.output
    rows = entry.output.split("\n")
    numbered = [(i, int(m.group(1))) for i, r in enumerate(rows) if (m := _NUMBERED_LINE.match(r))]
    if not numbered:
        return _clip(entry.output, limit)
    center = (line + end) // 2
    budget = limit - len(_TRIM_MARKER.encode())
    chosen: list[int] = []
    used = 0
    for idx, _n in sorted(numbered, key=lambda t: abs(t[1] - center)):
        cost = len(rows[idx].encode()) + 1
        if used + cost > budget:
            break
        chosen.append(idx)
        used += cost
    if not chosen:
        return _clip(entry.output, limit)
    return "\n".join(rows[i] for i in sorted(chosen)) + _TRIM_MARKER


def select_evidence(
    path: str,
    line: int,
    end_line: int | None,
    title: str,
    body: str,
    log: list[EvidenceEntry],
    max_bytes: int = DEFAULT_EVIDENCE_MAX_BYTES,
) -> list[Excerpt]:
    """Tool results bearing on one finding, best first, within ``max_bytes``.

    Priority: reads of the cited path near the cited lines, then grep results
    (empty and truncated ones included, labelled as such), then other reads
    that mention an anchor.
    """
    if not log or max_bytes <= 0:
        return []
    end = end_line or line
    terms = extract_anchors(path, title, body).terms

    near_reads: list[tuple[int, int, EvidenceEntry]] = []
    greps: list[tuple[int, int, EvidenceEntry]] = []
    other_reads: list[tuple[int, int, EvidenceEntry]] = []
    for order, e in enumerate(log):
        hits = _mentions(e, terms) if terms else 0
        if e.tool == "read_file":
            if path in e.paths and not e.empty and _near(e, line, end):
                near_reads.append((_distance(e, line), order, e))
            elif hits:
                other_reads.append((-hits, order, e))
        elif e.tool == "grep_repo" and hits:
            greps.append((-hits, order, e))

    ranked = [
        e
        for group in (near_reads, greps, other_reads)
        for _k, _o, e in sorted(group, key=lambda t: t[:2])
    ]

    per_excerpt = max(_MIN_EXCERPT_BYTES, max_bytes // 2)
    excerpts: list[Excerpt] = []
    used = 0
    for e in ranked:
        label = e.label
        room = min(per_excerpt, max_bytes - used) - len(label.encode())
        if room < min(_MIN_EXCERPT_BYTES, len(e.output.encode())):
            continue
        text = _read_window(e, line, end, room) if e.tool == "read_file" else _clip(e.output, room)
        ex = Excerpt(label=label, text=text, entry=e)
        if used + ex.size > max_bytes:
            continue
        excerpts.append(ex)
        used += ex.size
    return excerpts


def render_evidence_block(excerpts: list[Excerpt]) -> str:
    """The critic-prompt block for one finding; empty when there is nothing to show."""
    if not excerpts:
        return ""
    parts = ["    Evidence the reviewer gathered (tool results, may be outside the diff):\n"]
    for ex in excerpts:
        body = "\n".join(f"      {ln}" for ln in ex.text.split("\n"))
        parts.append(f"    [{ex.label}]\n{body}\n")
    return "".join(parts)


def coerce_log(items: list | None) -> list[EvidenceEntry]:
    """Accept entries or their serialized dicts (a bench replay loads them from JSON)."""
    out: list[EvidenceEntry] = []
    for it in items or []:
        if isinstance(it, EvidenceEntry):
            out.append(it)
        elif isinstance(it, dict):
            out.append(EvidenceEntry.from_dict(it))
    return out
