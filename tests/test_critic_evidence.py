"""The critic sees the evidence the agentic reviewer gathered."""

from __future__ import annotations

import json

import pytest

from mira.config import MiraConfig
from mira.core.evidence import (
    EvidenceEntry,
    extract_anchors,
    record_tool_result,
    render_evidence_block,
    select_evidence,
)
from mira.core.passes import agentic_review_loop, security_review_pass, self_critique
from mira.models import FileChangeType, FileDiff, HunkInfo, ReviewComment, Severity


def _read_out(path: str, first: int, last: int, filler: str = "x = 1") -> str:
    rows = "\n".join(f"{i:>5}  {filler} # {i}" for i in range(first, last + 1))
    return f"`{path}`:\n```\n{rows}\n```"


def _read(path: str, first: int, last: int, filler: str = "x = 1") -> EvidenceEntry:
    log: list[EvidenceEntry] = []
    entry = record_tool_result(
        log,
        "read_file",
        {"path": path, "start_line": first, "end_line": last},
        _read_out(path, first, last, filler),
    )
    assert entry is not None
    return entry


def _grep(pattern: str, output: str) -> EvidenceEntry:
    log: list[EvidenceEntry] = []
    entry = record_tool_result(log, "grep_repo", {"pattern": pattern}, output)
    assert entry is not None
    return entry


def _finding(**kw) -> ReviewComment:
    base: dict = {
        "path": "app/service.py",
        "line": 50,
        "end_line": None,
        "severity": Severity.WARNING,
        "category": "bug",
        "title": "`fetch_user` result is never checked",
        "body": "Callers in `lib/client.py` ignore the None that fetch_user() returns.",
        "confidence": 0.9,
    }
    base.update(kw)
    return ReviewComment(**base)


class TestAnchors:
    def test_backticked_names_calls_and_paths(self):
        a = extract_anchors(
            "app/service.py",
            "`fetch_user` result unchecked",
            "See `lib/client.py` and parse_token(x); `Foo.bar()` too. Not `None`.",
        )
        assert "fetch_user" in a.symbols
        assert "parse_token" in a.symbols
        assert "Foo.bar" in a.symbols and "bar" in a.symbols
        assert "lib/client.py" in a.files
        assert "None" not in a.symbols

    def test_own_path_is_not_a_search_term(self):
        a = extract_anchors("app/service.py", "t", "see app/service.py and `x_helper`")
        assert a.files == []
        assert "app/service.py" not in a.terms

    def test_plain_prose_yields_no_anchors(self):
        a = extract_anchors("a.py", "this is wrong", "it should be different")
        assert a.terms == []


class TestSelection:
    def test_no_match_gives_no_excerpts_and_no_block(self):
        log = [_read("other.py", 1, 20), _grep("unrelated", "[no content matches `unrelated`]")]
        out = select_evidence("app/service.py", 50, None, "`fetch_user` unchecked", "", log)
        assert out == []
        assert render_evidence_block(out) == ""

    def test_priority_reads_of_cited_path_then_greps_then_other_reads(self):
        far_read = _read("lib/client.py", 1, 10, "fetch_user(1)")
        grep = _grep(
            "fetch_user", "Content matches (scanned 3 files):\nlib/client.py:4: fetch_user(1)"
        )
        near_read = _read("app/service.py", 40, 60)
        out = select_evidence(
            "app/service.py", 50, None, "`fetch_user` unchecked", "", [far_read, grep, near_read]
        )
        assert [e.entry for e in out] == [near_read, grep, far_read]

    def test_read_of_cited_path_far_from_the_line_ranks_below_greps(self):
        far_same_file = _read("app/service.py", 400, 420, "fetch_user(1)")
        grep = _grep("fetch_user", "Content matches (scanned 1 files):\na.py:1: fetch_user(1)")
        out = select_evidence(
            "app/service.py", 50, None, "`fetch_user` unchecked", "", [far_same_file, grep]
        )
        assert [e.entry for e in out] == [grep, far_same_file]

    def test_nearer_read_wins_within_the_first_tier(self):
        a = _read("app/service.py", 1, 20)
        b = _read("app/service.py", 45, 55)
        out = select_evidence("app/service.py", 50, None, "t", "", [a, b])
        assert out[0].entry is b

    def test_empty_grep_is_shown_and_labelled_empty(self):
        g = _grep("fetch_user", "[no content matches `fetch_user` (scanned 12 files)]")
        out = select_evidence("a.py", 1, None, "`fetch_user` is dead", "", [g])
        assert [e.label for e in out] == ['grep_repo "fetch_user" (empty)']

    def test_truncated_and_capped_grep_labels(self):
        g = _grep(
            "fetch_user",
            "[no content matches `fetch_user` (scanned 300 files; 40 more files not scanned"
            " — narrow with `path_glob`)]",
        )
        c = _grep(
            "parse_token",
            "Content matches (scanned 9 files): showing first 50\nz.py:1: parse_token()",
        )
        out = select_evidence("a.py", 1, None, "`fetch_user` and `parse_token`", "", [g, c])
        labels = {e.label for e in out}
        assert 'grep_repo "fetch_user" (empty, truncated)' in labels
        assert 'grep_repo "parse_token" (result cap hit)' in labels

    def test_read_label_has_path_and_lines(self):
        out = select_evidence(
            "app/service.py", 50, None, "t", "", [_read("app/service.py", 40, 60)]
        )
        assert out[0].label == "read_file app/service.py:40-60"

    def test_cap_is_respected_and_best_evidence_survives(self):
        big = _read("app/service.py", 1, 400, "a_long_filler_statement_to_take_space")
        grep = _grep("fetch_user", "Content matches (scanned 1 files):\nb.py:1: fetch_user()")
        out = select_evidence("app/service.py", 200, None, "`fetch_user`", "", [big, grep], 2000)
        assert sum(e.size for e in out) <= 2000
        assert out[0].entry is big
        assert "# 200" in out[0].text  # trimmed around the cited line, not the head
        assert grep in [e.entry for e in out]

    def test_cap_zero_attaches_nothing(self):
        out = select_evidence(
            "app/service.py", 50, None, "t", "", [_read("app/service.py", 40, 60)], 0
        )
        assert out == []


class TestRecording:
    def test_duplicates_budget_and_errors_are_not_evidence(self):
        log: list[EvidenceEntry] = []
        for text in (
            "[duplicate call: this exact `read_file` call was already answered]",
            "[tool budget exhausted — no more tool calls accepted]",
            "[error: missing `path` argument]",
        ):
            assert record_tool_result(log, "read_file", {}, text) is None
        assert log == []

    def test_truncated_read_is_flagged(self):
        e = _read("a.py", 1, 3)
        assert not e.truncated
        log: list[EvidenceEntry] = []
        t = record_tool_result(
            log,
            "read_file",
            {"path": "a.py"},
            "`a.py`:\n```\n    1  x\n... [truncated: window capped at line 1 of 9]\n```",
        )
        assert t is not None and t.truncated

    def test_roundtrips_through_dict(self):
        e = _read("a.py", 1, 3)
        assert EvidenceEntry.from_dict(e.to_dict()) == e


def _diff_files() -> list[FileDiff]:
    return [
        FileDiff(
            path="app/service.py",
            change_type=FileChangeType.MODIFIED,
            hunks=[HunkInfo(40, 20, 40, 20, "+    user = fetch_user(uid)")],
        )
    ]


class _Critic:
    def __init__(self, verdict: str = "proven"):
        self.prompts: list[str] = []
        self.verdict = verdict

    async def complete_with_tools(self, messages, tools, temperature=None, **_):
        self.prompts.append(messages[0]["content"])
        return json.dumps({"verdicts": [{"index": 0, "evidence": self.verdict, "reason": "r"}]})


EVIDENCE = [_read("lib/client.py", 1, 10, "fetch_user(1)")]


async def _critique(critic, evidence, **kw):
    return await self_critique(
        None, [_finding()], indexing_llm=critic, diff_files=_diff_files(), evidence=evidence, **kw
    )


class TestCriticPrompt:
    @pytest.mark.asyncio
    async def test_block_and_guidance_present_when_enabled_with_matches(self):
        critic = _Critic()
        await _critique(critic, EVIDENCE)
        prompt = critic.prompts[0]
        assert "Evidence the reviewer gathered" in prompt
        assert "[read_file lib/client.py:1-10]" in prompt
        assert "fetch_user(1) # 1" in prompt
        assert "cannot prove that something is absent" in prompt

    @pytest.mark.asyncio
    async def test_prompt_is_byte_identical_when_disabled_or_unmatched(self):
        baseline, disabled, unmatched, empty = _Critic(), _Critic(), _Critic(), _Critic()
        await self_critique(None, [_finding()], indexing_llm=baseline, diff_files=_diff_files())
        await _critique(disabled, None)
        await _critique(unmatched, [_read("zzz.py", 1, 5)])
        await _critique(empty, [])
        assert disabled.prompts == baseline.prompts
        assert unmatched.prompts == baseline.prompts
        assert empty.prompts == baseline.prompts
        assert "Evidence the reviewer gathered" not in baseline.prompts[0]

    @pytest.mark.asyncio
    async def test_audit_records_excerpts_and_bytes_per_finding(self):
        audit: list[dict] = []
        await _critique(_Critic(), EVIDENCE, audit=audit)
        rec = next(a for a in audit if a["stage"] == "critic_evidence")
        assert rec["excerpts"] == 1 and rec["bytes"] > 0 and rec["path"] == "app/service.py"

    @pytest.mark.asyncio
    async def test_audit_records_zero_when_nothing_matches(self):
        audit: list[dict] = []
        await _critique(_Critic(), [_read("zzz.py", 1, 5)], audit=audit)
        rec = next(a for a in audit if a["stage"] == "critic_evidence")
        assert rec["excerpts"] == 0 and rec["bytes"] == 0

    @pytest.mark.asyncio
    async def test_byte_cap_is_applied(self):
        critic = _Critic()
        audit: list[dict] = []
        await _critique(
            critic,
            [_read("lib/client.py", 1, 300, "fetch_user(1)")],
            audit=audit,
            evidence_max_bytes=900,
        )
        rec = next(a for a in audit if a["stage"] == "critic_evidence")
        assert 0 < rec["bytes"] <= 900

    @pytest.mark.asyncio
    async def test_serialized_entries_are_accepted(self):
        critic = _Critic()
        await _critique(critic, [e.to_dict() for e in EVIDENCE])
        assert "Evidence the reviewer gathered" in critic.prompts[0]


class TestConfig:
    def test_defaults_off_with_8kb_cap(self):
        cfg = MiraConfig().review
        assert cfg.critic_evidence is False
        assert cfg.critic_evidence_max_bytes == 8192


class _ScriptedLLM:
    """Agentic security reviewer: reads one file, then files a cross-file finding."""

    async def complete_with_tools(self, messages, tools, force_tool=None, temperature=None):
        return json.dumps({"comments": [], "summary": "ok"})

    def __init__(self):
        self.hop = 0

    async def complete_agentic(self, convo, tools=None, temperature=None):
        self.hop += 1
        if self.hop == 1:
            fn = {"name": "read_file", "arguments": json.dumps({"path": "lib/client.py"})}
        else:
            finding = {
                "path": "src/a.ts",
                "line": 2,
                "severity": "warning",
                "category": "security",
                "title": "`fetch_user` result unchecked",
                "body": "Callers in `lib/client.py` skip the auth check.",
                "confidence": 0.9,
            }
            fn = {
                "name": "submit_review",
                "arguments": json.dumps({"comments": [finding], "summary": "s"}),
            }
        return {
            "content": "",
            "tool_calls": [{"id": f"c{self.hop}", "type": "function", "function": fn}],
        }


class _ReadExecutor:
    def __init__(self):
        self.call_log: list = []
        self.duplicate_calls = 0
        self.budget_exhausted = False

    async def execute(self, name, args):
        return _read_out(args["path"], 1, 10, "fetch_user(1)")


SEC_FILES = [
    FileDiff(
        path="src/a.ts",
        change_type=FileChangeType.MODIFIED,
        hunks=[HunkInfo(1, 1, 1, 3, "@@ -1 +1,3 @@\n+const x = 1;\n+fetch_user(x);\n")],
        added_lines=2,
    )
]


class TestPlumbing:
    @pytest.mark.asyncio
    async def test_agentic_loop_fills_the_log(self):
        log: list[EvidenceEntry] = []
        await agentic_review_loop(
            _ScriptedLLM(), [{"role": "system", "content": "s"}], _ReadExecutor(), evidence_log=log
        )
        assert [e.label for e in log] == ["read_file lib/client.py:1-10"]

    @pytest.mark.asyncio
    async def test_security_pass_evidence_reaches_the_critic(self):
        llm = _ScriptedLLM()
        result = await security_review_pass(
            llm, SEC_FILES, SEC_FILES, "t", security_llm=llm, agentic_executor_factory=_ReadExecutor
        )
        assert len(result) == 1 and result[0].source_pass == "security"
        assert [e.source for e in result.evidence] == ["security"]

        critic = _Critic()
        await self_critique(
            None, list(result), indexing_llm=critic, diff_files=SEC_FILES, evidence=result.evidence
        )
        assert "[read_file lib/client.py:1-10]" in critic.prompts[0]
