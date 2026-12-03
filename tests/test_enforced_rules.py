"""Enforced rules: repo-declared facts applied to findings after the critic."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import mira.config as mira_config
from mira.config import LLMConfig, MiraConfig, fetch_repo_config_overlay, load_config
from mira.core.enforced_rules import (
    CHECK_MAX_TOKENS,
    EnforcedRule,
    RuleScope,
    build_check_prompt,
    enforce_rules,
    parse_enforced_rules,
    parse_verdict,
)
from mira.core.engine import ReviewEngine
from mira.core.evidence import EvidenceEntry, record_tool_result
from mira.dashboard.models_config import get_enforcement_model, llm_config_for
from mira.models import (
    EnforcedFiring,
    FileChangeType,
    FileDiff,
    HunkInfo,
    PRInfo,
    ReviewComment,
    Severity,
    WalkthroughResult,
    render_enforcement_footer,
)

FIXTURES = Path(__file__).parent / "fixtures"


def finding(**kw) -> ReviewComment:
    base: dict = {
        "path": "libs/schema/index.ts",
        "line": 12,
        "end_line": None,
        "severity": Severity.WARNING,
        "category": "bug",
        "title": "z.number() accepts Infinity",
        "body": "The schema lets Infinity through; add .finite().",
        "confidence": 0.9,
        "existing_code": "const n = z.number();",
    }
    base.update(kw)
    return ReviewComment(**base)


def rule(**kw) -> dict:
    base: dict = {
        "id": "zod-finite",
        "statement": "zod 4 z.number() already rejects Infinity and NaN.",
        "source": "node_modules/zod/v4/core/schemas.js: Number.isFinite check",
        "scope": {"paths": ["**/*.ts"], "text_any": ["infinity"]},
        "action": "drop",
        "check": "pattern",
    }
    base.update(kw)
    return base


def parsed(**kw) -> EnforcedRule:
    return EnforcedRule.model_validate(rule(**kw))


class FakeLLM:
    """Scripted fact-check model; records every call."""

    def __init__(self, replies: list[str | BaseException] | str | BaseException = "") -> None:
        self.replies = list(replies) if isinstance(replies, list) else [replies]
        self.calls: list[dict] = []
        self.complete = AsyncMock(side_effect=self._complete)

    async def _complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
        self.calls.append(
            {
                "messages": messages,
                "json_mode": json_mode,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "text": "\n".join(m["content"] for m in messages),
            }
        )
        reply = self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        if isinstance(reply, BaseException):
            raise reply
        return reply


def verdict(kind: str, rule_id: str | None, reason: str = "because") -> str:
    return json.dumps({"verdict": kind, "rule": rule_id, "reason": reason})


# ── Schema ───────────────────────────────────────────────────────────


class TestSchema:
    def test_valid_rule(self):
        r = parsed()
        assert (r.id, r.action, r.check) == ("zod-finite", "drop", "pattern")
        assert r.scope[0].paths == ["**/*.ts"]

    def test_check_defaults_to_pattern(self):
        raw = rule()
        raw.pop("check")
        assert EnforcedRule.model_validate(raw).check == "pattern"

    def test_scope_may_be_a_list_of_scopes(self):
        r = parsed(scope=[{"paths": ["a/**"]}, {"title_any": ["x"]}])
        assert len(r.scope) == 2

    def test_single_string_where_a_list_is_expected(self):
        assert parsed(scope={"paths": "**/*.ts"}).scope[0].paths == ["**/*.ts"]

    @pytest.mark.parametrize("missing", ["id", "statement", "source", "scope", "action"])
    def test_required_field_missing(self, missing):
        raw = rule()
        del raw[missing]
        with pytest.raises(ValueError):
            EnforcedRule.model_validate(raw)

    @pytest.mark.parametrize(
        "override",
        [
            {"id": ""},
            {"id": "has space"},
            {"statement": ""},
            {"statement": "line one\nline two"},
            {"source": ""},
            {"source": "   "},
            {"scope": []},
            {"scope": {}},
            {"scope": {"exclude_paths": ["a/**"]}},
            {"scope": {"min_severity": "warning"}},
            {"scope": {"text_none": ["x"]}},
            {"scope": {"paths": ["a/**"], "min_severity": "loud"}},
            {"scope": {"title_any": ["(unclosed"]}},
            {"scope": {"title_any": ["x" * 501]}},
            {"scope": {"paths": [""]}},
            {"scope": {"paths": ["a"], "bogus": 1}},
            {"action": "demote"},
            {"action": "require_evidence"},
            {"check": "regex"},
            {"typo_field": 1},
        ],
    )
    def test_invalid(self, override):
        with pytest.raises(ValueError):
            EnforcedRule.model_validate(rule(**override))

    def test_malformed_rule_is_skipped_and_logged_others_survive(self, caplog):
        raw = [rule(id="good-1"), rule(id="bad", action="nuke"), "not a mapping", rule(id="good-2")]
        with caplog.at_level(logging.WARNING):
            rules = parse_enforced_rules(raw)
        assert [r.id for r in rules] == ["good-1", "good-2"]
        assert "bad" in caplog.text and "action" in caplog.text
        assert "#2" in caplog.text

    def test_duplicate_id_is_skipped(self, caplog):
        with caplog.at_level(logging.WARNING):
            rules = parse_enforced_rules([rule(), rule(statement="Another fact.")])
        assert len(rules) == 1 and "duplicate" in caplog.text

    @pytest.mark.parametrize("raw", [None, [], {}, "x", 5, {"id": "a"}])
    def test_non_list_or_empty_never_raises(self, raw):
        assert parse_enforced_rules(raw) == []


# ── Scope matching ───────────────────────────────────────────────────


def scope(**kw) -> RuleScope:
    return RuleScope.model_validate(kw)


class TestScope:
    def test_glob_double_star_crosses_directories(self):
        s = scope(paths=["**/*.ts"])
        assert s.matches(finding(path="a/b/c.ts"))
        assert s.matches(finding(path="c.ts"))
        assert not s.matches(finding(path="a/b/c.tsx"))

    def test_glob_single_star_stays_in_one_segment(self):
        s = scope(paths=["src/*.ts"])
        assert s.matches(finding(path="src/a.ts"))
        assert not s.matches(finding(path="src/deep/a.ts"))

    def test_glob_directory_prefix_and_literal_dots(self):
        s = scope(paths=["gen/**", "schema.graphql"])
        assert s.matches(finding(path="gen/x/y.ts"))
        assert s.matches(finding(path="schema.graphql"))
        assert not s.matches(finding(path="schemaXgraphql"))

    def test_exclude_paths_is_a_gate(self):
        s = scope(paths=["**/*.ts"], exclude_paths=["**/*.test.ts"])
        assert s.matches(finding(path="a/b.ts"))
        assert not s.matches(finding(path="a/b.test.ts"))

    def test_title_regex(self):
        s = scope(title_any=[r"\binfinity\b"])
        assert s.matches(finding(title="Accepts Infinity", body="nothing"))
        assert not s.matches(finding(title="nothing", body="Infinity in body only"))

    def test_body_regex(self):
        s = scope(body_any=[r"\.finite\(\)"])
        assert s.matches(finding(body="add .finite() here", title="x"))
        assert not s.matches(finding(body="nothing", title=".finite()"))

    def test_code_regex_runs_over_cited_code(self):
        s = scope(code_any=[r"z\.number\("])
        assert s.matches(finding(existing_code="z.number()", title="x", body="y"))
        assert not s.matches(finding(existing_code="", title="z.number()", body="z.number()"))

    def test_text_any_spans_title_and_body_not_code(self):
        s = scope(text_any=["alpha"])
        assert s.matches(finding(title="x", body="ALPHA"))
        assert not s.matches(finding(title="x", body="y", existing_code="alpha"))

    def test_text_all_needs_every_pattern(self):
        s = scope(text_all=["alpha", "beta"])
        assert s.matches(finding(title="alpha", body="beta"))
        assert not s.matches(finding(title="alpha", body="gamma"))

    def test_text_none_vetoes(self):
        s = scope(text_any=["alpha"], text_none=["zod ?3"])
        assert s.matches(finding(title="alpha", body="zod 4"))
        assert not s.matches(finding(title="alpha", body="zod 3"))

    def test_categories_are_exact_and_case_insensitive(self):
        s = scope(categories=["Security"])
        assert s.matches(finding(category="security"))
        assert not s.matches(finding(category="security-hardening"))

    def test_source_passes(self):
        s = scope(source_passes=["secrets"])
        assert s.matches(finding(source_pass="secrets"))
        assert not s.matches(finding(source_pass="main"))

    @pytest.mark.parametrize(
        ("minimum", "severity", "expected"),
        [
            ("warning", Severity.BLOCKER, True),
            ("warning", Severity.WARNING, True),
            ("warning", Severity.SUGGESTION, False),
            ("suggestion", Severity.NITPICK, False),
            ("nitpick", Severity.NITPICK, True),
        ],
    )
    def test_min_severity(self, minimum, severity, expected):
        s = scope(paths=["**"], min_severity=minimum)
        assert s.matches(finding(severity=severity)) is expected

    def test_every_present_field_must_match(self):
        s = scope(paths=["**/*.ts"], title_any=["infinity"], categories=["bug"])
        assert s.matches(finding())
        assert not s.matches(finding(category="style"))
        assert not s.matches(finding(path="a.py"))
        assert not s.matches(finding(title="other", body="other"))

    def test_rule_matches_when_any_scope_does(self):
        r = parsed(scope=[{"paths": ["only/here/**"]}, {"title_any": ["infinity"]}])
        assert r.matches(finding(path="elsewhere.ts"))
        assert not r.matches(finding(path="elsewhere.ts", title="x", body="y"))

    def test_empty_finding_fields_do_not_crash(self):
        s = scope(title_any=["x"], code_any=["y"])
        assert not s.matches(finding(title="", body="", existing_code=""))


# ── Actions ──────────────────────────────────────────────────────────


class TestPatternActions:
    async def test_drop(self):
        keep, hit = finding(path="a.py"), finding()
        out = await enforce_rules([hit, keep], parse_enforced_rules([rule()]))
        assert out.kept == [keep]
        assert [(f.rule_id, f.action, f.check) for f in out.firings] == [
            ("zod-finite", "drop", "pattern")
        ]
        assert out.firings[0].title == hit.title

    async def test_cap_suggestion_lowers_severity(self):
        r = parse_enforced_rules([rule(action="cap_suggestion")])
        out = await enforce_rules([finding(severity=Severity.BLOCKER)], r)
        assert [c.severity for c in out.kept] == [Severity.SUGGESTION]
        f = out.firings[0]
        assert (f.action, f.severity_before, f.severity_after) == (
            "cap_suggestion",
            "BLOCKER",
            "SUGGESTION",
        )

    @pytest.mark.parametrize("sev", [Severity.SUGGESTION, Severity.NITPICK])
    async def test_cap_on_a_low_finding_changes_nothing_and_is_not_a_firing(self, sev):
        original = finding(severity=sev)
        out = await enforce_rules([original], parse_enforced_rules([rule(action="cap_suggestion")]))
        assert out.kept == [original] and out.firings == []

    async def test_inputs_are_not_mutated(self):
        original = finding(severity=Severity.WARNING)
        await enforce_rules([original], parse_enforced_rules([rule(action="cap_suggestion")]))
        assert original.severity is Severity.WARNING

    async def test_drop_ends_processing_so_later_rules_do_not_fire(self):
        rules = parse_enforced_rules([rule(id="a"), rule(id="b", action="cap_suggestion")])
        out = await enforce_rules([finding()], rules)
        assert [f.rule_id for f in out.firings] == ["a"]

    async def test_cap_then_drop_both_recorded(self):
        rules = parse_enforced_rules([rule(id="cap", action="cap_suggestion"), rule(id="gone")])
        out = await enforce_rules([finding()], rules)
        assert out.kept == []
        assert [(f.rule_id, f.action) for f in out.firings] == [
            ("cap", "cap_suggestion"),
            ("gone", "drop"),
        ]

    async def test_no_rules_or_no_findings_is_identity(self):
        c = finding()
        assert (await enforce_rules([c], [])).kept == [c]
        assert (await enforce_rules([], parse_enforced_rules([rule()]))).kept == []

    async def test_pattern_rules_never_call_the_model(self):
        llm = FakeLLM("")
        await enforce_rules([finding()], parse_enforced_rules([rule()]), get_llm=lambda: llm)
        assert llm.calls == []


# ── The fact check ───────────────────────────────────────────────────


def llm_rule(**kw) -> dict:
    return rule(check="llm", **kw)


class TestLlmCheck:
    async def run(self, reply, comments=None, rules=None, **kw):
        llm = FakeLLM(reply)
        out = await enforce_rules(
            comments or [finding()],
            parse_enforced_rules(rules or [llm_rule()]),
            get_llm=lambda: llm,
            **kw,
        )
        return out, llm

    async def test_keep(self):
        c = finding()
        out, llm = await self.run(verdict("keep", None))
        assert out.kept == [c] and out.firings == []
        assert len(llm.calls) == 1

    async def test_drop(self):
        out, _ = await self.run(verdict("drop", "zod-finite", "zod 4 rejects it"))
        assert out.kept == []
        f = out.firings[0]
        assert (f.rule_id, f.action, f.check, f.reason) == (
            "zod-finite",
            "drop",
            "llm",
            "zod 4 rejects it",
        )

    async def test_cap(self):
        out, _ = await self.run(verdict("cap_suggestion", "zod-finite"))
        assert [c.severity for c in out.kept] == [Severity.SUGGESTION]
        assert out.firings[0].action == "cap_suggestion"

    async def test_drop_verdict_is_clipped_to_a_cap_rule(self):
        out, _ = await self.run(
            verdict("drop", "zod-finite"), rules=[llm_rule(action="cap_suggestion")]
        )
        assert len(out.kept) == 1 and out.kept[0].severity is Severity.SUGGESTION
        assert out.firings[0].action == "cap_suggestion"

    async def test_cap_verdict_on_a_drop_rule_only_caps(self):
        out, _ = await self.run(verdict("cap_suggestion", "zod-finite"))
        assert len(out.kept) == 1

    async def test_cap_verdict_on_a_low_finding_keeps_it_without_a_firing(self):
        out, _ = await self.run(
            verdict("cap_suggestion", "zod-finite"), comments=[finding(severity=Severity.NITPICK)]
        )
        assert len(out.kept) == 1 and out.firings == []

    async def test_unknown_rule_id_is_ignored(self):
        out, _ = await self.run(verdict("drop", "made-up-rule"))
        assert len(out.kept) == 1 and out.firings == []

    async def test_a_rule_that_exists_but_was_not_shown_is_ignored(self):
        rules = [
            llm_rule(),
            llm_rule(id="other", scope={"paths": ["**/*.py"]}),  # does not match the finding
        ]
        out, llm = await self.run(verdict("drop", "other"), rules=rules)
        assert len(out.kept) == 1 and out.firings == []
        assert "[zod-finite]" in llm.calls[0]["text"]
        assert "[other]" not in llm.calls[0]["text"]

    async def test_drop_without_a_rule_is_ignored(self):
        out, _ = await self.run(verdict("drop", None))
        assert len(out.kept) == 1

    async def test_rule_id_matches_case_insensitively(self):
        out, _ = await self.run(verdict("drop", "ZOD-FINITE"))
        assert out.kept == [] and out.firings[0].rule_id == "zod-finite"

    @pytest.mark.parametrize(
        "reply",
        [
            "",
            "I think this should be dropped.",
            "{not json",
            "[]",
            '"drop"',
            json.dumps({"verdict": "obliterate", "rule": "zod-finite"}),
            json.dumps({"rule": "zod-finite"}),
        ],
    )
    async def test_unparseable_or_unknown_reply_keeps(self, reply):
        out, _ = await self.run(reply)
        assert len(out.kept) == 1 and out.firings == []

    async def test_model_error_keeps_the_finding(self):
        out, _ = await self.run(RuntimeError("503"))
        assert len(out.kept) == 1 and out.firings == []

    async def test_one_failed_check_does_not_affect_the_others(self):
        a, b = finding(line=1), finding(line=2)
        out, _ = await self.run(
            [RuntimeError("boom"), verdict("drop", "zod-finite")], comments=[a, b]
        )
        assert out.kept == [a] and [f.line for f in out.firings] == [2]

    async def test_model_that_cannot_be_built_keeps_everything(self):
        def broken():
            raise RuntimeError("no key")

        c = finding()
        out = await enforce_rules([c], parse_enforced_rules([llm_rule()]), get_llm=broken)
        assert out.kept == [c]

    async def test_no_model_factory_keeps_everything(self):
        c = finding()
        out = await enforce_rules([c], parse_enforced_rules([llm_rule()]))
        assert out.kept == [c]

    async def test_fenced_and_chatty_replies_still_parse(self):
        reply = "Sure:\n```json\n" + verdict("drop", "zod-finite") + "\n```"
        out, _ = await self.run(reply)
        assert out.kept == []

    async def test_synonyms_for_cap(self):
        for word in ("cap", "demote"):
            out, _ = await self.run(verdict(word, "zod-finite"))
            assert len(out.kept) == 1 and out.kept[0].severity is Severity.SUGGESTION

    async def test_no_call_when_no_rule_scope_matches(self):
        out, llm = await self.run(verdict("drop", "zod-finite"), comments=[finding(path="a.py")])
        assert llm.calls == [] and len(out.kept) == 1

    async def test_factory_is_not_called_when_nothing_needs_a_check(self):
        built = []
        await enforce_rules(
            [finding(path="a.py")],
            parse_enforced_rules([llm_rule()]),
            get_llm=lambda: built.append(1) or FakeLLM(""),
        )
        assert built == []

    async def test_cap_only_rule_is_not_checked_for_a_finding_already_at_suggestion(self):
        out, llm = await self.run(
            verdict("cap_suggestion", "zod-finite"),
            comments=[finding(severity=Severity.SUGGESTION)],
            rules=[llm_rule(action="cap_suggestion")],
        )
        assert llm.calls == [] and len(out.kept) == 1

    async def test_one_call_per_finding_showing_all_its_matched_rules(self):
        rules = [
            llm_rule(id="r1"),
            llm_rule(id="r2", scope={"title_any": ["infinity"]}),
            llm_rule(id="r3", scope={"paths": ["**/*.py"]}),
        ]
        _, llm = await self.run(
            verdict("keep", None), comments=[finding(), finding(line=3)], rules=rules
        )
        assert len(llm.calls) == 2
        for call in llm.calls:
            assert "[r1]" in call["text"] and "[r2]" in call["text"] and "[r3]" not in call["text"]

    async def test_call_is_deterministic_json_with_a_small_output_cap(self):
        _, llm = await self.run(verdict("keep", None))
        call = llm.calls[0]
        assert call["temperature"] == 0.0
        assert call["json_mode"] is True
        assert call["max_tokens"] == CHECK_MAX_TOKENS <= 500

    async def test_prompt_carries_finding_excerpt_and_evidence(self):
        hunk = HunkInfo(
            source_start=10,
            source_length=1,
            target_start=10,
            target_length=3,
            content="@@ -10,1 +10,3 @@\n+// context line\n+const n = z.number();\n+export {n};",
        )
        diff = [
            FileDiff(
                path="libs/schema/index.ts",
                change_type=FileChangeType.MODIFIED,
                hunks=[hunk],
                language="typescript",
                added_lines=3,
                deleted_lines=0,
            )
        ]
        log: list[EvidenceEntry] = []
        record_tool_result(
            log,
            "grep_repo",
            {"pattern": "isFinite"},
            "node_modules/zod/v4/core/schemas.js:642: if (Number.isFinite(input)) return payload;",
        )
        _, llm = await self.run(
            verdict("keep", None),
            comments=[finding(body="z.number() accepts Infinity; `isFinite` was never searched")],
            diff_files=diff,
            evidence=log,
        )
        text = llm.calls[0]["text"]
        assert "zod 4 z.number() already rejects Infinity" in text
        assert "const n = z.number();" in text  # the excerpt
        assert "Number.isFinite(input)" in text  # section 2 evidence
        assert "grep_repo" in text

    async def test_prompt_without_evidence_or_excerpt_says_so(self):
        c = finding()
        text = build_check_prompt(c, [parsed()], "", "")
        assert "(not available)" in text and "Evidence the reviewer gathered" not in text

    async def test_pattern_cap_runs_before_the_check_and_the_check_sees_the_capped_severity(self):
        rules = [rule(id="cap", action="cap_suggestion"), llm_rule(id="fact")]
        _, llm = await self.run(verdict("keep", None), rules=rules)
        assert "shown severity SUGGESTION" in llm.calls[0]["text"]

    async def test_audit_entries_carry_rule_action_check_and_reason(self):
        audit: list[dict] = []
        await self.run(verdict("drop", "zod-finite", "zod 4 rejects it"), audit=audit)
        assert len(audit) == 1
        e = audit[0]
        assert e["stage"] == "enforced_rule"
        assert (e["rule"], e["action"], e["check"], e["reason"]) == (
            "zod-finite",
            "drop",
            "llm",
            "zod 4 rejects it",
        )
        assert (e["path"], e["line"], e["title"]) == (
            "libs/schema/index.ts",
            12,
            "z.number() accepts Infinity",
        )

    async def test_pattern_audit_entry(self):
        audit: list[dict] = []
        await enforce_rules([finding()], parse_enforced_rules([rule()]), audit=audit)
        assert [(e["stage"], e["rule"], e["action"], e["check"]) for e in audit] == [
            ("enforced_rule", "zod-finite", "drop", "pattern")
        ]
        assert audit[0]["reason"]


class TestParseVerdict:
    def test_clips_and_cites(self):
        shown = [parsed(action="cap_suggestion")]
        v = parse_verdict(verdict("drop", "zod-finite", "why"), shown)
        assert (v.kind, v.rule_id, v.reason) == ("cap_suggestion", "zod-finite", "why")

    def test_reason_is_one_short_line(self):
        v = parse_verdict(json.dumps({"verdict": "keep", "reason": "a\nb " + "x" * 600}), [])
        assert "\n" not in v.reason and len(v.reason) <= 300

    def test_none_and_non_strings(self):
        assert parse_verdict(None, [parsed()]).ignored == "unparseable"
        assert parse_verdict(42, [parsed()]).ignored == "unparseable"


# ── Placement in the review pipeline ─────────────────────────────────

MAIN_COMMENTS = [
    {
        "path": "src/utils.py",
        "line": 9,
        "severity": "warning",
        "category": "bug",
        "title": "Config reader accepts Infinity",
        "body": "Infinity is accepted by the reader.",
        "confidence": 0.95,
        "existing_code": "    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)",
    },
    {
        "path": "src/utils.py",
        "line": 16,
        "severity": "warning",
        "category": "bug",
        "title": "Unrelated main finding",
        "body": "Something real.",
        "confidence": 0.95,
        "existing_code": "        return eval(f.read())",
    },
]
SECURITY_COMMENTS = [
    {
        "path": "src/utils.py",
        "line": 21,
        "severity": "warning",
        "category": "security",
        "title": "Security pass: Infinity accepted",
        "body": "Infinity slips through.",
        "confidence": 0.95,
        "existing_code": '    return os.environ.get("API_KEY", "sk-default-key-12345")',
    }
]


def _submission(comments: list[dict]) -> str:
    return json.dumps(
        {
            "comments": comments,
            "key_issues": [],
            "summary": "s",
            "metadata": {"reviewed_files": 1},
        }
    )


class PipelineLLM:
    """Scripted engine LLM: main review, security pass, critic and fact check."""

    supports_temperature = True

    def __init__(
        self, main: list[dict], security: list[dict], critic_drops: set[str] = frozenset()
    ):
        self.main, self.security, self.critic_drops = main, security, set(critic_drops)
        self.events: list[str] = []
        self.critic_prompts: list[str] = []
        self.check_replies: list[str | BaseException] = []
        self.check_prompts: list[str] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.complete = AsyncMock(side_effect=self._complete)
        self.complete_with_tools = AsyncMock(side_effect=self._tools)

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    async def review(self, messages, temperature=None):
        self.events.append("main")
        return _submission(self.main)

    async def walkthrough(self, messages):
        return json.dumps({"summary": "wt", "change_groups": []})

    async def _tools(self, messages, tools, temperature=None, force_tool=None):
        name = force_tool or tools[0]["function"]["name"]
        if name == "submit_critique":
            self.events.append("critic")
            prompt = "\n".join(m["content"] for m in messages)
            self.critic_prompts.append(prompt)
            verdicts = []
            for m in re.finditer(r"\[(\d+)\] .*\n\s+Title: (.*)", prompt):
                grade = "unsupported" if m.group(2) in self.critic_drops else "proven"
                verdicts.append({"index": int(m.group(1)), "evidence": grade, "reason": "r"})
            return json.dumps({"verdicts": verdicts})
        self.events.append("security")
        return _submission(self.security)

    async def _complete(self, messages, json_mode=True, temperature=None, max_tokens=None):
        self.events.append("check")
        self.check_prompts.append("\n".join(m["content"] for m in messages))
        reply = self.check_replies.pop(0) if self.check_replies else verdict("keep", None)
        if isinstance(reply, BaseException):
            raise reply
        return reply


def _engine(llm: PipelineLLM, rules: list[dict], *, max_comments: int = 5, critic: bool = True):
    cfg = MiraConfig()
    cfg.review.walkthrough = False
    cfg.review.security_pass = True
    cfg.review.security_agentic = False
    cfg.review.agentic_tools = False
    cfg.review.dependency_overlap = False
    cfg.review.secrets_scan = False
    cfg.review.osv_scan = False
    cfg.review.code_context = False
    cfg.review.self_critique = critic
    cfg.review.include_summary = False
    cfg.review.overlap.enabled = False
    cfg.filter.max_comments = max_comments
    cfg.enforced_rules = rules
    return ReviewEngine(config=cfg, llm=llm, security_llm=llm, enforcement_llm=llm)


async def _review(engine: ReviewEngine, monkeypatch, tmp_path):
    monkeypatch.setenv("MIRA_INDEX_DIR", str(tmp_path))
    return await engine.review_diff((FIXTURES / "sample.diff").read_text())


def _titles(result) -> list[str]:
    return [c.title for c in result.comments]


class TestPlacement:
    async def test_runs_after_the_critic_and_covers_main_and_security_findings(
        self, monkeypatch, tmp_path
    ):
        casualty = dict(MAIN_COMMENTS[1], title="Critic casualty", line=17)
        llm = PipelineLLM([*MAIN_COMMENTS, casualty], SECURITY_COMMENTS, {"Critic casualty"})
        rules = [rule(id="inf", scope={"paths": ["**/*.py"], "text_any": ["infinity"]})]
        result = await _review(_engine(llm, rules), monkeypatch, tmp_path)

        assert _titles(result) == ["Unrelated main finding"]
        # The critic still graded the drafts the rule later removed: enforcement is after it.
        assert "Config reader accepts Infinity" in llm.critic_prompts[0]
        assert "Security pass: Infinity accepted" in llm.critic_prompts[0]
        firings = {(f.title, f.rule_id) for f in result.enforced_findings}
        assert firings == {
            ("Config reader accepts Infinity", "inf"),
            ("Security pass: Infinity accepted", "inf"),
        }
        stages = [e["stage"] for e in result.audit]
        assert stages.count("enforced_rule") == 2
        assert stages.index("self_critique") < stages.index("enforced_rule")

    async def test_applies_when_the_critic_is_off(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        rules = [rule(id="inf", scope={"paths": ["**/*.py"], "text_any": ["infinity"]})]
        result = await _review(_engine(llm, rules, critic=False), monkeypatch, tmp_path)
        assert _titles(result) == ["Unrelated main finding"]
        assert "critic" not in llm.events

    async def test_llm_check_runs_after_the_critic(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        llm.check_replies = [verdict("drop", "fact", "contradicted"), verdict("keep", None)]
        rules = [llm_rule(id="fact", scope={"paths": ["**/*.py"], "text_any": ["infinity"]})]
        result = await _review(_engine(llm, rules), monkeypatch, tmp_path)
        assert llm.events.index("critic") < llm.events.index("check")
        assert len(result.enforced_findings) == 1
        assert result.enforced_findings[0].check == "llm"
        assert len(result.comments) == 2

    async def test_a_dropped_finding_does_not_use_up_the_comment_cap(self, monkeypatch, tmp_path):
        suggestions = [
            {
                "path": "src/utils.py",
                "line": 9 + i,
                "severity": "suggestion",
                "category": "bug",
                "title": f"Suggestion {i}",
                "body": "Infinity matters." if i == 0 else "Something else.",
                "confidence": 0.99 - i / 100,
                "existing_code": "x",
            }
            for i in range(3)
        ]
        rules = [rule(id="inf", scope={"paths": ["**/*.py"], "text_any": ["infinity"]})]
        engine = _engine(PipelineLLM(suggestions, []), rules, max_comments=1)
        result = await _review(engine, monkeypatch, tmp_path)
        # Suggestion 0 ranks first and would have taken the only slot.
        assert _titles(result) == ["Suggestion 1"]
        assert [f.title for f in result.enforced_findings] == ["Suggestion 0"]

    async def test_cap_still_applies_when_rules_are_configured(self, monkeypatch, tmp_path):
        suggestions = [
            {
                "path": "src/utils.py",
                "line": 9 + i,
                "severity": "suggestion",
                "category": "bug",
                "title": f"Suggestion {i}",
                "body": "b",
                "confidence": 0.99 - i / 100,
                "existing_code": "x",
            }
            for i in range(3)
        ]
        engine = _engine(
            PipelineLLM(suggestions, []), [rule(scope={"paths": ["nothing/**"]})], max_comments=2
        )
        result = await _review(engine, monkeypatch, tmp_path)
        assert _titles(result) == ["Suggestion 0", "Suggestion 1"]
        assert result.enforced_findings == []

    async def test_no_rules_behaves_as_before(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        result = await _review(_engine(llm, []), monkeypatch, tmp_path)
        assert len(result.comments) == 3
        assert result.enforced_findings == [] and "check" not in llm.events
        assert not any(e["stage"] == "enforced_rule" for e in result.audit)

    async def test_a_malformed_rule_does_not_stop_the_good_ones(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        rules = [
            {"id": "broken"},
            rule(id="inf", scope={"paths": ["**/*.py"], "text_any": ["infinity"]}),
        ]
        result = await _review(_engine(llm, rules), monkeypatch, tmp_path)
        assert _titles(result) == ["Unrelated main finding"]

    async def test_check_errors_keep_every_finding(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        llm.check_replies = [RuntimeError("down")] * 3
        rules = [llm_rule(id="fact", scope={"paths": ["**/*.py"]})]
        result = await _review(_engine(llm, rules), monkeypatch, tmp_path)
        assert len(result.comments) == 3 and result.enforced_findings == []


# ── Footer and audit ─────────────────────────────────────────────────


def firing(**kw) -> EnforcedFiring:
    base = {
        "path": "a/b.ts",
        "line": 7,
        "title": "Accepts `Infinity`",
        "rule_id": "zod-finite",
        "action": "drop",
        "check": "pattern",
    }
    base.update(kw)
    return EnforcedFiring(**base)


class TestFooter:
    def test_lists_suppressed_and_capped_findings_with_rule_ids(self):
        text = render_enforcement_footer(
            [
                firing(),
                firing(path="c.ts", line=2, title="Other", rule_id="r2", action="cap_suggestion"),
            ]
        )
        assert "1 suppressed, 1 capped to suggestion" in text
        assert "- `a/b.ts:7` — Accepts 'Infinity' — suppressed by `zod-finite`" in text
        assert "- `c.ts:2` — Other — capped to suggestion by `r2`" in text
        assert text.startswith("<details>") and text.endswith("</details>")

    def test_empty_is_empty(self):
        assert render_enforcement_footer([]) == "" and render_enforcement_footer(None) == ""

    def test_long_lists_are_truncated(self):
        text = render_enforcement_footer([firing(line=i) for i in range(14)])
        assert text.count("suppressed by") == 10 and "and 4 more" in text

    def test_titles_are_one_line_and_bounded(self):
        text = render_enforcement_footer([firing(title="a\nb " + "x" * 300)])
        item = next(line for line in text.splitlines() if line.startswith("- "))
        assert len(item) < 220

    def test_walkthrough_carries_the_footer(self):
        md = WalkthroughResult(summary="s").to_markdown(enforced_findings=[firing()])
        assert "Enforced rules" in md and "`zod-finite`" in md
        assert md.index("Enforced rules") < md.index("help")

    def test_in_progress_walkthrough_has_no_footer(self):
        md = WalkthroughResult(summary="s").to_markdown(
            enforced_findings=[firing()], in_progress=True
        )
        assert "Enforced rules" not in md

    def test_walkthrough_without_firings_is_unchanged(self):
        assert WalkthroughResult(summary="s").to_markdown() == WalkthroughResult(
            summary="s"
        ).to_markdown(enforced_findings=None)

    async def test_review_result_feeds_the_footer(self, monkeypatch, tmp_path):
        llm = PipelineLLM(MAIN_COMMENTS, SECURITY_COMMENTS)
        rules = [rule(id="inf", scope={"paths": ["**/*.py"], "text_any": ["infinity"]})]
        result = await _review(_engine(llm, rules), monkeypatch, tmp_path)
        md = WalkthroughResult(summary="s").to_markdown(enforced_findings=result.enforced_findings)
        assert "2 suppressed" in md and md.count("suppressed by `inf`") == 2


# ── Config: per-repo path and model resolution ───────────────────────

HEAD = "abc123headsha"
REPO_YAML = """\
enforced_rules:
  - id: zod-finite
    statement: zod 4 z.number() already rejects Infinity and NaN.
    source: node_modules/zod/v4/core/schemas.js
    scope:
      paths: ["**/*.ts"]
      text_any: ["infinity"]
    action: drop
    check: pattern
  - id: broken
    statement: no source and an unknown action
    action: nuke
    scope: {paths: ["**"]}
"""


class _FileProvider:
    def __init__(self, files: dict[tuple[str, str], str]):
        self.files = files

    async def get_file_content(self, pr_info, path, ref):
        return self.files.get((path, ref), "")


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    saved = mira_config._global_defaults
    mira_config._global_defaults = {}
    monkeypatch.setattr("mira.dashboard.api._app_db", None)
    monkeypatch.chdir(tmp_path)
    yield
    mira_config._global_defaults = saved


class TestConfigPath:
    async def test_rules_arrive_through_the_per_repo_overlay(self, isolated_config):
        pr = PRInfo(
            title="t",
            description="",
            base_branch="main",
            head_branch="f",
            url="u",
            number=1,
            owner="o",
            repo="r",
            head_sha=HEAD,
        )
        overlay = await fetch_repo_config_overlay(
            _FileProvider({(".mira.yaml", HEAD): REPO_YAML}), pr
        )
        config = load_config(repo_overlay=overlay)
        # The malformed entry rides along raw: config loading never fails on it.
        assert len(config.enforced_rules) == 2
        assert [r.id for r in parse_enforced_rules(config.enforced_rules)] == ["zod-finite"]

    def test_rules_from_a_local_file(self, isolated_config, tmp_path):
        (tmp_path / ".mira.yaml").write_text(REPO_YAML)
        assert len(load_config().enforced_rules) == 2

    def test_default_is_no_rules(self, isolated_config):
        assert load_config().enforced_rules == []

    def test_enforcement_model_is_not_deployment_only(self, isolated_config):
        overlay = {"llm": {"enforcement_model": "x/y", "provider": "codex"}}
        cfg = load_config(repo_overlay=overlay)
        assert cfg.llm.enforcement_model == "x/y" and cfg.llm.provider == "openai"

    def test_enforcement_model_falls_back_to_the_review_model(self):
        base = LLMConfig(model="m-default", review_model="m-review")
        assert get_enforcement_model(base) == "m-review"
        assert get_enforcement_model(LLMConfig(model="m-default")) == "m-default"

    def test_enforcement_model_wins_and_never_uses_the_indexing_tier(self):
        base = LLMConfig(model="m", indexing_model="m-cheap", enforcement_model="m-enforce")
        assert get_enforcement_model(base) == "m-enforce"
        assert get_enforcement_model(LLMConfig(model="m", indexing_model="m-cheap")) == "m"
        assert get_enforcement_model(base, db_value="m-db") == "m-db"

    def test_enforcement_llm_config_has_reasoning_off(self, monkeypatch):
        monkeypatch.setattr("mira.dashboard.api._app_db", None)
        base = LLMConfig(model="m", review_reasoning_effort="high", enforcement_model="m-enforce")
        resolved = llm_config_for("enforcement", base)
        assert resolved.model == "m-enforce" and resolved.reasoning_effort is None
        assert llm_config_for("review", base).reasoning_effort == "high"


class TestDocsExample:
    def test_example_in_the_docs_is_valid(self):
        text = (Path(__file__).parent.parent / "docs" / "enforced-rules.md").read_text()
        block = re.search(r"```yaml\n(enforced_rules:.*?)```", text, re.S)
        assert block, "docs/enforced-rules.md must carry an enforced_rules example"
        import yaml

        raw = yaml.safe_load(block.group(1))["enforced_rules"]
        rules = parse_enforced_rules(raw)
        assert len(rules) == len(raw) == 3
        assert {r.check for r in rules} == {"pattern", "llm"}
