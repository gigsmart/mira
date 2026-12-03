"""Enforced rules: repo-declared facts applied to findings before they are posted.

A repository lists ``enforced_rules`` in its ``.mira.yaml``. Each rule states a
checkable fact (``statement``), the evidence it is true (``source``), the
findings it covers (``scope``) and what to do with them (``action``):

* ``drop`` removes the finding.
* ``cap_suggestion`` lowers its severity to ``suggestion``.

``check: pattern`` fires on a scope match alone and is deterministic. ``check:
llm`` makes one short fact-check call for the findings whose scope matches; the
model sees the finding, its code excerpt, the evidence the reviewer gathered and
only the matched rules, and may answer ``keep``, ``drop`` or ``cap_suggestion``.
The answer is clipped to the rule's own action, a verdict citing a rule that was
not shown is ignored, and any error or unparseable reply keeps the finding.

The stage runs after the critic and before posting. It only ever removes or
downgrades; it never fails closed and never fails the review.

Rules are meant to be facts about libraries, runtimes or the repository. A rule
that encodes a review preference ("test code cannot block") removes valid
findings; the schema does not forbid it, the documentation says not to.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from mira.core.evidence import (
    EvidenceEntry,
    coerce_log,
    render_evidence_block,
    select_evidence,
)
from mira.core.passes import _hunk_evidence
from mira.llm.base import LLMProviderProtocol
from mira.llm.response_parser import loads_lenient
from mira.models import EnforcedFiring, ReviewComment, Severity

logger = logging.getLogger(__name__)

AUDIT_STAGE = "enforced_rule"

MAX_RULES = 200
MAX_PATTERN_CHARS = 500
MAX_STATEMENT_CHARS = 800
# Output cap for the fact-check call: a verdict, a rule id and one sentence.
CHECK_MAX_TOKENS = 400
CHECK_EVIDENCE_MAX_BYTES = 4_096
CHECK_CONCURRENCY = 4

_SEVERITY_NAMES = {
    "nitpick": Severity.NITPICK,
    "suggestion": Severity.SUGGESTION,
    "warning": Severity.WARNING,
    "blocker": Severity.BLOCKER,
}
_RULE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,79}$")


# ── Schema ───────────────────────────────────────────────────────────


def _as_list(value: Any) -> Any:
    if value is None:
        return []
    return [value] if isinstance(value, str) else value


@functools.lru_cache(maxsize=1024)
def _glob_regex(glob: str) -> re.Pattern[str]:
    """``**`` crosses directories, ``*`` and ``?`` stay inside one path segment."""
    out: list[str] = []
    i = 0
    while i < len(glob):
        if glob.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif glob.startswith("**", i):
            out.append(".*")
            i += 2
        elif glob[i] == "*":
            out.append("[^/]*")
            i += 1
        elif glob[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(glob[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


@functools.lru_cache(maxsize=1024)
def _regex(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


_LIST_FIELDS = (
    "paths",
    "exclude_paths",
    "title_any",
    "body_any",
    "code_any",
    "text_any",
    "text_all",
    "text_none",
    "categories",
    "source_passes",
)
_REGEX_FIELDS = ("title_any", "body_any", "code_any", "text_any", "text_all", "text_none")


class RuleScope(BaseModel):
    """Which findings a rule covers.

    Every field that is present must match (AND); inside a list field any entry
    matches (OR), except ``text_all`` (every entry must match) and ``text_none``
    (no entry may match). Regexes are case-insensitive and unanchored. ``text_*``
    run over the title and body together; ``code_any`` runs over the code the
    finding cites.

    Selectors: ``paths``, ``title_any``, ``body_any``, ``code_any``, ``text_any``,
    ``text_all``, ``categories``, ``source_passes``. A scope needs at least one.
    Gates (they narrow, never select): ``exclude_paths``, ``text_none``,
    ``min_severity``.
    """

    model_config = ConfigDict(extra="forbid")

    paths: list[str] = Field(default_factory=list)
    exclude_paths: list[str] = Field(default_factory=list)
    title_any: list[str] = Field(default_factory=list)
    body_any: list[str] = Field(default_factory=list)
    code_any: list[str] = Field(default_factory=list)
    text_any: list[str] = Field(default_factory=list)
    text_all: list[str] = Field(default_factory=list)
    text_none: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    source_passes: list[str] = Field(default_factory=list)
    min_severity: str | None = None

    @field_validator(*_LIST_FIELDS, mode="before")
    @classmethod
    def _listify(cls, value: Any) -> Any:
        return _as_list(value)

    @field_validator(*_LIST_FIELDS)
    @classmethod
    def _non_empty_entries(cls, value: list[str]) -> list[str]:
        if any(not isinstance(v, str) or not v.strip() for v in value):
            raise ValueError("entries must be non-empty strings")
        return value

    @field_validator(*_REGEX_FIELDS)
    @classmethod
    def _compiles(cls, value: list[str]) -> list[str]:
        for pattern in value:
            if len(pattern) > MAX_PATTERN_CHARS:
                raise ValueError(f"pattern longer than {MAX_PATTERN_CHARS} characters")
            try:
                re.compile(pattern, re.IGNORECASE)
            except re.error as exc:
                raise ValueError(f"invalid regex {pattern!r}: {exc}") from exc
        return value

    @field_validator("min_severity")
    @classmethod
    def _known_severity(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if value.strip().lower() not in _SEVERITY_NAMES:
            raise ValueError(f"min_severity must be one of {sorted(_SEVERITY_NAMES)}")
        return value.strip().lower()

    @model_validator(mode="after")
    def _has_selector(self) -> RuleScope:
        selectors = (
            self.paths,
            self.title_any,
            self.body_any,
            self.code_any,
            self.text_any,
            self.text_all,
            self.categories,
            self.source_passes,
        )
        if not any(selectors):
            raise ValueError(
                "scope needs at least one selector: paths, title_any, body_any, code_any, "
                "text_any, text_all, categories or source_passes"
            )
        return self

    def matches(self, c: ReviewComment) -> bool:
        title, body, code = c.title or "", c.body or "", c.existing_code or ""
        text = f"{title}\n{body}"
        path = c.path or ""
        if self.min_severity and c.severity < _SEVERITY_NAMES[self.min_severity]:
            return False
        if self.paths and not any(_glob_regex(g).match(path) for g in self.paths):
            return False
        if any(_glob_regex(g).match(path) for g in self.exclude_paths):
            return False
        if self.categories and (c.category or "").lower() not in {
            x.strip().lower() for x in self.categories
        }:
            return False
        if self.source_passes and c.source_pass not in self.source_passes:
            return False
        if self.title_any and not any(_regex(p).search(title) for p in self.title_any):
            return False
        if self.body_any and not any(_regex(p).search(body) for p in self.body_any):
            return False
        if self.code_any and not any(_regex(p).search(code) for p in self.code_any):
            return False
        if self.text_any and not any(_regex(p).search(text) for p in self.text_any):
            return False
        if self.text_all and not all(_regex(p).search(text) for p in self.text_all):
            return False
        return not any(_regex(p).search(text) for p in self.text_none)


class EnforcedRule(BaseModel):
    """One enforced rule. Unknown keys are rejected so a typo skips the rule
    instead of silently widening it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str
    source: str
    scope: list[RuleScope]
    action: Literal["drop", "cap_suggestion"]
    check: Literal["pattern", "llm"] = "pattern"

    @field_validator("id")
    @classmethod
    def _valid_id(cls, value: str) -> str:
        value = value.strip()
        if not _RULE_ID.match(value):
            raise ValueError("id must be 1-80 characters: letters, digits and _ . : -")
        return value

    @field_validator("statement")
    @classmethod
    def _one_line_statement(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("statement must not be empty")
        if "\n" in value or "\r" in value:
            raise ValueError("statement must be a single line")
        if len(value) > MAX_STATEMENT_CHARS:
            raise ValueError(f"statement longer than {MAX_STATEMENT_CHARS} characters")
        return value

    @field_validator("source")
    @classmethod
    def _source_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("source is required: say where the fact can be verified")
        return value

    @field_validator("scope", mode="before")
    @classmethod
    def _scope_forms(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return [value]
        return value

    @field_validator("scope")
    @classmethod
    def _scope_not_empty(cls, value: list[RuleScope]) -> list[RuleScope]:
        if not value:
            raise ValueError("scope must not be empty")
        return value

    def matches(self, c: ReviewComment) -> bool:
        return any(s.matches(c) for s in self.scope)


def parse_enforced_rules(raw: Any) -> list[EnforcedRule]:
    """Validate the configured rules one by one.

    A malformed rule (or a duplicate id) is logged and skipped; the others still
    apply. Never raises.
    """
    if not raw:
        return []
    if not isinstance(raw, list):
        logger.warning("Ignoring enforced_rules: expected a list, got %s", type(raw).__name__)
        return []
    rules: list[EnforcedRule] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        label = item.get("id") if isinstance(item, dict) else None
        label = f"{label!r}" if label else f"#{index}"
        if len(rules) >= MAX_RULES:
            logger.warning("Ignoring enforced_rules past the first %d", MAX_RULES)
            break
        try:
            rule = EnforcedRule.model_validate(item)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'rule'}: {e['msg']}" for e in exc.errors()
            )
            logger.warning("Skipping malformed enforced rule %s: %s", label, problems[:500])
            continue
        if rule.id in seen:
            logger.warning("Skipping enforced rule %r: duplicate id", rule.id)
            continue
        seen.add(rule.id)
        rules.append(rule)
    return rules


# ── The fact-check call ──────────────────────────────────────────────

VERDICT_KEEP = "keep"
VERDICT_DROP = "drop"
VERDICT_CAP = "cap_suggestion"
_VERDICT_ALIASES = {
    "keep": VERDICT_KEEP,
    "drop": VERDICT_DROP,
    "cap_suggestion": VERDICT_CAP,
    "cap": VERDICT_CAP,
    "demote": VERDICT_CAP,
}

CHECK_SYSTEM_PROMPT = """You are a fact checker for an automated code reviewer. You are given ONE draft review finding, the code it was written against, and a short list of repository rules, each stating a fact.

Decide whether the finding's claim is contradicted by one of the listed rules. Use only the listed rules and the text you are shown. Do not judge whether the finding is otherwise right or wrong, and do not use outside knowledge to reject it.

Verdicts:
- "drop": the finding's central claim is directly contradicted by a listed rule's stated fact. Quote or paraphrase the clause you rely on.
- "cap_suggestion": a listed rule says a finding of this kind should be a suggestion at most, and the finding is shown above suggestion.
- "keep": every other case, including when no rule clearly applies, when the finding only brushes against a rule, or when the finding is about something the rule does not state (a different behaviour, a different input, a case the rule does not cover).

Be conservative. A rule that merely mentions the same topic is not a contradiction. When unsure, keep.

Reply with ONLY a JSON object: {"verdict": "keep|drop|cap_suggestion", "rule": "<rule id or null>", "reason": "<one sentence>"}"""


@dataclass
class Verdict:
    kind: str = VERDICT_KEEP
    rule_id: str | None = None
    reason: str = ""
    # Why a non-keep reply was turned into keep ("unparseable", "unshown rule", ...).
    ignored: str = ""


def build_check_prompt(
    c: ReviewComment,
    rules: list[EnforcedRule],
    hunk: str,
    evidence_block: str,
) -> str:
    rule_lines = "\n".join(
        f"[{r.id}] (may {'drop' if r.action == 'drop' else 'only cap to suggestion'}) {r.statement}"
        for r in rules
    )
    cited = (c.existing_code or "").strip()
    if len(cited) > 400:
        cited = cited[:400] + "…"
    parts = [
        f"## Rules that may apply\n{rule_lines}\n",
        f"## Draft finding\n{c.path}:{c.line} - shown severity {c.severity.name} "
        f"/ category {c.category}\n"
        f"Title: {c.title}\n"
        f"Body: {(c.body or '').strip()[:1500]}\n"
        f"Cites: {cited or '(none)'}\n",
        f"## Code excerpt the finding was written against\n{hunk[:2400] or '(not available)'}\n",
    ]
    if evidence_block:
        parts.append(f"## Evidence the reviewer gathered\n{evidence_block}")
    parts.append("Return the JSON verdict.")
    return "\n".join(parts)


def parse_verdict(text: object, shown: list[EnforcedRule]) -> Verdict:
    """Read the model's reply; anything doubtful becomes ``keep``.

    A drop or cap must cite a rule that was shown (ids match case-insensitively);
    a verdict citing any other rule is ignored.
    """
    data = loads_lenient(text) if isinstance(text, str) and text.strip() else None
    if not isinstance(data, dict):
        return Verdict(ignored="unparseable")
    raw_kind = str(data.get("verdict", "")).strip().lower()
    kind = _VERDICT_ALIASES.get(raw_kind)
    reason = " ".join(str(data.get("reason") or "").split())[:300]
    if kind is None:
        return Verdict(reason=reason, ignored=f"unknown verdict {raw_kind!r}")
    if kind == VERDICT_KEEP:
        return Verdict(reason=reason)
    by_id = {r.id.lower(): r for r in shown}
    cited = data.get("rule")
    rule = by_id.get(cited.strip().lower()) if isinstance(cited, str) else None
    if rule is None:
        return Verdict(reason=reason, ignored=f"verdict cites a rule that was not shown: {cited!r}")
    return Verdict(kind=clip_verdict(kind, rule), rule_id=rule.id, reason=reason)


def clip_verdict(kind: str, rule: EnforcedRule) -> str:
    """A verdict may not be stronger than the rule's own action."""
    if kind == VERDICT_DROP and rule.action == "cap_suggestion":
        return VERDICT_CAP
    return kind


# ── Applying the rules ───────────────────────────────────────────────


@dataclass
class EnforcementResult:
    kept: list[ReviewComment] = field(default_factory=list)
    firings: list[EnforcedFiring] = field(default_factory=list)


def _capped(c: ReviewComment) -> ReviewComment | None:
    """The finding at suggestion severity, or None when it is already there or lower."""
    if c.severity <= Severity.SUGGESTION:
        return None
    return replace(c, severity=Severity.SUGGESTION)


def _firing(
    c: ReviewComment, rule: EnforcedRule, reason: str, after: Severity | None
) -> EnforcedFiring:
    return EnforcedFiring(
        path=c.path,
        line=c.line,
        title=c.title,
        rule_id=rule.id,
        action=rule.action if after is None else "cap_suggestion",
        check=rule.check,
        reason=reason,
        severity_before=c.severity.name,
        severity_after=after.name if after is not None else None,
    )


def audit_entry(c: ReviewComment, f: EnforcedFiring) -> dict:
    return {
        "stage": AUDIT_STAGE,
        "path": c.path,
        "line": c.line,
        "title": c.title,
        "severity": f.severity_before,
        "severity_after": f.severity_after,
        "category": c.category,
        "confidence": c.confidence,
        "source_pass": c.source_pass,
        "rule": f.rule_id,
        "action": f.action,
        "check": f.check,
        "reason": f.reason,
    }


async def _llm_verdict(
    llm: LLMProviderProtocol,
    c: ReviewComment,
    rules: list[EnforcedRule],
    diff_files: list | None,
    evidence_log: list[EvidenceEntry],
    evidence_max_bytes: int,
) -> Verdict:
    """One fact-check call. Any failure is a keep."""
    try:
        excerpts = select_evidence(
            c.path, c.line, c.end_line, c.title, c.body or "", evidence_log, evidence_max_bytes
        )
        prompt = build_check_prompt(
            c, rules, _hunk_evidence(c, diff_files), render_evidence_block(excerpts)
        )
        raw = await llm.complete(
            [
                {"role": "system", "content": CHECK_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
            temperature=0.0,
            max_tokens=CHECK_MAX_TOKENS,
        )
    except Exception as exc:  # noqa: BLE001 - never fail closed
        logger.warning(
            "Enforced-rule check failed for %s:%s, keeping finding: %s", c.path, c.line, exc
        )
        return Verdict(ignored=f"check failed: {type(exc).__name__}")
    verdict = parse_verdict(raw, rules)
    if verdict.ignored:
        logger.info("Enforced-rule check kept %s:%s (%s)", c.path, c.line, verdict.ignored)
    return verdict


async def enforce_rules(
    comments: list[ReviewComment],
    rules: list[EnforcedRule],
    *,
    get_llm: Callable[[], LLMProviderProtocol] | None = None,
    diff_files: list | None = None,
    evidence: list | None = None,
    evidence_max_bytes: int = CHECK_EVIDENCE_MAX_BYTES,
    audit: list[dict] | None = None,
    concurrency: int = CHECK_CONCURRENCY,
) -> EnforcementResult:
    """Apply ``rules`` to ``comments``; returns the survivors and what fired.

    Pattern rules run first, in rule order: a ``drop`` ends the finding's
    processing, a ``cap_suggestion`` lowers its severity. The findings still
    standing then go to the fact check, one call each, showing only the ``llm``
    rules whose scope matches. ``get_llm`` is called at most once, and only when
    a fact check is needed; if it raises, those findings are kept. Inputs are
    never mutated.
    """
    if not comments or not rules:
        return EnforcementResult(kept=list(comments))

    evidence_log = coerce_log(evidence)
    current: list[ReviewComment | None] = list(comments)
    firings_for: list[list[EnforcedFiring]] = [[] for _ in comments]
    pending: dict[int, list[EnforcedRule]] = {}

    for i, original in enumerate(comments):
        c = original
        dropped = False
        for rule in rules:
            if rule.check != "pattern" or not rule.matches(c):
                continue
            if rule.action == "drop":
                firings_for[i].append(_firing(c, rule, "scope matched", None))
                dropped = True
                break
            lowered = _capped(c)
            if lowered is not None:
                firings_for[i].append(_firing(c, rule, "scope matched", Severity.SUGGESTION))
                c = lowered
        if dropped:
            current[i] = None
            continue
        current[i] = c
        matched = [
            r
            for r in rules
            if r.check == "llm"
            and r.matches(c)
            # A cap-only rule has nothing to do to a finding already at suggestion.
            and (r.action == "drop" or c.severity > Severity.SUGGESTION)
        ]
        if matched:
            pending[i] = matched

    llm: LLMProviderProtocol | None = None
    if pending and get_llm is not None:
        try:
            llm = get_llm()
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Enforced-rule model unavailable, keeping %d finding(s): %s", len(pending), exc
            )

    verdicts: dict[int, Verdict] = {}
    if llm is not None:
        gate = asyncio.Semaphore(max(1, concurrency))

        async def _one(i: int) -> None:
            c = current[i]
            assert c is not None
            async with gate:
                verdicts[i] = await _llm_verdict(
                    llm, c, pending[i], diff_files, evidence_log, evidence_max_bytes
                )

        await asyncio.gather(*(_one(i) for i in pending))

    result = EnforcementResult()
    by_id = {r.id: r for r in rules}
    for i in range(len(comments)):
        final: ReviewComment | None = current[i]
        v = verdicts.get(i)
        if final is not None and v is not None and v.kind != VERDICT_KEEP and v.rule_id:
            rule = by_id[v.rule_id]
            if v.kind == VERDICT_DROP:
                firings_for[i].append(_firing(final, rule, v.reason, None))
                final = None
            else:
                lowered = _capped(final)
                if lowered is not None:
                    firings_for[i].append(_firing(final, rule, v.reason, Severity.SUGGESTION))
                    final = lowered
        for f in firings_for[i]:
            result.firings.append(f)
            if audit is not None:
                audit.append(audit_entry(comments[i], f))
        if final is not None:
            result.kept.append(final)
    return result


def enforcement_llm_factory(
    fallback: LLMProviderProtocol, llm_config: Any
) -> Callable[[], LLMProviderProtocol]:
    """Lazy builder for the fact-check provider.

    Uses ``llm.enforcement_model`` when set, else the review model, always with
    reasoning off (a reasoning model can spend the whole output cap thinking and
    return nothing). Falls back to ``fallback`` if the provider cannot be built.
    """

    def _build() -> LLMProviderProtocol:
        from mira.dashboard.models_config import llm_config_for
        from mira.llm import create_llm

        try:
            return create_llm(llm_config_for("enforcement", llm_config))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not build the enforcement model, using the review model: %s", exc)
            return fallback

    return _build
