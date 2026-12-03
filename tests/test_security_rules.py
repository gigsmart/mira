"""Repo rules and learned rules reach the security pass prompt."""

from __future__ import annotations

import json

import pytest

from mira.core.passes import _with_security_rules, security_review_pass
from mira.llm.prompts.review import build_security_review_prompt
from mira.models import FileChangeType, FileDiff, HunkInfo

SENTINEL = "SENTINEL-FACT-zod4-rejects-Infinity"
LEARNED = "SENTINEL-LEARNED-prefer-small-diffs"
RULES = [{"title": "Repo facts", "content": f"- {SENTINEL}"}]
FILES = [
    FileDiff(
        path="src/a.ts",
        change_type=FileChangeType.MODIFIED,
        hunks=[HunkInfo(1, 1, 1, 2, "@@ -1 +1,2 @@\n+const x = 1;\n")],
        added_lines=1,
    )
]


class FakeLLM:
    """Records every message list the security pass sends; answers with an empty review."""

    def __init__(self):
        self.seen = []

    async def complete_with_tools(self, messages, tools, force_tool=None, temperature=None):
        self.seen.append(messages)
        return json.dumps({"comments": [], "summary": "ok"})

    async def complete_agentic(self, convo, tools=None, temperature=None):
        self.seen.append(convo)
        call = {
            "id": "s1",
            "type": "function",
            "function": {
                "name": "submit_review",
                "arguments": json.dumps({"comments": [], "summary": "ok"}),
            },
        }
        return {"content": "", "tool_calls": [call]}


class FakeExecutor:
    def __init__(self):
        self.call_log: list = []
        self.bytes_used = 0
        self.budget_bytes = 1
        self.duplicate_calls = 0
        self.budget_exhausted = False

    async def execute(self, name, args):
        return ""


def _text(messages):
    return "\n".join(str(m.get("content")) for m in messages)


async def _run(**kwargs):
    llm = FakeLLM()
    await security_review_pass(llm, FILES, FILES, "t", security_llm=llm, **kwargs)
    return llm


class TestSecurityPassPrompt:
    @pytest.mark.asyncio
    async def test_repo_rule_reaches_the_one_shot_prompt(self):
        llm = await _run(custom_rules=RULES, learned_rules=[LEARNED])

        assert SENTINEL in _text(llm.seen[-1])

    @pytest.mark.asyncio
    async def test_learned_rule_reaches_the_one_shot_prompt(self):
        llm = await _run(custom_rules=RULES, learned_rules=[LEARNED])

        assert LEARNED in _text(llm.seen[-1])

    @pytest.mark.asyncio
    async def test_rules_sit_in_a_system_message_not_the_user_diff(self):
        llm = await _run(custom_rules=RULES, learned_rules=[LEARNED])
        sent = llm.seen[-1]
        system = [m for m in sent if m["role"] == "system"]

        assert SENTINEL in system[-1]["content"]
        assert SENTINEL not in sent[-1]["content"]

    @pytest.mark.asyncio
    async def test_repo_rule_reaches_the_first_agentic_hop(self):
        llm = FakeLLM()
        await security_review_pass(
            llm,
            FILES,
            FILES,
            "t",
            security_llm=llm,
            agentic_executor_factory=FakeExecutor,
            custom_rules=RULES,
        )

        assert llm.seen
        assert SENTINEL in _text(llm.seen[0])

    @pytest.mark.asyncio
    async def test_no_rules_leaves_the_stock_prompt_untouched(self):
        llm = await _run()

        assert llm.seen[-1] == build_security_review_prompt(files=FILES, pr_title="t")

    @pytest.mark.asyncio
    async def test_cache_prefix_message_is_unchanged_when_rules_are_present(self):
        llm = await _run(custom_rules=RULES)
        stock = build_security_review_prompt(files=FILES, pr_title="t")

        assert llm.seen[-1][0] == stock[0]


class TestWithSecurityRules:
    def test_empty_rules_return_the_messages_as_is(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

        assert _with_security_rules(messages, None, None) is messages
        assert _with_security_rules(messages, [{"title": "t", "content": "  "}], []) is messages

    def test_input_messages_are_not_mutated(self):
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        _with_security_rules(messages, RULES, [LEARNED])

        assert messages == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]

    def test_block_is_appended_to_the_last_system_message(self):
        messages = [
            {"role": "system", "content": "stable"},
            {"role": "system", "content": "per-request"},
            {"role": "user", "content": "u"},
        ]
        out = _with_security_rules(messages, RULES, [LEARNED])

        assert out[0]["content"] == "stable"
        assert out[1]["content"].startswith("per-request\n\n## Repository Rules")
        assert "### Repo facts\n- " + SENTINEL in out[1]["content"]
        assert f"## Team Preferences (Learned from Feedback)\n\n- {LEARNED}" in out[1]["content"]
        assert out[2] == messages[2]

    def test_untitled_rule_has_no_heading(self):
        out = _with_security_rules(
            [{"role": "system", "content": "s"}], [{"content": "bare"}], None
        )

        assert "###" not in out[0]["content"]
        assert "bare" in out[0]["content"]

    def test_learned_rules_alone_are_enough(self):
        out = _with_security_rules([{"role": "system", "content": "s"}], None, [LEARNED])

        assert "## Repository Rules" not in out[0]["content"]
        assert LEARNED in out[0]["content"]

    def test_without_a_system_message_one_is_inserted_first(self):
        out = _with_security_rules([{"role": "user", "content": "u"}], RULES, None)

        assert out[0]["role"] == "system"
        assert SENTINEL in out[0]["content"]
        assert out[1] == {"role": "user", "content": "u"}
