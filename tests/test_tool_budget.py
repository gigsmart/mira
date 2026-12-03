"""Tool-output budget, repeated-call short-circuit and early loop exit for agentic reviews."""

from __future__ import annotations

import importlib
import json

import pytest

from mira.core.passes import agentic_review_loop
from mira.llm import agentic_tools
from mira.llm.agentic_tools import AgenticToolExecutor

FILES = {
    f"src/f{i}.py": "\n".join(f"line {j} of file {i} " + "x" * 60 for j in range(400))
    for i in range(40)
}
FILES["src/small.py"] = "def isJsonObject(x):\n    return True\n"

SYSTEM = [{"role": "system", "content": "sys"}, {"role": "user", "content": "diff"}]


class FakeFetcher:
    def __init__(self, flaky=()):
        self.fetches = 0
        self.flaky = set(flaky)

    async def fetch(self, path):
        self.fetches += 1
        if path in self.flaky:
            self.flaky.discard(path)
            raise ConnectionError("transient")
        return FILES.get(path)


def call(i, name, **args):
    return {
        "id": f"c{i}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def submit_call(summary):
    return {
        "id": "s",
        "type": "function",
        "function": {
            "name": "submit_review",
            "arguments": json.dumps({"comments": [], "summary": summary}),
        },
    }


class FakeLLM:
    """Plays a scripted list of hops (repeating the last forever) and records forced prompts."""

    def __init__(self, hops):
        self.hops = hops
        self.n = 0
        self.forced = []

    async def complete_agentic(self, convo, tools=None, temperature=None):
        hop = self.hops[min(self.n, len(self.hops) - 1)]
        self.n += 1
        return {"content": "", "tool_calls": [dict(c, id=f"{c['id']}-{self.n}") for c in hop]}

    async def complete_with_tools(self, messages, tools, force_tool=None, temperature=None):
        self.forced.append(messages[-1]["content"])
        return json.dumps({"comments": [], "summary": "ok"})


def make_executor(**kw):
    return AgenticToolExecutor(
        source_fetcher=kw.pop("fetcher", FakeFetcher()), repo_tree=list(FILES), **kw
    )


def budget_entry(executor):
    return next((c for c in executor.call_log if c.get("tool") == "tool_budget"), None)


class TestDuplicateCalls:
    @pytest.mark.asyncio
    async def test_identical_read_is_answered_once_without_spending_budget(self):
        e = make_executor()
        await e.execute("read_file", {"path": "src/small.py"})
        spent = e.bytes_used
        again = await e.execute(
            "read_file", {"path": "src/small.py", "start_line": None, "end_line": None}
        )

        assert again.startswith("[duplicate call")
        assert e.bytes_used == spent
        assert e.duplicate_calls == 1

    @pytest.mark.asyncio
    async def test_line_numbers_are_normalised_between_str_and_int(self):
        e = make_executor()
        first = await e.execute(
            "read_file", {"path": "src/small.py", "start_line": "1", "end_line": 2}
        )
        second = await e.execute(
            "read_file", {"path": "src/small.py", "start_line": 1, "end_line": "2"}
        )

        assert not first.startswith("[duplicate")
        assert second.startswith("[duplicate call")

    @pytest.mark.asyncio
    async def test_identical_grep_is_deduped_but_a_different_glob_is_not(self):
        e = make_executor()
        await e.execute("grep_repo", {"pattern": "isJsonObject", "path_glob": "src/*"})
        same = await e.execute(
            "grep_repo", {"pattern": "isJsonObject", "path_glob": "src/*", "path_only": False}
        )
        other = await e.execute(
            "grep_repo", {"pattern": "isJsonObject", "path_glob": "src/small.py"}
        )

        assert same.startswith("[duplicate")
        assert not other.startswith("[duplicate")

    @pytest.mark.asyncio
    async def test_duplicates_are_logged_for_the_audit(self):
        e = make_executor()
        await e.execute("read_file", {"path": "src/small.py"})
        for _ in range(3):
            await e.execute("read_file", {"path": "src/small.py"})

        assert sum(1 for c in e.call_log if c.get("duplicate")) == 3

    @pytest.mark.asyncio
    async def test_a_call_that_raised_is_retried_not_deduped(self):
        e = make_executor(fetcher=FakeFetcher(flaky={"src/f1.py"}))
        first = await e.execute("read_file", {"path": "src/f1.py"})
        second = await e.execute("read_file", {"path": "src/f1.py"})

        assert first.startswith("[error executing")
        assert "line 0" in second


class TestBudgetExhaustion:
    @pytest.fixture
    def small_budget(self, monkeypatch):
        monkeypatch.setattr(agentic_tools, "_MAX_TOTAL_OUTPUT_BYTES", 30_000)  # ~2.5 windows

    @pytest.fixture
    def read_a_file_per_hop(self):
        return [[call(i, "read_file", path=f"src/f{i}.py")] for i in range(30)]

    @pytest.mark.asyncio
    async def test_loop_stops_at_the_exhausting_hop(self, small_budget, read_a_file_per_hop):
        llm, e = FakeLLM(read_a_file_per_hop), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=30)

        assert result.hops == 3
        assert not result.hit_hop_cap
        assert llm.n == 3

    @pytest.mark.asyncio
    async def test_forced_prompt_says_exhausted_and_drop_unverified(
        self, small_budget, read_a_file_per_hop
    ):
        llm, e = FakeLLM(read_a_file_per_hop), make_executor()
        await agentic_review_loop(llm, SYSTEM, e, max_hops=30)

        assert llm.forced
        assert "budget for this review is exhausted" in llm.forced[0]
        assert "drop any finding" in llm.forced[0]

    @pytest.mark.asyncio
    async def test_audit_entry_records_the_exit(self, small_budget, read_a_file_per_hop):
        llm, e = FakeLLM(read_a_file_per_hop), make_executor()
        await agentic_review_loop(llm, SYSTEM, e, max_hops=30)
        entry = budget_entry(e)

        assert entry is not None
        assert entry["arg"] == "tool budget exhausted"
        assert entry["exhausted_at_hop"] == 3
        assert entry["bytes_used"] >= 30_000
        assert entry["budget_bytes"] == 30_000
        assert entry["duplicate_calls"] == 0

    @pytest.mark.asyncio
    async def test_submission_is_still_returned(self, small_budget, read_a_file_per_hop):
        llm, e = FakeLLM(read_a_file_per_hop), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=30)

        assert result.raw_arguments
        assert json.loads(result.raw_arguments)["summary"] == "ok"

    @pytest.mark.asyncio
    async def test_exhaustion_on_the_last_hop_uses_the_verified_only_prompt(
        self, small_budget, read_a_file_per_hop
    ):
        llm, e = FakeLLM(read_a_file_per_hop), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=3)

        assert result.hops == 3
        assert result.hit_hop_cap
        assert llm.forced
        assert "exhausted" in llm.forced[0]


class TestRepeatedCalls:
    @pytest.fixture
    def repeat_hop(self):
        return [
            call(k, "grep_repo", pattern="some_symbol", path_glob=f"src/f{k}.py") for k in range(4)
        ]

    @pytest.mark.asyncio
    async def test_stops_after_two_all_duplicate_hops(self, repeat_hop):
        llm, e = FakeLLM([repeat_hop]), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=30)

        assert result.hops == 3  # one real hop + two all-duplicate hops
        assert not result.hit_hop_cap
        assert llm.n == 3

    @pytest.mark.asyncio
    async def test_forced_prompt_names_repeated_calls(self, repeat_hop):
        llm, e = FakeLLM([repeat_hop]), make_executor()
        await agentic_review_loop(llm, SYSTEM, e, max_hops=30)

        assert llm.forced
        assert "repeated calls" in llm.forced[0]

    @pytest.mark.asyncio
    async def test_audit_entry_counts_duplicates(self, repeat_hop):
        llm, e = FakeLLM([repeat_hop]), make_executor()
        await agentic_review_loop(llm, SYSTEM, e, max_hops=30)
        entry = budget_entry(e)

        assert entry is not None
        assert entry["duplicate_calls"] == 8
        assert entry["arg"] == "repeated tool calls"

    @pytest.mark.asyncio
    async def test_a_hop_with_a_new_call_resets_the_streak(self):
        script = [[call(0, "read_file", path="src/small.py")]] + [
            [
                call(0, "read_file", path="src/small.py"),
                call(1, "grep_repo", pattern=f"p{i}", path_glob="src/small.py"),
            ]
            for i in range(40)
        ]
        llm, e = FakeLLM(script), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=10)
        entry = budget_entry(e)

        assert result.hops == 10
        assert result.hit_hop_cap
        # The hop-cap path keeps the original forced prompt.
        assert llm.forced[0].startswith("You have reached the tool-call limit.")
        assert entry is not None
        assert entry["arg"] == "hop cap"
        assert entry["hops"] == 10
        assert entry["exhausted_at_hop"] is None


class TestNormalSubmission:
    @pytest.mark.asyncio
    async def test_models_own_submission_is_returned_and_audited(self):
        script = [[call(0, "read_file", path="src/small.py")], [submit_call("done")]]
        llm, e = FakeLLM(script), make_executor()
        result = await agentic_review_loop(llm, SYSTEM, e, max_hops=30)
        entry = budget_entry(e)

        assert result.hops == 2
        assert not llm.forced
        assert json.loads(result.raw_arguments)["summary"] == "done"
        assert entry is not None
        assert entry["arg"] == "submitted"
        assert entry["hops"] == 2


class TestBudgetSize:
    def test_default_is_120_kb(self, monkeypatch):
        monkeypatch.delenv("MIRA_AGENTIC_TOOL_BUDGET_BYTES", raising=False)
        try:
            importlib.reload(agentic_tools)
            assert agentic_tools._MAX_TOTAL_OUTPUT_BYTES == 120_000
        finally:
            importlib.reload(agentic_tools)

    @pytest.mark.parametrize("value, limit", [("90000", 90_000), ("", 120_000)])
    def test_env_var_overrides_the_default(self, monkeypatch, value, limit):
        monkeypatch.setenv("MIRA_AGENTIC_TOOL_BUDGET_BYTES", value)
        try:
            importlib.reload(agentic_tools)
            assert limit == agentic_tools._MAX_TOTAL_OUTPUT_BYTES
        finally:
            monkeypatch.undo()
            importlib.reload(agentic_tools)
