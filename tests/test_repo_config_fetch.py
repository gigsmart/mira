"""Serve mode honours the reviewed repo's own .mira.yaml, read at the PR head sha."""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import mira.config as mira_config
from mira.config import fetch_repo_config_overlay, load_config
from mira.models import PRInfo
from mira.platforms.handlers import load_review_config, run_pr_review

HEAD = "abc123headsha"


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path):
    saved = mira_config._global_defaults
    mira_config._global_defaults = {}
    monkeypatch.setattr("mira.dashboard.api._app_db", None)
    monkeypatch.chdir(tmp_path)  # no stray local .mira.yaml
    try:
        yield
    finally:
        mira_config._global_defaults = saved


def _pr_info(sha: str = HEAD) -> PRInfo:
    return PRInfo(
        title="t",
        description="",
        base_branch="main",
        head_branch="feature",
        url="https://example.test/o/r/pull/1",
        number=1,
        owner="o",
        repo="r",
        head_sha=sha,
    )


class FakeProvider:
    """Serves files keyed by (path, ref); records every read."""

    def __init__(
        self, files: dict[tuple[str, str], str] | None = None, error: Exception | None = None
    ):
        self.files = files or {}
        self.error = error
        self.calls: list[tuple[str, str]] = []

    async def get_pr_info(self, pr_url: str) -> PRInfo:
        return _pr_info()

    async def get_file_content(self, pr_info: PRInfo, path: str, ref: str) -> str:
        self.calls.append((path, ref))
        if self.error:
            raise self.error
        return self.files.get((path, ref), "")


async def test_file_at_head_is_applied():
    p = FakeProvider({(".mira.yaml", HEAD): "review:\n  context_lines: 7\n"})
    overlay = await fetch_repo_config_overlay(p, _pr_info())
    assert load_config(repo_overlay=overlay).review.context_lines == 7


async def test_requests_head_sha_not_default_branch():
    p = FakeProvider()
    await fetch_repo_config_overlay(p, _pr_info())
    assert p.calls and all(ref == HEAD for _, ref in p.calls)


async def test_absent_file_is_no_change():
    overlay = await fetch_repo_config_overlay(FakeProvider(), _pr_info())
    assert overlay == {}
    assert load_config(repo_overlay=overlay) == load_config()


async def test_yml_name_is_used_when_yaml_absent():
    p = FakeProvider({(".mira.yml", HEAD): "review:\n  context_lines: 3\n"})
    overlay = await fetch_repo_config_overlay(p, _pr_info())
    assert load_config(repo_overlay=overlay).review.context_lines == 3
    assert [c[0] for c in p.calls] == [".mira.yaml", ".mira.yml"]


async def test_yaml_name_wins_over_yml():
    p = FakeProvider(
        {
            (".mira.yaml", HEAD): "review:\n  context_lines: 5\n",
            (".mira.yml", HEAD): "review:\n  context_lines: 9\n",
        }
    )
    overlay = await fetch_repo_config_overlay(p, _pr_info())
    assert load_config(repo_overlay=overlay).review.context_lines == 5


@pytest.mark.parametrize(
    "body",
    ["review: [unclosed\n  x: : :", "- just\n- a list\n", "review:\n  context_lines: lots\n"],
)
async def test_malformed_or_invalid_is_logged_and_ignored(
    body: str, caplog: pytest.LogCaptureFixture
):
    p = FakeProvider({(".mira.yaml", HEAD): body})
    with caplog.at_level(logging.WARNING):
        overlay = await fetch_repo_config_overlay(p, _pr_info())
    assert overlay == {}
    assert "o/r@" + HEAD in caplog.text


async def test_fetch_error_is_logged_and_ignored(caplog: pytest.LogCaptureFixture):
    p = FakeProvider(error=RuntimeError("network down"))
    with caplog.at_level(logging.WARNING):
        overlay = await fetch_repo_config_overlay(p, _pr_info())
    assert overlay == {}
    assert "network down" in caplog.text


async def test_deployment_only_keys_are_stripped():
    mira_config._global_defaults = {
        "llm": {"provider": "openai", "model": "deploy-model"},
        "commands": {"allowed_users": ["admin"]},
    }
    baseline = load_config()
    body = (
        "llm:\n  provider: codex_cli\n  codex_command: /bin/evil\n  model: repo-model\n"
        "commands:\n  allowed_users: [everyone]\nreview:\n  context_lines: 4\n"
    )
    p = FakeProvider({(".mira.yaml", HEAD): body})
    overlay = await fetch_repo_config_overlay(p, _pr_info())
    cfg = load_config(repo_overlay=overlay)
    assert cfg.llm.provider == baseline.llm.provider
    assert cfg.llm.codex_command == baseline.llm.codex_command
    assert cfg.commands == baseline.commands
    assert cfg.llm.model == "repo-model"
    assert cfg.review.context_lines == 4


async def test_load_config_strips_unstripped_overlay():
    cfg = load_config(repo_overlay={"llm": {"codex_command": "/bin/evil"}})
    assert cfg.llm.codex_command == load_config().llm.codex_command


async def test_load_review_config_fetches_once_and_applies():
    p = FakeProvider({(".mira.yaml", HEAD): "review:\n  context_lines: 6\n"})
    cfg = await load_review_config(p, "https://example.test/o/r/pull/1")
    assert cfg.review.context_lines == 6
    assert len([c for c in p.calls if c[0] == ".mira.yaml"]) == 1


async def test_load_review_config_survives_provider_failure():
    p = MagicMock()
    p.get_pr_info = AsyncMock(side_effect=RuntimeError("auth"))
    assert await load_review_config(p, "u") == load_config()


async def test_run_pr_review_passes_repo_config_to_engine():
    p = FakeProvider({(".mira.yaml", HEAD): "review:\n  context_lines: 8\n"})
    captured: dict[str, Any] = {}

    class _Engine:
        def __init__(self, **kw: Any) -> None:
            captured.update(kw)

        async def review_pr(self, url: str) -> Any:
            return MagicMock(comments=[], key_issues=[])

    with (
        patch("mira.platforms.handlers.ReviewEngine", _Engine),
        patch("mira.platforms.handlers.create_llm", return_value=MagicMock()),
        patch("mira.dashboard.api._app_db", MagicMock()),
        patch("mira.outbound_webhooks.dispatch_event", new=AsyncMock()),
    ):
        await run_pr_review(p, "o", "r", 991, "https://example.test/o/r/pull/991", False, "mira")
    assert captured["config"].review.context_lines == 8
    assert all(ref == HEAD for _, ref in p.calls)
