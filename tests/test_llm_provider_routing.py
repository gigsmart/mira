"""MIRA_OPENROUTER_PROVIDER is sent as the ``provider`` object on every chat request."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mira.config import LLMConfig
from mira.llm.provider import LLMProvider, _provider_routing

ENV = "MIRA_OPENROUTER_PROVIDER"
ROUTING = {"only": ["example-host"], "allow_fallbacks": False}
MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]


def _response(message: dict) -> MagicMock:
    data = {
        "choices": [{"message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = data
    resp.text = json.dumps(data)
    return resp


class _Recorder:
    """Patches httpx.AsyncClient and records the JSON body of every POST."""

    def __init__(self, message: dict | None = None):
        self.bodies: list[dict] = []
        self._message = message or {"role": "assistant", "content": '{"ok": true}'}

    async def _post(self, url, **kwargs):
        self.bodies.append(kwargs["json"])
        return _response(self._message)

    def __enter__(self):
        client = AsyncMock()
        client.post = AsyncMock(side_effect=self._post)
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=False)
        self._patch = patch("mira.llm.provider.httpx.AsyncClient", return_value=client)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


@pytest.fixture
def llm() -> LLMProvider:
    return LLMProvider(LLMConfig(model="test-model", api_key_env=""))


class TestRequestBody:
    @pytest.mark.asyncio
    async def test_plain_completion_carries_provider(self, monkeypatch, llm):
        monkeypatch.setenv(ENV, json.dumps(ROUTING))
        with _Recorder() as rec:
            await llm.complete(MESSAGES)

        assert [b.get("provider") for b in rec.bodies] == [ROUTING]

    @pytest.mark.asyncio
    async def test_tool_call_carries_provider(self, monkeypatch, llm):
        monkeypatch.setenv(ENV, json.dumps(ROUTING))
        with _Recorder() as rec:
            await llm.complete_with_tools(MESSAGES, TOOLS)

        assert [b.get("provider") for b in rec.bodies] == [ROUTING]

    @pytest.mark.asyncio
    async def test_agentic_hop_carries_provider(self, monkeypatch, llm):
        monkeypatch.setenv(ENV, json.dumps(ROUTING))
        with _Recorder() as rec:
            await llm.complete_agentic(MESSAGES, TOOLS)

        assert [b.get("provider") for b in rec.bodies] == [ROUTING]

    @pytest.mark.asyncio
    async def test_nested_preferences_are_sent_unchanged(self, monkeypatch, llm):
        routing = {
            "order": ["a", "b"],
            "sort": "price",
            "max_price": {"prompt": 1, "completion": 2},
        }
        monkeypatch.setenv(ENV, json.dumps(routing))
        with _Recorder() as rec:
            await llm.complete(MESSAGES)

        assert rec.bodies[0]["provider"] == routing

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [None, "", "   "])
    async def test_unset_or_blank_sends_no_provider_key(self, monkeypatch, llm, value):
        if value is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, value)
        with _Recorder() as rec:
            await llm.complete(MESSAGES)
            await llm.complete_with_tools(MESSAGES, TOOLS)
            await llm.complete_agentic(MESSAGES, TOOLS)

        assert len(rec.bodies) == 3
        assert all("provider" not in b for b in rec.bodies)

    @pytest.mark.asyncio
    async def test_value_is_read_per_request_not_at_import(self, monkeypatch, llm):
        monkeypatch.delenv(ENV, raising=False)
        with _Recorder() as rec:
            await llm.complete(MESSAGES)
            monkeypatch.setenv(ENV, json.dumps(ROUTING))
            await llm.complete(MESSAGES)

        assert [b.get("provider") for b in rec.bodies] == [None, ROUTING]


class TestParsing:
    def test_json_object_is_returned(self, monkeypatch):
        monkeypatch.setenv(ENV, ' {"only": ["x"]} ')

        assert _provider_routing() == {"only": ["x"]}

    def test_unset_returns_none(self, monkeypatch):
        monkeypatch.delenv(ENV, raising=False)

        assert _provider_routing() is None

    def test_invalid_json_names_the_variable(self, monkeypatch):
        monkeypatch.setenv(ENV, "{not json")

        with pytest.raises(ValueError, match=f"{ENV} is not valid JSON"):
            _provider_routing()

    @pytest.mark.parametrize("value", ["[1, 2]", '"text"', "3", "null"])
    def test_non_object_json_is_rejected(self, monkeypatch, value):
        monkeypatch.setenv(ENV, value)

        with pytest.raises(ValueError, match="must be a JSON object"):
            _provider_routing()
