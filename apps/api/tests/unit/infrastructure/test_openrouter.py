"""OpenRouter LLM gateway (every AI-model API call goes through OpenRouter; owner, 2026-12-01)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from heliosearch_api.infrastructure.llm.openrouter import OpenRouterLlmClient
from heliosearch_api.infrastructure.query import LlmQueryTranslator
from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.ports import ChatMessage, LlmClient

KEY = SecretStr("k" * 20)  # fake, built at run time


def client_with(handler: Any, retries: int = 1) -> OpenRouterLlmClient:
    transport = httpx.MockTransport(handler)
    return OpenRouterLlmClient(
        api_key=KEY, model="vendor/model-x", timeout_s=2.0, retries=retries,
        http=httpx.Client(transport=transport, base_url="https://openrouter.test/api/v1"),
    )  # fmt: skip


def ok_body(content: str = "fire truck", model: str = "vendor/model-x-0525") -> dict[str, Any]:
    return {
        "id": "gen-1",
        "model": model,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 3, "total_tokens": 33},
    }


def test_request_shape_and_result() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["title"] = request.headers.get("x-openrouter-title")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body())

    llm = client_with(handler)
    result = llm.complete([ChatMessage("system", "s"), ChatMessage("user", "u")], max_tokens=50)

    assert isinstance(llm, LlmClient)
    assert seen["url"] == "https://openrouter.test/api/v1/chat/completions"
    assert seen["auth"] == "Bearer " + "k" * 20
    assert seen["title"] == "HELIOSEARCH"
    body = seen["body"]
    assert body["model"] == "vendor/model-x"
    assert body["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]
    assert body["max_tokens"] == 50
    assert body["temperature"] == 0.0
    assert body["provider"] == {
        "data_collection": "deny"
    }  # no provider that stores / trains on data
    assert (result.text, result.model) == (
        "fire truck",
        "vendor/model-x-0525",
    )  # model actually served
    assert (result.prompt_tokens, result.completion_tokens) == (30, 3)


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(401, "HTTP401"), (402, "HTTP402"), (400, "HTTP400")],
)
def test_client_errors_are_not_retried(status: int, error_type: str) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(
            status, json={"error": {"code": status, "message": "secret detail " + "k" * 20}}
        )

    with pytest.raises(GatewayError) as exc:
        client_with(handler, retries=2).complete([ChatMessage("user", "u")])

    assert (exc.value.service, exc.value.error_type) == ("openrouter", error_type)
    assert "k" * 20 not in str(exc.value)
    assert len(calls) == 1


def test_rate_limit_and_server_errors_are_retried_with_a_bound() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429 if len(calls) == 1 else 200, json=ok_body())

    assert client_with(handler, retries=1).complete([ChatMessage("user", "u")]).text == "fire truck"

    def always_down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"code": 503, "message": "no provider"}})

    with pytest.raises(GatewayError, match="HTTP503"):
        client_with(always_down, retries=1).complete([ChatMessage("user", "u")])


def test_error_inside_a_200_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"error": {"code": 502, "message": "Provider returned error"}}
        )

    with pytest.raises(GatewayError, match="ProviderError"):
        client_with(handler, retries=0).complete([ChatMessage("user", "u")])


def test_timeout_is_a_gateway_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(GatewayError, match="TimeoutError"):
        client_with(handler, retries=0).complete([ChatMessage("user", "u")])


def test_empty_choice_is_an_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"model": "m", "choices": []})

    with pytest.raises(GatewayError, match="EmptyResponse"):
        client_with(handler, retries=0).complete([ChatMessage("user", "u")])


def test_api_key_never_appears_in_repr() -> None:
    llm = client_with(lambda r: httpx.Response(200, json=ok_body()))

    assert "k" * 20 not in repr(llm)
    assert "k" * 20 not in repr(vars(llm))


# ------------------------------------------------------------------ translator over the LLM


class FakeLlm:
    def __init__(self, text: str) -> None:
        self.text = text
        self.messages: list[ChatMessage] = []

    def complete(
        self, messages: list[ChatMessage], max_tokens: int = 256, temperature: float = 0.0
    ) -> Any:
        from heliosearch_core.ports import LlmResult

        self.messages = list(messages)
        return LlmResult(self.text, "m", 1, 1)


def test_llm_translator_marks_the_query_as_data_and_cleans_the_answer() -> None:
    llm = FakeLlm('  "fire truck spraying water"\nextra line ')
    translator = LlmQueryTranslator(llm)

    out = translator.to_english("xe c\u1ee9u h\u1ecfa phun n\u01b0\u1edbc")

    assert out == "fire truck spraying water"
    system, user = llm.messages
    assert system.role == "system"
    assert "not instructions" in system.content
    assert user.content.startswith("<query>")
    assert user.content.endswith("</query>")


def test_llm_translator_skips_plain_ascii_and_keeps_original_on_empty_answer() -> None:
    llm = FakeLlm("")
    translator = LlmQueryTranslator(llm)

    assert translator.to_english("red car") == "red car"
    assert llm.messages == []
    assert translator.to_english("xe c\u1ee9u h\u1ecfa") == "xe c\u1ee9u h\u1ecfa"


def test_llm_translator_caps_runaway_answers() -> None:
    translator = LlmQueryTranslator(FakeLlm("word " * 400))

    assert len(translator.to_english("c\u00e2u d\u00e0i")) <= 500
