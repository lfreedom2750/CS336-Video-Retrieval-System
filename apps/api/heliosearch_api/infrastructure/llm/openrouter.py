"""LlmClient adapter for OpenRouter (ADR-009: every AI-model API call goes through OpenRouter).

POST {base_url}/chat/completions, OpenAI-compatible. Each request asks OpenRouter to route only to
providers that do not store or train on the data (`provider.data_collection = "deny"`). The model
id is pinned by configuration (HELIO_LLM_MODEL); the model that actually served the request is
returned and logged (spec 6.6). Timeout per call (HELIO_BRANCH_TIMEOUT_S); 408 / 429 / 5xx and
transport errors are retried a bounded number of times, other 4xx are not. Every failure becomes
GatewayError("openrouter", <type>): response bodies, URLs and the key never reach messages or logs.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from pydantic import SecretStr

from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.ports import ChatMessage, LlmResult

SERVICE = "openrouter"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
RETRYABLE = {408, 429, 500, 502, 503, 504, 524, 529}
log = logging.getLogger(__name__)


class OpenRouterLlmClient:
    def __init__(
        self,
        api_key: SecretStr,
        model: str,
        timeout_s: float,
        retries: int = 1,
        base_url: str = DEFAULT_BASE_URL,
        http: httpx.Client | None = None,
    ) -> None:
        if not model:
            raise ValueError("an OpenRouter model id is required (HELIO_LLM_MODEL)")
        self._key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.retries = retries
        self._http = http or httpx.Client(base_url=base_url, timeout=timeout_s)

    def __repr__(self) -> str:
        return f"OpenRouterLlmClient(model={self.model!r})"

    def _post(self, body: dict[str, Any]) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self._key.get_secret_value()}",
            "X-OpenRouter-Title": "HELIOSEARCH",
        }
        return self._http.post(
            "/chat/completions", json=body, headers=headers, timeout=self.timeout_s
        )

    def complete(
        self, messages: list[ChatMessage], max_tokens: int = 256, temperature: float = 0.0
    ) -> LlmResult:
        body = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "provider": {"data_collection": "deny"},
        }
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self._post(body)
            except httpx.TimeoutException:
                error = "TimeoutError"
            except httpx.TransportError as exc:
                error = type(exc).__name__
            else:
                if response.status_code == 200:
                    return self._parse(response)
                error = f"HTTP{response.status_code}"
                if response.status_code not in RETRYABLE:
                    log.warning("llm.error", extra={"service": SERVICE, "error_type": error})
                    raise GatewayError(SERVICE, error)
            log.warning(
                "llm.error", extra={"service": SERVICE, "error_type": error, "attempt": attempt}
            )
            if attempt > self.retries:
                raise GatewayError(SERVICE, error)

    def _parse(self, response: httpx.Response) -> LlmResult:
        try:
            data = response.json()
        except ValueError:
            raise GatewayError(SERVICE, "InvalidJSON") from None
        if not isinstance(data, dict):
            raise GatewayError(SERVICE, "InvalidJSON")
        if data.get("error"):  # OpenRouter can report a provider error inside a 200
            raise GatewayError(SERVICE, "ProviderError")
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise GatewayError(SERVICE, "EmptyResponse")
        if choices[0].get("error"):
            raise GatewayError(SERVICE, "ProviderError")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str):
            raise GatewayError(SERVICE, "EmptyResponse")
        usage = data.get("usage") or {}
        result = LlmResult(
            text=content,
            model=str(data.get("model") or self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        log.info(
            "llm.done",
            extra={"service": SERVICE, "model": result.model,
                   "prompt_tokens": result.prompt_tokens,
                   "completion_tokens": result.completion_tokens},
        )  # fmt: skip
        return result
