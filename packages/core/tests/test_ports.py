"""P2a.1: shared ports are structural Protocols; simple fakes satisfy them (spec 5.3)."""

from __future__ import annotations

from heliosearch_core.ports import ChatMessage, LlmClient, LlmResult, TextImageEmbedder, Vector


class FakeEmbedder:
    dimension = 3

    def encode_text(self, text: str) -> Vector:
        return [1.0, 0.0, 0.0]

    def encode_image(self, image: bytes) -> Vector:
        return [0.0, 1.0, 0.0]


class FakeLlm:
    def complete(
        self, messages: list[ChatMessage], max_tokens: int = 256, temperature: float = 0.0
    ) -> LlmResult:
        return LlmResult("ok", "fake", None, None)


def test_fakes_satisfy_ports() -> None:
    assert isinstance(FakeEmbedder(), TextImageEmbedder)
    assert isinstance(FakeLlm(), LlmClient)


def test_incomplete_class_does_not_satisfy_port() -> None:
    class NoEncode:
        dimension = 3

    assert not isinstance(NoEncode(), TextImageEmbedder)
