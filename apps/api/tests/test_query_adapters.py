"""P2a.6: outbound calls with timeout + bounded retry; translator and WordNet expansion."""

from __future__ import annotations

import time

import pytest
from pydantic import SecretStr

from heliosearch_api.bootstrap.container import build_translator
from heliosearch_api.infrastructure.config import Settings
from heliosearch_api.infrastructure.guard import call_with_timeout
from heliosearch_api.infrastructure.query import (
    LlmQueryTranslator,
    NoTranslation,
    UnavailableTranslation,
    WordNetQueryRewriter,
)
from heliosearch_core.domain.errors import GatewayError

VI = "xe c\u1ee9u h\u1ecfa"  # Vietnamese with diacritics


# ------------------------------------------------------------------ guard


def test_guard_returns_value() -> None:
    assert call_with_timeout("svc", lambda: 42, timeout_s=1.0) == 42


def test_guard_timeout_becomes_gateway_error_without_retry() -> None:
    calls = []

    def slow() -> int:
        calls.append(1)
        time.sleep(0.5)
        return 1

    with pytest.raises(GatewayError) as exc:
        call_with_timeout("translator", slow, timeout_s=0.05, retries=2)

    assert (exc.value.service, exc.value.error_type) == ("translator", "TimeoutError")
    assert len(calls) == 1  # a timeout is not retried: latency stays bounded


def test_guard_retries_other_errors_then_gives_up() -> None:
    attempts = []

    def flaky() -> str:
        attempts.append(1)
        if len(attempts) < 2:
            raise ConnectionError("reset")
        return "ok"

    assert call_with_timeout("svc", flaky, timeout_s=1.0, retries=1) == "ok"

    def broken() -> str:
        raise ConnectionError("down with https://user:" + "x" * 12 + "@host")  # built at run time

    with pytest.raises(GatewayError) as exc:
        call_with_timeout("svc", broken, timeout_s=1.0, retries=1)
    assert exc.value.error_type == "ConnectionError"
    assert "x" * 12 not in str(exc.value)  # SDK text never reaches the message


# ------------------------------------------------------------------ translator choice (ADR-009)


def test_translation_off_keeps_the_text() -> None:
    assert NoTranslation().to_english(VI) == VI


def test_translation_wanted_but_not_configured_is_visible() -> None:
    t = UnavailableTranslation("NotConfigured")

    assert t.to_english("red car") == "red car"  # nothing to translate
    with pytest.raises(GatewayError) as exc:
        t.to_english(VI)
    assert (exc.value.service, exc.value.error_type) == ("translator", "NotConfigured")


def test_container_picks_the_translator_from_settings() -> None:
    base = {"_env_file": None}
    assert isinstance(build_translator(Settings(**base, query_translation="none")), NoTranslation)
    assert isinstance(build_translator(Settings(**base)), UnavailableTranslation)  # no key / model
    configured = Settings(**base, openrouter_api_key=SecretStr("k" * 20), llm_model="vendor/m")
    assert isinstance(build_translator(configured), LlmQueryTranslator)


# ------------------------------------------------------------------ WordNet expansion


SYNONYMS = {"fire": ["fire", "firing", "flame"], "truck": ["motortruck", "truck"], "on": []}


def test_expansion_follows_the_legacy_template() -> None:
    r = WordNetQueryRewriter(synonyms=lambda w: SYNONYMS.get(w, []))

    assert r.refine("fire truck on") == (
        "Find images related to 'fire truck on'. "
        "Scene may include: fire firing truck motortruck on."
    )


def test_expansion_uses_at_most_five_words_and_dedupes() -> None:
    r = WordNetQueryRewriter(synonyms=lambda w: [w + "x"])

    out = r.refine("a b a c d e f")

    assert out.endswith("Scene may include: a ax b bx c cx d dx.")


@pytest.mark.skipif(not WordNetQueryRewriter.data_available(), reason="nltk WordNet data not found")
def test_real_wordnet_gives_a_synonym() -> None:
    out = WordNetQueryRewriter.from_nltk().refine("car")

    assert out.startswith("Find images related to 'car'. Scene may include: car ")
