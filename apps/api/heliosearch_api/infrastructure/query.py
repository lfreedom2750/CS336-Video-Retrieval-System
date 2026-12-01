"""Query translation and expansion adapters (P2a.6; legacy rules of backend/milvus).

- GoogleQueryTranslator (QueryTranslator): `deep-translator` GoogleTranslator, auto -> English.
  Text made only of ASCII letters, digits and spaces is not sent (legacy rule). An empty answer
  keeps the original text. The call runs under `call_with_timeout`.
- WordNetQueryRewriter (QueryRewriter): legacy "expanded prompt": the first five words plus their
  first WordNet synonym, inside "Find images related to '<query>'. Scene may include: <words>."
  The legacy code took synonyms from a set (random order); here they are sorted, so the prompt
  is deterministic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

from heliosearch_api.infrastructure.guard import call_with_timeout

PLAIN = re.compile(r"^[a-zA-Z0-9\s]+$")
EXPANSION_WORDS = 5


def _google_translate(text: str) -> str:
    from deep_translator import GoogleTranslator  # type: ignore[import-untyped]

    result: str | None = GoogleTranslator(source="auto", target="en").translate(text)
    return result or ""


class NoTranslation:
    """QueryTranslator that keeps the text (HELIO_TRANSLATE_QUERIES=false, offline runs)."""

    def to_english(self, text: str) -> str:
        return text


class GoogleQueryTranslator:
    def __init__(
        self,
        translate: Callable[[str], str] = _google_translate,
        timeout_s: float = 5.0,
        retries: int = 1,
    ) -> None:
        self._translate = translate
        self.timeout_s = timeout_s
        self.retries = retries

    def to_english(self, text: str) -> str:
        if PLAIN.match(text):
            return text
        translated = call_with_timeout(
            "translator", lambda: self._translate(text), self.timeout_s, self.retries
        )
        return translated.strip() or text


class WordNetQueryRewriter:
    def __init__(self, synonyms: Callable[[str], list[str]]) -> None:
        self._synonyms = synonyms

    @staticmethod
    def _configure(data_dir: str | None) -> None:
        import nltk  # type: ignore[import-untyped]

        for path in filter(None, [data_dir, os.environ.get("HELIO_NLTK_DATA"), "nltk_data"]):
            if Path(path).is_dir() and path not in nltk.data.path:
                nltk.data.path.insert(0, path)

    @classmethod
    def data_available(cls, data_dir: str | None = None) -> bool:
        try:
            cls._configure(data_dir)
            from nltk.corpus import wordnet  # type: ignore[import-untyped]

            wordnet.ensure_loaded()
        except LookupError:
            return False
        return True

    @classmethod
    def from_nltk(cls, data_dir: str | None = None) -> WordNetQueryRewriter:
        """Uses local WordNet data (no download at request time); fails at start if missing."""
        cls._configure(data_dir)
        from nltk.corpus import wordnet

        wordnet.ensure_loaded()

        def synonyms(word: str) -> list[str]:
            names = {lemma.name() for syn in wordnet.synsets(word) for lemma in syn.lemmas()}
            return sorted(names)

        return cls(synonyms)

    def refine(self, text: str) -> str:
        words: list[str] = []
        for word in text.split()[:EXPANSION_WORDS]:
            words.append(word)
            words += [s for s in self._synonyms(word) if s != word][:1]
        expanded = " ".join(dict.fromkeys(words))
        return f"Find images related to '{text}'. Scene may include: {expanded}."
