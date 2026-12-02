"""WordNetQueryRewriter (QueryRewriter; P2a.6): the legacy "expanded prompt".

The first five words plus their first WordNet synonym, inside
"Find images related to '<query>'. Scene may include: <words>."
The legacy code took synonyms from a set (random order); here they are sorted (deterministic).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

EXPANSION_WORDS = 5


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
