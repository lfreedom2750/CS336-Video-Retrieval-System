"""Code, comments, tests and config are written in English (AGENTS.md).

Prose documents (docs/, *.md) stay in Vietnamese. Legacy demo code (backend/, fe/) is
replaced in G2a (P2a.8, P2a.9) and is not translated. A line that must carry Vietnamese
as test data ends with the pragma `allow-vietnamese`.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# Latin letters with diacritics: Latin-1 Supplement, Latin Extended-A/B and
# Latin Extended Additional (where most Vietnamese letters with tone marks live).
NON_ENGLISH = re.compile("[\u00c0-\u024f\u1e00-\u1eff]")
PRAGMA = "allow-vietnamese"

EXCLUDED = re.compile(
    r"^(backend|fe|docs)/"
    r"|\.md$"
    r"|\.(csv|jsonl|pdf|docx|lock)$"
    r"|^(index\.html|script\.js|style\.css|requirements\.txt)$"
)


def _tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    return [p for p in result.stdout.split("\0") if p]


def _violations(text: str) -> list[int]:
    return [
        number
        for number, line in enumerate(text.splitlines(), start=1)
        if NON_ENGLISH.search(line) and PRAGMA not in line
    ]


@pytest.mark.parametrize(
    "line",
    [
        "# Ki\u1ec3m tra quy\u1ec1n",
        'raise ValueError("kh\u00f4ng h\u1ee3p l\u1ec7")',
        "HELIO_X=1  # \u0111\u01b0\u1eddng d\u1eabn",
    ],
)
def test_detects_vietnamese(line: str) -> None:
    assert _violations(line) == [1]


@pytest.mark.parametrize(
    "line",
    [
        "# Check permissions",
        'query = "tin t\u1ee9c"  # allow-vietnamese',
        'escaped = "\\u0111"',
    ],
)
def test_allows_english_pragma_and_escapes(line: str) -> None:
    assert _violations(line) == []


def test_code_and_config_are_english_only() -> None:
    findings: list[str] = []
    for rel in _tracked_files():
        if EXCLUDED.search(rel):
            continue
        path = REPO / rel
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # binary file
        findings.extend(f"{rel}:{n}" for n in _violations(text))
    assert findings == [], "Non-English text in code/config:\n" + "\n".join(findings)
