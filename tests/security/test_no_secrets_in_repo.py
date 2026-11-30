"""P0.2: no secrets in tracked files; `.env` and generated files are not tracked.

On a finding the test reports only `file:line` and the pattern name, **never** the value
(CI logs are public).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# Real secret shapes. The `.env.example` template uses `changeme`, which matches none of them.
SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "gemini_api_key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "credentials_in_url": re.compile(r"[a-z+]+://[^/\s:@\"']+:[^@\s\"'/]+@"),
    "hardcoded_secret_constant": re.compile(
        r"^\s*[A-Z_]*(API_KEY|TOKEN|SECRET|PASSWORD|SESSION_ID|EVALUATION_ID)\s*=\s*"
        r"[rbuRBU]?[\"'][^\"']{8,}[\"']",
        re.MULTILINE,
    ),
    "secret_default_in_getenv": re.compile(
        r"getenv\(\s*[\"'][A-Z_]*(URI|URL|KEY|TOKEN|SECRET|PASSWORD)[\"']\s*,\s*[\"'][^\"']{8,}"
    ),
}

MUST_NOT_BE_TRACKED: dict[str, re.Pattern[str]] = {
    ".env": re.compile(r"(^|/)\.env(\.(?!example$)[^/]+)?$"),
    "__pycache__": re.compile(r"(^|/)__pycache__/"),
    "*.pyc": re.compile(r"\.py[cod]$"),
    "nltk_data/": re.compile(r"^nltk_data/"),
    "fe/fe.zip": re.compile(r"^fe/fe\.zip$"),
}


def _git(*args: str) -> str:
    result = subprocess.run(  # noqa: S603 - fixed command, no external input
        ["git", *args],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout


def _tracked_files() -> list[str]:
    return [p for p in _git("ls-files", "-z").split("\0") if p]


def _scan_text(text: str) -> list[tuple[int, str]]:
    """Return (line number, pattern name) for every match; never the value."""
    hits: list[tuple[int, str]] = []
    for name, pattern in SECRET_PATTERNS.items():
        for match in pattern.finditer(text):
            hits.append((text.count("\n", 0, match.start()) + 1, name))
    return hits


@pytest.mark.parametrize(
    ("sample", "expected"),
    [
        # Fake values from "x" * n: low entropy, so gitleaks (generic-api-key) ignores them.
        ('API_KEY = "' + "x" * 16 + '"', "hardcoded_secret_constant"),
        ('MILVUS_TOKEN = "' + "x" * 16 + '"', "hardcoded_secret_constant"),
        ('SESSION_ID = "' + "x" * 12 + '"', "hardcoded_secret_constant"),
        # Strings are concatenated so this test file itself does not match when scanned.
        ('uri = "mongodb+srv://user:' + 'pa55@cluster0.example.net"', "credentials_in_url"),
        ('os.getenv("MONGO_URI", ' + '"mongodb://localhost:27017")', "secret_default_in_getenv"),
        ("key = 'AIza" + "x" * 35 + "'", "gemini_api_key"),
    ],
)
def test_scanner_detects_known_secret_shapes(sample: str, expected: str) -> None:
    assert expected in {name for _, name in _scan_text(sample)}


@pytest.mark.parametrize(
    "sample",
    [
        'API_KEY = os.environ["HELIO_GEMINI_API_KEY"]',
        'TOKENIZER_PATH = r"C:/models/beit3.spm"',
        "HELIO_ZILLIZ_TOKEN=changeme",
        "HELIO_MONGO_URI=mongodb+srv://changeme",
        "tokens = [tokenizer.bos_token_id] + token_ids",
    ],
)
def test_scanner_ignores_env_reads_and_placeholders(sample: str) -> None:
    assert _scan_text(sample) == []


def test_no_tracked_file_contains_a_secret() -> None:
    findings: list[str] = []
    for rel in _tracked_files():
        path = REPO / rel
        if not path.is_file():
            continue
        # latin-1 decodes any byte => binary files such as .pyc are scanned too.
        text = path.read_bytes().decode("latin-1")
        findings.extend(f"{rel}:{line} [{name}]" for line, name in _scan_text(text))
    assert findings == [], "Secrets in tracked files:\n" + "\n".join(findings)


def test_generated_and_secret_files_are_not_tracked() -> None:
    tracked = _tracked_files()
    offenders = [
        f"{rel} ({label})"
        for rel in tracked
        for label, pattern in MUST_NOT_BE_TRACKED.items()
        if pattern.search(rel)
    ]
    assert offenders == []


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "backend/__pycache__/main.cpython-311.pyc",
        "x.pyc",
        "nltk_data/corpora/wordnet.zip",
        "fe/fe.zip",
    ],
)
def test_gitignore_covers(path: str) -> None:
    assert _git("check-ignore", "--no-index", path).strip() == path


def test_env_example_is_not_ignored() -> None:
    assert _git("check-ignore", "--no-index", ".env.example").strip() == ""


def test_every_helio_variable_used_by_legacy_code_is_documented() -> None:
    documented = set(
        re.findall(r"^(HELIO_[A-Z0-9_]+)=", (REPO / ".env.example").read_text("utf-8"), re.M)
    )
    used: set[str] = set()
    for path in (REPO / "backend").rglob("*.py"):
        used |= set(re.findall(r"HELIO_[A-Z0-9_]+", path.read_text("utf-8")))
    assert used, "legacy code must read its configuration from HELIO_* variables"
    assert used - documented == set()
