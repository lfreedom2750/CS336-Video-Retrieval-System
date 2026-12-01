"""P1.4: Vietnamese full-text spike on Zilliz (spec 3.4, D6, ADR-002 condition 2).

Question: which analyzer makes BM25 on Zilliz work for Vietnamese news text, including queries typed
without diacritics and the letter d-stroke? Configurations compared (CONFIGS):
    standard       standard tokenizer + lowercase
    standard_fold  standard tokenizer + lowercase + asciifolding
    icu            ICU tokenizer + lowercase
    icu_fold       ICU tokenizer + lowercase + asciifolding
    code_fold      diacritics stripped in code (text and query) + standard tokenizer + lowercase

Phase A (no data written): `run_analyzer` on probe strings; records tokens and whether d-stroke
folds.
Phase B (ranking): for each configuration a temporary collection named TEMP_PREFIX + config + random
suffix is created with a BM25 function, the hand-labelled corpus is inserted, every query is
searched, and the collection is dropped in a `finally` block. Only collections this run created can
be dropped.
Phase B needs a Zilliz user that may create collections and --allow-temp-collections.

Run:
    uv run --env-file .env python infra/spikes/p1_4_zilliz_vi.py --allow-temp-collections \\
        --out-json docs/data/spike_p1_4.json --out-md docs/data/spike_p1_4.md
    uv run python infra/spikes/p1_4_zilliz_vi.py --local --out-json ... --out-md ...   # offline

Without HELIO_ZILLIZ_URI / HELIO_ZILLIZ_TOKEN (and without --local) the run prints SKIP and exits 0.
The local backend is a plain-Python BM25 (k1 = 1.2, b = 0.75) with a regex tokenizer; it cannot tell
the standard and ICU tokenizers apart and is only a reference for the Zilliz numbers.
Exit code: 0 done or skipped, 2 bad input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
import uuid
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DATA = Path(__file__).resolve().parent / "data"
TEMP_PREFIX = "helio_spike_p14_"
LIMIT = 10
FOLD_PROBE = "\u0110\u00e0 N\u1eb5ng"  # "Da Nang" with diacritics; must fold to ["da", "nang"]
PROBES = [
    FOLD_PROBE,
    "\u0110\u1ed2NG B\u1eb0NG S\u00d4NG C\u1eecU LONG",
    "TP.HCM: K\u1eb8T XE",
    "76,5 TRI\u1ec6U \u0110\u1ed2NG/L\u01af\u1ee2NG",
    "\u0110\u1eafk L\u1eafk",
    "l\u0169 qu\u00e9t",
]


class SpikeInputError(ValueError):
    """Corpus or query file is malformed."""


@dataclass(frozen=True)
class Config:
    params: dict[str, Any]
    code_fold: bool


CONFIGS: dict[str, Config] = {
    "standard": Config({"tokenizer": "standard", "filter": ["lowercase"]}, False),
    "standard_fold": Config(
        {"tokenizer": "standard", "filter": ["lowercase", "asciifolding"]}, False
    ),
    "icu": Config({"tokenizer": "icu", "filter": ["lowercase"]}, False),
    "icu_fold": Config({"tokenizer": "icu", "filter": ["lowercase", "asciifolding"]}, False),
    "code_fold": Config({"tokenizer": "standard", "filter": ["lowercase"]}, True),
}


@dataclass(frozen=True)
class Doc:
    doc_id: str
    source: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str
    query_type: str
    relevant: tuple[str, ...]


# ------------------------------------------------------------------ text helpers


def strip_diacritics(text: str) -> str:
    """Remove Vietnamese tone and vowel marks; map d-stroke to d (NFD does not decompose it)."""
    text = text.replace("\u0111", "d").replace("\u0110", "D")
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize(
        "NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SpikeInputError(f"{path}:{n}: invalid JSON") from exc
    return rows


def load_corpus(path: Path) -> list[Doc]:
    docs = [Doc(str(r["id"]), str(r["source"]), str(r["text"])) for r in _read_jsonl(path)]
    if len({d.doc_id for d in docs}) != len(docs):
        raise SpikeInputError(f"{path}: duplicate document id")
    return docs


def load_queries(path: Path, docs: Sequence[Doc]) -> list[Query]:
    known = {d.doc_id for d in docs}
    queries: list[Query] = []
    seen: set[str] = set()
    for row in _read_jsonl(path):
        q = Query(str(row["id"]), str(row["query"]), str(row["type"]), tuple(row["relevant"]))
        if q.query_id in seen:
            raise SpikeInputError(f"{path}: duplicate query id {q.query_id}")
        seen.add(q.query_id)
        unknown = [r for r in q.relevant if r not in known]
        if unknown or not q.relevant:
            raise SpikeInputError(f"{path}: query {q.query_id} has unknown relevant ids {unknown}")
        queries.append(q)
    return queries


# ------------------------------------------------------------------ metrics


def _metrics(ranks: Sequence[int | None]) -> dict[str, float]:
    n = len(ranks)
    return {
        "queries": n,
        "hit@1": round(sum(1 for r in ranks if r == 1) / n, 3),
        "hit@5": round(sum(1 for r in ranks if r is not None and r <= 5) / n, 3),
        "mrr": round(sum(1 / r for r in ranks if r is not None) / n, 3),
    }


def score(queries: Sequence[Query], rankings: dict[str, list[str]]) -> dict[str, Any]:
    ranks: dict[str, int | None] = {}
    for q in queries:
        found = [
            i
            for i, doc in enumerate(rankings.get(q.query_id, [])[:LIMIT], start=1)
            if doc in q.relevant
        ]
        ranks[q.query_id] = found[0] if found else None
    by_type: dict[str, list[int | None]] = defaultdict(list)
    for q in queries:
        by_type[q.query_type].append(ranks[q.query_id])
    return {
        "overall": _metrics(list(ranks.values())),
        "by_type": {t: _metrics(r) for t, r in sorted(by_type.items())},
        "misses": [qid for qid, r in ranks.items() if r is None],
    }


# ------------------------------------------------------------------ backends


class Backend(Protocol):
    name: str

    def analyze(self, texts: list[str], params: dict[str, Any]) -> list[list[str]]: ...

    def build_index(self, config: str, params: dict[str, Any], docs: Sequence[Doc]) -> str: ...

    def search(self, handle: str, query: str, limit: int) -> list[str]: ...

    def drop(self, handle: str) -> None: ...


class LocalBm25Backend:
    """Offline reference: regex tokenizer + lowercase (+ folding) + BM25 (k1 = 1.2, b = 0.75)."""

    name = "local"

    def __init__(self) -> None:
        self._indexes: dict[str, tuple[dict[str, Any], list[tuple[str, Counter[str]]]]] = {}

    def analyze(self, texts: list[str], params: dict[str, Any]) -> list[list[str]]:
        fold = "asciifolding" in params.get("filter", [])
        out = []
        for text in texts:
            tokens = re.findall(r"\w+", text.lower())
            out.append([strip_diacritics(t) for t in tokens] if fold else tokens)
        return out

    def build_index(self, config: str, params: dict[str, Any], docs: Sequence[Doc]) -> str:
        tokenized = [
            (d.doc_id, Counter(t))
            for d, t in zip(docs, self.analyze([d.text for d in docs], params), strict=True)
        ]
        self._indexes[config] = (params, tokenized)
        return config

    def search(self, handle: str, query: str, limit: int) -> list[str]:
        params, docs = self._indexes[handle]
        terms = self.analyze([query], params)[0]
        n = len(docs)
        avg_len = sum(sum(c.values()) for _, c in docs) / n
        df = Counter(t for _, c in docs for t in c)
        scores: dict[str, float] = {}
        for doc_id, counts in docs:
            length = sum(counts.values())
            s = 0.0
            for t in terms:
                tf = counts.get(t, 0)
                if tf:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / avg_len))
            if s > 0:
                scores[doc_id] = s
        return [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))][:limit]

    def drop(self, handle: str) -> None:
        self._indexes.pop(handle, None)


class ZillizBackend:
    """Zilliz Cloud through a MilvusClient; temporary collections only, dropped by the caller."""

    name = "zilliz"

    def __init__(self, client: Any, timeout_s: float) -> None:
        self.client = client
        self.timeout_s = timeout_s
        self._created: set[str] = set()

    def analyze(self, texts: list[str], params: dict[str, Any]) -> list[list[str]]:
        results = self.client.run_analyzer(texts, analyzer_params=params, timeout=self.timeout_s)
        return [list(getattr(r, "tokens", r)) for r in results]

    def build_index(self, config: str, params: dict[str, Any], docs: Sequence[Doc]) -> str:
        from pymilvus import DataType, Function, FunctionType, MilvusClient

        name = f"{TEMP_PREFIX}{config}_{uuid.uuid4().hex[:6]}"
        schema = MilvusClient.create_schema(auto_id=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field(
            "text", DataType.VARCHAR, max_length=4000, enable_analyzer=True, analyzer_params=params
        )
        schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(
            Function(name="bm25", function_type=FunctionType.BM25,
                     input_field_names=["text"], output_field_names=["sparse"])
        )  # fmt: skip
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25"
        )
        self.client.create_collection(
            collection_name=name, schema=schema, index_params=index_params,
            consistency_level="Strong", timeout=self.timeout_s,
        )  # fmt: skip
        self._created.add(name)
        self.client.insert(
            name, data=[{"id": d.doc_id, "text": d.text} for d in docs], timeout=self.timeout_s
        )
        return name

    def search(self, handle: str, query: str, limit: int) -> list[str]:
        result = self.client.search(
            handle, data=[query], anns_field="sparse", limit=limit,
            search_params={"metric_type": "BM25"}, output_fields=["id"], timeout=self.timeout_s,
        )  # fmt: skip
        return [str(hit.get("id") or hit["entity"]["id"]) for hit in result[0]]

    def drop(self, handle: str) -> None:
        if handle not in self._created:
            raise ValueError(f"refusing to drop {handle!r}: not created by this run")
        self.client.drop_collection(handle, timeout=self.timeout_s)
        self._created.discard(handle)


# ------------------------------------------------------------------ spike


def _prepare(text: str, config: Config) -> str:
    return strip_diacritics(text) if config.code_fold else text


def run_spike(
    backend: Backend, docs: Sequence[Doc], queries: Sequence[Query], ranking: bool
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "backend": backend.name,
        "configs": {k: v.params | {"code_fold": v.code_fold} for k, v in CONFIGS.items()},
    }
    probes: dict[str, dict[str, list[str]]] = {}
    fold_checks: dict[str, bool] = {}
    for name, config in CONFIGS.items():
        tokens = backend.analyze([_prepare(p, config) for p in PROBES], config.params)
        probes[name] = dict(zip(PROBES, tokens, strict=True))
        fold_checks[name] = probes[name][FOLD_PROBE] == ["da", "nang"]
    report["probes"] = probes
    report["fold_checks"] = fold_checks

    if not ranking:
        report["ranking"] = "skipped (pass --allow-temp-collections)"
        return report
    results: dict[str, Any] = {}
    for name, config in CONFIGS.items():
        prepared = [Doc(d.doc_id, d.source, _prepare(d.text, config)) for d in docs]
        handle = backend.build_index(name, config.params, prepared)
        try:
            rankings = {
                q.query_id: backend.search(handle, _prepare(q.text, config), LIMIT) for q in queries
            }
        finally:
            backend.drop(handle)
        results[name] = score(queries, rankings)
    report["ranking"] = results
    return report


def render_markdown(report: dict[str, Any]) -> str:
    out = [f"# P1.4 Vietnamese analyzer spike ({report['backend']})", ""]
    if "inputs" in report:
        out += [f"- `{i['path']}` sha256 `{i['sha256']}`" for i in report["inputs"]] + [""]
    out += [
        "## d-stroke folding (`" + FOLD_PROBE + "` -> `da nang`)",
        "",
        "| Config | Folds | Tokens |",
        "|---|---|---|",
    ]
    for name, ok in report["fold_checks"].items():
        out.append(
            f"| {name} | {'yes' if ok else 'no'} | {' '.join(report['probes'][name][FOLD_PROBE])} |"
        )
    out += ["", "## Probe tokens", ""]
    for name, probes in report["probes"].items():
        out.append(f"- **{name}**: " + " / ".join(" ".join(t) for t in probes.values()))
    ranking = report["ranking"]
    out += ["", "## BM25 ranking", ""]
    if isinstance(ranking, str):
        out.append(ranking)
    else:
        types = sorted({t for r in ranking.values() for t in r["by_type"]})
        out += [
            "| Config | hit@1 | hit@5 | MRR | " + " | ".join(f"{t} hit@5" for t in types) + " |",
            "|---|---|---|---|" + "---|" * len(types),
        ]
        for name, r in ranking.items():
            o = r["overall"]
            cells = [str(r["by_type"].get(t, {}).get("hit@5", "-")) for t in types]
            out.append(
                f"| {name} | {o['hit@1']} | {o['hit@5']} | {o['mrr']} | " + " | ".join(cells) + " |"
            )
        out += ["", "Misses (no relevant document in the top 10):", ""]
        out += [f"- {name}: {', '.join(r['misses']) or '(none)'}" for name, r in ranking.items()]
    out.append("")
    return "\n".join(out)


# ------------------------------------------------------------------ CLI


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--corpus", type=Path, default=DATA / "p1_4_corpus.jsonl")
    parser.add_argument("--queries", type=Path, default=DATA / "p1_4_queries.jsonl")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    parser.add_argument("--local", action="store_true", help="offline reference backend, no Zilliz")
    parser.add_argument("--allow-temp-collections", action="store_true",
                        help="phase B: temporary collections on Zilliz")  # fmt: skip
    parser.add_argument(
        "--timeout", type=float, default=float(os.environ.get("HELIO_BRANCH_TIMEOUT_S", "30"))
    )
    args = parser.parse_args(argv)

    try:
        docs = load_corpus(args.corpus)
        queries = load_queries(args.queries, docs)
    except (SpikeInputError, OSError, KeyError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    backend: Backend
    if args.local:
        backend, ranking = LocalBm25Backend(), True
    else:
        uri, token = os.environ.get("HELIO_ZILLIZ_URI"), os.environ.get("HELIO_ZILLIZ_TOKEN")
        if not uri or not token:
            print(
                "SKIP: HELIO_ZILLIZ_URI / HELIO_ZILLIZ_TOKEN not set (--local: offline reference)",
                file=sys.stderr,
            )
            return 0
        from pymilvus import MilvusClient

        backend = ZillizBackend(
            MilvusClient(uri=uri, token=token, timeout=args.timeout), args.timeout
        )
        ranking = args.allow_temp_collections

    report = {
        "inputs": [
            {"path": p.as_posix(), "sha256": _sha256(p)} for p in (args.corpus, args.queries)
        ]
    }
    report |= run_spike(backend, docs, queries, ranking)
    for out in (args.out_json, args.out_md):
        out.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    args.out_md.write_text(render_markdown(report), encoding="utf-8", newline="\n")
    print(f"{report['backend']}: wrote {args.out_json} and {args.out_md}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
