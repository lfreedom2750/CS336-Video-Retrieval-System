"""P0.11: check that the serving path's READ-ONLY user is denied writes / deletes.

Run (reads variables from .env, never prints secret values):
    uv run --env-file .env python scripts/checks/db_permissions.py

Each target (Zilliz, MongoDB) is skipped (SKIP) when its environment variables are missing.
Passes when: reads are ALLOWED, insert and delete are DENIED for lack of permission.

Data safety:
- delete only uses a filter matching the marker key `PROBE_MARKER` (never matches real data);
- MongoDB inserts go to a dedicated probe collection `MONGO_PROBE_COLLECTION`;
- Zilliz inserts use one marker row built from the schema.
If the user can write after all (ALLOWED = misconfigured), the probe row is deleted at once.
Exit code: 0 when every target passes or is skipped; 1 when any result is unexpected.
"""

from __future__ import annotations

import enum
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

PROBE_MARKER = "__helio_permission_probe__"
PROBE_INT = -987_654_321
MONGO_PROBE_COLLECTION = "_helio_permission_probe"

ZILLIZ_ENV = ("HELIO_ZILLIZ_URI", "HELIO_ZILLIZ_TOKEN")
MONGO_ENV = ("HELIO_MONGO_URI",)
REQUIRED_ENV = ZILLIZ_ENV + MONGO_ENV
ENV_VARS = (
    *ZILLIZ_ENV,
    "HELIO_ZILLIZ_COLLECTION",
    *MONGO_ENV,
    "HELIO_MONGO_DB",
    "HELIO_MONGO_OBJECTS_COLLECTION",
    "HELIO_BRANCH_TIMEOUT_S",
)

_MILVUS_DENIED = re.compile(r"permi(t|ssion)|privilege|denied|unauthori", re.IGNORECASE)
_MONGO_DENIED = re.compile(r"not (authorized|allowed)|unauthori", re.IGNORECASE)
_MONGO_DENIED_CODES = {13, 8000}  # Unauthorized; Atlas "user is not allowed to do action"


class Outcome(enum.Enum):
    ALLOWED = "ALLOWED"
    DENIED = "DENIED"
    FAILED = "FAILED"  # other error (network, schema, ...): says nothing about permissions


EXPECTED = {"read": Outcome.ALLOWED, "insert": Outcome.DENIED, "delete": Outcome.DENIED}


@dataclass(frozen=True)
class ProbeResult:
    target: str
    operation: str
    outcome: Outcome
    detail: str


class UnsupportedFieldError(ValueError):
    pass


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:200]}"


# ---------------------------------------------------------------- MongoDB


def _mongo_outcome(exc: Exception) -> Outcome:
    from pymongo.errors import OperationFailure

    if isinstance(exc, OperationFailure) and (
        exc.code in _MONGO_DENIED_CODES or _MONGO_DENIED.search(str(exc))
    ):
        return Outcome.DENIED
    return Outcome.FAILED


def probe_mongo(db: Any, collection: str) -> list[ProbeResult]:
    results: list[ProbeResult] = []

    try:
        db[collection].find_one({}, {"_id": 1})
        results.append(ProbeResult("mongo", "read", Outcome.ALLOWED, ""))
    except Exception as exc:  # noqa: BLE001 - classified and reported, never swallowed
        results.append(ProbeResult("mongo", "read", _mongo_outcome(exc), _describe(exc)))

    try:
        inserted = db[MONGO_PROBE_COLLECTION].insert_one({"_id": PROBE_MARKER, "probe": True})
        db[MONGO_PROBE_COLLECTION].delete_one({"_id": inserted.inserted_id})
        results.append(
            ProbeResult("mongo", "insert", Outcome.ALLOWED, "write allowed; probe document deleted")
        )
    except Exception as exc:  # noqa: BLE001
        results.append(ProbeResult("mongo", "insert", _mongo_outcome(exc), _describe(exc)))

    try:
        db[collection].delete_many({"_id": PROBE_MARKER})
        results.append(ProbeResult("mongo", "delete", Outcome.ALLOWED, "delete allowed"))
    except Exception as exc:  # noqa: BLE001
        results.append(ProbeResult("mongo", "delete", _mongo_outcome(exc), _describe(exc)))

    return results


# ---------------------------------------------------------------- Zilliz / Milvus


def _milvus_outcome(exc: Exception) -> Outcome:
    from pymilvus import MilvusException

    if isinstance(exc, MilvusException) and _MILVUS_DENIED.search(str(exc)):
        return Outcome.DENIED
    return Outcome.FAILED


def _primary(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    for field in schema["fields"]:
        if field.get("is_primary"):
            return dict(field)
    raise UnsupportedFieldError("collection has no primary key")


def _probe_value(field: Mapping[str, Any]) -> Any:
    from pymilvus import DataType

    dtype = field["type"]
    params = field.get("params", {})
    if dtype in (DataType.INT8, DataType.INT16, DataType.INT32, DataType.INT64):
        return PROBE_INT if field.get("is_primary") else -1
    if dtype in (DataType.FLOAT, DataType.DOUBLE):
        return 0.0
    if dtype is DataType.BOOL:
        return False
    if dtype in (DataType.VARCHAR, DataType.STRING):
        return PROBE_MARKER[: int(params.get("max_length", len(PROBE_MARKER)))]
    if dtype is DataType.JSON:
        return {}
    if dtype is DataType.ARRAY:
        return []
    if dtype is DataType.FLOAT_VECTOR:
        return [0.0] * int(params["dim"])
    if dtype is DataType.FLOAT16_VECTOR:
        import numpy as np

        return np.zeros(int(params["dim"]), dtype=np.float16)
    raise UnsupportedFieldError(f"unsupported field {field['name']} of type {dtype}")


def probe_row(schema: Mapping[str, Any]) -> dict[str, Any]:
    """One schema-valid row carrying the marker key.

    Skips an auto_id primary key and function-generated fields (e.g. BM25 sparse).
    """
    row: dict[str, Any] = {}
    for field in schema["fields"]:
        if field.get("is_function_output"):
            continue
        if field.get("is_primary") and (schema.get("auto_id") or field.get("auto_id")):
            continue
        row[field["name"]] = _probe_value(field)
    return row


def _pk_literal(pk: Mapping[str, Any]) -> str:
    from pymilvus import DataType

    if pk["type"] in (DataType.VARCHAR, DataType.STRING):
        return f'"{PROBE_MARKER}"'
    return str(PROBE_INT)


def probe_milvus(client: Any, collection: str) -> list[ProbeResult]:
    try:
        schema = client.describe_collection(collection_name=collection)
        pk = _primary(schema)
        client.query(collection_name=collection, filter="", output_fields=[pk["name"]], limit=1)
    except Exception as exc:  # noqa: BLE001
        outcome = _milvus_outcome(exc)
        return [
            ProbeResult("zilliz", "read", outcome, _describe(exc)),
            ProbeResult("zilliz", "insert", Outcome.FAILED, "skipped: schema not readable"),
            ProbeResult("zilliz", "delete", Outcome.FAILED, "skipped: schema not readable"),
        ]
    results = [ProbeResult("zilliz", "read", Outcome.ALLOWED, "")]

    try:
        res = client.insert(collection_name=collection, data=[probe_row(schema)])
        client.delete(collection_name=collection, ids=list(res["ids"]))
        results.append(
            ProbeResult("zilliz", "insert", Outcome.ALLOWED, "write allowed; probe row deleted")
        )
    except UnsupportedFieldError as exc:
        results.append(ProbeResult("zilliz", "insert", Outcome.FAILED, str(exc)))
    except Exception as exc:  # noqa: BLE001
        results.append(ProbeResult("zilliz", "insert", _milvus_outcome(exc), _describe(exc)))

    try:
        client.delete(collection_name=collection, filter=f"{pk['name']} == {_pk_literal(pk)}")
        results.append(ProbeResult("zilliz", "delete", Outcome.ALLOWED, "delete allowed"))
    except Exception as exc:  # noqa: BLE001
        results.append(ProbeResult("zilliz", "delete", _milvus_outcome(exc), _describe(exc)))

    return results


# ---------------------------------------------------------------- main


def all_as_expected(results: list[ProbeResult]) -> bool:
    return all(r.outcome is EXPECTED[r.operation] for r in results)


def _print(results: list[ProbeResult]) -> None:
    for r in results:
        mark = "OK  " if r.outcome is EXPECTED[r.operation] else "FAIL"
        print(f"{mark} {r.target:7} {r.operation:7} {r.outcome.value:8} {r.detail}")


def main(env: Mapping[str, str] | None = None) -> int:
    # The default Windows console (cp1252) cannot print every character.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    env = os.environ if env is None else env
    timeout = float(env.get("HELIO_BRANCH_TIMEOUT_S", "5"))
    results: list[ProbeResult] = []

    if all(env.get(n) for n in ZILLIZ_ENV):
        from pymilvus import MilvusClient

        client = MilvusClient(
            uri=env["HELIO_ZILLIZ_URI"], token=env["HELIO_ZILLIZ_TOKEN"], timeout=timeout
        )
        try:
            results += probe_milvus(
                client, env.get("HELIO_ZILLIZ_COLLECTION", "video_embeddings_beit3")
            )
        finally:
            client.close()
    else:
        print(f"SKIP zilliz: missing {', '.join(n for n in ZILLIZ_ENV if not env.get(n))}")

    if all(env.get(n) for n in MONGO_ENV):
        from pymongo import MongoClient

        ms = int(timeout * 1000)
        mongo: Any = MongoClient(
            env["HELIO_MONGO_URI"],
            serverSelectionTimeoutMS=ms,
            connectTimeoutMS=ms,
            socketTimeoutMS=ms,
        )
        try:
            db = mongo[env.get("HELIO_MONGO_DB", "obj-detection")]
            results += probe_mongo(
                db, env.get("HELIO_MONGO_OBJECTS_COLLECTION", "object-detection-results")
            )
        finally:
            mongo.close()
    else:
        print(f"SKIP mongo: missing {', '.join(n for n in MONGO_ENV if not env.get(n))}")

    _print(results)
    return 0 if all_as_expected(results) else 1


if __name__ == "__main__":
    sys.exit(main())
