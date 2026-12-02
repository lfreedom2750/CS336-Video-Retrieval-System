"""P0.11: the script that checks the read-only user is denied insert/delete (spec 10; process 4.2).

Unit tests use fake clients (no network). The `integration` case runs against the real cloud
and skips itself when environment variables are missing.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from pymilvus import DataType, MilvusException
from pymongo.errors import OperationFailure, ServerSelectionTimeoutError

REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "db_permissions", REPO / "scripts" / "checks" / "db_permissions.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["db_permissions"] = module
    spec.loader.exec_module(module)
    return module


dbp = _load()
DENIED, ALLOWED, FAILED = dbp.Outcome.DENIED, dbp.Outcome.ALLOWED, dbp.Outcome.FAILED


# ---------------------------------------------------------------- MongoDB fakes


class FakeInsertResult:
    inserted_id = "probe-id"


class FakeMongoCollection:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.deleted: list[dict[str, Any]] = []
        self.inserted: list[dict[str, Any]] = []

    def find_one(self, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        if self.error:
            raise self.error
        return {"_id": 1}

    def insert_one(self, doc: dict[str, Any]) -> FakeInsertResult:
        if self.error:
            raise self.error
        self.inserted.append(doc)
        return FakeInsertResult()

    def delete_many(self, flt: dict[str, Any]) -> None:
        if self.error:
            raise self.error
        self.deleted.append(flt)

    def delete_one(self, flt: dict[str, Any]) -> None:
        self.deleted.append(flt)


class FakeMongoDb:
    def __init__(self, error: Exception | None = None) -> None:
        self.collections: dict[str, FakeMongoCollection] = {}
        self.error = error

    def __getitem__(self, name: str) -> FakeMongoCollection:
        return self.collections.setdefault(name, FakeMongoCollection(self.error))


ATLAS_DENIED = OperationFailure("user is not allowed to do action [insert] on [db.c]", code=8000)
MONGO_UNAUTHORIZED = OperationFailure("not authorized on db to execute command", code=13)


@pytest.mark.parametrize("error", [MONGO_UNAUTHORIZED, ATLAS_DENIED])
def test_mongo_write_rejected_by_permission_is_denied(error: Exception) -> None:
    results = dbp.probe_mongo(FakeMongoDb(error), "objects")

    by_op = {r.operation: r.outcome for r in results}
    assert by_op["insert"] is DENIED
    assert by_op["delete"] is DENIED


def test_mongo_writable_user_is_reported_and_probe_document_removed() -> None:
    db = FakeMongoDb()

    results = dbp.probe_mongo(db, "objects")

    by_op = {r.operation: r.outcome for r in results}
    assert by_op == {"read": ALLOWED, "insert": ALLOWED, "delete": ALLOWED}
    probe = db[dbp.MONGO_PROBE_COLLECTION]
    assert probe.deleted == [{"_id": "probe-id"}]  # leaves nothing behind
    # deleting on the real collection uses only a filter that matches nothing
    assert db["objects"].deleted == [{"_id": dbp.PROBE_MARKER}]


def test_mongo_connection_error_is_failed_not_denied() -> None:
    results = dbp.probe_mongo(FakeMongoDb(ServerSelectionTimeoutError("timeout")), "objects")

    assert {r.outcome for r in results} == {FAILED}


# ---------------------------------------------------------------- Zilliz fakes

SCHEMA = {
    "auto_id": False,
    "fields": [
        {"name": "id", "type": DataType.VARCHAR, "params": {"max_length": 64}, "is_primary": True},
        {"name": "frame", "type": DataType.INT64, "params": {}},
        {"name": "score", "type": DataType.FLOAT, "params": {}},
        {"name": "meta", "type": DataType.JSON, "params": {}},
        {"name": "objects", "type": DataType.ARRAY, "params": {"max_capacity": 8}},
        {"name": "vec", "type": DataType.FLOAT_VECTOR, "params": {"dim": 4}},
        {
            "name": "sparse",
            "type": DataType.SPARSE_FLOAT_VECTOR,
            "params": {},
            "is_function_output": True,
        },
    ],
}

PERMISSION_DENIED = MilvusException(
    code=1401, message="PrivilegeNotPermitted: user ro is not permitted to Insert"
)


class FakeMilvus:
    def __init__(self, write_error: Exception | None = None, schema: dict[str, Any] = SCHEMA):
        self.write_error = write_error
        self.schema = schema
        self.inserted: list[dict[str, Any]] = []
        self.deleted: list[dict[str, Any]] = []

    def describe_collection(self, collection_name: str, **kw: Any) -> dict[str, Any]:
        return self.schema

    def query(self, collection_name: str, **kw: Any) -> list[dict[str, Any]]:
        return [{"id": "x"}]

    def insert(self, collection_name: str, data: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        if self.write_error:
            raise self.write_error
        self.inserted.extend(data)
        return {"insert_count": len(data), "ids": [row.get("id") for row in data]}

    def delete(self, collection_name: str, **kw: Any) -> dict[str, int]:
        if self.write_error:
            raise self.write_error
        self.deleted.append(kw)
        return {"delete_count": 0}


def test_probe_row_matches_schema_and_skips_function_outputs() -> None:
    row = dbp.probe_row(SCHEMA)

    assert row["id"] == dbp.PROBE_MARKER
    assert row["frame"] == -1
    assert row["vec"] == [0.0, 0.0, 0.0, 0.0]
    assert row["objects"] == []
    assert "sparse" not in row


def test_probe_row_skips_auto_id_primary_key() -> None:
    schema = {
        "auto_id": True,
        "fields": [
            {"name": "pk", "type": DataType.INT64, "params": {}, "is_primary": True},
            {"name": "vec", "type": DataType.FLOAT_VECTOR, "params": {"dim": 2}},
        ],
    }

    assert dbp.probe_row(schema) == {"vec": [0.0, 0.0]}


def test_probe_row_rejects_unknown_field_type() -> None:
    schema = {"fields": [{"name": "g", "type": DataType.GEOMETRY, "params": {}}]}

    with pytest.raises(dbp.UnsupportedFieldError):
        dbp.probe_row(schema)


def test_milvus_permission_error_is_denied() -> None:
    results = dbp.probe_milvus(FakeMilvus(PERMISSION_DENIED), "kf")

    assert {r.operation: r.outcome for r in results} == {
        "read": ALLOWED,
        "insert": DENIED,
        "delete": DENIED,
    }


def test_milvus_writable_user_is_reported_and_probe_row_removed() -> None:
    client = FakeMilvus()

    results = dbp.probe_milvus(client, "kf")

    assert {r.operation: r.outcome for r in results}["insert"] is ALLOWED
    assert {"ids": [dbp.PROBE_MARKER]} in client.deleted  # the probe row is deleted again


def test_milvus_non_permission_error_is_failed() -> None:
    error = MilvusException(code=1100, message="field vec dim mismatch")

    results = dbp.probe_milvus(FakeMilvus(error), "kf")

    by_op = {r.operation: r.outcome for r in results}
    assert by_op["insert"] is FAILED
    assert by_op["delete"] is FAILED


# ---------------------------------------------------------------- main


def test_main_skips_each_target_without_env(capsys: pytest.CaptureFixture[str]) -> None:
    assert dbp.main(env={}) == 0

    out = capsys.readouterr().out
    assert "zilliz" in out
    assert "mongo" in out
    assert out.count("SKIP") == 2


def test_main_does_not_crash_on_cp1252_console(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252")  # default Windows console
    monkeypatch.setattr(sys, "stdout", console)

    assert dbp.main(env={}) == 0
    console.flush()
    assert b"SKIP" in raw.getvalue()


def test_report_fails_on_any_unexpected_outcome() -> None:
    ok = [
        dbp.ProbeResult("mongo", "read", ALLOWED, ""),
        dbp.ProbeResult("mongo", "insert", DENIED, ""),
        dbp.ProbeResult("mongo", "delete", DENIED, ""),
    ]
    bad = [*ok[:2], dbp.ProbeResult("mongo", "delete", ALLOWED, "")]

    assert dbp.all_as_expected(ok)
    assert not dbp.all_as_expected(bad)


def test_every_env_var_used_is_documented_in_env_example() -> None:
    example = (REPO / ".env.example").read_text(encoding="utf-8")

    for name in dbp.ENV_VARS:
        assert f"\n{name}=" in example, name


@pytest.mark.integration
def test_read_only_users_on_real_cloud() -> None:
    missing = [n for n in dbp.REQUIRED_ENV if not os.environ.get(n)]
    if missing:
        pytest.skip(f"missing env: {', '.join(missing)}")

    assert dbp.main(env=dict(os.environ)) == 0
