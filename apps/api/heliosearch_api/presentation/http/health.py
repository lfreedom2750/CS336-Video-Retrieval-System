"""Liveness (spec 10). `/readyz` is added once real adapters exist (G2a)."""

from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
