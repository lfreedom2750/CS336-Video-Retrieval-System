"""KeyframeRepository over the Zilliz `keyframes` collection (P2a.5; ADR-002).

Search: HNSW, inner product on FLOAT16 vectors (L2-normalised, so IP equals cosine). Filters are
built only from validated values (`SearchFilters` checks group and video ids; object names are
quoted with json.dumps), never from free text. Every call is bounded by HELIO_BRANCH_TIMEOUT_S;
failures become GatewayError("zilliz", <type>) without the SDK message (it may hold the URI).
Hits whose id does not parse are dropped and logged.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

import numpy as np

from heliosearch_core.domain.errors import GatewayError
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef, SearchFilters
from heliosearch_core.ports import Vector

SERVICE = "zilliz"
MAX_LIMIT = 16_384  # Zilliz upper bound for limit (topk)
log = logging.getLogger(__name__)


class SearchClient(Protocol):
    def search(self, collection_name: str, **kwargs: Any) -> list[list[dict[str, Any]]]: ...


def build_filter(filters: SearchFilters) -> str:
    parts: list[str] = []
    if filters.collection_groups:
        parts.append(f"collection_group in {json.dumps(sorted(filters.collection_groups))}")
    if filters.video_ids:
        parts.append(f"video_id in {json.dumps(sorted(filters.video_ids))}")
    if filters.objects:
        fn = "ARRAY_CONTAINS_ALL" if filters.require_all else "ARRAY_CONTAINS_ANY"
        parts.append(f"{fn}(objects, {json.dumps(list(filters.objects), ensure_ascii=False)})")
    return " and ".join(parts)


class ZillizKeyframeRepository:
    def __init__(
        self, client: SearchClient, collection: str, timeout_s: float, ef: int = 256
    ) -> None:
        self._client = client
        self.collection = collection
        self.timeout_s = timeout_s
        self.ef = ef

    def __repr__(self) -> str:
        return f"ZillizKeyframeRepository(collection={self.collection!r})"

    def search(self, vector: Vector, top_k: int, filters: SearchFilters) -> list[KeyframeHit]:
        limit = min(top_k, MAX_LIMIT)
        query = np.asarray(vector, dtype=np.float16)
        try:
            result = self._client.search(
                self.collection,
                data=[query],
                anns_field="image_vec",
                limit=limit,
                filter=build_filter(filters),
                search_params={"metric_type": "IP", "params": {"ef": max(self.ef, limit)}},
                output_fields=[],
                timeout=self.timeout_s,
            )
        except Exception as exc:  # noqa: BLE001 - SDK errors become GatewayError (spec 5.3)
            error = (
                "TimeoutError" if "timeout" in type(exc).__name__.lower() else type(exc).__name__
            )
            log.warning("zilliz.error", extra={"service": SERVICE, "error_type": error})
            raise GatewayError(SERVICE, error) from None

        hits: list[KeyframeHit] = []
        for hit in result[0] if result else []:
            key = hit.get("id", hit.get("keyframe_id"))
            try:
                ref = KeyframeRef.parse(str(key))
            except ValueError:
                log.warning("zilliz.bad_id", extra={"service": SERVICE, "keyframe_id": str(key)})
                continue
            hits.append(KeyframeHit(ref, float(hit["distance"])))
        return hits


def connect(uri: str, token: str, collection: str, timeout_s: float) -> ZillizKeyframeRepository:
    """Builds the repository with a real MilvusClient (read-only serving user, P0.10)."""
    from pymilvus import MilvusClient

    try:
        client = MilvusClient(uri=uri, token=token, timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001 - never surface the SDK message (may hold the URI)
        raise GatewayError(SERVICE, type(exc).__name__) from None
    return ZillizKeyframeRepository(client, collection, timeout_s)
