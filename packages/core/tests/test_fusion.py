"""P2a.7: legacy weighted-sum fusion kept as characterization tests (spec 5.3; H4 fixed).

Expected numbers are computed by hand from the rules of backend/milvus/milvus_beit3v2.py run_search:
main score = 0.7 * similarity; a next-query hit with similarity > 0.5 adds 0.5 to an existing
keyframe or enters with 0.4 * similarity; duplicates keep the maximum.
"""

from __future__ import annotations

import pytest

from heliosearch_core.domain.fusion import LegacyWeights, fuse_legacy
from heliosearch_core.domain.search import KeyframeHit, KeyframeRef


def hit(video: str, ms: int, score: float) -> KeyframeHit:
    return KeyframeHit(KeyframeRef(video, ms), score)


A, B, C, D = (KeyframeRef("K01_V001", 0), KeyframeRef("K01_V001", 4000),
              KeyframeRef("K01_V002", 1000), KeyframeRef("K01_V003", 0))  # fmt: skip


def scores(results: list) -> dict:  # type: ignore[type-arg]
    return {r.ref: round(r.combined_score, 6) for r in results}


def test_main_branch_only_scores_seventy_percent_of_similarity() -> None:
    results = fuse_legacy([hit("K01_V001", 0, 0.9), hit("K01_V001", 4000, 0.5)], [])

    assert scores(results) == {A: 0.63, B: 0.35}
    assert results[0].components == {"vector": 0.9}


def test_next_query_boosts_existing_and_adds_new_keyframes() -> None:
    main = [hit("K01_V001", 0, 0.8), hit("K01_V001", 4000, 0.6)]
    nxt = [[hit("K01_V001", 4000, 0.7),   # existing -> 0.42 + 0.5
            hit("K01_V002", 1000, 0.9),   # new -> 0.4 * 0.9
            hit("K01_V003", 0, 0.5)]]  # not above 0.5 -> ignored  # fmt: skip

    results = fuse_legacy(main, nxt)

    assert scores(results) == {A: 0.56, B: 0.92, C: 0.36}
    by_ref = {r.ref: r for r in results}
    assert by_ref[B].components == {"vector": 0.7, "next": 0.7}  # similarity -> max(0.6, 0.7)
    assert by_ref[C].components == {"next": 0.9}


def test_several_next_queries_each_boost_once() -> None:
    main = [hit("K01_V001", 0, 0.8)]
    nxt = [[hit("K01_V001", 0, 0.6)], [hit("K01_V001", 0, 0.9), hit("K01_V002", 1000, 0.6)],
           [hit("K01_V002", 1000, 0.8)]]  # fmt: skip

    results = fuse_legacy(main, nxt)

    # A: 0.56 + 0.5 + 0.5; C: added at 0.24 by query 2, then boosted +0.5 by query 3
    assert scores(results) == {A: 1.56, C: 0.74}


def test_duplicates_inside_one_branch_keep_the_maximum() -> None:
    results = fuse_legacy([hit("K01_V001", 0, 0.4), hit("K01_V001", 0, 0.9)], [])

    assert scores(results) == {A: 0.63}


def test_results_are_sorted_best_first_with_stable_ties() -> None:
    results = fuse_legacy([hit("K01_V002", 1000, 0.5), hit("K01_V001", 0, 0.5)], [])

    assert [r.ref for r in results] == [A, C]


def test_custom_weights() -> None:
    w = LegacyWeights(vector=1.0, next_min_similarity=0.0, next_boost=0.1, next_new=1.0)

    results = fuse_legacy([hit("K01_V001", 0, 0.5)], [[hit("K01_V001", 0, 0.2)]], w)

    assert scores(results) == {A: 0.6}


def test_weights_are_validated() -> None:
    with pytest.raises(ValueError, match="vector"):
        LegacyWeights(vector=-0.1)
