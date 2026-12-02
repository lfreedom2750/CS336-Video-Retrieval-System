"""P2a.4: LoadKeyframes publishes every finished artifact; one bad video never stops the batch."""

from __future__ import annotations

import pytest

from heliosearch_pipeline.application.load.load_keyframes import (
    FailedLoad,
    LoadedVideo,
    LoadKeyframes,
)


class FakeWriter:
    def __init__(self, broken: set[str] | None = None, created: bool = True) -> None:
        self.broken = broken or set()
        self.created = created
        self.prepared: list[str] = []
        self.loaded: list[str] = []

    def prepare(self, first_artifact: str) -> tuple[bool, int]:
        self.prepared.append(first_artifact)
        return self.created, 768

    def load(self, artifact: str) -> tuple[int, int]:
        if artifact in self.broken:
            raise OSError("unreadable parquet")
        self.loaded.append(artifact)
        return 10, 1


ARTIFACTS = [("K01_V001", "a/K01_V001/v1"), ("K01_V002", "a/K01_V002/v1")]


def test_loads_every_video_in_order_after_preparing_with_the_first() -> None:
    writer = FakeWriter()

    report = LoadKeyframes(writer).execute(ARTIFACTS)

    assert writer.prepared == ["a/K01_V001/v1"]
    assert writer.loaded == ["a/K01_V001/v1", "a/K01_V002/v1"]
    assert report.created is True
    assert report.dimension == 768
    assert report.loaded == (LoadedVideo("K01_V001", 10, 1), LoadedVideo("K01_V002", 10, 1))
    assert report.failed == ()
    assert report.keyframes == 20
    assert report.deleted == 2


def test_a_failing_video_is_reported_and_the_rest_still_load() -> None:
    writer = FakeWriter(broken={"a/K01_V001/v1"}, created=False)

    report = LoadKeyframes(writer).execute(ARTIFACTS)

    assert report.created is False
    assert report.loaded == (LoadedVideo("K01_V002", 10, 1),)
    assert report.failed == (FailedLoad("K01_V001", "OSError"),)


def test_nothing_to_load_is_an_input_error() -> None:
    with pytest.raises(ValueError, match="no artifacts"):
        LoadKeyframes(FakeWriter()).execute([])
