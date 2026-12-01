"""BEiT-3 inference wrapper (P2a.2). Tests marked `model` need the checkpoint and tokenizer in
HELIO_BEIT3_DIR (default D:/heliosearch-data/models/beit3); they skip when the files are missing."""

from __future__ import annotations

import io
import math
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# CI type-checks and tests without torch (it is not installed there): skip this module cleanly.
pytest.importorskip("torch", reason="torch is not installed (CI installs without it)")

from heliosearch_models.beit3 import (
    CHECKPOINT,
    TOKENIZER,
    Beit3Embedder,
    XlmrTokenizer,
    preprocess_image,
)

MODEL_DIR = Path(os.environ.get("HELIO_BEIT3_DIR", "D:/heliosearch-data/models/beit3"))
needs_files = pytest.mark.skipif(
    not (MODEL_DIR / CHECKPOINT).is_file() or not (MODEL_DIR / TOKENIZER).is_file(),
    reason=f"BEiT-3 files not in {MODEL_DIR}",
)


def png(colour: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ no weights needed


def test_preprocess_official_normalises_to_minus_one_one() -> None:
    white = Image.new("RGB", (100, 50), (255, 255, 255))

    official = preprocess_image(white, legacy=False)
    legacy = preprocess_image(white, legacy=True)

    assert tuple(official.shape) == (3, 384, 384)
    assert float(official.max()) == pytest.approx(1.0)
    assert float(legacy.max()) == pytest.approx(1.0)
    black = preprocess_image(Image.new("RGB", (10, 10)), legacy=False)
    assert float(black.min()) == pytest.approx(-1.0)  # (0 - 0.5) / 0.5


def test_preprocess_converts_any_mode_to_rgb() -> None:
    gray = Image.new("L", (20, 20), 128)
    assert tuple(preprocess_image(gray, legacy=False).shape) == (3, 384, 384)


# ------------------------------------------------------------------ tokenizer (needs beit3.spm)


@pytest.mark.model
@needs_files
def test_tokenizer_special_ids_and_padding() -> None:
    tok = XlmrTokenizer(MODEL_DIR / TOKENIZER)

    ids, mask = tok.encode("a red car", max_len=8)
    assert len(ids) == len(mask) == 8
    assert ids[0] == 0  # <s>
    assert 2 in ids  # </s>
    end = ids.index(2)
    assert ids[end + 1 :] == [1] * (8 - end - 1)  # <pad>
    assert mask == [0] * (end + 1) + [1] * (8 - end - 1)  # official: 1 marks padding

    long_ids, _ = tok.encode("word " * 100, max_len=8)
    assert len(long_ids) == 8
    assert long_ids[-1] == 2  # truncated, still closed by </s>

    _, legacy_mask = tok.encode("a red car", max_len=8, legacy=True)
    assert legacy_mask == [0] * 8  # legacy code never masked padding


# ------------------------------------------------------------------ model


@pytest.fixture(scope="module")
def embedder() -> Beit3Embedder:
    if not (MODEL_DIR / CHECKPOINT).is_file():
        pytest.skip(f"BEiT-3 files not in {MODEL_DIR}")
    return Beit3Embedder(MODEL_DIR, device="cpu")


@pytest.mark.model
@needs_files
def test_embeddings_are_768_dim_unit_vectors(embedder: Beit3Embedder) -> None:
    text = embedder.encode_text("a red car on the street")
    image = embedder.encode_image(png((200, 30, 30)))

    assert embedder.dimension == 768
    assert len(text) == len(image) == 768
    assert math.isclose(float(np.linalg.norm(text)), 1.0, rel_tol=1e-4)
    assert math.isclose(float(np.linalg.norm(image)), 1.0, rel_tol=1e-4)


@pytest.mark.model
@needs_files
def test_text_matches_the_right_colour(embedder: Beit3Embedder) -> None:
    red, blue = embedder.encode_image(png((220, 20, 20))), embedder.encode_image(png((20, 30, 220)))
    t_red = embedder.encode_text("a plain red background")
    t_blue = embedder.encode_text("a plain blue background")

    assert float(np.dot(red, t_red)) > float(np.dot(red, t_blue))
    assert float(np.dot(blue, t_blue)) > float(np.dot(blue, t_red))


@pytest.mark.model
@needs_files
def test_batch_images_match_single_calls(embedder: Beit3Embedder) -> None:
    images = [Image.open(io.BytesIO(png(c))) for c in [(200, 30, 30), (30, 200, 30)]]

    batch = embedder.encode_images(images)

    assert batch.shape == (2, 768)
    single = np.asarray(embedder.encode_image(png((30, 200, 30))))
    assert np.allclose(batch[1], single, atol=1e-4)


def test_missing_files_give_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="beit3"):
        Beit3Embedder(tmp_path)
