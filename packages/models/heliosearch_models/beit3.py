"""BEiT-3 base, COCO retrieval, inference only (P2a.2; MIT, microsoft/unilm + torchscale).

Text and images map into one 768-dim space (L2-normalised). Files (not in git):
    <model_dir>/beit3_base_patch16_384_coco_retrieval.pth   sha256 df39666a...8c629
    <model_dir>/beit3.spm                                   sha256 6f5e2fef...043f4
from the release linked by the official README (docs/licenses.md).

Preprocessing follows the official retrieval evaluation: image resized to 384x384 (bicubic) and
normalised with mean = std = 0.5; text = XLM-R sentencepiece ids, <s> ... </s>, max 64 tokens,
padding marked in `padding_mask`. `legacy=True` reproduces the old demo instead (no image
normalisation, padding never masked), only to compare with it.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.transforms import functional as tf  # type: ignore[import-untyped]

CHECKPOINT = "beit3_base_patch16_384_coco_retrieval.pth"
TOKENIZER = "beit3.spm"
IMAGE_SIZE = 384
EMBED_DIM = 768
MAX_TEXT_TOKENS = 64
BOS, PAD, EOS, UNK = 0, 1, 2, 3  # XLM-R / fairseq special ids
FAIRSEQ_OFFSET = 1


def preprocess_image(image: Image.Image, legacy: bool = False) -> torch.Tensor:
    """PIL image -> float tensor [3, 384, 384]."""
    rgb = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
    tensor: torch.Tensor = tf.to_tensor(rgb)
    if legacy:
        return tensor
    normalised: torch.Tensor = tf.normalize(tensor, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return normalised


class XlmrTokenizer:
    """XLM-R ids from the BEiT-3 sentencepiece model (same mapping as HF XLMRobertaTokenizer)."""

    def __init__(self, spm_path: Path) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=str(spm_path))

    def _piece_id(self, piece: str) -> int:
        spm_id = self._sp.piece_to_id(piece)
        return spm_id + FAIRSEQ_OFFSET if spm_id else UNK

    def encode(
        self, text: str, max_len: int = MAX_TEXT_TOKENS, legacy: bool = False
    ) -> tuple[list[int], list[int]]:
        pieces = self._sp.encode(text, out_type=str)
        body = [self._piece_id(p) for p in pieces][: max_len - 2]
        ids = [BOS, *body, EOS]
        n_pad = max_len - len(ids)
        mask = [0] * len(ids) + [1] * n_pad
        ids += [PAD] * n_pad
        return ids, ([0] * max_len if legacy else mask)


class _Beit3Retrieval(nn.Module):
    """The inference part of unilm's BEiT3ForRetrieval: encoder + two projection heads."""

    def __init__(self) -> None:
        super().__init__()
        from torchscale.architecture.config import (  # type: ignore[import-untyped]
            EncoderConfig,
        )
        from torchscale.model.BEiT3 import BEiT3  # type: ignore[import-untyped]

        args = EncoderConfig(
            img_size=IMAGE_SIZE, patch_size=16, vocab_size=64010, multiway=True,
            layernorm_embedding=False, normalize_output=True, no_output_layer=True,
            drop_path_rate=0.0, encoder_embed_dim=EMBED_DIM, encoder_attention_heads=12,
            encoder_ffn_embed_dim=EMBED_DIM * 4, encoder_layers=12, checkpoint_activations=None,
        )  # fmt: skip
        self.beit3 = BEiT3(args)
        self.language_head = nn.Linear(EMBED_DIM, EMBED_DIM, bias=False)
        self.vision_head = nn.Linear(EMBED_DIM, EMBED_DIM, bias=False)
        self.logit_scale = nn.Parameter(torch.ones([]))  # in the checkpoint; unused at inference

    def encode_images(self, pixels: torch.Tensor) -> torch.Tensor:
        out = self.beit3(textual_tokens=None, visual_tokens=pixels, text_padding_position=None)
        return nn.functional.normalize(self.vision_head(out["encoder_out"][:, 0, :]), dim=-1)

    def encode_texts(self, ids: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        out = self.beit3(textual_tokens=ids, visual_tokens=None, text_padding_position=padding_mask)
        return nn.functional.normalize(self.language_head(out["encoder_out"][:, 0, :]), dim=-1)


class Beit3Embedder:
    """TextImageEmbedder port (heliosearch_core.ports) backed by BEiT-3 base retrieval."""

    dimension = EMBED_DIM

    def __init__(self, model_dir: Path | str, device: str = "cpu", legacy: bool = False) -> None:
        model_dir = Path(model_dir)
        missing = [n for n in (CHECKPOINT, TOKENIZER) if not (model_dir / n).is_file()]
        if missing:
            raise FileNotFoundError(f"BEiT-3 files missing in {model_dir}: {missing}")
        self.device = torch.device(device)
        self.legacy = legacy
        self.tokenizer = XlmrTokenizer(model_dir / TOKENIZER)
        model = _Beit3Retrieval()
        state = torch.load(model_dir / CHECKPOINT, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"], strict=True)
        self.model = model.float().eval().to(self.device)

    @torch.no_grad()
    def encode_text(self, text: str) -> list[float]:
        ids, mask = self.tokenizer.encode(text, legacy=self.legacy)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_t = torch.tensor([mask], dtype=torch.long, device=self.device)
        vector = self.model.encode_texts(ids_t, mask_t)[0]
        return [float(x) for x in vector.cpu()]

    @torch.no_grad()
    def encode_images(
        self, images: Sequence[Image.Image], batch_size: int = 16
    ) -> np.ndarray[Any, Any]:
        """Batch of PIL images -> float32 array [N, 768] (pipeline use)."""
        chunks = []
        for start in range(0, len(images), batch_size):
            pixels = torch.stack(
                [preprocess_image(i, self.legacy) for i in images[start : start + batch_size]]
            )
            chunks.append(self.model.encode_images(pixels.to(self.device)).cpu().numpy())
        if not chunks:
            return np.zeros((0, EMBED_DIM), dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32)

    def encode_image(self, image: bytes) -> list[float]:
        with Image.open(io.BytesIO(image)) as img:
            return [float(x) for x in self.encode_images([img])[0]]
