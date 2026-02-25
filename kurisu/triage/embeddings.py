"""CLIP image/text embedder for reference-image triage."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def _check_clip_available() -> None:
    try:
        import torch as _torch  # noqa: F401
        from transformers import CLIPModel as _CM  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "CLIP dependencies not installed. "
            "Run:  pip install torch transformers"
        ) from exc


class CLIPEmbedder:
    """Encode images and text into a shared CLIP embedding space.

    All embeddings are L2-normalised so cosine similarity == dot product.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        _check_clip_available()
        from transformers import CLIPModel, CLIPProcessor

        self.model_name = model_name
        self._processor = CLIPProcessor.from_pretrained(model_name)
        self._model = CLIPModel.from_pretrained(model_name)
        self._model.eval()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_image_features(self, pixel_values: "torch.Tensor") -> "torch.Tensor":
        """Vision encoder → projection (handles ModelOutput wrapper)."""
        vision_outputs = self._model.vision_model(pixel_values=pixel_values)
        pooled = vision_outputs.pooler_output  # (batch, 768)
        return self._model.visual_projection(pooled)  # (batch, 512)

    @staticmethod
    def _normalise(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        """Return an L2-normalised 512-dim embedding for a single image."""
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            inputs = self._processor(images=image, return_tensors="pt")
            features = self._get_image_features(inputs["pixel_values"])
        return self._normalise(features[0].numpy())

    def encode_images(self, image_paths: list[Path]) -> list[np.ndarray]:
        """Batch-encode a list of images (more efficient than looping)."""
        import torch
        from PIL import Image

        if not image_paths:
            return []

        images = [Image.open(p).convert("RGB") for p in image_paths]
        with torch.no_grad():
            inputs = self._processor(images=images, return_tensors="pt")
            features = self._get_image_features(inputs["pixel_values"])

        embeddings: list[np.ndarray] = []
        for i in range(features.shape[0]):
            embeddings.append(self._normalise(features[i].numpy()))
        return embeddings

    def encode_text(self, text: str) -> np.ndarray:
        """Return an L2-normalised 512-dim embedding for a text prompt."""
        import torch

        with torch.no_grad():
            inputs = self._processor(
                text=[text], return_tensors="pt", padding=True
            )
            text_outputs = self._model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            pooled = text_outputs.pooler_output
            features = self._model.text_projection(pooled)
        return self._normalise(features[0].numpy())

    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Batch-encode text prompts."""
        import torch

        with torch.no_grad():
            inputs = self._processor(
                text=texts, return_tensors="pt", padding=True
            )
            text_outputs = self._model.text_model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            pooled = text_outputs.pooler_output
            features = self._model.text_projection(pooled)

        return [
            self._normalise(features[i].numpy())
            for i in range(features.shape[0])
        ]

    # ------------------------------------------------------------------
    # Similarity helpers
    # ------------------------------------------------------------------

    @staticmethod
    def similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Cosine similarity (== dot product for L2-normalised vectors)."""
        return float(np.dot(embedding1, embedding2))

    @staticmethod
    def best_match_score(
        frame_embeddings: list[np.ndarray],
        reference_embedding: np.ndarray,
    ) -> tuple[float, int]:
        """Return ``(highest_similarity, best_frame_index)``."""
        best_score = -1.0
        best_idx = 0
        for idx, emb in enumerate(frame_embeddings):
            score = float(np.dot(emb, reference_embedding))
            if score > best_score:
                best_score = score
                best_idx = idx
        return best_score, best_idx
