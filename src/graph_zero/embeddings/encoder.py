"""SentenceTransformers encoder tuned for RTX 3050 CUDA with CPU fallback."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from graph_zero.config import EmbeddingConfig

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


class EmbeddingEncoder:
    """Bi-encoder wrapper for BGE/E5/MiniLM models with L2 normalization."""

    def __init__(self, cfg: EmbeddingConfig | None = None) -> None:
        self.cfg = cfg or EmbeddingConfig()
        self._model = None
        self.device = self._resolve_device(self.cfg.device)

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                logger.info("Using CUDA device: %s", name)
                return "cuda"
        except Exception:
            pass
        logger.info("CUDA unavailable; using CPU for embeddings.")
        return "cpu"

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s on %s", self.cfg.model_name, self.device)
            self._model = SentenceTransformer(self.cfg.model_name, device=self.device)
        return self._model

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        """Encode document chunks to L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, self.cfg.dimension), dtype=np.float32)
        model = self._load_model()
        vecs = model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            show_progress_bar=len(texts) > 64,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize_embeddings,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        return l2_normalize(arr) if self.cfg.normalize_embeddings else arr

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single search query with optional BGE/E5 instruction prefix."""
        prefixed = f"{self.cfg.query_instruction}{query}" if self.cfg.query_instruction else query
        model = self._load_model()
        vec = model.encode(
            prefixed,
            convert_to_numpy=True,
            normalize_embeddings=self.cfg.normalize_embeddings,
        )
        arr = np.asarray(vec, dtype=np.float32)
        return l2_normalize(arr) if self.cfg.normalize_embeddings else arr


def save_embedding_cache(
    chunk_ids: list[str],
    embeddings: np.ndarray,
    embeddings_path: str | Path,
    ids_path: str | Path,
) -> None:
    ep = Path(embeddings_path)
    ip = Path(ids_path)
    ep.parent.mkdir(parents=True, exist_ok=True)
    ip.parent.mkdir(parents=True, exist_ok=True)
    np.save(ep, np.asarray(embeddings, dtype=np.float32))
    ip.write_text(json.dumps(chunk_ids, indent=2), encoding="utf-8")


def load_embedding_cache(
    embeddings_path: str | Path,
    ids_path: str | Path,
) -> tuple[list[str], np.ndarray] | None:
    ep = Path(embeddings_path)
    ip = Path(ids_path)
    if not ep.exists() or not ip.exists():
        return None
    ids = json.loads(ip.read_text(encoding="utf-8"))
    vecs = np.load(ep).astype(np.float32)
    if len(ids) != vecs.shape[0]:
        return None
    return ids, vecs
