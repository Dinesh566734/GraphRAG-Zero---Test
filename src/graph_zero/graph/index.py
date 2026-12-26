"""FAISS Inner-Product vector index with persistent ID mapping."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from graph_zero.embeddings.encoder import l2_normalize


class FaissVectorStore:
    """FlatIP (or HNSWFlat) FAISS index mapped cleanly to deterministic chunk_ids."""

    def __init__(self, dimension: int, use_hnsw: bool = False, hnsw_m: int = 32) -> None:
        self.dimension = dimension
        self.use_hnsw = use_hnsw
        self.hnsw_m = hnsw_m
        self.index = self._create_index()
        self.chunk_ids: list[str] = []
        self._id_to_pos: dict[str, int] = {}

    def _create_index(self) -> faiss.Index:
        if self.use_hnsw:
            return faiss.IndexHNSWFlat(self.dimension, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        return faiss.IndexFlatIP(self.dimension)

    def build(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        """Rebuild the index from L2-normalized embeddings."""
        arr = np.ascontiguousarray(l2_normalize(embeddings), dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise ValueError(f"Expected embeddings shape (N, {self.dimension}), got {arr.shape}")
        if len(chunk_ids) != arr.shape[0]:
            raise ValueError("chunk_ids length must match embeddings rows.")
        self.index = self._create_index()
        self.index.add(arr)
        self.chunk_ids = list(chunk_ids)
        self._id_to_pos = {cid: i for i, cid in enumerate(self.chunk_ids)}

    def add(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        """Incrementally append new vectors not already in the index."""
        new_ids: list[str] = []
        new_rows: list[np.ndarray] = []
        arr = l2_normalize(embeddings)
        for cid, vec in zip(chunk_ids, arr):
            if cid not in self._id_to_pos:
                new_ids.append(cid)
                new_rows.append(vec)
        if not new_ids:
            return
        mat = np.ascontiguousarray(np.vstack(new_rows), dtype=np.float32)
        self.index.add(mat)
        for cid in new_ids:
            self._id_to_pos[cid] = len(self.chunk_ids)
            self.chunk_ids.append(cid)

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_similarity), ...] sorted descending."""
        if not self.chunk_ids or top_k <= 0:
            return []
        q = np.ascontiguousarray(l2_normalize(query_vector).reshape(1, -1), dtype=np.float32)
        k = min(top_k, len(self.chunk_ids))
        scores, indices = self.index.search(q, k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            results.append((self.chunk_ids[int(idx)], float(score)))
        return results

    def batch_search(self, query_vectors: np.ndarray, top_k: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Batch KNN search returning (scores, indices)."""
        mat = np.ascontiguousarray(l2_normalize(query_vectors), dtype=np.float32)
        k = min(top_k, len(self.chunk_ids))
        return self.index.search(mat, k)

    def save(self, index_path: str | Path) -> None:
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        meta_path.write_text(
            json.dumps(
                {
                    "dimension": self.dimension,
                    "use_hnsw": self.use_hnsw,
                    "hnsw_m": self.hnsw_m,
                    "chunk_ids": self.chunk_ids,
                }
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, index_path: str | Path) -> FaissVectorStore:
        path = Path(index_path)
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        store = cls(
            dimension=int(meta["dimension"]),
            use_hnsw=bool(meta.get("use_hnsw", False)),
            hnsw_m=int(meta.get("hnsw_m", 32)),
        )
        store.index = faiss.read_index(str(path))
        store.chunk_ids = list(meta["chunk_ids"])
        store._id_to_pos = {cid: i for i, cid in enumerate(store.chunk_ids)}
        return store
