"""Unified Stage 4 retriever supporting strategies A/B/C/D."""

from __future__ import annotations

import numpy as np

from graph_zero.config import RetrievalConfig
from graph_zero.graph.index import FaissVectorStore
from graph_zero.graph.store import GraphStore
from graph_zero.retrieval.mmr import select_with_mmr
from graph_zero.retrieval.ppr import compute_weighted_ppr
from graph_zero.schemas import RetrievedChunk


def _min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / span for k, v in scores.items()}


class GraphZeroRetriever:
    """Combines vector seed retrieval, weighted PPR, and community-aware MMR."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        graph_store: GraphStore,
        embedding_lookup: dict[str, np.ndarray],
        cfg: RetrievalConfig | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.embedding_lookup = embedding_lookup
        self.cfg = cfg or RetrievalConfig()

    def retrieve(
        self,
        query_vector: np.ndarray,
        strategy: str | None = None,
        token_budget: int | None = None,
    ) -> list[RetrievedChunk]:
        mode = strategy or self.cfg.strategy
        budget = token_budget or self.cfg.token_budget

        seeds = self.vector_store.search(query_vector, top_k=self.cfg.top_seeds)
        if not seeds:
            return []

        max_seed_sim = seeds[0][1]
        if max_seed_sim < self.cfg.min_seed_similarity:
            return []

        if mode == "vector":
            return self._pack_vector_only(seeds, budget)

        seed_scores = {cid: max(0.0, score) for cid, score in seeds}
        subgraph = self.graph_store.get_k_hop_subgraph(
            seed_ids=list(seed_scores.keys()),
            k=self.cfg.subgraph_hops,
            edge_types=("SIMILAR_TO", "NEXT_CHUNK"),
        )
        ppr_raw = compute_weighted_ppr(
            subgraph=subgraph,
            personalization=seed_scores,
            alpha=self.cfg.ppr_alpha,
            max_iter=self.cfg.ppr_max_iter,
            tol=self.cfg.ppr_tol,
        )

        # Compute exact cosine similarity against query for every node in subgraph
        vec_raw: dict[str, float] = {}
        for cid in subgraph.nodes():
            if cid in seed_scores:
                vec_raw[cid] = seed_scores[cid]
            elif cid in self.embedding_lookup:
                vec_raw[cid] = max(0.0, float(np.dot(query_vector, self.embedding_lookup[cid])))
            else:
                vec_raw[cid] = 0.0

        vec_norm = _min_max_normalize(vec_raw)
        ppr_norm = _min_max_normalize(ppr_raw)
        eta = self.cfg.hybrid_eta

        candidates: list[RetrievedChunk] = []
        for cid in subgraph.nodes():
            chunk = self.graph_store.get_chunk(cid)
            if chunk is None or not chunk.is_active:
                continue
            hybrid = eta * vec_norm.get(cid, 0.0) + (1.0 - eta) * ppr_norm.get(cid, 0.0)
            candidates.append(
                RetrievedChunk(
                    chunk=chunk,
                    vector_score=round(vec_raw.get(cid, 0.0), 6),
                    ppr_score=round(ppr_raw.get(cid, 0.0), 6),
                    hybrid_score=round(hybrid, 6),
                    selection_reason="seed" if cid in seed_scores else "graph_hop",
                )
            )

        candidates.sort(key=lambda r: r.hybrid_score, reverse=True)
        pool = candidates[: self.cfg.pool_size]

        if mode == "ppr":
            return self._pack_by_budget(pool, budget)
        if mode == "ppr_mmr":
            return select_with_mmr(
                candidates=pool,
                embedding_lookup=self.embedding_lookup,
                token_budget=budget,
                mmr_lambda=self.cfg.mmr_lambda,
                community_penalty=0.0,
                use_community_penalty=False,
            )
        if mode == "community_mmr":
            return select_with_mmr(
                candidates=pool,
                embedding_lookup=self.embedding_lookup,
                token_budget=budget,
                mmr_lambda=self.cfg.mmr_lambda,
                community_penalty=self.cfg.community_penalty,
                use_community_penalty=True,
            )
        raise ValueError(f"Unknown retrieval strategy: {mode}")

    def _pack_vector_only(self, seeds: list[tuple[str, float]], budget: int) -> list[RetrievedChunk]:
        items: list[RetrievedChunk] = []
        for cid, score in seeds:
            chunk = self.graph_store.get_chunk(cid)
            if chunk is None or not chunk.is_active:
                continue
            items.append(
                RetrievedChunk(
                    chunk=chunk,
                    vector_score=round(score, 6),
                    ppr_score=0.0,
                    hybrid_score=round(score, 6),
                    selection_reason="seed",
                )
            )
        return self._pack_by_budget(items, budget)

    @staticmethod
    def _pack_by_budget(items: list[RetrievedChunk], budget: int) -> list[RetrievedChunk]:
        selected: list[RetrievedChunk] = []
        used = 0
        for item in items:
            tok = item.chunk.token_count
            if used + tok > budget and selected:
                continue
            selected.append(item)
            used += tok
            if used >= budget:
                break
        return selected
