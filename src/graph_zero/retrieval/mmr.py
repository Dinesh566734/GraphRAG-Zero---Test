"""Community-aware Maximal Marginal Relevance (MMR) and token-budget packing."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from graph_zero.schemas import RetrievedChunk


def select_with_mmr(
    candidates: list[RetrievedChunk],
    embedding_lookup: dict[str, np.ndarray],
    token_budget: int = 4000,
    mmr_lambda: float = 0.72,
    community_penalty: float = 0.05,
    use_community_penalty: bool = True,
) -> list[RetrievedChunk]:
    """Iteratively select diverse, relevant chunks within `token_budget`."""
    if not candidates or token_budget <= 0:
        return []

    remaining = list(candidates)
    selected: list[RetrievedChunk] = []
    selected_vecs: list[np.ndarray] = []
    comm_counts: dict[int | None, int] = defaultdict(int)
    used_tokens = 0

    while remaining and used_tokens < token_budget:
        best_idx = -1
        best_score = -float("inf")

        for idx, cand in enumerate(remaining):
            tok = cand.chunk.token_count
            if used_tokens + tok > token_budget and selected:
                continue

            vec = embedding_lookup.get(cand.chunk.chunk_id)
            if vec is not None and selected_vecs:
                max_sim = max(float(np.dot(vec, svec)) for svec in selected_vecs)
            else:
                max_sim = 0.0

            c_pen = 0.0
            if use_community_penalty and cand.chunk.community_id is not None:
                c_pen = community_penalty * comm_counts[cand.chunk.community_id]

            mmr_score = mmr_lambda * cand.hybrid_score - (1.0 - mmr_lambda) * max_sim - c_pen
            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx < 0:
            break

        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        vec = embedding_lookup.get(chosen.chunk.chunk_id)
        if vec is not None:
            selected_vecs.append(vec)
        comm_counts[chosen.chunk.community_id] += 1
        used_tokens += chosen.chunk.token_count

    return selected
