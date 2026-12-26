"""Algorithmic graph construction: structural + undirected hybrid Mutual-kNN edges."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from graph_zero.config import GraphConfig
from graph_zero.graph.index import FaissVectorStore
from graph_zero.schemas import ChunkRecord, GraphEdge


def build_structural_edges(chunks: list[ChunkRecord], graph_version: int = 1) -> list[GraphEdge]:
    """Create deterministic directed PART_OF and NEXT_CHUNK edges."""
    edges: list[GraphEdge] = []
    by_doc: dict[str, list[ChunkRecord]] = defaultdict(list)
    for chunk in chunks:
        edges.append(
            GraphEdge(
                source=chunk.chunk_id,
                target=chunk.doc_id,
                edge_type="PART_OF",
                weight=1.0,
                method="structural",
                graph_version=graph_version,
            )
        )
        by_doc[chunk.doc_id].append(chunk)

    for doc_chunks in by_doc.values():
        ordered = sorted(doc_chunks, key=lambda c: c.chunk_index)
        for a, b in zip(ordered[:-1], ordered[1:]):
            edges.append(
                GraphEdge(
                    source=a.chunk_id,
                    target=b.chunk_id,
                    edge_type="NEXT_CHUNK",
                    weight=1.0,
                    method="structural",
                    graph_version=graph_version,
                )
            )
    return edges


def build_semantic_edges(
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    vector_store: FaissVectorStore,
    cfg: GraphConfig,
    embedding_model: str = "",
    graph_version: int = 1,
) -> list[GraphEdge]:
    """Build undirected weighted SIMILAR_TO edges via Mutual-kNN + threshold + degree cap."""
    n = len(chunks)
    if n < 2:
        return []

    chunk_by_id = {c.chunk_id: c for c in chunks}
    id_list = [c.chunk_id for c in chunks]
    top_k = min(n, cfg.k_candidates + 1)  # +1 for self
    scores, indices = vector_store.batch_search(embeddings, top_k=top_k)

    # Collect per-node top-K_mutual neighbor sets and all candidate similarities
    mutual_sets: dict[str, set[str]] = {}
    best_fallback: dict[str, tuple[str, float]] = {}
    candidate_pairs: dict[tuple[str, str], tuple[float, bool]] = {}

    for row_idx, src_chunk in enumerate(chunks):
        src_id = src_chunk.chunk_id
        top_neighbors: list[tuple[str, float]] = []
        for col_idx, sim in zip(indices[row_idx], scores[row_idx]):
            if col_idx < 0:
                continue
            dst_id = vector_store.chunk_ids[int(col_idx)]
            if dst_id == src_id or dst_id not in chunk_by_id:
                continue
            dst_chunk = chunk_by_id[dst_id]
            if (
                cfg.exclude_adjacent_same_doc
                and src_chunk.doc_id == dst_chunk.doc_id
                and abs(src_chunk.chunk_index - dst_chunk.chunk_index) <= 1
            ):
                continue
            top_neighbors.append((dst_id, float(sim)))

        mutual_sets[src_id] = {dst_id for dst_id, _ in top_neighbors[: cfg.k_mutual]}
        if top_neighbors:
            best_fallback[src_id] = top_neighbors[0]

        for dst_id, sim in top_neighbors:
            if sim < cfg.similarity_threshold:
                continue
            key = (src_id, dst_id) if src_id < dst_id else (dst_id, src_id)
            prev = candidate_pairs.get(key)
            if prev is None or sim > prev[0]:
                candidate_pairs[key] = (sim, False)

    # Gate candidate pairs with Mutual-kNN check
    accepted_pairs: dict[tuple[str, str], tuple[float, bool]] = {}
    degree_count: dict[str, int] = defaultdict(int)
    for (u, v), (sim, _) in sorted(candidate_pairs.items(), key=lambda kv: kv[1][0], reverse=True):
        is_mutual = (v in mutual_sets.get(u, set())) and (u in mutual_sets.get(v, set()))
        if not is_mutual:
            continue
        if degree_count[u] >= cfg.max_semantic_degree or degree_count[v] >= cfg.max_semantic_degree:
            continue
        accepted_pairs[(u, v)] = (sim, True)
        degree_count[u] += 1
        degree_count[v] += 1

    # Isolated node fallback: connect single strongest neighbor above fallback_threshold
    for src_id in id_list:
        if degree_count[src_id] > 0:
            continue
        fb = best_fallback.get(src_id)
        if fb is None:
            continue
        dst_id, sim = fb
        if sim < cfg.fallback_threshold:
            continue
        key = (src_id, dst_id) if src_id < dst_id else (dst_id, src_id)
        if key in accepted_pairs:
            continue
        if degree_count[dst_id] >= cfg.max_semantic_degree + 2:
            continue
        accepted_pairs[key] = (sim, False)
        degree_count[src_id] += 1
        degree_count[dst_id] += 1

    edges: list[GraphEdge] = []
    for (u, v), (sim, is_mutual) in accepted_pairs.items():
        weight = max(0.0, sim) ** cfg.weight_power
        is_cross_doc = chunk_by_id[u].doc_id != chunk_by_id[v].doc_id
        edges.append(
            GraphEdge(
                source=u,
                target=v,
                edge_type="SIMILAR_TO",
                weight=round(weight, 6),
                cosine_sim=round(sim, 6),
                method="hybrid_mknn" if is_mutual else "fallback_knn",
                is_mutual=is_mutual,
                is_cross_doc=is_cross_doc,
                embedding_model=embedding_model,
                graph_version=graph_version,
            )
        )
    return edges


def build_graph(
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    vector_store: FaissVectorStore,
    cfg: GraphConfig,
    embedding_model: str = "",
    graph_version: int = 1,
) -> tuple[list[GraphEdge], list[GraphEdge]]:
    """Return (structural_edges, semantic_edges) for the given chunks and embeddings."""
    structural = build_structural_edges(chunks, graph_version=graph_version)
    semantic = build_semantic_edges(
        chunks=chunks,
        embeddings=embeddings,
        vector_store=vector_store,
        cfg=cfg,
        embedding_model=embedding_model,
        graph_version=graph_version,
    )
    return structural, semantic
