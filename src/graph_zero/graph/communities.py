"""Leiden community detection (Traag et al., 2019) using igraph + leidenalg."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np

from graph_zero.schemas import ChunkRecord, GraphEdge

logger = logging.getLogger(__name__)


def compute_leiden_communities(
    chunks: list[ChunkRecord],
    edges: list[GraphEdge],
    resolution: float = 1.0,
    seed: int = 42,
) -> tuple[dict[str, int], dict[int, dict]]:
    """Partition chunks into well-connected communities using Leiden modularity.

    Returns:
        (chunk_to_community, community_meta) where community_meta stores size and
        zero-LLM centroid member statistics.
    """
    if not chunks:
        return {}, {}

    node_ids = [c.chunk_id for c in chunks]
    idx_by_id = {cid: idx for idx, cid in enumerate(node_ids)}

    sem_edges = [
        (idx_by_id[e.source], idx_by_id[e.target], max(1e-6, float(e.weight)))
        for e in edges
        if e.edge_type == "SIMILAR_TO" and e.source in idx_by_id and e.target in idx_by_id
    ]

    if not sem_edges:
        # Degenerate fallback: group by document
        doc_to_comm: dict[str, int] = {}
        membership: dict[str, int] = {}
        for c in chunks:
            if c.doc_id not in doc_to_comm:
                doc_to_comm[c.doc_id] = len(doc_to_comm)
            membership[c.chunk_id] = doc_to_comm[c.doc_id]
        return membership, _build_meta(membership)

    try:
        import igraph as ig
        import leidenalg as la

        g = ig.Graph(n=len(node_ids), directed=False)
        g.add_edges([(u, v) for u, v, _ in sem_edges])
        weights = [w for _, _, w in sem_edges]
        partition = la.find_partition(
            g,
            la.RBConfigurationVertexPartition,
            weights=weights,
            resolution_parameter=resolution,
            seed=seed,
        )
        membership = {node_ids[i]: int(cid) for i, cid in enumerate(partition.membership)}
        logger.info(
            "Leiden found %d communities (quality=%.4f, resolution=%.2f)",
            len(set(membership.values())),
            partition.quality(),
            resolution,
        )
        return membership, _build_meta(membership, quality=float(partition.quality()))
    except Exception as exc:
        logger.warning("Leiden failed (%s); falling back to NetworkX Louvain.", exc)
        import networkx as nx

        g_nx = nx.Graph()
        g_nx.add_nodes_from(node_ids)
        for e in edges:
            if e.edge_type == "SIMILAR_TO" and e.source in idx_by_id and e.target in idx_by_id:
                g_nx.add_edge(e.source, e.target, weight=max(1e-6, float(e.weight)))
        comms = nx.community.louvain_communities(g_nx, weight="weight", resolution=resolution, seed=seed)
        membership = {}
        for cid, group in enumerate(comms):
            for node_id in group:
                membership[node_id] = cid
        return membership, _build_meta(membership)


def find_community_centroids(
    chunks: list[ChunkRecord],
    embeddings: np.ndarray,
    membership: dict[str, int],
) -> dict[int, str]:
    """Identify the most representative chunk per community via embedding centroid (zero LLM)."""
    by_comm: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)
    for chunk, vec in zip(chunks, embeddings):
        cid = membership.get(chunk.chunk_id)
        if cid is not None:
            by_comm[cid].append((chunk.chunk_id, vec))

    centroids: dict[int, str] = {}
    for comm_id, items in by_comm.items():
        mat = np.vstack([v for _, v in items])
        mean_vec = mat.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 1e-12:
            mean_vec = mean_vec / norm
        sims = mat @ mean_vec
        best_idx = int(np.argmax(sims))
        centroids[comm_id] = items[best_idx][0]
    return centroids


def _build_meta(membership: dict[str, int], quality: float | None = None) -> dict[int, dict]:
    counts: dict[int, int] = defaultdict(int)
    for comm_id in membership.values():
        counts[comm_id] += 1
    return {
        comm_id: {"size": size, "quality": quality}
        for comm_id, size in sorted(counts.items())
    }
