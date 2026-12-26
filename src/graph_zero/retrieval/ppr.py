"""Weighted Personalized PageRank over local k-hop subgraphs (zero LLM)."""

from __future__ import annotations

import networkx as nx


def compute_weighted_ppr(
    subgraph: nx.Graph,
    personalization: dict[str, float],
    alpha: float = 0.25,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Compute Personalized PageRank with restart probability `alpha`.

    Higher `alpha` keeps probability mass closer to vector seed nodes.
    """
    if subgraph.number_of_nodes() == 0:
        return {}

    valid_pers = {nid: max(0.0, float(score)) for nid, score in personalization.items() if nid in subgraph}
    total = sum(valid_pers.values())
    if total <= 1e-12:
        n = subgraph.number_of_nodes()
        valid_pers = {nid: 1.0 / n for nid in subgraph.nodes()}
    else:
        valid_pers = {nid: score / total for nid, score in valid_pers.items()}

    if subgraph.number_of_edges() == 0:
        return valid_pers

    damping = max(0.0, min(1.0, 1.0 - alpha))
    try:
        return nx.pagerank(
            subgraph,
            alpha=damping,
            personalization=valid_pers,
            max_iter=max_iter,
            tol=tol,
            weight="weight",
        )
    except nx.PowerIterationFailedConvergence:
        return nx.pagerank(
            subgraph,
            alpha=damping,
            personalization=valid_pers,
            max_iter=max_iter * 3,
            tol=tol * 10,
            weight="weight",
        )
