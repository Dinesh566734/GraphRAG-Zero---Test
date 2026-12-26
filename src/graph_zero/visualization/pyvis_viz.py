"""Render the Graph Zero semantic chunk graph as an interactive PyVis HTML file."""

from __future__ import annotations

from pathlib import Path

import networkx as nx

_PALETTE = [
    "#4E79A7",
    "#F28E2B",
    "#E15759",
    "#76B7B2",
    "#59A14F",
    "#EDC948",
    "#B07AA1",
    "#FF9DA7",
    "#9C755F",
    "#BAB0AC",
]


def render_pyvis_graph(
    graph: nx.Graph,
    output_path: str | Path = "data/artifacts/graph.html",
    max_nodes: int = 300,
) -> Path:
    """Export an interactive HTML graph colored by Leiden community ID."""
    from pyvis.network import Network

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Cap large graphs to keep browser rendering snappy
    if graph.number_of_nodes() > max_nodes:
        top_nodes = sorted(graph.degree, key=lambda kv: kv[1], reverse=True)[:max_nodes]
        view = graph.subgraph([nid for nid, _ in top_nodes]).copy()
    else:
        view = graph

    net = Network(height="800px", width="100%", bgcolor="#0f172a", font_color="#e2e8f0")
    net.barnes_hut(gravity=-2800, central_gravity=0.3, spring_length=140, spring_strength=0.04)

    for node_id, attrs in view.nodes(data=True):
        comm_id = attrs.get("community_id")
        color = _PALETTE[comm_id % len(_PALETTE)] if isinstance(comm_id, int) else "#64748b"
        title_doc = attrs.get("title", "")
        chunk_idx = attrs.get("chunk_index", 0)
        preview = (attrs.get("text_preview", "") or "").replace("<", "&lt;").replace(">", "&gt;")
        tooltip = (
            f"<b>{title_doc}</b> (chunk {chunk_idx})<br>"
            f"ID: {node_id}<br>Community: {comm_id}<br><br>{preview}..."
        )
        degree = view.degree(node_id)
        size = max(10, min(36, 10 + degree * 2))
        net.add_node(
            node_id,
            label=f"{str(title_doc)[:18]}#{chunk_idx}",
            title=tooltip,
            color=color,
            size=size,
        )

    for u, v, attrs in view.edges(data=True):
        et = attrs.get("edge_type", "SIMILAR_TO")
        weight = float(attrs.get("weight", 1.0))
        if et == "NEXT_CHUNK":
            net.add_edge(u, v, color="#475569", width=1.0, dashes=True, title="NEXT_CHUNK")
        else:
            sim = attrs.get("cosine_sim")
            label = f"SIMILAR_TO ({sim:.3f})" if sim is not None else f"SIMILAR_TO ({weight:.3f})"
            net.add_edge(
                u,
                v,
                color="#38bdf8" if attrs.get("is_mutual") else "#94a3b8",
                width=max(1.0, weight * 4.0),
                title=label,
            )

    net.write_html(str(out), notebook=False)
    return out
