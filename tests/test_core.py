"""Unit and integration tests for Graph Zero (zero LLM calls required)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graph_zero.config import GraphConfig, IngestionConfig, RetrievalConfig
from graph_zero.embeddings.encoder import l2_normalize
from graph_zero.generation.llm import GroqGenerator
from graph_zero.generation.prompt import ABSTENTION_TEXT, build_evidence_context, extract_citations
from graph_zero.graph.builder import build_graph
from graph_zero.graph.communities import compute_leiden_communities, find_community_centroids
from graph_zero.graph.index import FaissVectorStore
from graph_zero.graph.store import NetworkXGraphStore
from graph_zero.ingestion.chunker import RecursiveChunker
from graph_zero.ingestion.cleaner import clean_text, remove_repeated_lines
from graph_zero.ingestion.dedup import IngestionManifest
from graph_zero.ingestion.loaders import load_markdown, load_txt
from graph_zero.retrieval.mmr import select_with_mmr
from graph_zero.retrieval.ppr import compute_weighted_ppr
from graph_zero.retrieval.retriever import GraphZeroRetriever
from graph_zero.schemas import ChunkRecord, RetrievedChunk


def _synthetic_chunks(n: int = 12) -> tuple[list[ChunkRecord], np.ndarray]:
    rng = np.random.default_rng(42)
    dim = 16
    # Two clear topic clusters in embedding space
    c1 = rng.normal(loc=1.0, scale=0.1, size=(n // 2, dim))
    c2 = rng.normal(loc=-1.0, scale=0.1, size=(n - n // 2, dim))
    vecs = l2_normalize(np.vstack([c1, c2]).astype(np.float32))

    chunks: list[ChunkRecord] = []
    for i in range(n):
        doc_id = "doc_a" if i < n // 2 else "doc_b"
        chunks.append(
            ChunkRecord(
                chunk_id=f"c_{i:02d}",
                doc_id=doc_id,
                doc_version=1,
                source_uri=f"file:///{doc_id}.md",
                title=f"Document {doc_id}",
                doc_type="md",
                chunk_index=i if doc_id == "doc_a" else i - n // 2,
                text=f"Chunk {i} content about topic {'alpha' if i < n // 2 else 'beta'}.",
                embed_text=f"Chunk {i} content.",
                char_start=i * 20,
                char_end=i * 20 + 18,
                token_count=20,
            )
        )
    return chunks, vecs


def test_cleaner_and_repeated_headers() -> None:
    dirty = "Hello\x00   world\r\n\r\n\r\n\r\nNext   line"
    assert clean_text(dirty) == "Hello world\n\nNext line"

    pages = [
        "CONFIDENTIAL FOOTER\nPage 1 body text",
        "CONFIDENTIAL FOOTER\nPage 2 body text",
        "CONFIDENTIAL FOOTER\nPage 3 body text",
        "Other\nPage 4 body text",
    ]
    cleaned = remove_repeated_lines(pages, ratio=0.6)
    assert all("CONFIDENTIAL FOOTER" not in p for p in cleaned)


def test_loaders_chunker_and_manifest(tmp_path: Path) -> None:
    md_file = tmp_path / "sample.md"
    md_file.write_text("# Arch\n\nIntro paragraph.\n\n## Auth\n\nJWT token flow " * 15, encoding="utf-8")
    txt_file = tmp_path / "note.txt"
    txt_file.write_text("Plain text document.", encoding="utf-8")

    doc_md = load_markdown(md_file)
    doc_txt = load_txt(txt_file)
    assert doc_md.doc_type == "md"
    assert doc_txt.doc_type == "txt"

    manifest = IngestionManifest(tmp_path / "manifest.sqlite")
    action, ver = manifest.check_status(doc_md)
    assert (action, ver) == ("new", 1)
    manifest.record(doc_md)
    action2, ver2 = manifest.check_status(doc_md)
    assert (action2, ver2) == ("skip", 1)

    chunker = RecursiveChunker(
        IngestionConfig(target_chunk_tokens=40, max_chunk_tokens=80, min_chunk_tokens=5, chunk_overlap_tokens=8)
    )
    chunks = chunker.chunk_document(doc_md)
    assert len(chunks) >= 2
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.doc_id == doc_md.doc_id for c in chunks)
    assert all(c.heading_path for c in chunks)


def test_faiss_graph_leiden_and_retrieval() -> None:
    chunks, vecs = _synthetic_chunks(12)
    vs = FaissVectorStore(dimension=vecs.shape[1])
    vs.build([c.chunk_id for c in chunks], vecs)

    gcfg = GraphConfig(
        similarity_threshold=0.5,
        fallback_threshold=0.3,
        k_candidates=6,
        k_mutual=5,
        max_semantic_degree=5,
        exclude_adjacent_same_doc=False,
    )
    struct_edges, sem_edges = build_graph(chunks, vecs, vs, gcfg, embedding_model="synthetic")
    assert struct_edges
    assert sem_edges
    assert all(e.source != e.target for e in sem_edges)
    assert all(e.source < e.target for e in sem_edges)  # canonical undirected

    membership, meta = compute_leiden_communities(chunks, sem_edges, resolution=1.0)
    assert len(membership) == len(chunks)
    assert len(meta) >= 2

    centroids = find_community_centroids(chunks, vecs, membership)
    assert len(centroids) == len(meta)

    store = NetworkXGraphStore()
    store.upsert_chunks(chunks)
    store.upsert_edges(struct_edges)
    store.upsert_edges(sem_edges)
    store.update_communities(membership, centroids=centroids)

    sub = store.get_k_hop_subgraph(["c_00"], k=2)
    assert "c_00" in sub
    ppr = compute_weighted_ppr(sub, {"c_00": 1.0}, alpha=0.25)
    assert abs(sum(ppr.values()) - 1.0) < 1e-4

    emb_lookup = {c.chunk_id: v for c, v in zip(chunks, vecs)}
    retriever = GraphZeroRetriever(
        vector_store=vs,
        graph_store=store,
        embedding_lookup=emb_lookup,
        cfg=RetrievalConfig(top_seeds=4, min_seed_similarity=0.1, token_budget=100),
    )

    for mode in ("vector", "ppr", "ppr_mmr", "community_mmr"):
        results = retriever.retrieve(vecs[0], strategy=mode)
        assert results
        assert sum(r.chunk.token_count for r in results) <= 100


def test_mmr_respects_token_budget() -> None:
    chunks, vecs = _synthetic_chunks(6)
    lookup = {c.chunk_id: v for c, v in zip(chunks, vecs)}
    cands = [RetrievedChunk(chunk=c, hybrid_score=1.0 - i * 0.05) for i, c in enumerate(chunks)]
    picked = select_with_mmr(cands, lookup, token_budget=45, mmr_lambda=0.7)
    assert len(picked) == 2
    assert sum(p.chunk.token_count for p in picked) <= 45


def test_citations_and_empty_abstention() -> None:
    chunks, _ = _synthetic_chunks(2)
    items = [RetrievedChunk(chunk=c, hybrid_score=0.9) for c in chunks]
    ctx, reg = build_evidence_context(items)
    assert "[E1]" in ctx and "[E2]" in ctx

    valid, invalid = extract_citations("Claim [E1] and [E99] and \u3010E2\u3011.", reg)
    assert [v["label"] for v in valid] == ["E1", "E2"]
    assert invalid == ["E99"]

    gen = GroqGenerator(api_key=None)
    ans = gen.generate("Question?", retrieved=[], strategy="community_mmr")
    assert ans.abstained is True
    assert ans.answer == ABSTENTION_TEXT
