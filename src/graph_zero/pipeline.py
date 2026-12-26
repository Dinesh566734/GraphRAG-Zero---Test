"""High-level Graph Zero pipeline orchestrator (Stages 1-5)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from graph_zero.config import AppConfig
from graph_zero.embeddings.encoder import (
    EmbeddingEncoder,
    load_embedding_cache,
    save_embedding_cache,
)
from graph_zero.generation.llm import GroqGenerator
from graph_zero.graph.builder import build_graph
from graph_zero.graph.communities import compute_leiden_communities, find_community_centroids
from graph_zero.graph.index import FaissVectorStore
from graph_zero.graph.store import GraphStore, NetworkXGraphStore, create_graph_store
from graph_zero.ingestion.chunker import RecursiveChunker
from graph_zero.ingestion.dedup import IngestionManifest
from graph_zero.ingestion.loaders import NotionLoader, load_directory
from graph_zero.retrieval.retriever import GraphZeroRetriever
from graph_zero.schemas import ChunkRecord, DocumentRecord, GeneratedAnswer, RetrievedChunk
from graph_zero.visualization.pyvis_viz import render_pyvis_graph

logger = logging.getLogger(__name__)


def _save_chunks(chunks: list[ChunkRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def _load_chunks(path: Path) -> list[ChunkRecord]:
    if not path.exists():
        return []
    chunks: list[ChunkRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(ChunkRecord.model_validate_json(line))
    return chunks


class GraphZeroPipeline:
    """Modular end-to-end GraphRAG pipeline with ZERO LLM extraction."""

    def __init__(self, cfg: AppConfig, graph_store: GraphStore | None = None) -> None:
        self.cfg = cfg
        self.cfg.ensure_dirs()
        self.manifest = IngestionManifest(cfg.paths.manifest_path)
        self.chunker = RecursiveChunker(cfg.ingestion)
        self.encoder = EmbeddingEncoder(cfg.embedding)
        self.graph_store = graph_store or create_graph_store(cfg, fallback_to_networkx=True)
        self.generator = GroqGenerator(api_key=cfg.env.groq_api_key, cfg=cfg.generation)

    def close(self) -> None:
        self.graph_store.close()

    def ingest_and_build(
        self,
        raw_dir: str | Path | None = None,
        include_notion: bool = True,
        force_rebuild: bool = False,
        render_html: bool = True,
    ) -> dict[str, Any]:
        """Run Stages 1 -> 2 -> 3 (strictly zero LLM calls)."""
        source_dir = Path(raw_dir) if raw_dir else self.cfg.paths.raw_dir
        incoming_docs: list[DocumentRecord] = load_directory(
            source_dir,
            supported_extensions=self.cfg.ingestion.supported_extensions,
            remove_headers=self.cfg.ingestion.remove_repeated_headers,
            repeated_line_ratio=self.cfg.ingestion.repeated_line_ratio,
        )

        if include_notion and self.cfg.env.notion_api_key:
            page_ids = self.cfg.env.notion_page_ids
            db_ids = self.cfg.env.notion_database_ids
            if page_ids or db_ids:
                logger.info("Fetching Notion sources (%d pages, %d DBs)...", len(page_ids), len(db_ids))
                notion = NotionLoader(self.cfg.env.notion_api_key)
                incoming_docs.extend(notion.load_sources(page_ids=page_ids, database_ids=db_ids))

        # Deduplicate & version-check
        existing_chunks = _load_chunks(self.cfg.paths.chunks_path) if not force_rebuild else []
        chunks_by_doc: dict[str, list[ChunkRecord]] = {}
        for c in existing_chunks:
            chunks_by_doc.setdefault(c.doc_id, []).append(c)

        new_or_updated_docs: list[DocumentRecord] = []
        skipped = 0
        for doc in incoming_docs:
            action, version = self.manifest.check_status(doc)
            if action == "skip" and not force_rebuild:
                skipped += 1
                continue
            doc.doc_version = version
            doc_chunks = self.chunker.chunk_document(doc)
            chunks_by_doc[doc.doc_id] = doc_chunks
            new_or_updated_docs.append(doc)
            self.manifest.record(doc)

        all_chunks: list[ChunkRecord] = []
        for doc_chunks in chunks_by_doc.values():
            all_chunks.extend(doc_chunks)

        if not all_chunks:
            return {"status": "empty", "docs_ingested": 0, "docs_skipped": skipped, "chunks": 0}

        # Stage 2: Embed (reuse cached vectors when chunk_id matches)
        cached = load_embedding_cache(self.cfg.paths.embeddings_path, self.cfg.paths.embedding_ids_path)
        cache_map: dict[str, np.ndarray] = {}
        if cached and not force_rebuild:
            c_ids, c_vecs = cached
            cache_map = {cid: vec for cid, vec in zip(c_ids, c_vecs)}

        to_encode_idx = [i for i, c in enumerate(all_chunks) if c.chunk_id not in cache_map]
        if to_encode_idx:
            texts = [all_chunks[i].embed_text for i in to_encode_idx]
            new_vecs = self.encoder.encode_passages(texts)
            for idx, vec in zip(to_encode_idx, new_vecs):
                cid = all_chunks[idx].chunk_id
                cache_map[cid] = vec
                all_chunks[idx].embedding_model = self.cfg.embedding.model_name

        ordered_ids = [c.chunk_id for c in all_chunks]
        embeddings = np.vstack([cache_map[cid] for cid in ordered_ids]).astype(np.float32)

        save_embedding_cache(
            ordered_ids,
            embeddings,
            self.cfg.paths.embeddings_path,
            self.cfg.paths.embedding_ids_path,
        )
        _save_chunks(all_chunks, self.cfg.paths.chunks_path)

        # Stage 3: Build FAISS index + algorithmic graph + Leiden communities
        dim = int(embeddings.shape[1])
        use_hnsw = len(all_chunks) >= 50_000
        vector_store = FaissVectorStore(dimension=dim, use_hnsw=use_hnsw)
        vector_store.build(ordered_ids, embeddings)
        vector_store.save(self.cfg.paths.faiss_index_path)

        structural_edges, semantic_edges = build_graph(
            chunks=all_chunks,
            embeddings=embeddings,
            vector_store=vector_store,
            cfg=self.cfg.graph,
            embedding_model=self.cfg.embedding.model_name,
        )
        membership, _ = compute_leiden_communities(
            chunks=all_chunks,
            edges=semantic_edges,
            resolution=self.cfg.graph.leiden_resolution,
        )
        centroids = find_community_centroids(all_chunks, embeddings, membership)
        for c in all_chunks:
            c.community_id = membership.get(c.chunk_id)
        _save_chunks(all_chunks, self.cfg.paths.chunks_path)

        # Persist to GraphStore (Neo4j or NetworkX)
        if new_or_updated_docs:
            self.graph_store.upsert_documents(new_or_updated_docs)
        elif force_rebuild and incoming_docs:
            self.graph_store.upsert_documents(incoming_docs)
        self.graph_store.upsert_chunks(all_chunks)
        self.graph_store.upsert_edges(structural_edges)
        self.graph_store.upsert_edges(semantic_edges)
        self.graph_store.update_communities(membership, centroids=centroids)

        if isinstance(self.graph_store, NetworkXGraphStore):
            self.graph_store.save(self.cfg.paths.graph_pickle_path)

        html_path: str | None = None
        if render_html:
            nx_graph = self.graph_store.to_networkx()
            html_path = str(render_pyvis_graph(nx_graph, self.cfg.paths.graph_html_path))

        stats = self.graph_store.get_stats()
        stats.update(
            {
                "status": "ok",
                "docs_ingested": len(new_or_updated_docs),
                "docs_skipped": skipped,
                "structural_edges": len(structural_edges),
                "semantic_edges_built": len(semantic_edges),
                "embeddings_computed": len(to_encode_idx),
                "graph_html": html_path,
            }
        )
        return stats

    def _load_retriever(self) -> GraphZeroRetriever:
        vector_store = FaissVectorStore.load(self.cfg.paths.faiss_index_path)
        cached = load_embedding_cache(self.cfg.paths.embeddings_path, self.cfg.paths.embedding_ids_path)
        if cached is None:
            raise RuntimeError("Embedding cache missing. Run ingestion first.")
        ids, vecs = cached
        emb_lookup = {cid: vec for cid, vec in zip(ids, vecs)}
        return GraphZeroRetriever(
            vector_store=vector_store,
            graph_store=self.graph_store,
            embedding_lookup=emb_lookup,
            cfg=self.cfg.retrieval,
        )

    def retrieve(
        self,
        query: str,
        strategy: str | None = None,
        token_budget: int | None = None,
    ) -> list[RetrievedChunk]:
        """Run Stage 4 retrieval only (zero LLM calls)."""
        retriever = self._load_retriever()
        q_vec = self.encoder.encode_query(query)
        return retriever.retrieve(q_vec, strategy=strategy, token_budget=token_budget)

    def query(
        self,
        query: str,
        strategy: str | None = None,
        token_budget: int | None = None,
    ) -> GeneratedAnswer:
        """Run Stage 4 retrieval followed by Stage 5 Groq grounded synthesis."""
        mode = strategy or self.cfg.retrieval.strategy
        retrieved = self.retrieve(query, strategy=mode, token_budget=token_budget)
        return self.generator.generate(query=query, retrieved=retrieved, strategy=mode)
