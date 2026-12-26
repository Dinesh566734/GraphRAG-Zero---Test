"""Core canonical data models shared across all pipeline stages."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_doc_id(source_uri: str) -> str:
    return sha256_text(source_uri)[:16]


def make_chunk_id(doc_id: str, doc_version: int, char_start: int, char_end: int) -> str:
    return sha256_text(f"{doc_id}:{doc_version}:{char_start}:{char_end}")[:16]


class DocumentSection(BaseModel):
    """A structural section extracted deterministically from a source document."""

    text: str
    heading_path: str = ""
    page_or_section: str = ""
    char_start: int = 0
    char_end: int = 0


class DocumentRecord(BaseModel):
    """Canonical representation of an ingested source document."""

    doc_id: str
    source_uri: str
    title: str
    doc_type: Literal["pdf", "docx", "txt", "md", "notion"]
    content_hash: str
    doc_version: int = 1
    raw_text: str
    sections: list[DocumentSection] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now_iso)
    ingested_at: str = Field(default_factory=utc_now_iso)
    is_active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    """Canonical representation of a graph node (document chunk)."""

    chunk_id: str
    doc_id: str
    doc_version: int
    source_uri: str
    title: str
    doc_type: str
    chunk_index: int
    text: str
    embed_text: str
    heading_path: str = ""
    page_or_section: str = ""
    char_start: int
    char_end: int
    token_count: int
    embedding_model: str = ""
    community_id: int | None = None
    pagerank_global: float = 0.0
    is_active: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    """Edge connecting chunks or documents."""

    source: str
    target: str
    edge_type: Literal["SIMILAR_TO", "NEXT_CHUNK", "PART_OF"]
    weight: float = 1.0
    cosine_sim: float | None = None
    method: str = "structural"
    is_mutual: bool = False
    is_cross_doc: bool = False
    embedding_model: str = ""
    graph_version: int = 1
    created_at: str = Field(default_factory=utc_now_iso)


class RetrievedChunk(BaseModel):
    """A chunk returned by Stage 4 retrieval with full scoring & provenance."""

    chunk: ChunkRecord
    vector_score: float = 0.0
    ppr_score: float = 0.0
    hybrid_score: float = 0.0
    selection_reason: str = "seed"


class GeneratedAnswer(BaseModel):
    """Final Stage 5 output after grounded synthesis."""

    query: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    abstained: bool = False
    strategy: str = ""
    model: str = ""
    evidence_count: int = 0
    used_tokens: int = 0
