"""Typed configuration loader for Graph Zero."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class PathsConfig(BaseModel):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("data/artifacts")
    manifest_path: Path = Path("data/processed/manifest.sqlite")
    chunks_path: Path = Path("data/processed/chunks.jsonl")
    embeddings_path: Path = Path("data/processed/embeddings.npy")
    embedding_ids_path: Path = Path("data/processed/embedding_ids.json")
    faiss_index_path: Path = Path("data/artifacts/faiss.index")
    graph_pickle_path: Path = Path("data/artifacts/graph.pkl")
    graph_html_path: Path = Path("data/artifacts/graph.html")


class IngestionConfig(BaseModel):
    supported_extensions: list[str] = Field(default_factory=lambda: [".pdf", ".docx", ".txt", ".md"])
    remove_repeated_headers: bool = True
    repeated_line_ratio: float = 0.6
    min_chunk_tokens: int = 40
    target_chunk_tokens: int = 380
    max_chunk_tokens: int = 512
    chunk_overlap_tokens: int = 50
    inject_heading_context: bool = True


class EmbeddingConfig(BaseModel):
    model_name: str = "BAAI/bge-base-en-v1.5"
    dimension: int = 768
    batch_size: int = 64
    device: str = "auto"
    normalize_embeddings: bool = True
    query_instruction: str = "Represent this sentence for searching relevant passages: "


class GraphConfig(BaseModel):
    backend: Literal["neo4j", "networkx"] = "neo4j"
    similarity_threshold: float = 0.62
    fallback_threshold: float = 0.50
    k_candidates: int = 20
    k_mutual: int = 10
    max_semantic_degree: int = 15
    weight_power: float = 1.0
    exclude_adjacent_same_doc: bool = True
    leiden_resolution: float = 1.0
    leiden_recompute_delta: float = 0.05


class RetrievalConfig(BaseModel):
    strategy: Literal["vector", "ppr", "ppr_mmr", "community_mmr"] = "community_mmr"
    top_seeds: int = 15
    subgraph_hops: int = 2
    ppr_alpha: float = 0.25
    ppr_max_iter: int = 100
    ppr_tol: float = 1e-6
    hybrid_eta: float = 0.55
    pool_size: int = 40
    mmr_lambda: float = 0.72
    community_penalty: float = 0.05
    include_adjacent_chunk: bool = False
    token_budget: int = 4000
    min_seed_similarity: float = 0.35


class GenerationConfig(BaseModel):
    provider: str = "groq"
    model: str = "openai/gpt-oss-120b"
    temperature: float = 0.1
    max_tokens: int = 1024


class EnvConfig(BaseModel):
    groq_api_key: str | None = None
    groq_model: str | None = None
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str | None = None
    neo4j_database: str = "neo4j"
    notion_api_key: str | None = None
    notion_page_ids: list[str] = Field(default_factory=list)
    notion_database_ids: list[str] = Field(default_factory=list)


class AppConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    env: EnvConfig = Field(default_factory=EnvConfig)

    def ensure_dirs(self) -> None:
        self.paths.raw_dir.mkdir(parents=True, exist_ok=True)
        self.paths.processed_dir.mkdir(parents=True, exist_ok=True)
        self.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)


def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def load_config(config_path: str | Path = "configs/default.yaml") -> AppConfig:
    """Load YAML config merged with environment variables from .env."""
    load_dotenv()
    path = Path(config_path)
    raw: dict = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    env = EnvConfig(
        groq_api_key=os.getenv("GROQ_API_KEY") or None,
        groq_model=os.getenv("GROQ_MODEL") or None,
        neo4j_uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_username=os.getenv("NEO4J_USERNAME", "neo4j"),
        neo4j_password=os.getenv("NEO4J_PASSWORD") or None,
        neo4j_database=os.getenv("NEO4J_DATABASE", "neo4j"),
        notion_api_key=os.getenv("NOTION_API_KEY") or None,
        notion_page_ids=_split_csv(os.getenv("NOTION_PAGE_IDS")),
        notion_database_ids=_split_csv(os.getenv("NOTION_DATABASE_IDS")),
    )
    cfg = AppConfig(**raw, env=env)
    if env.groq_model:
        cfg.generation.model = env.groq_model
    return cfg
