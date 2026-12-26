"""FastAPI REST API and minimal zero-build Q&A UI for Graph Zero."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from graph_zero.config import load_config
from graph_zero.pipeline import GraphZeroPipeline
from graph_zero.schemas import GeneratedAnswer

_STATIC_DIR = Path(__file__).parent / "static"
_pipeline: GraphZeroPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    cfg = load_config()
    _pipeline = GraphZeroPipeline(cfg)
    try:
        yield
    finally:
        if _pipeline is not None:
            _pipeline.close()
            _pipeline = None


app = FastAPI(
    title="Graph Zero API",
    version="0.1.0",
    description="Zero-LLM-Extraction GraphRAG with Neo4j, FAISS, Leiden, PPR, MMR, and Groq.",
    lifespan=lifespan,
)

# Mount PyVis local assets directory if generated alongside graph.html
_pyvis_lib = Path("lib")
if _pyvis_lib.exists() and _pyvis_lib.is_dir():
    app.mount("/lib", StaticFiles(directory=str(_pyvis_lib)), name="pyvis-lib")


def _get_pipeline() -> GraphZeroPipeline:
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialized.")
    return _pipeline


class IngestRequest(BaseModel):
    raw_dir: str | None = None
    include_notion: bool = True
    force_rebuild: bool = False
    render_html: bool = True


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    strategy: Literal["vector", "ppr", "ppr_mmr", "community_mmr"] | None = None
    token_budget: int | None = Field(default=None, ge=100, le=16000)


@app.get("/", include_in_schema=False)
def ui_index() -> FileResponse:
    index_file = _STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI file not found.")
    return FileResponse(index_file)


@app.get("/graph", include_in_schema=False)
def ui_graph() -> FileResponse:
    graph_file = _get_pipeline().cfg.paths.graph_html_path
    if not graph_file.exists():
        raise HTTPException(status_code=404, detail="graph.html not generated yet. Run ingestion first.")
    return FileResponse(graph_file)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/graph/stats")
def graph_stats() -> dict:
    return _get_pipeline().graph_store.get_stats()


@app.get("/documents")
def list_documents() -> list[dict]:
    return _get_pipeline().manifest.list_documents()


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict:
    try:
        return _get_pipeline().ingest_and_build(
            raw_dir=req.raw_dir,
            include_notion=req.include_notion,
            force_rebuild=req.force_rebuild,
            render_html=req.render_html,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/retrieve")
def retrieve_only(req: QueryRequest) -> dict:
    try:
        results = _get_pipeline().retrieve(
            query=req.query,
            strategy=req.strategy,
            token_budget=req.token_budget,
        )
        return {
            "query": req.query,
            "count": len(results),
            "results": [r.model_dump() for r in results],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/query", response_model=GeneratedAnswer)
def query(req: QueryRequest) -> GeneratedAnswer:
    try:
        return _get_pipeline().query(
            query=req.query,
            strategy=req.strategy,
            token_budget=req.token_budget,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
