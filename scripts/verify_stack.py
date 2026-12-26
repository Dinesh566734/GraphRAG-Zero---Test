"""End-to-end verification script for Graph Zero (never prints secret values)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from graph_zero.config import load_config
from graph_zero.graph.index import FaissVectorStore
from graph_zero.pipeline import GraphZeroPipeline


def check_torch() -> dict:
    try:
        import torch

        return {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        return {"error": str(exc)}


def check_notion(api_key: str | None) -> dict:
    if not api_key or "your_" in api_key:
        return {"status": "skipped", "reason": "NOTION_API_KEY not configured"}
    try:
        from notion_client import Client

        client = Client(auth=api_key)
        me = client.users.me()
        search = client.search(page_size=20)
        items = []
        for obj in search.get("results", []):
            otype = obj.get("object")
            title = ""
            if otype == "page":
                for prop in obj.get("properties", {}).values():
                    if prop.get("type") == "title":
                        title = "".join(t.get("plain_text", "") for t in prop.get("title", []))
                        break
            elif otype == "database":
                title = "".join(t.get("plain_text", "") for t in obj.get("title", []))
            items.append({"type": otype, "id": obj.get("id"), "title": title or "(untitled)"})
        return {
            "status": "ok",
            "bot_name": me.get("name"),
            "accessible_count": len(items),
            "accessible_items": items,
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def check_faiss_and_embeddings(cfg) -> dict:
    try:
        vs = FaissVectorStore.load(cfg.paths.faiss_index_path)
        vecs = np.load(cfg.paths.embeddings_path)
        norms = np.linalg.norm(vecs, axis=1)
        chunks_lines = sum(1 for _ in Path(cfg.paths.chunks_path).open("r", encoding="utf-8"))
        return {
            "status": "ok",
            "faiss_vectors": len(vs.chunk_ids),
            "embeddings_shape": list(vecs.shape),
            "chunks_jsonl_lines": chunks_lines,
            "norm_min": round(float(norms.min()), 6),
            "norm_max": round(float(norms.max()), 6),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def main() -> None:
    cfg = load_config()
    report: dict = {}

    report["torch"] = check_torch()
    report["notion"] = check_notion(cfg.env.notion_api_key)
    report["faiss_embeddings"] = check_faiss_and_embeddings(cfg)

    pipeline = GraphZeroPipeline(cfg)
    try:
        report["graph_stats"] = pipeline.graph_store.get_stats()

        # Sample retrieval across all 4 strategies (ZERO LLM)
        sample_query = "What are the Qu and what did they do to humanity?"
        strategies = {}
        for mode in ("vector", "ppr", "ppr_mmr", "community_mmr"):
            t0 = time.perf_counter()
            items = pipeline.retrieve(sample_query, strategy=mode, token_budget=1500)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            strategies[mode] = {
                "chunks": len(items),
                "tokens": sum(i.chunk.token_count for i in items),
                "latency_ms": ms,
                "communities": sorted({i.chunk.community_id for i in items if i.chunk.community_id is not None}),
            }
        report["retrieval_strategies"] = strategies

        # Single live Groq Stage 5 smoke test
        t0 = time.perf_counter()
        try:
            ans = pipeline.query(sample_query, strategy="community_mmr", token_budget=1500)
            report["groq_smoke_test"] = {
                "status": "ok",
                "model": ans.model,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "abstained": ans.abstained,
                "citations_count": len(ans.citations),
                "invalid_citations": ans.invalid_citations,
                "answer_preview": ans.answer[:320],
            }
        except Exception as exc:
            report["groq_smoke_test"] = {
                "status": "error",
                "configured_model": pipeline.generator.cfg.model,
                "error": str(exc),
                "note": "Try setting GROQ_MODEL=openai/gpt-oss-120b in .env",
            }
            # Verify live generation with fallback model available on this account
            orig_model = pipeline.generator.cfg.model
            pipeline.generator.cfg.model = "openai/gpt-oss-120b"
            try:
                t1 = time.perf_counter()
                ans = pipeline.query(sample_query, strategy="community_mmr", token_budget=1500)
                report["groq_fallback_test"] = {
                    "status": "ok",
                    "model": ans.model,
                    "latency_ms": round((time.perf_counter() - t1) * 1000, 1),
                    "abstained": ans.abstained,
                    "citations_count": len(ans.citations),
                    "invalid_citations": ans.invalid_citations,
                    "answer_preview": ans.answer[:320],
                }
            finally:
                pipeline.generator.cfg.model = orig_model
    finally:
        pipeline.close()

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
