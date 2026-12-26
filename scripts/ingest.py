"""CLI: Run Stages 1-3 (ingest PDF/DOCX/TXT/MD + Notion, embed, build graph, visualize)."""

from __future__ import annotations

import argparse
import json
import logging

from graph_zero.config import load_config
from graph_zero.pipeline import GraphZeroPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Graph Zero ingestion & graph builder (ZERO LLM).")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--no-notion", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-html", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    pipeline = GraphZeroPipeline(cfg)
    try:
        stats = pipeline.ingest_and_build(
            raw_dir=args.raw_dir,
            include_notion=not args.no_notion,
            force_rebuild=args.force,
            render_html=not args.no_html,
        )
        print(json.dumps(stats, indent=2))
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
