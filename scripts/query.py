"""CLI: Run Stage 4 retrieval (and optional Stage 5 Groq answer generation)."""

from __future__ import annotations

import argparse
import json
import logging

from graph_zero.config import load_config
from graph_zero.pipeline import GraphZeroPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Graph Zero.")
    parser.add_argument("query", help="Question to ask")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--strategy", choices=["vector", "ppr", "ppr_mmr", "community_mmr"], default=None)
    parser.add_argument("--token-budget", type=int, default=None)
    parser.add_argument("--retrieve-only", action="store_true", help="Skip Stage 5 LLM call.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    cfg = load_config(args.config)
    pipeline = GraphZeroPipeline(cfg)
    try:
        if args.retrieve_only:
            items = pipeline.retrieve(args.query, strategy=args.strategy, token_budget=args.token_budget)
            print(json.dumps([i.model_dump() for i in items], indent=2))
        else:
            ans = pipeline.query(args.query, strategy=args.strategy, token_budget=args.token_budget)
            print(ans.answer)
            print("\n--- Citations ---")
            print(json.dumps(ans.citations, indent=2))
            if ans.invalid_citations:
                print("\nWARNING - Invalid citations emitted:", ans.invalid_citations)
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
