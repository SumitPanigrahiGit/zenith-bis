"""
inference.py — Team Zenith | Leader: Sumit Panigrahi
Entry-point script for BIS Standards RAG evaluation.

Usage:
    python inference.py --input hidden_private_dataset.json --output team_results.json
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# ─── Add src/ to path ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag_pipeline import BISRAGEngine


def parse_args():
    parser = argparse.ArgumentParser(
        description="Team Zenith — BIS Standards RAG Inference Script"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input JSON file with queries (list of {id, query})"
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to save output JSON results"
    )
    parser.add_argument(
        "--pdf", default="data/BIS_SP21_Building_Materials.pdf",
        help="Path to BIS SP21 PDF dataset"
    )
    parser.add_argument(
        "--force-rebuild", action="store_true",
        help="Force rebuild of vector index even if cache exists"
    )
    parser.add_argument(
        "--provider", default="anthropic",
        choices=["anthropic", "openai", "ollama"],
        help="LLM provider"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Load input queries ────────────────────────────────────────────────────
    logger.info(f"Loading queries from: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        queries = json.load(f)

    if not isinstance(queries, list):
        logger.error("Input JSON must be a list of {id, query} objects.")
        sys.exit(1)

    logger.info(f"Loaded {len(queries)} queries.")

    # ── Initialize RAG engine ─────────────────────────────────────────────────
    config = {
        "llm_provider": args.provider,
        "top_k_retrieve": 15,
        "top_k_rerank": 5,
        "chunk_size": 300,
        "overlap": 60,
    }
    engine = BISRAGEngine(config=config)

    # ── Ingest PDF (or load cached index) ─────────────────────────────────────
    if not Path(args.pdf).exists():
        logger.warning(
            f"PDF not found at '{args.pdf}'. "
            "Place BIS_SP21_Building_Materials.pdf in the data/ directory."
        )
    else:
        engine.ingest(args.pdf, force_rebuild=args.force_rebuild)

    # ── Run inference ─────────────────────────────────────────────────────────
    results = []
    total_latency = 0.0

    for i, item in enumerate(queries):
        query_id = item.get("id", f"q_{i+1}")
        query_text = item.get("query", "")

        if not query_text:
            logger.warning(f"Empty query for id={query_id}, skipping.")
            results.append({
                "id": query_id,
                "retrieved_standards": [],
                "latency_seconds": 0.0
            })
            continue

        logger.info(f"[{i+1}/{len(queries)}] Processing: {query_text[:80]}...")

        try:
            result = engine.query(query_text)
            entry = {
                "id": query_id,
                "retrieved_standards": result["retrieved_standards"],
                "latency_seconds": result["latency_seconds"]
            }
            total_latency += result["latency_seconds"]
        except Exception as e:
            logger.error(f"Error on query {query_id}: {e}")
            entry = {
                "id": query_id,
                "retrieved_standards": [],
                "latency_seconds": 0.0
            }

        results.append(entry)

    # ── Save output ───────────────────────────────────────────────────────────
    os.makedirs(Path(args.output).parent, exist_ok=True) if Path(args.output).parent.name else None
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    avg_latency = total_latency / len(queries) if queries else 0
    logger.info(f"✅ Done! Results saved to: {args.output}")
    logger.info(f"   Total queries : {len(queries)}")
    logger.info(f"   Avg latency   : {avg_latency:.3f}s per query")


if __name__ == "__main__":
    main()
