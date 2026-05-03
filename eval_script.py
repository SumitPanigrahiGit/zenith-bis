"""
eval_script.py — Team Zenith | Leader: Sumit Panigrahi
Evaluation script: Hit Rate @3, MRR @5, Avg Latency

Usage:
    python eval_script.py --predictions team_results.json --ground_truth public_test_set.json
"""

import argparse
import json
import sys


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compute_metrics(predictions: list, ground_truth: list) -> dict:
    """
    predictions: list of {id, retrieved_standards, latency_seconds}
    ground_truth: list of {id, query, expected_standards}
    """
    # Build lookup dicts
    pred_map = {item["id"]: item for item in predictions}
    gt_map   = {item["id"]: item for item in ground_truth}

    ids = list(gt_map.keys())
    n = len(ids)

    if n == 0:
        print("No ground-truth queries found.")
        sys.exit(1)

    hit_count = 0        # For Hit Rate @3
    mrr_sum   = 0.0      # For MRR @5
    total_latency = 0.0

    for qid in ids:
        gt_item   = gt_map[qid]
        pred_item = pred_map.get(qid)

        expected = set(s.strip() for s in gt_item.get("expected_standards", []))
        retrieved = pred_item.get("retrieved_standards", []) if pred_item else []
        latency   = pred_item.get("latency_seconds", 0.0) if pred_item else 0.0

        total_latency += latency

        # Hit Rate @3: at least 1 expected in top-3
        top3 = [s.strip() for s in retrieved[:3]]
        if expected & set(top3):
            hit_count += 1

        # MRR @5: reciprocal rank of first hit in top-5
        top5 = [s.strip() for s in retrieved[:5]]
        for rank, std in enumerate(top5, start=1):
            if std in expected:
                mrr_sum += 1.0 / rank
                break

    hit_rate = (hit_count / n) * 100
    mrr      = mrr_sum / n
    avg_lat  = total_latency / n

    return {
        "hit_rate_at_3":   round(hit_rate, 2),
        "mrr_at_5":        round(mrr, 4),
        "avg_latency_sec": round(avg_lat, 4),
        "num_queries":     n,
        "hits":            hit_count,
    }


def main():
    parser = argparse.ArgumentParser(description="BIS RAG Evaluation — Team Zenith")
    parser.add_argument("--predictions",  required=True, help="Path to predictions JSON")
    parser.add_argument("--ground_truth", required=True, help="Path to ground truth JSON")
    args = parser.parse_args()

    predictions  = load_json(args.predictions)
    ground_truth = load_json(args.ground_truth)

    metrics = compute_metrics(predictions, ground_truth)

    print("\n" + "="*50)
    print("  TEAM ZENITH — Evaluation Results")
    print("="*50)
    print(f"  Queries Evaluated : {metrics['num_queries']}")
    print(f"  Hit Rate @3       : {metrics['hit_rate_at_3']:.2f}%   (target >80%)")
    print(f"  MRR @5            : {metrics['mrr_at_5']:.4f}     (target >0.7)")
    print(f"  Avg Latency       : {metrics['avg_latency_sec']:.4f}s   (target <5s)")
    print("="*50 + "\n")

    # Save metrics summary
    with open("data/eval_results.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Results saved to data/eval_results.json")


if __name__ == "__main__":
    main()
