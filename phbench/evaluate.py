#!/usr/bin/env python3
"""
PHBench — Official Evaluation Module

Usage (as module):
    from phbench.evaluate import evaluate_submission
    metrics = evaluate_submission(y_true, y_prob, model_name="MyModel")

Usage (CLI quick-check):
    python phbench/evaluate.py --labels data/benchmark/phbench_test_labels.csv \
                               --submission data/benchmark/phbench_baseline_submission.csv \
                               --model "XGBoost baseline"
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


def precision_at_k(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> float:
    """Precision among the top-k highest-probability predictions."""
    if k <= 0:
        return 0.0
    k = min(k, len(y_prob))
    top_k_idx = np.argsort(y_prob)[::-1][:k]
    return float(np.asarray(y_true)[top_k_idx].mean())


def evaluate_submission(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str = "model",
    print_results: bool = True,
) -> dict:
    """
    Official PHBench evaluation function.

    Args:
        y_true      : array-like of true binary labels (0/1)
        y_prob      : array-like of predicted probabilities for class 1
        model_name  : display name for the output header
        print_results: whether to print the formatted result block

    Returns:
        dict with all metrics
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) != len(y_prob):
        raise ValueError(
            f"Length mismatch: y_true={len(y_true)}, y_prob={len(y_prob)}"
        )
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("y_true must be binary (0/1)")
    if np.any(y_prob < 0) or np.any(y_prob > 1):
        raise ValueError("y_prob values must be in [0.0, 1.0]")

    n_total     = len(y_true)
    n_positives = int(y_true.sum())
    base_rate   = float(y_true.mean())

    y_pred = (y_prob >= 0.5).astype(int)

    p50  = precision_at_k(y_true, y_prob, k=50)
    p100 = precision_at_k(y_true, y_prob, k=100)
    p200 = precision_at_k(y_true, y_prob, k=200)

    # Handle edge cases where only one class is present
    try:
        auc_roc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc_roc = float("nan")

    try:
        avg_prec = float(average_precision_score(y_true, y_prob))
    except ValueError:
        avg_prec = float("nan")

    zero_div = 0.0
    f1   = float(f1_score(y_true, y_pred, zero_division=zero_div))
    prec = float(precision_score(y_true, y_pred, zero_division=zero_div))
    rec  = float(recall_score(y_true, y_pred, zero_division=zero_div))

    metrics = {
        "model_name":       model_name,
        "auc_roc":          auc_roc,
        "avg_precision":    avg_prec,
        "precision_at_50":  p50,
        "precision_at_100": p100,
        "precision_at_200": p200,
        "f1_at_05":         f1,
        "precision_at_05":  prec,
        "recall_at_05":     rec,
        "n_positives":      n_positives,
        "n_total":          n_total,
        "base_rate":        base_rate,
    }

    if print_results:
        _print_metrics(metrics)

    return metrics


def _print_metrics(m: dict):
    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  PHBench Evaluation — {m['model_name']}")
    print(sep)
    print(f"  Dataset         : {m['n_total']:,} posts | "
          f"{m['n_positives']} positives ({m['base_rate']:.2%})")
    print()
    print(f"  PRIMARY METRIC")
    print(f"  AUC-ROC         : {m['auc_roc']:.4f}")
    print()
    print(f"  SECONDARY METRICS")
    print(f"  Avg Precision   : {m['avg_precision']:.4f}")
    n50  = min(50,  m['n_total'])
    n100 = min(100, m['n_total'])
    n200 = min(200, m['n_total'])
    print(f"  Precision@50    : {m['precision_at_50']:.4f}  "
          f"(top {n50} preds, {m['precision_at_50']*n50:.0f} are SA)")
    print(f"  Precision@100   : {m['precision_at_100']:.4f}  "
          f"({m['precision_at_100']*n100:.0f} of top 100 are SA)")
    print(f"  Precision@200   : {m['precision_at_200']:.4f}  "
          f"({m['precision_at_200']*n200:.0f} of top 200 are SA)")
    print()
    print(f"  THRESHOLD METRICS (threshold=0.5)")
    print(f"  F1              : {m['f1_at_05']:.4f}")
    print(f"  Precision       : {m['precision_at_05']:.4f}")
    print(f"  Recall          : {m['recall_at_05']:.4f}")
    print(sep)


# ── CLI quick-check ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PHBench quick evaluator")
    parser.add_argument("--labels",     required=True,
                        help="Path to phbench_test_labels.csv (post_id, label_series_a_within_18m)")
    parser.add_argument("--submission", required=True,
                        help="Path to submission CSV (post_id, series_a_prob)")
    parser.add_argument("--model",      default="model",
                        help="Model name for display")
    args = parser.parse_args()

    labels = pd.read_csv(args.labels)
    sub    = pd.read_csv(args.submission)

    # Align on post_id
    merged = labels.merge(sub, on="post_id", how="left")
    missing = merged["series_a_prob"].isna().sum()
    if missing:
        print(f"WARNING: {missing} post_ids in labels have no prediction — filling with 0.0")
        merged["series_a_prob"] = merged["series_a_prob"].fillna(0.0)

    evaluate_submission(
        y_true=merged["label_series_a_within_18m"].values,
        y_prob=merged["series_a_prob"].values,
        model_name=args.model,
    )
