#!/usr/bin/env python3
"""
PHBench — Submission Scorer & Leaderboard Manager

Scores a submission CSV against the held-out test labels, appends the result
to data/benchmark/leaderboard.csv, re-ranks by AUC-ROC, and prints the full table.

Usage:
    python phbench/score_submission.py \
        --submission data/benchmark/phbench_baseline_submission.csv \
        --team "Vela Research" \
        --model "XGBoost baseline" \
        [--notes "63 features, scale_pos_weight=125"] \
        [--validate-only]          # score but do NOT write to leaderboard

Required file (never share publicly):
    data/benchmark/phbench_test_labels.csv
"""

import argparse
import datetime
from pathlib import Path

import pandas as pd

from phbench.evaluate import evaluate_submission

LABEL_FILE   = Path("data/benchmark/phbench_test_labels.csv")
BOARD_FILE   = Path("data/benchmark/leaderboard.csv")
MAPPING_FILE = Path("data/benchmark/phbench_id_mapping.csv")

BOARD_COLS = [
    "rank",
    "team",
    "model",
    "auc_roc",
    "avg_precision",
    "precision_at_50",
    "precision_at_100",
    "precision_at_200",
    "f1_at_05",
    "n_total",
    "n_positives",
    "submitted_at",
    "notes",
]


def load_and_align(submission_path: str, use_anon: bool = False) -> tuple:
    """Load labels + submission, align on post_id, return (y_true, y_prob).

    If use_anon=True, the submission uses anon_id instead of post_id.
    The private mapping file (phbench_id_mapping.csv) is used to translate
    anon_id → ph_id before joining against the test labels.
    """
    labels = pd.read_csv(LABEL_FILE)
    sub    = pd.read_csv(submission_path)

    if "series_a_prob" not in sub.columns:
        raise ValueError(
            f"Submission must have a 'series_a_prob' column. "
            f"Found: {list(sub.columns)}"
        )

    if use_anon:
        if "anon_id" not in sub.columns:
            raise ValueError(
                "Expected 'anon_id' column in submission when using --anon flag. "
                f"Found: {list(sub.columns)}"
            )
        if not MAPPING_FILE.exists():
            raise FileNotFoundError(
                f"Mapping file not found: {MAPPING_FILE}\n"
                "Run `PYTHONPATH=. python phbench/anonymize_dataset.py` to generate it."
            )
        mapping = pd.read_csv(MAPPING_FILE, dtype=str)
        sub = sub.rename(columns={"anon_id": "anon_id"})
        sub["anon_id"] = sub["anon_id"].astype(str)
        mapping["anon_id"] = mapping["anon_id"].astype(str)
        mapping["ph_id"]   = mapping["ph_id"].astype(str)
        sub = sub.merge(mapping[["anon_id", "ph_id"]], on="anon_id", how="left")
        missing_map = sub["ph_id"].isna().sum()
        if missing_map:
            print(f"WARNING: {missing_map} anon_ids not found in mapping — they will score as 0.0")
        sub = sub.rename(columns={"ph_id": "post_id"})

    # Coerce post_id to str for safe merge
    labels["post_id"] = labels["post_id"].astype(str)
    sub["post_id"]    = sub["post_id"].astype(str)

    merged  = labels.merge(sub[["post_id", "series_a_prob"]], on="post_id", how="left")
    missing = merged["series_a_prob"].isna().sum()
    if missing:
        print(f"WARNING: {missing} post_ids have no prediction — filling with 0.0")
        merged["series_a_prob"] = merged["series_a_prob"].fillna(0.0)

    # Validate range
    if (merged["series_a_prob"] < 0).any() or (merged["series_a_prob"] > 1).any():
        raise ValueError("series_a_prob values must be in [0.0, 1.0]")

    return (
        merged["label_series_a_within_18m"].values,
        merged["series_a_prob"].values,
    )


def append_to_leaderboard(metrics: dict, team: str, model: str, notes: str):
    """Append new row to leaderboard, re-rank, save, return full table."""
    now = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    new_row = {
        "team":             team,
        "model":            model,
        "auc_roc":          round(metrics["auc_roc"],          4),
        "avg_precision":    round(metrics["avg_precision"],    4),
        "precision_at_50":  round(metrics["precision_at_50"],  4),
        "precision_at_100": round(metrics["precision_at_100"], 4),
        "precision_at_200": round(metrics["precision_at_200"], 4),
        "f1_at_05":         round(metrics["f1_at_05"],         4),
        "n_total":          metrics["n_total"],
        "n_positives":      metrics["n_positives"],
        "submitted_at":     now,
        "notes":            notes or "",
    }

    if BOARD_FILE.exists():
        board = pd.read_csv(BOARD_FILE)
    else:
        board = pd.DataFrame(columns=[c for c in BOARD_COLS if c != "rank"])

    board = pd.concat([board, pd.DataFrame([new_row])], ignore_index=True)
    board = board.sort_values("auc_roc", ascending=False).reset_index(drop=True)
    board.insert(0, "rank", range(1, len(board) + 1))

    board.to_csv(BOARD_FILE, index=False)
    return board


def print_leaderboard(board: pd.DataFrame):
    sep = "=" * 100
    print(f"\n{sep}")
    print(f"  PHBench Leaderboard")
    print(sep)
    header = (
        f"  {'Rank':>4}  {'Team':<20}  {'Model':<28}  "
        f"{'AUC-ROC':>7}  {'AvgPrec':>7}  {'P@50':>5}  {'P@100':>6}  "
        f"{'P@200':>6}  {'F1@0.5':>7}  {'Submitted':<20}"
    )
    print(header)
    print("-" * 100)
    for _, row in board.iterrows():
        print(
            f"  {int(row['rank']):>4}  {str(row['team']):<20}  {str(row['model']):<28}  "
            f"{row['auc_roc']:>7.4f}  {row['avg_precision']:>7.4f}  "
            f"{row['precision_at_50']:>5.3f}  {row['precision_at_100']:>6.3f}  "
            f"{row['precision_at_200']:>6.3f}  {row['f1_at_05']:>7.4f}  "
            f"{str(row['submitted_at']):<20}"
        )
    print(sep)
    print(f"  {len(board)} submission(s) total\n")


def main():
    parser = argparse.ArgumentParser(description="PHBench submission scorer")
    parser.add_argument("--submission",    required=True,
                        help="Path to submission CSV (post_id, series_a_prob)")
    parser.add_argument("--team",          default="anonymous",
                        help="Team or author name")
    parser.add_argument("--model",         default="model",
                        help="Short model description")
    parser.add_argument("--notes",         default="",
                        help="Optional notes (features used, hyperparams, etc.)")
    parser.add_argument("--validate-only", action="store_true",
                        help="Score and print metrics but do NOT write to leaderboard")
    parser.add_argument("--anon", action="store_true",
                        help="Submission uses anon_id instead of post_id (public benchmark format)")
    args = parser.parse_args()

    if not LABEL_FILE.exists():
        raise FileNotFoundError(
            f"Label file not found: {LABEL_FILE}\n"
            "This file is private — keep it out of version control."
        )

    print(f"Scoring: {args.submission}" + (" (anon_id mode)" if args.anon else ""))
    y_true, y_prob = load_and_align(args.submission, use_anon=args.anon)

    metrics = evaluate_submission(
        y_true=y_true,
        y_prob=y_prob,
        model_name=f"{args.team} / {args.model}",
    )

    if args.validate_only:
        print("\n--validate-only flag set: leaderboard NOT updated.")
        return

    board = append_to_leaderboard(
        metrics=metrics,
        team=args.team,
        model=args.model,
        notes=args.notes,
    )
    print_leaderboard(board)
    print(f"Leaderboard saved to: {BOARD_FILE}")


if __name__ == "__main__":
    main()
