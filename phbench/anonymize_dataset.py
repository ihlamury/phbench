#!/usr/bin/env python3
"""
PHBench — Anonymized Public Dataset Generator

Strips all identifying information from the benchmark split files and produces
public-facing CSVs keyed on a salted SHA-256 hash (anon_id) instead of the
real Product Hunt post ID or slug.

Outputs (public — safe to distribute externally):
    data/benchmark/phbench_public_train.csv
    data/benchmark/phbench_public_validation.csv
    data/benchmark/phbench_public_test.csv
    data/benchmark/phbench_public_sample_submission.csv

Output (private — gitignored, used internally for scoring):
    data/benchmark/phbench_id_mapping.csv   (anon_id → ph_id + slug)

Usage:
    PYTHONPATH=. python phbench/anonymize_dataset.py

Requires PHBENCH_ANON_SALT in .env (or as environment variable).
"""

import hashlib
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from phbench.features import engineer_features

load_dotenv()

BENCHMARK = Path("data/benchmark")

INPUT_FILES = {
    "train":      BENCHMARK / "phbench_train.csv",
    "validation": BENCHMARK / "phbench_validation.csv",
    "test":       BENCHMARK / "phbench_test_features.csv",
}

# Columns stripped from public files — all direct company/post identifiers
# id and slug are replaced by anon_id; everything else is excluded.
IDENTIFYING_COLS = {
    # Direct post identifiers → replaced by anon_id
    "id", "slug",
    # Raw text — searchable and identifying
    "name", "tagline", "description",
    # URLs — direct company link
    "website", "website_resolved", "website_domain", "website_http_code",
    # Maker names — a name string finds the company instantly; rely on maker_count + maker_followers_total instead
    "makers_names",
    # Crunchbase fields — all identify the company directly
    "cb_permalink", "cb_name", "cb_founded_on", "cb_categories", "cb_location",
    "cb_employees", "cb_ipo_status", "cb_operating_status", "cb_num_funding_rounds",
    "cb_raised_any_funding", "cb_raised_pre_seed", "cb_raised_seed", "cb_raised_angel",
    "cb_raised_series_b", "cb_raised_series_c_plus", "cb_went_public",
    "cb_first_seed_date", "cb_first_series_a_date", "cb_first_series_b_date",
    "cb_early_stage_total_usd", "cb_series_a_total_usd", "cb_series_b_total_usd",
    "cb_total_funding_usd",
    # Leaks exact Series A date and amount for positives
    "days_to_series_a",
    # Secondary label columns (keep only the primary binary label)
    "cb_raised_series_a",
}

# Kept in public files (non-identifying):
#   createdAt, featuredAt    — exact timestamps; useful for temporal features
#   makers_ids               — PH integer user IDs (low identifying risk)
#   makers_followers         — numeric follower counts (pipe-separated)

LABEL_COL = "label_series_a_within_18m"


def make_anon_id(ph_id: str, salt: str) -> str:
    """Deterministic 16-char hex ID: sha256(ph_id + salt)."""
    return hashlib.sha256(f"{ph_id}{salt}".encode()).hexdigest()[:16]


def derive_maker_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """Compute maker_count and maker_followers_total from raw pipe-separated columns."""
    def _count(val):
        if pd.isna(val) or str(val).strip() == "":
            return 0
        return len(str(val).split("|"))

    def _sum_followers(val):
        if pd.isna(val) or str(val).strip() == "":
            return 0
        total = 0
        for part in str(val).split("|"):
            try:
                total += float(part.strip())
            except ValueError:
                pass
        return int(total)

    df = df.copy()
    df["maker_count"] = df["makers_ids"].apply(_count)
    df["maker_followers_total"] = df["makers_followers"].apply(_sum_followers)
    return df


def process_split(
    split_name: str,
    df: pd.DataFrame,
    salt: str,
    include_label: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (public_df, mapping_df).
    public_df  — what gets written to phbench_public_{split}.csv
    mapping_df — anon_id, ph_id, slug rows for the private mapping table
    """
    # Compute anon IDs
    df = df.copy()
    anon_ids = df["id"].astype(str).apply(lambda x: make_anon_id(x, salt))

    # Build private mapping
    mapping_df = pd.DataFrame({
        "anon_id": anon_ids,
        "ph_id":   df["id"].astype(str),
        "slug":    df["slug"].astype(str),
        "split":   split_name,
    })

    # Derive maker aggregates before stripping raw columns
    df = derive_maker_aggregates(df)

    # Engineer features (needs raw columns — call before any stripping)
    feats = engineer_features(df)
    feat_cols = [c for c in feats.columns if c != "post_id"]

    # Safe raw columns to carry through
    safe_raw = [
        "quarter", "is_featured",
        "createdAt", "featuredAt",
        "votesCount", "commentsCount", "reviewsCount", "reviewsRating",
        "topics",
        "dailyRank", "weeklyRank", "monthlyRank", "yearlyRank",
        "makers_ids", "makers_followers",
        "maker_count", "maker_followers_total",
        "website_status",
    ]
    # Only keep columns that actually exist in this split
    safe_raw = [c for c in safe_raw if c in df.columns]

    public_df = pd.DataFrame({"anon_id": anon_ids})
    for col in safe_raw:
        public_df[col] = df[col].values
    for col in feat_cols:
        public_df[col] = feats[col].values
    if include_label and LABEL_COL in df.columns:
        public_df[LABEL_COL] = df[LABEL_COL].values

    return public_df, mapping_df


def main():
    salt = os.getenv("PHBENCH_ANON_SALT", "")
    if not salt:
        print("ERROR: PHBENCH_ANON_SALT is not set in .env or environment.")
        print("  Add PHBENCH_ANON_SALT=<random_string> to your .env file.")
        sys.exit(1)

    all_mappings = []
    splits_meta = []

    for split_name, input_path in INPUT_FILES.items():
        if not input_path.exists():
            print(f"SKIP: {input_path} not found")
            continue

        print(f"Processing {split_name} ({input_path}) ...")
        df = pd.read_csv(input_path, dtype=str, low_memory=False)

        include_label = split_name in ("train", "validation")
        public_df, mapping_df = process_split(split_name, df, salt, include_label)

        out_path = BENCHMARK / f"phbench_public_{split_name}.csv"
        public_df.to_csv(out_path, index=False)

        all_mappings.append(mapping_df)
        n_pos = (
            public_df[LABEL_COL].astype(int).sum()
            if include_label and LABEL_COL in public_df.columns
            else None
        )
        splits_meta.append((split_name, len(public_df), n_pos, out_path))

    if not all_mappings:
        print("No splits processed — check that input files exist in data/benchmark/")
        sys.exit(1)

    # Write private mapping table
    mapping_all = pd.concat(all_mappings, ignore_index=True)
    mapping_path = BENCHMARK / "phbench_id_mapping.csv"
    mapping_all.to_csv(mapping_path, index=False)

    # Sanity check: no hash collisions
    n_unique = mapping_all["anon_id"].nunique()
    n_total  = len(mapping_all)
    if n_unique != n_total:
        print(f"WARNING: {n_total - n_unique} hash collision(s) detected! Increase salt entropy.")
    else:
        print(f"No hash collisions ({n_unique} unique anon_ids)")

    # Write sample submission from test set (5 rows, prob=0.0)
    test_pub_path = BENCHMARK / "phbench_public_test.csv"
    if test_pub_path.exists():
        test_pub = pd.read_csv(test_pub_path)
        sample = test_pub[["anon_id"]].head(5).copy()
        sample["series_a_prob"] = 0.0
        sample.to_csv(BENCHMARK / "phbench_public_sample_submission.csv", index=False)
        print(f"Sample submission written: phbench_public_sample_submission.csv")

    # Summary
    print("\n── Summary ──────────────────────────────────────")
    for split_name, n_rows, n_pos, out_path in splits_meta:
        pos_str = f"  {n_pos} positives ({n_pos/n_rows*100:.2f}%)" if n_pos is not None else ""
        print(f"  {split_name:<12} {n_rows:>6} rows{pos_str}")
        print(f"             → {out_path}")
    print(f"  mapping     {n_total:>6} rows → {mapping_path}  [PRIVATE]")
    print("─────────────────────────────────────────────────\n")
    print("Identifying columns removed:")
    sorted_stripped = sorted(IDENTIFYING_COLS)
    for i in range(0, len(sorted_stripped), 5):
        print("  " + ", ".join(sorted_stripped[i:i+5]))


if __name__ == "__main__":
    main()
