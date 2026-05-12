#!/usr/bin/env python3
"""
PHBench — Stratified Train/Validation/Test Split

Company-level grouping: all posts from the same cb_permalink go into the
same split to prevent company-level leakage. Unmatched posts (cb_permalink
null) are each treated as their own group.

Stratification dimensions:
  year_bucket  : pre_covid | covid_boom | vc_winter | ai_era
  topic_bucket : is_ai | is_fintech | is_devtools | other
  label        : 0 | 1

Split ratios: 70% train / 10% validation / 20% test

Usage:
  python phbench/split_dataset.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit

SEED = 42
np.random.seed(SEED)

IN_FILE  = Path("data/benchmark/ph_dataset_cb_featured.csv")
OUT_DIR  = Path("data/benchmark")

# Columns that must NOT appear in the public test features file
LABEL_COLS = [
    "label_series_a_within_18m",
    "cb_raised_series_a",
    "cb_raised_series_b",
    "cb_raised_series_c_plus",
    "cb_raised_any_funding",
    "cb_raised_pre_seed",
    "cb_raised_seed",
    "cb_raised_angel",
    "cb_went_public",
]
FUNDING_DATE_COLS = [
    "cb_first_seed_date",
    "cb_first_series_a_date",
    "cb_first_series_b_date",
    "days_to_series_a",
    "cb_series_a_total_usd",
    "cb_series_b_total_usd",
    "cb_early_stage_total_usd",
    "cb_total_funding_usd",
    "cb_num_funding_rounds",
]

PRIVATE_COLS = LABEL_COLS + FUNDING_DATE_COLS


def year_bucket(year):
    if year <= 2019:               return "pre_covid"
    if year <= 2021:               return "covid_boom"
    if year <= 2023:               return "vc_winter"
    return                                "ai_era"


def topic_bucket(topics: str) -> str:
    t = str(topics).lower()
    if "artificial intelligence" in t or "machine learning" in t:
        return "is_ai"
    if "fintech" in t or "payments" in t:
        return "is_fintech"
    if "developer tools" in t or " api" in t or t.startswith("api"):
        return "is_devtools"
    return "other"


def main():
    print("Loading dataset...")
    df = pd.read_csv(IN_FILE, dtype=str, low_memory=False)
    print(f"  Loaded {len(df):,} posts, {len(df.columns)} columns")

    # ── Build label ────────────────────────────────────────────────────────────
    days = pd.to_numeric(df["days_to_series_a"], errors="coerce")
    df["label_series_a_within_18m"] = (
        (df["cb_raised_series_a"] == "1") & days.between(0, 548)
    ).astype(int)

    n_pos = df["label_series_a_within_18m"].sum()
    print(f"  Positives: {n_pos:,} / {len(df):,} ({n_pos/len(df)*100:.3f}%)")

    # ── Derived fields for stratification ─────────────────────────────────────
    df["_year"] = pd.to_numeric(
        df["createdAt"].str[:4], errors="coerce"
    ).fillna(2022).astype(int)
    df["_year_bucket"]  = df["_year"].apply(year_bucket)
    df["_topic_bucket"] = df["topics"].apply(topic_bucket)

    # ── Company-level grouping ─────────────────────────────────────────────────
    # Posts with a cb_permalink → group by that permalink
    # Posts without → each is its own group (unique key)
    df["_group"] = df["cb_permalink"].fillna("")
    no_match_mask = df["_group"] == ""
    # Assign each unmatched post a unique synthetic group
    n_unmatched = no_match_mask.sum()
    df.loc[no_match_mask, "_group"] = [
        f"__unmatched_{i}" for i in range(n_unmatched)
    ]

    # ── Build group-level DataFrame for splitting ──────────────────────────────
    # For each group: take the row with the highest-funded post
    # (or label=1 if any post in group has label=1)
    group_df = (
        df.groupby("_group")
        .agg(
            label        = ("label_series_a_within_18m", "max"),
            year_bucket  = ("_year_bucket",  lambda x: x.mode().iloc[0]),
            topic_bucket = ("_topic_bucket", lambda x: x.mode().iloc[0]),
            n_posts      = ("id",            "count"),
        )
        .reset_index()
    )

    group_df["strat_key"] = (
        group_df["year_bucket"] + "|" +
        group_df["topic_bucket"] + "|" +
        group_df["label"].astype(str)
    )

    print(f"\n  Groups total     : {len(group_df):,}")
    print(f"  Positive groups  : {group_df['label'].sum():,}")
    print(f"  Strat keys       : {group_df['strat_key'].nunique()}")

    # ── Check strata have enough groups for splitting ──────────────────────────
    strat_counts = group_df["strat_key"].value_counts()
    rare = strat_counts[strat_counts < 3]
    if len(rare):
        print(f"\n  WARNING: {len(rare)} strata have <3 groups — merging into 'other':")
        for k, n in rare.items():
            print(f"    {k}: {n} groups")
        # Merge rare strata: collapse topic to "other"
        rare_keys = set(rare.index)
        group_df["strat_key"] = group_df["strat_key"].apply(
            lambda k: k if k not in rare_keys
            else k.split("|")[0] + "|other|" + k.split("|")[2]
        )

    # ── Split 1: carve out test (20%) from all groups ─────────────────────────
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    trainval_idx, test_idx = next(sss1.split(group_df, group_df["strat_key"]))

    trainval_groups = group_df.iloc[trainval_idx].reset_index(drop=True)
    test_groups     = group_df.iloc[test_idx].reset_index(drop=True)

    # ── Split 2: carve out val (10/80 = 12.5% of trainval) from trainval ──────
    # Target: val = 10% of total → 10/80 of trainval
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
    train_idx2, val_idx2 = next(sss2.split(trainval_groups, trainval_groups["strat_key"]))

    train_groups = trainval_groups.iloc[train_idx2].reset_index(drop=True)
    val_groups   = trainval_groups.iloc[val_idx2].reset_index(drop=True)

    # ── Expand groups → posts ─────────────────────────────────────────────────
    train_set = df[df["_group"].isin(set(train_groups["_group"]))].copy()
    val_set   = df[df["_group"].isin(set(val_groups["_group"]))].copy()
    test_set  = df[df["_group"].isin(set(test_groups["_group"]))].copy()

    # ── Verify no leakage ─────────────────────────────────────────────────────
    matched_permalinks = df[~df["cb_permalink"].fillna("").eq("")]["cb_permalink"]
    tr_p = set(train_set[train_set["cb_permalink"].fillna("").ne("")]["cb_permalink"])
    va_p = set(val_set[val_set["cb_permalink"].fillna("").ne("")]["cb_permalink"])
    te_p = set(test_set[test_set["cb_permalink"].fillna("").ne("")]["cb_permalink"])
    overlap_tv = tr_p & va_p
    overlap_tt = tr_p & te_p
    overlap_vt = va_p & te_p
    assert not overlap_tv, f"LEAKAGE: {len(overlap_tv)} cb_permalinks in train AND val"
    assert not overlap_tt, f"LEAKAGE: {len(overlap_tt)} cb_permalinks in train AND test"
    assert not overlap_vt, f"LEAKAGE: {len(overlap_vt)} cb_permalinks in val AND test"
    print("\n  Leakage check PASSED — no cb_permalink appears in multiple splits")

    # ── Drop internal columns ──────────────────────────────────────────────────
    for s in (train_set, val_set, test_set):
        s.drop(columns=["_group", "_year", "_year_bucket", "_topic_bucket"],
               inplace=True, errors="ignore")

    # ── Print split summary ────────────────────────────────────────────────────
    def split_stats(name, s):
        n  = len(s)
        p  = s["label_series_a_within_18m"].sum()
        yb = s["_year_bucket"].value_counts(normalize=True) if "_year_bucket" in s.columns else {}
        return n, p, p/n*100

    tr_n, tr_p, tr_r = split_stats("Train",      train_set)
    va_n, va_p, va_r = split_stats("Validation", val_set)
    te_n, te_p, te_r = split_stats("Test",       test_set)

    # Recompute year buckets for summary (from createdAt)
    def year_dist(s):
        yrs = pd.to_numeric(s["createdAt"].str[:4], errors="coerce").fillna(2022).astype(int)
        bkts = yrs.apply(year_bucket)
        return bkts.value_counts(normalize=True).to_dict()

    tr_yb = year_dist(train_set)
    va_yb = year_dist(val_set)
    te_yb = year_dist(test_set)

    tr_co = len(set(train_set["cb_permalink"].fillna("").unique()) - {""})
    va_co = len(set(val_set["cb_permalink"].fillna("").unique()) - {""})
    te_co = len(set(test_set["cb_permalink"].fillna("").unique()) - {""})

    print(f"\n{'='*58}")
    print(f"Split Summary")
    print(f"{'='*58}")
    print(f"Train      : {tr_n:>6,} posts | {int(tr_p):>4} positives ({tr_r:.2f}%) | {tr_co:>4} companies")
    print(f"Validation : {va_n:>6,} posts | {int(va_p):>4} positives ({va_r:.2f}%) | {va_co:>4} companies")
    print(f"Test       : {te_n:>6,} posts | {int(te_p):>4} positives ({te_r:.2f}%) | {te_co:>4} companies")
    print(f"\nStratification check:")
    print(f"Year bucket distribution across splits:")
    for bkt in ["pre_covid", "covid_boom", "vc_winter", "ai_era"]:
        print(f"  {bkt:<12}: train={tr_yb.get(bkt,0)*100:.1f}%  "
              f"val={va_yb.get(bkt,0)*100:.1f}%  "
              f"test={te_yb.get(bkt,0)*100:.1f}%")
    print(f"\nLabel rate across splits:")
    print(f"  train={tr_r:.2f}%  val={va_r:.2f}%  test={te_r:.2f}%")

    if int(va_p) < 20:
        print(f"\nWARNING: validation has only {int(va_p)} positives (< 20 minimum)")
    if int(te_p) < 20:
        print(f"\nWARNING: test has only {int(te_p)} positives (< 20 minimum)")

    # ── Save outputs ───────────────────────────────────────────────────────────
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Train and validation: all columns including label
    train_set.to_csv(OUT_DIR / "phbench_train.csv", index=False)
    val_set.to_csv(OUT_DIR / "phbench_validation.csv", index=False)

    # Test features: drop all private/label columns
    test_private_cols = [c for c in PRIVATE_COLS if c in test_set.columns]
    test_features = test_set.drop(columns=test_private_cols)
    test_features.to_csv(OUT_DIR / "phbench_test_features.csv", index=False)

    # Test labels: post_id + label ONLY (never share publicly)
    test_labels = test_set[["id", "label_series_a_within_18m"]].rename(
        columns={"id": "post_id"}
    )
    test_labels.to_csv(OUT_DIR / "phbench_test_labels.csv", index=False)

    # Sample submission: 5 rows
    sample = test_labels.head(5).copy()
    sample["series_a_prob"] = 0.05
    sample = sample[["post_id", "series_a_prob"]]
    sample.to_csv(OUT_DIR / "phbench_sample_submission.csv", index=False)

    print(f"\nFiles written:")
    for fname in ["phbench_train.csv", "phbench_validation.csv",
                  "phbench_test_features.csv", "phbench_test_labels.csv",
                  "phbench_sample_submission.csv"]:
        p = OUT_DIR / fname
        print(f"  {p}  ({p.stat().st_size/1024:.0f} KB)")

    print(f"\n{'='*58}")
    print("Split complete.")


if __name__ == "__main__":
    main()
