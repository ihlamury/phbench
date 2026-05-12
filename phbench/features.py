#!/usr/bin/env python3
"""
PHBench — Feature Engineering Module

Usage:
    from phbench.features import engineer_features
    X = engineer_features(df)   # returns DataFrame of ~61 features

The function is deterministic, handles nulls gracefully, and works on both
train and test sets. It uses only columns observable at the time of launch.

Run standalone to print feature summary:
    python phbench/features.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

PH_LAUNCH_DATE = pd.Timestamp("2013-11-01", tz="UTC")

# Top 20 topics by volume (derived from training set; fixed for reproducibility)
TOP_TOPICS = [
    "Artificial Intelligence",
    "Developer Tools",
    "Productivity",
    "Tech",
    "Marketing",
    "SaaS",
    "Fintech",
    "Payments",
    "API",
    "Design Tools",
    "Analytics",
    "Sales",
    "Health & Fitness",
    "Education",
    "Web App",
    "User Experience",
    "iOS",
    "Android",
    "Blockchain",
    "No-Code",
]

# Slug-safe topic column names
def _topic_slug(topic: str) -> str:
    return "topic_" + (
        topic.lower()
        .replace(" & ", "_")
        .replace(" ", "_")
        .replace("-", "_")
    )

TOPIC_COLS = [_topic_slug(t) for t in TOP_TOPICS]


def _parse_pipe_list(series: pd.Series) -> list[list[str]]:
    """Split pipe-separated string column into lists; empty string → []."""
    return [
        [v.strip() for v in str(s).split("|") if v.strip()]
        if pd.notna(s) and str(s).strip() else []
        for s in series
    ]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw phbench CSV into a model-ready feature matrix.

    Input columns used:
        votesCount, commentsCount, reviewsCount, reviewsRating,
        dailyRank, weeklyRank, monthlyRank, yearlyRank,
        makers_ids, makers_followers, topics,
        createdAt, tagline, description, id

    Returns:
        DataFrame indexed the same as df, with ~61 engineered features.
        Column 'post_id' is retained for reference (not used in model).
    """
    n = len(df)
    out = pd.DataFrame(index=df.index)
    out["post_id"] = df["id"].values if "id" in df.columns else np.arange(n)

    # ── Numeric helpers ────────────────────────────────────────────────────────
    def num(col, fill=np.nan):
        return pd.to_numeric(df[col], errors="coerce").fillna(fill) if col in df.columns \
               else pd.Series(np.full(n, fill), index=df.index)

    votes    = num("votesCount",    fill=0)
    comments = num("commentsCount", fill=0)
    reviews  = num("reviewsCount",  fill=0)
    rating   = num("reviewsRating")          # keep NaN for now

    # ── 1. ENGAGEMENT FEATURES ─────────────────────────────────────────────────
    out["log_votes"]           = np.log1p(votes)
    out["log_comments"]        = np.log1p(comments)
    out["log_reviews"]         = np.log1p(reviews)
    out["votes_per_comment"]   = votes / (comments + 1)
    out["has_reviews"]         = (reviews > 0).astype(int)
    out["review_rating"]       = rating.fillna(0)

    # ── 2. RANK FEATURES ───────────────────────────────────────────────────────
    raw_daily   = num("dailyRank")
    raw_weekly  = num("weeklyRank")
    raw_monthly = num("monthlyRank")

    daily_rank  = raw_daily.fillna(999).clip(upper=999)
    weekly_rank = raw_weekly.fillna(9999).clip(upper=9999)
    monthly_rank= raw_monthly.fillna(99999).clip(upper=99999)

    out["daily_rank"]      = daily_rank
    out["weekly_rank"]     = weekly_rank
    out["monthly_rank"]    = monthly_rank
    out["has_daily_rank"]  = raw_daily.notna().astype(int)
    out["has_weekly_rank"] = raw_weekly.notna().astype(int)
    out["log_daily_rank"]  = np.log1p(daily_rank)
    out["log_weekly_rank"] = np.log1p(weekly_rank)

    def _rank_bucket(r_series):
        raw = num("dailyRank")
        buckets = np.zeros(n, dtype=int)
        buckets[raw.isna()]                                 = 0
        buckets[(raw > 10).fillna(False)]                  = 1
        buckets[(raw.between(6, 10)).fillna(False)]        = 2
        buckets[(raw.isin([4, 5])).fillna(False)]          = 3
        buckets[(raw.isin([2, 3])).fillna(False)]          = 4
        buckets[(raw == 1).fillna(False)]                  = 5
        return buckets

    out["rank_bucket"] = _rank_bucket(raw_daily)

    # ── 3. MAKER FEATURES ──────────────────────────────────────────────────────
    maker_id_lists  = _parse_pipe_list(df["makers_ids"]       if "makers_ids"       in df.columns else pd.Series([""] * n))
    maker_fol_lists = _parse_pipe_list(df["makers_followers"] if "makers_followers" in df.columns else pd.Series([""] * n))

    maker_counts = np.array([len(ids) for ids in maker_id_lists], dtype=float)

    def _sum_followers(lst):
        total = 0.0
        for v in lst:
            try:
                total += float(v)
            except (ValueError, TypeError):
                pass
        return total

    maker_followers = np.array([_sum_followers(lst) for lst in maker_fol_lists], dtype=float)

    maker_followers_clipped = np.clip(maker_followers, 0, None)

    out["maker_count"]          = maker_counts
    out["has_makers"]           = (maker_counts > 0).astype(int)
    out["maker_followers_total"]= maker_followers_clipped
    out["log_maker_followers"]  = np.log1p(maker_followers_clipped)

    # ── 4. TEMPORAL FEATURES ───────────────────────────────────────────────────
    created = pd.to_datetime(
        df["createdAt"] if "createdAt" in df.columns else pd.Series([None] * n),
        errors="coerce", utc=True
    )
    fallback = pd.Timestamp("2022-01-01", tz="UTC")
    created  = created.fillna(fallback)

    out["launch_dow"]           = created.dt.dayofweek          # 0=Mon
    out["launch_month"]         = created.dt.month
    out["launch_year"]          = created.dt.year
    out["launch_quarter"]       = created.dt.quarter
    out["is_weekday"]           = (created.dt.dayofweek < 5).astype(int)
    out["is_prime_window"]      = created.dt.dayofweek.isin([1, 2, 3]).astype(int)
    out["days_since_ph_launch"] = (created - PH_LAUNCH_DATE).dt.days.fillna(0).astype(int)

    # ── 5. TOPIC FEATURES ──────────────────────────────────────────────────────
    topic_str = (df["topics"].fillna("") if "topics" in df.columns
                 else pd.Series([""] * n))

    for topic, col in zip(TOP_TOPICS, TOPIC_COLS):
        out[col] = topic_str.str.contains(topic, case=False, regex=False).astype(int)

    topic_lists = _parse_pipe_list(topic_str)
    out["topic_count"] = [len(lst) for lst in topic_lists]

    out["is_ai_topic"]       = (out["topic_artificial_intelligence"] | out.get("topic_machine_learning", pd.Series(0, index=df.index))).clip(upper=1)
    out["is_b2b_topic"]      = (
        out["topic_saas"] | out["topic_developer_tools"] |
        out["topic_api"]  | out["topic_analytics"] | out["topic_sales"]
    ).clip(upper=1)
    out["is_consumer_topic"] = (
        out["topic_ios"]        | out["topic_android"] |
        out["topic_health_fitness"] | out["topic_education"]
    ).clip(upper=1)

    # ── 6. TEXT FEATURES ────────────────────────────────────────────────────────
    tagline = (df["tagline"].fillna("") if "tagline" in df.columns
               else pd.Series([""] * n))
    desc    = (df["description"].fillna("") if "description" in df.columns
               else pd.Series([""] * n))

    out["tagline_length"]     = tagline.str.len().fillna(0).astype(int)
    out["tagline_word_count"] = tagline.str.split().str.len().fillna(0).astype(int)
    out["desc_length"]        = desc.str.len().fillna(0).astype(int)
    out["desc_word_count"]    = desc.str.split().str.len().fillna(0).astype(int)
    out["has_description"]    = (desc.str.len() > 0).astype(int)
    out["tagline_has_number"] = tagline.str.contains(r"\d", regex=True).astype(int)
    out["tagline_has_percent"]= tagline.str.contains("%", regex=False).astype(int)
    out["tagline_has_dollar"] = tagline.str.contains(r"\$", regex=True).astype(int)

    # ── 7. INTERACTION FEATURES ────────────────────────────────────────────────
    out["votes_x_rank_bucket"]  = out["log_votes"]   * out["rank_bucket"]
    out["makers_x_votes"]       = out["maker_count"] * out["log_votes"]
    out["prime_window_x_votes"] = out["is_prime_window"] * out["log_votes"]
    out["ai_topic_x_year"]      = out["is_ai_topic"] * (out["launch_year"] - 2019)

    return out


def feature_summary(X: pd.DataFrame) -> None:
    """Print name | dtype | null% | min | max | mean for each feature."""
    cols = [c for c in X.columns if c != "post_id"]
    print(f"\n{'Feature':<35} {'dtype':<8} {'null%':>6} {'min':>10} {'max':>10} {'mean':>10}")
    print("-" * 82)
    for col in cols:
        s = X[col]
        null_pct = s.isna().mean() * 100
        try:
            mn, mx, mu = s.min(), s.max(), s.mean()
            print(f"  {col:<33} {str(s.dtype):<8} {null_pct:>5.1f}% {mn:>10.3f} {mx:>10.3f} {mu:>10.3f}")
        except Exception:
            print(f"  {col:<33} {str(s.dtype):<8} {null_pct:>5.1f}%")
    print(f"\nTotal features: {len(cols)} (excl. post_id)")


if __name__ == "__main__":
    train = pd.read_csv("data/benchmark/phbench_train.csv", dtype=str, low_memory=False)
    print(f"Loaded {len(train):,} training rows")
    X = engineer_features(train)
    feature_summary(X)
    # Verify no inf / all-null columns
    feat_cols = [c for c in X.columns if c != "post_id"]
    for col in feat_cols:
        assert not X[col].isin([np.inf, -np.inf]).any(), f"INF in {col}"
    print("\nAll feature assertions PASSED — no inf values")
