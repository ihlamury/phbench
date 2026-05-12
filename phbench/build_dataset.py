#!/usr/bin/env python3
"""
Build final PH dataset by merging posts + URLs + ranks.

Reads all quarterly CSVs from data/producthunt/{posts,urls,ranks}/
Left-joins URLs and ranks onto posts by id.
Adds derived columns: quarter, is_featured.

Output:
  data/ph_dataset_final.csv    — all posts (288k rows)
  data/ph_dataset_featured.csv — featured posts only (~64k rows)

Usage:
  python build_dataset.py
"""

import sys
import subprocess

for pkg in ("pandas",):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

import pandas as pd
from pathlib import Path

POSTS_DIR   = Path("data/producthunt/posts")
URLS_DIR    = Path("data/producthunt/urls")
RANKS_DIR   = Path("data/producthunt/ranks")
OUT_FINAL   = Path("data/ph_dataset_final.csv")
OUT_FEATURED = Path("data/ph_dataset_featured.csv")

FINAL_COLS = [
    # Identity
    "id", "slug", "quarter",
    # Post metadata
    "name", "tagline", "description",
    "votesCount", "commentsCount", "reviewsCount", "reviewsRating",
    "createdAt", "featuredAt", "is_featured",
    "website", "topics",
    "makers_ids", "makers_names", "makers_followers",
    # URL resolution
    "website_resolved", "website_domain", "website_status", "website_http_code",
    # Ranks
    "dailyRank", "weeklyRank", "monthlyRank", "yearlyRank",
]


def load_quarter(label: str) -> pd.DataFrame:
    posts_path = POSTS_DIR / f"ph_posts_{label}.csv"
    urls_path  = URLS_DIR  / f"ph_urls_{label}.csv"
    ranks_path = RANKS_DIR / f"ph_ranks_{label}.csv"

    if not posts_path.exists():
        print(f"  [{label}] Posts file missing — skipping")
        return pd.DataFrame()

    # Posts
    posts = pd.read_csv(posts_path, dtype=str, low_memory=False)
    posts["quarter"]    = label
    posts["is_featured"] = posts["featuredAt"].fillna("").str.strip().ne("").astype(int)

    # URLs — dedup by id, keep first
    if urls_path.exists():
        urls = pd.read_csv(urls_path, dtype=str, low_memory=False)
        urls = urls.drop_duplicates(subset="id", keep="first")
        url_cols = ["id", "website_resolved", "website_domain",
                    "website_status", "website_http_code"]
        urls = urls[[c for c in url_cols if c in urls.columns]]
        # Drop slug from urls to avoid collision with posts slug
        posts = posts.merge(urls, on="id", how="left")
    else:
        for c in ["website_resolved", "website_domain", "website_status", "website_http_code"]:
            posts[c] = ""

    # Ranks — dedup by id, keep first
    if ranks_path.exists():
        ranks = pd.read_csv(ranks_path, dtype=str, low_memory=False)
        ranks = ranks.drop_duplicates(subset="id", keep="first")
        rank_cols = ["id", "dailyRank", "weeklyRank", "monthlyRank", "yearlyRank"]
        ranks = ranks[[c for c in rank_cols if c in ranks.columns]]
        posts = posts.merge(ranks, on="id", how="left")
    else:
        for c in ["dailyRank", "weeklyRank", "monthlyRank", "yearlyRank"]:
            posts[c] = ""

    # Keep only final columns that exist
    cols = [c for c in FINAL_COLS if c in posts.columns]
    return posts[cols]


def main():
    labels = sorted(
        p.stem.replace("ph_posts_", "")
        for p in POSTS_DIR.glob("ph_posts_*.csv")
    )

    print(f"Building dataset from {len(labels)} quarters: {labels[0]} → {labels[-1]}\n")

    frames = []
    for label in labels:
        df = load_quarter(label)
        if not df.empty:
            frames.append(df)
            print(f"  [{label}] {len(df):>6} posts")

    if not frames:
        print("No data found.")
        return

    full = pd.concat(frames, ignore_index=True)

    # ── Summary ───────────────────────────────────────────────────────────────
    total      = len(full)
    featured   = full["is_featured"].astype(int).sum()
    url_filled = full["website_resolved"].fillna("").str.strip().ne("").sum()
    url_live   = (full["website_status"] == "live").sum()
    rank_filled = full["dailyRank"].fillna("").str.strip().ne("").sum()

    print(f"\n{'='*50}")
    print(f"Total posts       : {total:,}")
    print(f"Featured posts    : {featured:,}  ({featured/total*100:.1f}%)")
    print(f"URL resolved      : {url_filled:,}  ({url_filled/total*100:.1f}%)")
    print(f"URL live          : {url_live:,}  ({url_live/total*100:.1f}%)")
    print(f"Rank coverage     : {rank_filled:,}  ({rank_filled/total*100:.1f}%)")
    print(f"{'='*50}\n")

    # ── Write outputs ─────────────────────────────────────────────────────────
    OUT_FINAL.parent.mkdir(parents=True, exist_ok=True)

    full.to_csv(OUT_FINAL, index=False)
    print(f"Written: {OUT_FINAL}  ({total:,} rows)")

    featured_df = full[full["is_featured"] == 1]
    featured_df.to_csv(OUT_FEATURED, index=False)
    print(f"Written: {OUT_FEATURED}  ({len(featured_df):,} rows)")


if __name__ == "__main__":
    main()
