#!/usr/bin/env python3
"""
Build notebooks/01_eda.ipynb and figures/ from ph_dataset_cb_featured.csv.
Run from repo root: python notebooks/build_eda.py
"""

import json
import textwrap
from pathlib import Path

NOTEBOOK = Path("notebooks/01_eda.ipynb")
Path("figures").mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Notebook cell helpers
# ---------------------------------------------------------------------------

def md(text):
    return {"cell_type": "markdown", "metadata": {},
            "source": [textwrap.dedent(text).strip()]}

def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [textwrap.dedent(text).strip()]}

cells = []

# ── 0. Setup ────────────────────────────────────────────────────────────────
cells.append(md("# 01 · EDA — PH Featured Posts × Crunchbase\n\n"
                "**Dataset:** `ph_dataset_cb_featured.csv` — 67,292 featured posts  \n"
                "**Positive class:** Series A raised within 18 months of PH launch (days_to_series_a ∈ [0, 548])"))

cells.append(code("""
import os, pathlib
# Ensure working directory is always the repo root regardless of where kernel starts
_root = pathlib.Path(__file__).resolve().parent.parent if "__file__" in dir() else pathlib.Path.cwd()
while _root != _root.parent and not (_root / "data").exists():
    _root = _root.parent
os.chdir(_root)
print(f"Working directory: {os.getcwd()}")

import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from pathlib import Path

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
FIGURES = Path("figures")
FIGURES.mkdir(exist_ok=True)

df = pd.read_csv("data/benchmark/ph_dataset_cb_featured.csv", dtype=str, low_memory=False)

# ── Numeric casts ────────────────────────────────────────────────────────────
NUM_COLS = ["votesCount","commentsCount","reviewsCount","reviewsRating",
            "dailyRank","weeklyRank","monthlyRank","yearlyRank",
            "days_to_series_a","cb_series_a_total_usd","cb_total_funding_usd",
            "makers_followers"]
for c in NUM_COLS:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# ── Datetime ─────────────────────────────────────────────────────────────────
df["createdAt_dt"] = pd.to_datetime(df["createdAt"], errors="coerce", utc=True)
df["year"]  = df["createdAt_dt"].dt.year
df["month"] = df["createdAt_dt"].dt.month
df["dow"]   = df["createdAt_dt"].dt.day_name()
df["quarter_label"] = df["quarter"].fillna("")

# ── Labels ───────────────────────────────────────────────────────────────────
df["sa_18m"] = (
    (df["cb_raised_series_a"] == "1") &
    df["days_to_series_a"].between(0, 548)
).astype(int)

df["sa_12m"] = (
    (df["cb_raised_series_a"] == "1") &
    df["days_to_series_a"].between(0, 365)
).astype(int)

df["sa_24m"] = (
    (df["cb_raised_series_a"] == "1") &
    df["days_to_series_a"].between(0, 730)
).astype(int)

# ── Funding tier ─────────────────────────────────────────────────────────────
def funding_tier(row):
    if row["cb_raised_series_c_plus"] == "1": return 4
    if row["cb_raised_series_b"] == "1":      return 3
    if row["cb_raised_series_a"] == "1":      return 2
    if row["cb_raised_seed"] == "1":          return 1
    return 0
df["funding_tier"] = df.apply(funding_tier, axis=1)

# ── Maker features ────────────────────────────────────────────────────────────
def maker_count(s):
    s = str(s) if pd.notna(s) else ""
    parts = [p.strip() for p in s.split("|") if p.strip()]
    return len(parts)

def maker_followers_total(s):
    s = str(s) if pd.notna(s) else ""
    parts = [p.strip() for p in s.split("|") if p.strip()]
    total = 0
    for p in parts:
        try: total += float(p)
        except: pass
    return total if parts else np.nan

df["maker_count"] = df["makers_ids"].apply(maker_count)
df["maker_followers_total"] = df["makers_followers"].apply(maker_followers_total)

def maker_tier(row):
    f = row["maker_followers_total"]
    if pd.isna(f): return "unknown"
    if f >= 5000:  return "high (5k+)"
    if f >= 500:   return "mid (500–5k)"
    return "low (<500)"
df["maker_tier"] = df.apply(maker_tier, axis=1)

POS = df[df["sa_18m"] == 1]
NEG = df[df["sa_18m"] == 0]
print(f"Dataset loaded: {len(df):,} posts | Positives: {len(POS):,} | Negatives: {len(NEG):,}")
"""))

# ── 1. LABEL DISTRIBUTION ────────────────────────────────────────────────────
cells.append(md("## 1 · Label Distribution"))

cells.append(code("""
# 1a. Funding tier distribution
tier_counts = df["funding_tier"].value_counts().sort_index()
tier_labels = {0:"No CB funding",1:"Seed",2:"Series A",3:"Series B",4:"Series C+"}
print("Funding tier distribution:")
for t, n in tier_counts.items():
    print(f"  Tier {t} ({tier_labels[t]:<16}): {n:>6,}  ({n/len(df)*100:.2f}%)")

# 1b. Series A window counts
print(f"\\nSeries A within 12mo: {df['sa_12m'].sum():,}")
print(f"Series A within 18mo: {df['sa_18m'].sum():,}  ← primary label")
print(f"Series A within 24mo: {df['sa_24m'].sum():,}")

# 1c. Year-over-year positive rate
print("\\nYear-over-year Series A 18mo conversion rate:")
yoy = df.groupby("year").agg(total=("sa_18m","count"), pos=("sa_18m","sum")).reset_index()
yoy["rate"] = yoy["pos"] / yoy["total"] * 100
for _, r in yoy.iterrows():
    print(f"  {int(r.year)}: {r.pos:>4} / {r.total:>6,}  = {r.rate:.3f}%")

# Plot funding tier
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].bar([tier_labels[t] for t in tier_counts.index],
            tier_counts.values, color=sns.color_palette("muted", len(tier_counts)))
axes[0].set_title("Funding Tier Distribution")
axes[0].set_xlabel("Tier"); axes[0].set_ylabel("Post count")
axes[0].tick_params(axis="x", rotation=20)

axes[1].bar(yoy["year"].astype(int), yoy["rate"], color="#4C72B0")
axes[1].set_title("Series A 18mo Conversion Rate by Year (%)")
axes[1].set_xlabel("Launch year"); axes[1].set_ylabel("Conversion rate (%)")

plt.tight_layout()
plt.savefig(FIGURES / "01_label_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("\\nSaved: figures/01_label_distribution.png")
"""))

# ── 2. ENGAGEMENT SIGNALS ────────────────────────────────────────────────────
cells.append(md("## 2 · Engagement Signals — Positive vs Negative Class"))

cells.append(code("""
from scipy.stats import mannwhitneyu

eng_cols = ["votesCount", "commentsCount", "dailyRank", "weeklyRank"]
lower_is_better = {"dailyRank", "weeklyRank"}  # rank 1 = best

print(f"{'Metric':<18} {'Pos Med':>9} {'Neg Med':>9} {'Pos P90':>9} {'Neg P90':>9} {'MW p-val':>12}")
print("-" * 70)
stats_rows = []
for col in eng_cols:
    pos_v = POS[col].dropna()
    neg_v = NEG[col].dropna()
    if len(pos_v) < 10 or len(neg_v) < 10:
        continue
    u, p = mannwhitneyu(pos_v, neg_v, alternative="two-sided")
    row = dict(
        metric=col,
        pos_med=pos_v.median(), neg_med=neg_v.median(),
        pos_p75=pos_v.quantile(.75), neg_p75=neg_v.quantile(.75),
        pos_p90=pos_v.quantile(.90), neg_p90=neg_v.quantile(.90),
        mw_p=p
    )
    stats_rows.append(row)
    print(f"{col:<18} {row['pos_med']:>9.1f} {row['neg_med']:>9.1f} "
          f"{row['pos_p90']:>9.1f} {row['neg_p90']:>9.1f} {p:>12.2e}")

# Distribution plots
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
axes = axes.flatten()
for ax, col in zip(axes, eng_cols):
    pos_v = POS[col].dropna().clip(upper=POS[col].quantile(.99))
    neg_v = NEG[col].dropna().clip(upper=NEG[col].quantile(.99))
    ax.hist(neg_v, bins=60, alpha=0.5, label="Negative", density=True, color="#6C8EBF")
    ax.hist(pos_v, bins=60, alpha=0.7, label="Positive (SA 18mo)", density=True, color="#E07B39")
    ax.set_xscale("log")
    ax.set_title(col)
    ax.set_xlabel(f"{col} (log scale)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

plt.suptitle("Engagement Signal Distributions: Positive vs Negative", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(FIGURES / "02_engagement_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("\\nSaved: figures/02_engagement_distributions.png")
"""))

# ── 3. TOPIC ANALYSIS ────────────────────────────────────────────────────────
cells.append(md("## 3 · Topic Analysis"))

cells.append(code("""
# Explode pipe-separated topics
def explode_topics(frame, label_col="sa_18m"):
    rows = []
    for _, r in frame.iterrows():
        topics = [t.strip() for t in str(r.get("topics","")).split("|") if t.strip()]
        for t in topics:
            rows.append({"topic": t, label_col: r[label_col]})
    return pd.DataFrame(rows)

topic_df = explode_topics(df)
topic_agg = (topic_df.groupby("topic")["sa_18m"]
             .agg(total="count", positives="sum")
             .reset_index())
topic_agg["conversion_rate"] = topic_agg["positives"] / topic_agg["total"] * 100
topic_agg = topic_agg[topic_agg["total"] >= 50].sort_values("conversion_rate", ascending=False)

print("Top 20 topics by Series A 18mo conversion rate (min 50 posts):")
print(f"{'Topic':<35} {'Total':>7} {'Pos':>6} {'Conv%':>8}")
print("-" * 60)
for _, r in topic_agg.head(20).iterrows():
    print(f"{r.topic:<35} {r.total:>7,} {r.positives:>6,} {r.conversion_rate:>7.2f}%")

# Scatter: volume vs conversion rate
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

top20 = topic_agg.head(20)
axes[0].barh(top20["topic"][::-1], top20["conversion_rate"][::-1], color="#4C72B0")
axes[0].set_xlabel("Series A 18mo Conversion Rate (%)")
axes[0].set_title("Top 20 Topics by Conversion Rate (min 50 posts)")

scatter_data = topic_agg[topic_agg["total"] >= 100]
axes[1].scatter(scatter_data["total"], scatter_data["conversion_rate"],
                alpha=0.6, s=40, color="#4C72B0")
for _, r in scatter_data[scatter_data["conversion_rate"] > scatter_data["conversion_rate"].quantile(.85)].iterrows():
    axes[1].annotate(r["topic"], (r["total"], r["conversion_rate"]),
                     fontsize=7, ha="left", va="bottom")
axes[1].set_xlabel("Topic volume (posts)")
axes[1].set_ylabel("Conversion rate (%)")
axes[1].set_title("Topic Volume vs Conversion Rate")
axes[1].set_xscale("log")

plt.tight_layout()
plt.savefig(FIGURES / "03_topic_analysis.png", dpi=150, bbox_inches="tight")
plt.close()
print("\\nSaved: figures/03_topic_analysis.png")

# AI/ML trend by year
ai_topics = {"Artificial Intelligence","Machine Learning","AI","Deep Learning","Natural Language Processing"}
ai_mask = topic_df["topic"].isin(ai_topics)
ai_posts = topic_df[ai_mask].merge(df[["id","year","sa_18m"]] if "id" in df.columns
                                   else df.reset_index()[["index","year","sa_18m"]].rename(columns={"index":"id"}),
                                   left_index=True, right_index=True, how="left", suffixes=("","_df"))

# Simpler approach: filter df rows that have AI topics
df["has_ai_topic"] = df["topics"].fillna("").str.contains(
    "Artificial Intelligence|Machine Learning", case=False, regex=True)
ai_yoy = (df[df["has_ai_topic"]]
          .groupby("year")["sa_18m"]
          .agg(total="count", pos="sum")
          .reset_index())
ai_yoy["rate"] = ai_yoy["pos"] / ai_yoy["total"] * 100
print("\\nAI/ML topic conversion rate by year:")
for _, r in ai_yoy.iterrows():
    if pd.notna(r.year) and r.year >= 2019:
        print(f"  {int(r.year)}: {r.pos:.0f} / {r.total:.0f} = {r.rate:.2f}%")
"""))

# ── 4. TEMPORAL PATTERNS ─────────────────────────────────────────────────────
cells.append(md("## 4 · Temporal Patterns"))

cells.append(code("""
DOW_ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

# Day of week
dow_agg = (df.groupby("dow")["sa_18m"]
             .agg(total="count", pos="sum")
             .reindex(DOW_ORDER).reset_index())
dow_agg["rate"] = dow_agg["pos"] / dow_agg["total"] * 100

print("Series A 18mo conversion by launch day:")
for _, r in dow_agg.iterrows():
    bar = "█" * int(r.rate * 20)
    print(f"  {r.dow:<12}: {r.rate:.3f}%  {bar}")

# Month
month_agg = (df.groupby("month")["sa_18m"]
               .agg(total="count", pos="sum")
               .reset_index())
month_agg["rate"] = month_agg["pos"] / month_agg["total"] * 100
MONTHS = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# Quarter trend
qtr_agg = (df.groupby("quarter_label")["sa_18m"]
             .agg(total="count", pos="sum")
             .reset_index()
             .sort_values("quarter_label"))
qtr_agg["rate"] = qtr_agg["pos"] / qtr_agg["total"] * 100
qtr_agg = qtr_agg[qtr_agg["quarter_label"].str.match(r"\\d{4}_Q\\d")]

fig, axes = plt.subplots(2, 2, figsize=(16, 10))

axes[0][0].bar(dow_agg["dow"], dow_agg["rate"], color="#4C72B0")
axes[0][0].set_title("Conversion Rate by Launch Day of Week")
axes[0][0].set_ylabel("Series A 18mo rate (%)")
axes[0][0].tick_params(axis="x", rotation=30)

month_agg_sorted = month_agg.sort_values("month")
axes[0][1].bar([MONTHS[int(m)-1] for m in month_agg_sorted["month"]], month_agg_sorted["rate"], color="#55A868")
axes[0][1].set_title("Conversion Rate by Launch Month")
axes[0][1].set_ylabel("Series A 18mo rate (%)")

axes[1][0].bar(range(len(qtr_agg)), qtr_agg["total"], color="#6C8EBF", alpha=0.8)
axes[1][0].set_xticks(range(0, len(qtr_agg), 4))
axes[1][0].set_xticklabels(qtr_agg["quarter_label"].iloc[::4], rotation=45, ha="right", fontsize=8)
axes[1][0].set_title("Featured Posts per Quarter (Volume Trend)")
axes[1][0].set_ylabel("Post count")

axes[1][1].plot(range(len(qtr_agg)), qtr_agg["rate"], marker="o", markersize=3, color="#E07B39")
axes[1][1].set_xticks(range(0, len(qtr_agg), 4))
axes[1][1].set_xticklabels(qtr_agg["quarter_label"].iloc[::4], rotation=45, ha="right", fontsize=8)
axes[1][1].set_title("Series A 18mo Conversion Rate per Quarter")
axes[1][1].set_ylabel("Conversion rate (%)")

plt.tight_layout()
plt.savefig(FIGURES / "04_temporal_patterns.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/04_temporal_patterns.png")
"""))

# ── 5. MAKER SIGNALS ─────────────────────────────────────────────────────────
cells.append(md("## 5 · Maker Signals"))

cells.append(code("""
for col, label in [("maker_count","Maker count"), ("maker_followers_total","Maker followers total")]:
    pos_v = POS[col].dropna()
    neg_v = NEG[col].dropna()
    if len(pos_v) < 5: continue
    u, p = mannwhitneyu(pos_v, neg_v, alternative="two-sided")
    print(f"{label}:")
    print(f"  Positive — median: {pos_v.median():.1f}  mean: {pos_v.mean():.1f}  p90: {pos_v.quantile(.9):.1f}")
    print(f"  Negative — median: {neg_v.median():.1f}  mean: {neg_v.mean():.1f}  p90: {neg_v.quantile(.9):.1f}")
    print(f"  Mann-Whitney p-value: {p:.4e}\\n")

# Maker tier
mt_pos = POS["maker_tier"].value_counts(normalize=True) * 100
mt_neg = NEG["maker_tier"].value_counts(normalize=True) * 100
print("Maker tier distribution (% of class):")
print(f"{'Tier':<18} {'Positive%':>12} {'Negative%':>12}")
for tier in ["high (5k+)","mid (500–5k)","low (<500)","unknown"]:
    print(f"  {tier:<16} {mt_pos.get(tier,0):>11.1f}% {mt_neg.get(tier,0):>11.1f}%")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# maker_count
for ax, col, xlabel in zip(axes[:2],
                            ["maker_count","maker_followers_total"],
                            ["Maker count","Total maker followers (log)"]):
    pos_v = POS[col].dropna()
    neg_v = NEG[col].dropna()
    clip = neg_v.quantile(.98)
    ax.hist(neg_v.clip(upper=clip), bins=40, alpha=0.5, density=True,
            label="Negative", color="#6C8EBF")
    ax.hist(pos_v.clip(upper=clip), bins=40, alpha=0.7, density=True,
            label="Positive", color="#E07B39")
    if "followers" in col:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel); ax.set_ylabel("Density")
    ax.set_title(f"{xlabel}: Pos vs Neg")
    ax.legend(fontsize=8)

# maker tier grouped bar
tier_order = ["high (5k+)","mid (500–5k)","low (<500)","unknown"]
x = np.arange(len(tier_order))
w = 0.35
axes[2].bar(x - w/2, [mt_pos.get(t,0) for t in tier_order], w, label="Positive", color="#E07B39", alpha=0.85)
axes[2].bar(x + w/2, [mt_neg.get(t,0) for t in tier_order], w, label="Negative", color="#6C8EBF", alpha=0.85)
axes[2].set_xticks(x); axes[2].set_xticklabels(tier_order, rotation=20)
axes[2].set_ylabel("% of class"); axes[2].set_title("Maker Tier: Positive vs Negative")
axes[2].legend()

plt.tight_layout()
plt.savefig(FIGURES / "05_maker_signals.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: figures/05_maker_signals.png")
"""))

# ── 6. RANK SIGNALS ──────────────────────────────────────────────────────────
cells.append(md("## 6 · Rank Signals"))

cells.append(code("""
ranked = df[df["dailyRank"].notna()].copy()
print(f"Posts with dailyRank data: {len(ranked):,} ({len(ranked)/len(df)*100:.1f}% of featured)")
print(f"  Positives with rank: {ranked['sa_18m'].sum()} / {len(POS)} positives total")

pos_ranked = ranked[ranked["sa_18m"] == 1]
neg_ranked = ranked[ranked["sa_18m"] == 0]

u, p = mannwhitneyu(pos_ranked["dailyRank"], neg_ranked["dailyRank"], alternative="two-sided")
print(f"\\ndailyRank — Positive median: {pos_ranked['dailyRank'].median():.1f}  "
      f"Negative median: {neg_ranked['dailyRank'].median():.1f}  p={p:.3e}")

pct_number_one_pos = (pos_ranked["dailyRank"] == 1).mean() * 100
pct_number_one_neg = (neg_ranked["dailyRank"] == 1).mean() * 100
print(f"  #1 Product of Day: {pct_number_one_pos:.1f}% of ranked positives vs "
      f"{pct_number_one_neg:.1f}% of ranked negatives")

# Conversion by rank bucket
def rank_bucket(r):
    if r == 1:   return "#1"
    if r <= 3:   return "#2-3"
    if r <= 5:   return "#4-5"
    if r <= 10:  return "#6-10"
    return "#11+"

ranked["rank_bucket"] = ranked["dailyRank"].apply(rank_bucket)
bucket_order = ["#1","#2-3","#4-5","#6-10","#11+"]
rb = (ranked.groupby("rank_bucket")["sa_18m"]
      .agg(total="count", pos="sum")
      .reindex(bucket_order).reset_index())
rb["rate"] = rb["pos"] / rb["total"] * 100

print("\\nConversion rate by rank bucket:")
print(f"{'Bucket':<10} {'Posts':>8} {'SA 18mo':>8} {'Rate%':>8}")
for _, r in rb.iterrows():
    print(f"  {r.rank_bucket:<10} {r.total:>8,} {r.pos:>8,} {r.rate:>7.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# dailyRank distribution
pos_r = pos_ranked["dailyRank"].clip(upper=50)
neg_r = neg_ranked["dailyRank"].clip(upper=50)
axes[0].hist(neg_r, bins=50, alpha=0.5, density=True, label="Negative", color="#6C8EBF")
axes[0].hist(pos_r, bins=50, alpha=0.7, density=True, label="Positive", color="#E07B39")
axes[0].set_xlabel("Daily Rank (clipped at 50)"); axes[0].set_ylabel("Density")
axes[0].set_title("Daily Rank Distribution: Pos vs Neg")
axes[0].legend()

axes[1].bar(rb["rank_bucket"], rb["rate"], color=sns.color_palette("Blues_d", len(rb)))
axes[1].set_xlabel("Rank Bucket"); axes[1].set_ylabel("Series A 18mo rate (%)")
axes[1].set_title("Conversion Rate by Daily Rank Bucket")

plt.tight_layout()
plt.savefig(FIGURES / "06_rank_signals.png", dpi=150, bbox_inches="tight")
plt.close()
print("\\nSaved: figures/06_rank_signals.png")
"""))

# ── 7. FUNDING TRAJECTORY ────────────────────────────────────────────────────
cells.append(md("## 7 · Funding Trajectory"))

cells.append(code("""
sa_pos = df[(df["cb_raised_series_a"] == "1") & (df["days_to_series_a"].between(0, 548))]
print(f"Series A positives (18mo window): {len(sa_pos):,}")

had_seed = (sa_pos["cb_raised_seed"] == "1").sum()
had_preseed = (sa_pos["cb_raised_pre_seed"] == "1").sum()
print(f"  Had seed before Series A   : {had_seed} ({had_seed/len(sa_pos)*100:.1f}%)")
print(f"  Had pre-seed               : {had_preseed} ({had_preseed/len(sa_pos)*100:.1f}%)")

dta = sa_pos["days_to_series_a"].dropna()
print(f"\\nDays from PH launch to Series A:")
print(f"  Min    : {dta.min():.0f}")
print(f"  Median : {dta.median():.0f}")
print(f"  Mean   : {dta.mean():.0f}")
print(f"  P75    : {dta.quantile(.75):.0f}")
print(f"  Max    : {dta.max():.0f}")
print(f"  0-90d  : {dta.between(0,90).sum()} posts")
print(f"  90-180d: {dta.between(90,180).sum()} posts")
print(f"  180-365d:{dta.between(180,365).sum()} posts")
print(f"  365-548d:{dta.between(365,548).sum()} posts")

sa_usd = pd.to_numeric(sa_pos["cb_series_a_total_usd"], errors="coerce").dropna()
if len(sa_usd):
    print(f"\\nSeries A size (n={len(sa_usd)}):")
    print(f"  Median: ${sa_usd.median()/1e6:.1f}M")
    print(f"  Mean  : ${sa_usd.mean()/1e6:.1f}M")
    print(f"  P75   : ${sa_usd.quantile(.75)/1e6:.1f}M")
    print(f"  P90   : ${sa_usd.quantile(.90)/1e6:.1f}M")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(dta, bins=40, color="#4C72B0", alpha=0.85, edgecolor="white")
axes[0].axvline(dta.median(), color="red", linestyle="--", label=f"Median={dta.median():.0f}d")
axes[0].set_xlabel("Days from PH launch to Series A")
axes[0].set_ylabel("Count"); axes[0].set_title("Days to Series A (positives, 0-548d)")
axes[0].legend()

if len(sa_usd):
    axes[1].hist(sa_usd.clip(upper=sa_usd.quantile(.95)) / 1e6, bins=40,
                 color="#55A868", alpha=0.85, edgecolor="white")
    axes[1].axvline(sa_usd.median()/1e6, color="red", linestyle="--",
                    label=f"Median=${sa_usd.median()/1e6:.1f}M")
    axes[1].set_xlabel("Series A amount ($M, clipped at p95)")
    axes[1].set_ylabel("Count"); axes[1].set_title("Series A Amount Distribution")
    axes[1].legend()

plt.tight_layout()
plt.savefig(FIGURES / "07_funding_trajectory.png", dpi=150, bbox_inches="tight")
plt.close()
print("\\nSaved: figures/07_funding_trajectory.png")
"""))

# ── 8. TOP PERFORMING LAUNCHES ───────────────────────────────────────────────
cells.append(md("## 8 · Top Performing Launches"))

cells.append(code("""
top_launches = (sa_pos.sort_values("votesCount", ascending=False)
                      .head(20)
                      [["name","slug","votesCount","dailyRank",
                        "cb_first_series_a_date","days_to_series_a","cb_series_a_total_usd"]]
                      .copy())
top_launches["cb_series_a_total_usd"] = (
    pd.to_numeric(top_launches["cb_series_a_total_usd"], errors="coerce") / 1e6
).round(1).astype(str) + "M"
top_launches["days_to_series_a"] = top_launches["days_to_series_a"].fillna("").astype(str)

print("Top 20 Series A launches by votesCount:")
print(f"{'Name':<35} {'Votes':>7} {'Rank':>6} {'SA Date':<14} {'Days':>7} {'SA $M':>10}")
print("-" * 88)
for _, r in top_launches.iterrows():
    rank_str = str(r.get("dailyRank",""))[:5] if pd.notna(r.get("dailyRank")) else "—"
    print(f"{str(r['name'])[:34]:<35} {str(r['votesCount'])[:7]:>7} {rank_str:>6} "
          f"{str(r['cb_first_series_a_date'])[:13]:<14} {str(r['days_to_series_a'])[:6]:>7} "
          f"{str(r['cb_series_a_total_usd']):>10}")
"""))

# ── 9. FINAL SUMMARY ─────────────────────────────────────────────────────────
cells.append(md("## 9 · Final Summary"))

cells.append(code("""
total = len(df)
featured = total
matched = df["cb_permalink"].fillna("").ne("").sum()
pos = df["sa_18m"].sum()
neg = total - pos
ratio = neg / pos if pos else float("inf")

print("=" * 60)
print("FINAL EDA SUMMARY")
print("=" * 60)
print(f"Total featured posts      : {total:,}")
print(f"CB matched (any funding)  : {matched:,}  ({matched/total*100:.2f}%)")
print(f"Positive class (SA 18mo)  : {pos:,}  ({pos/total*100:.3f}%)")
print(f"Negative class            : {neg:,}  ({neg/total*100:.3f}%)")
print(f"Class imbalance ratio     : 1 : {ratio:.0f}")
print()
print("KEY SIGNALS (positive vs negative):")
for col in ["votesCount","commentsCount","dailyRank"]:
    pv = POS[col].dropna()
    nv = NEG[col].dropna()
    if len(pv) > 10:
        u, p = mannwhitneyu(pv, nv, alternative="two-sided")
        print(f"  {col:<22}: pos_med={pv.median():.1f}  neg_med={nv.median():.1f}  p={p:.2e}")
print()
print("MAKER:")
pf = POS["maker_followers_total"].dropna()
nf = NEG["maker_followers_total"].dropna()
if len(pf) > 10:
    u, p = mannwhitneyu(pf, nf, alternative="two-sided")
    print(f"  maker_followers_total  : pos_med={pf.median():.0f}  neg_med={nf.median():.0f}  p={p:.2e}")
print()
print("TOP TOPICS (conversion rate):")
for _, r in topic_agg.head(5).iterrows():
    print(f"  {r.topic:<30}: {r.conversion_rate:.2f}%  (n={r.total:,})")
print()
print("RANK:")
if len(pos_ranked):
    print(f"  #1 Product of Day → {pct_number_one_pos:.1f}% of ranked positives")
    rb1 = rb[rb["rank_bucket"]=="#1"]
    if len(rb1):
        print(f"  Rank #1 conversion rate  : {rb1['rate'].values[0]:.2f}%")
print("=" * 60)
"""))

# ── Write notebook ──────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"}
    },
    "cells": cells,
}

NOTEBOOK.write_text(json.dumps(nb, indent=1))
print(f"Notebook written: {NOTEBOOK}")
