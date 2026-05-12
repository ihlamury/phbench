#!/usr/bin/env python3
"""
PHBench — Vanilla LLM Evaluation (Anonymized Numerical Signals Only)

Tests Gemini (+ GPT-4o fallback) on the validation set using ONLY anonymized
quantitative signals. No product names, taglines, descriptions, or identifiers.

Goal: does an LLM extract signal from structured launch metrics alone,
      without being able to reverse-engineer the company?

Usage:
    pip install google-generativeai openai
    PYTHONPATH=. python phbench/llm_vanilla.py
"""

import json
import os
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from phbench.evaluate import evaluate_submission, precision_at_k

load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_RATE = 0.0078
ML_CHAMPION = {"name": "ENS_ISO (ML champion)", "ap": 0.1130, "f05": 0.2893, "p50": 0.10, "p100": 0.13, "auc": 0.8499}
LR_BASELINE  = {"name": "LR Baseline",           "ap": 0.0438, "f05": 0.0453, "p50": 0.10, "p100": 0.06, "auc": 0.8247}

OUT_DIR = Path("data/experiments")
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_CSV  = OUT_DIR / "llm_vanilla_results.csv"
SUMMARY_JSON = OUT_DIR / "llm_vanilla_summary.json"

# ── Category mapping ──────────────────────────────────────────────────────────

# Priority order: higher-signal / more specific buckets take precedence
BUCKET_PRIORITY = [
    "Fintech/Payments",
    "Web3/Crypto",
    "Developer Tools",
    "AI/ML",
    "Health/Wellness",
    "Marketing/Sales",
    "E-commerce",
    "Productivity",
    "Consumer/Social",
    "Other",
]

TOPIC_MAP = {
    # Fintech / Payments
    "Fintech":         "Fintech/Payments",
    "Payments":        "Fintech/Payments",
    "Finance":         "Fintech/Payments",
    "Banking":         "Fintech/Payments",
    "Investing":       "Fintech/Payments",
    "Crypto":          "Web3/Crypto",
    "Blockchain":      "Web3/Crypto",
    "Web3":            "Web3/Crypto",
    "NFT":             "Web3/Crypto",
    "DeFi":            "Web3/Crypto",
    # Dev Tools
    "Developer Tools": "Developer Tools",
    "API":             "Developer Tools",
    "DevOps":          "Developer Tools",
    "Open Source":     "Developer Tools",
    "GitHub":          "Developer Tools",
    "SaaS":            "Developer Tools",
    "No-Code":         "Developer Tools",
    "Low-Code":        "Developer Tools",
    # AI / ML
    "Artificial Intelligence": "AI/ML",
    "Machine Learning":        "AI/ML",
    "AI":                      "AI/ML",
    "Bots":                    "AI/ML",
    "Computer Vision":         "AI/ML",
    "Natural Language Processing": "AI/ML",
    # Health
    "Health & Fitness": "Health/Wellness",
    "Health":           "Health/Wellness",
    "Mental Health":    "Health/Wellness",
    "Fitness":          "Health/Wellness",
    "Medical":          "Health/Wellness",
    "Wellness":         "Health/Wellness",
    # Marketing / Sales
    "Marketing":        "Marketing/Sales",
    "Sales":            "Marketing/Sales",
    "Analytics":        "Marketing/Sales",
    "SEO":              "Marketing/Sales",
    "Email":            "Marketing/Sales",
    "CRM":              "Marketing/Sales",
    "Social Media":     "Consumer/Social",
    # E-commerce
    "E-Commerce":       "E-commerce",
    "Shopping":         "E-commerce",
    "Marketplace":      "E-commerce",
    # Productivity
    "Productivity":     "Productivity",
    "Task Management":  "Productivity",
    "Project Management": "Productivity",
    "Note-Taking":      "Productivity",
    "Collaboration":    "Productivity",
    "Remote Work":      "Productivity",
    "Design Tools":     "Productivity",
    "Education":        "Productivity",
    # Consumer / Social
    "Consumer":         "Consumer/Social",
    "Community":        "Consumer/Social",
    "Gaming":           "Consumer/Social",
    "Music":            "Consumer/Social",
    "Video":            "Consumer/Social",
    "Photography":      "Consumer/Social",
    "Travel":           "Consumer/Social",
    "Food & Drink":     "Consumer/Social",
}


def map_to_category_bucket(topic_str: str) -> str:
    """Map pipe-separated topics to a single highest-priority bucket."""
    topics = [t.strip() for t in str(topic_str).split("|") if t.strip()]
    found = set()
    for t in topics:
        bucket = TOPIC_MAP.get(t)
        if bucket:
            found.add(bucket)
    if not found:
        return "Other"
    # Return the highest-priority bucket found
    for b in BUCKET_PRIORITY:
        if b in found:
            return b
    return "Other"


# ── Anonymization ─────────────────────────────────────────────────────────────

def anonymize_post(row: pd.Series) -> dict:
    """
    Return anonymized signal dict safe to send to any LLM.
    No names, slugs, taglines, descriptions, domains, or exact dates.
    """
    topic_str = str(row.get("topics", ""))
    category  = map_to_category_bucket(topic_str)

    dt = pd.to_datetime(row["createdAt"], utc=True)
    launch_period = f"{dt.year} Q{(dt.month - 1) // 3 + 1}"
    day_name      = dt.strftime("%A")

    votes     = int(round(float(row.get("votesCount",    0) or 0) / 10)  * 10)
    comments  = int(round(float(row.get("commentsCount", 0) or 0) / 5)  * 5)
    followers = int(round(float(row.get("maker_followers_total", 0) or 0) / 1000) * 1000)
    reviews   = int(round(float(row.get("reviewsCount",  0) or 0) / 5)  * 5)
    rating    = round(float(row.get("reviewsRating", 0) or 0), 1)

    daily_rank_raw = row.get("dailyRank", None)
    try:
        rank_str = f"#{int(float(daily_rank_raw))}" if pd.notna(daily_rank_raw) else "not ranked"
    except (ValueError, TypeError):
        rank_str = "not ranked"

    maker_count = int(row.get("maker_count", 0) or 0)

    return {
        "category":        category,
        "launch_period":   launch_period,
        "launch_year":     dt.year,
        "day_of_week":     day_name,
        "is_prime_window": "Yes" if dt.weekday() in [1, 2, 3] else "No",
        "votes":           votes,
        "comments":        comments,
        "daily_rank":      rank_str,
        "maker_count":     maker_count,
        "maker_followers": followers,
        "reviews_count":   reviews,
        "review_rating":   rating,
    }


PROMPT_TEMPLATE = """\
You are evaluating an anonymized startup launch. No company names, product \
names, or identifying information is provided. You must predict purely from \
quantitative signals.

LAUNCH SIGNALS:
- Category: {category}
- Launch period: {launch_period} (year and quarter only)
- Day of week: {day_of_week}
- Prime launch window (Tue/Wed/Thu): {is_prime_window}
- Upvotes (rounded): {votes}
- Comments (rounded): {comments}
- Daily rank: {daily_rank}
- Number of makers: {maker_count}
- Total maker followers (rounded): {maker_followers}
- Number of reviews: {reviews_count}
- Average review rating: {review_rating}

CONTEXT:
- This is a Product Hunt launch from {launch_year}
- Only 0.78% of Product Hunt launches raise Series A within 18 months (1 in 126)
- Your task is to estimate the probability THIS launch is one of them

Respond with ONLY a valid JSON object, nothing else:
{{"probability": 0.XX, "reasoning": "one sentence, reference only the signals above, no company names"}}

The probability must be between 0.0 and 1.0.
Do not mention any specific companies or products.\
"""


def build_prompt(signals: dict) -> str:
    return PROMPT_TEMPLATE.format(**signals)


# ── Model discovery & API wrappers ────────────────────────────────────────────

def get_gemini_models(gemini_client) -> list[str]:
    """List available Gemini models and pick the 2 most capable text-gen models."""
    # Suffixes that indicate non-text-generation models to exclude
    EXCLUDE = ["tts", "image", "audio", "vision", "embedding",
               "computer-use", "robotics", "live", "vr", "clip",
               "lyria", "nano", "banana", "research"]

    try:
        all_names = [m.name for m in gemini_client.models.list()]
        # Keep only plain gemini text models
        text_models = [
            m for m in all_names
            if "gemini" in m.lower()
            and not any(excl in m.lower() for excl in EXCLUDE)
        ]

        print("\nAvailable Gemini text-generation models:")
        for m in sorted(text_models):
            print(f"  {m}")

        # Explicit preference order — most capable first
        PREFER = [
            # Gemini 3.x
            "models/gemini-3.1-pro-preview",
            "models/gemini-3-pro-preview",
            "models/gemini-3.1-flash-lite-preview",
            "models/gemini-3-flash-preview",
            # Gemini 2.5
            "models/gemini-2.5-pro",
            "models/gemini-2.5-flash",
            # Gemini 2.0
            "models/gemini-2.0-flash",
            "models/gemini-2.0-flash-001",
            # Gemini 1.5
            "models/gemini-1.5-pro",
            "models/gemini-1.5-flash",
        ]
        chosen = [m for m in PREFER if m in text_models][:2]
        if not chosen:
            chosen = sorted(text_models)[:2]
        return chosen
    except Exception as e:
        print(f"Gemini model listing failed: {e}")
        return ["models/gemini-2.5-flash", "models/gemini-2.0-flash"]


def call_gemini(model_name: str, prompt: str, client) -> tuple[float, str]:
    """Call Gemini via new google-genai SDK. Raises on failure."""
    from google.genai import types as _types

    # gemini-2.5+ models enable thinking by default — disable it so output
    # tokens are not consumed by the thinking budget.
    needs_thinking_off = any(v in model_name for v in ("2.5", "3-", "3."))
    thinking_cfg = _types.ThinkingConfig(thinking_budget=0) if needs_thinking_off else None

    kwargs = dict(temperature=0, max_output_tokens=512,
                  response_mime_type="application/json")
    if thinking_cfg is not None:
        kwargs["thinking_config"] = thinking_cfg

    cfg = _types.GenerateContentConfig(**kwargs)
    try:
        resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg)
        text = resp.text.strip()
    except Exception:
        # Fallback without mime_type for models that don't support it
        fb_kwargs = dict(temperature=0, max_output_tokens=512)
        if thinking_cfg is not None:
            fb_kwargs["thinking_config"] = thinking_cfg
        cfg2 = _types.GenerateContentConfig(**fb_kwargs)
        resp = client.models.generate_content(model=model_name, contents=prompt, config=cfg2)
        text = resp.text.strip()

    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:]).rstrip("`").strip()

    obj  = json.loads(text)
    prob = float(obj["probability"])
    prob = max(0.0, min(1.0, prob))
    reasoning = str(obj.get("reasoning", ""))
    return prob, reasoning


def call_openai(model_name: str, prompt: str, client) -> tuple[float, str]:
    """Call OpenAI, return (probability, reasoning). Raises on failure."""
    resp = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=150,
    )
    text = resp.choices[0].message.content.strip()
    if text.startswith("```"):
        text = "\n".join(text.split("\n")[1:])
        text = text.rstrip("`").strip()
    obj  = json.loads(text)
    prob = float(obj["probability"])
    prob = max(0.0, min(1.0, prob))
    reasoning = str(obj.get("reasoning", ""))
    return prob, reasoning


# ── Per-model run ─────────────────────────────────────────────────────────────

def run_model(
    model_name: str,
    call_fn,
    client,
    rows: list[dict],
    post_ids: list,
    y_true: np.ndarray,
    checkpoint_path: Path,
) -> tuple[np.ndarray, list[str]]:
    """
    Run one model over all rows. Saves incrementally every 100 posts.
    Returns (probs array, reasonings list).
    """
    n = len(rows)
    probs      = [None] * n
    reasonings = [""] * n
    n_success = n_parse_fail = n_api_error = 0

    # Resume from checkpoint
    start_idx = 0
    if checkpoint_path.exists():
        ckpt = pd.read_csv(checkpoint_path)
        done = set(str(x) for x in ckpt["post_id"].tolist())
        for i, pid in enumerate(post_ids):
            if str(pid) in done:
                row_ckpt = ckpt[ckpt["post_id"].astype(str) == str(pid)].iloc[0]
                probs[i]      = float(row_ckpt["prob"])
                reasonings[i] = str(row_ckpt.get("reasoning", ""))
                n_success += 1
        start_idx = n_success
        print(f"  Resuming from checkpoint: {n_success}/{n} already done")

    sample_fail_log: list[str] = []

    for i in range(n):
        if probs[i] is not None:
            continue

        signals = rows[i]
        prompt  = build_prompt(signals)

        prob, reasoning, ok = None, "", False
        for attempt in range(2):
            try:
                prob, reasoning = call_fn(model_name, prompt, client)
                ok = True
                break
            except json.JSONDecodeError as e:
                raw = str(e)
                sample_fail_log.append(raw)
                n_parse_fail += 1
                if attempt == 0:
                    time.sleep(1)
            except Exception as e:
                n_api_error += 1
                print(f"  API error (attempt {attempt+1}): {e}")
                if attempt == 0:
                    time.sleep(3)

        if not ok:
            prob      = 0.5
            reasoning = "FALLBACK"

        if ok:
            n_success += 1
        probs[i]      = prob
        reasonings[i] = reasoning

        # Check parse failure rate
        attempted = i + 1
        if attempted >= 50 and n_parse_fail / attempted > 0.10:
            print(f"\n  ERROR: Parse failure rate {n_parse_fail/attempted:.1%} > 10%")
            print("  Sample raw parse failures:")
            for s in sample_fail_log[:10]:
                print(f"    {s[:120]}")
            # In non-interactive mode, stop automatically on high failure rate
            try:
                cont = input("  Too many parse failures — continue anyway? (y/n): ").strip().lower()
            except EOFError:
                cont = "n"
            if cont != "y":
                sys.exit(1)

        time.sleep(0.5)

        # Progress + incremental save every 100
        if (i + 1) % 100 == 0 or (i + 1) == n:
            current_probs = np.array([p if p is not None else 0.5 for p in probs[:i+1]])
            running_ap = None
            try:
                from sklearn.metrics import average_precision_score
                running_ap = average_precision_score(y_true[:i+1], current_probs)
            except Exception:
                pass
            ap_str = f"{running_ap:.4f}" if running_ap is not None else "n/a"
            mean_p = float(np.mean(current_probs))
            print(f"  Progress: {i+1}/{n} | Running AP: {ap_str} | "
                  f"Mean prob: {mean_p:.3f} | "
                  f"ok={n_success} fail_parse={n_parse_fail} fail_api={n_api_error}")

            # Save checkpoint
            ckpt_rows = [{"post_id": post_ids[j], "prob": probs[j], "reasoning": reasonings[j]}
                         for j in range(i + 1) if probs[j] is not None]
            pd.DataFrame(ckpt_rows).to_csv(checkpoint_path, index=False)

    return np.array(probs, dtype=float), reasonings


# ── Analysis helpers ──────────────────────────────────────────────────────────

def category_breakdown(val_df: pd.DataFrame, signals: list[dict],
                        model_probs: dict[str, np.ndarray],
                        y_true: np.ndarray):
    from sklearn.metrics import average_precision_score
    cats = [s["category"] for s in signals]
    val_df = val_df.copy()
    val_df["_cat"] = cats

    print("\n── Category Breakdown ────────────────────────────────")
    print(f"{'Category':<22} {'N':>5} {'Pos':>4} {'Rate':>6}  " +
          "  ".join(f"{n:<16}" for n in model_probs))
    for cat in BUCKET_PRIORITY:
        mask = val_df["_cat"] == cat
        if mask.sum() < 5:
            continue
        n_posts = mask.sum()
        n_pos   = int(y_true[mask].sum())
        rate    = n_pos / n_posts if n_posts else 0
        aps = []
        for mname, probs in model_probs.items():
            try:
                ap = average_precision_score(y_true[mask], probs[mask])
            except Exception:
                ap = float("nan")
            aps.append(f"AP={ap:.4f}")
        print(f"  {cat:<20} {n_posts:>5} {n_pos:>4} {rate:>5.1%}  " +
              "  ".join(f"{a:<16}" for a in aps))


def year_breakdown(val_df: pd.DataFrame, signals: list[dict],
                   model_probs: dict[str, np.ndarray],
                   y_true: np.ndarray):
    from sklearn.metrics import average_precision_score
    years = [s["launch_year"] for s in signals]
    val_df = val_df.copy()
    val_df["_year"] = years

    print("\n── Year Breakdown ────────────────────────────────────")
    print(f"{'Year':<8} {'N':>5} {'Pos':>4} {'Rate':>6}  " +
          "  ".join(f"{n:<16}" for n in model_probs))
    for yr in sorted(val_df["_year"].unique()):
        mask = val_df["_year"] == yr
        n_posts = mask.sum()
        n_pos   = int(y_true[mask].sum())
        rate    = n_pos / n_posts if n_posts else 0
        aps = []
        for mname, probs in model_probs.items():
            try:
                ap = average_precision_score(y_true[mask], probs[mask])
            except Exception:
                ap = float("nan")
            aps.append(f"AP={ap:.4f}")
        print(f"  {yr:<6} {n_posts:>5} {n_pos:>4} {rate:>5.1%}  " +
              "  ".join(f"{a:<16}" for a in aps))


def rank_signal_test(val_df: pd.DataFrame, signals: list[dict],
                     model_probs: dict[str, np.ndarray],
                     y_true: np.ndarray):
    from sklearn.metrics import average_precision_score
    has_rank = np.array([s["daily_rank"] != "not ranked" for s in signals])

    print("\n── Rank Signal Test ──────────────────────────────────")
    print(f"{'Group':<12} {'N':>5} {'Pos':>4}  " +
          "  ".join(f"{n:<16}" for n in model_probs))
    for label, mask in [("Ranked", has_rank), ("Unranked", ~has_rank)]:
        n_posts = mask.sum()
        n_pos   = int(y_true[mask].sum())
        aps = []
        for mname, probs in model_probs.items():
            try:
                ap = average_precision_score(y_true[mask], probs[mask])
            except Exception:
                ap = float("nan")
            aps.append(f"AP={ap:.4f}")
        print(f"  {label:<10} {n_posts:>5} {n_pos:>4}  " +
              "  ".join(f"{a:<16}" for a in aps))


def print_comparison_table(all_metrics: list[dict]):
    n_models = len(all_metrics)
    sep = "=" * 78
    print(f"\n{sep}")
    print("VANILLA LLM vs ML — PHBench Validation (Anonymized Signals)")
    print("6,753 posts | 53 positives | Base rate: 0.78%")
    print("All prompts: anonymized signals only — no company names")
    print(sep)
    hdr = f"{'Model':<32} {'AP':>7}  {'F0.5':>6}  {'P@50':>5}  {'P@100':>5}  {'AUC':>6}  {'MeanP':>6}"
    print(hdr)
    print("─" * 78)

    def row(name, ap, f05, p50, p100, auc, mean_p=None, note=""):
        mp = f"{mean_p:.3f}" if mean_p is not None else "  —  "
        print(f"  {name:<30} {ap:>7.4f}  {f05:>6.4f}  {p50:>5.3f}  {p100:>5.3f}  {auc:>6.4f}  {mp:>6}  {note}")

    row(ML_CHAMPION["name"], ML_CHAMPION["ap"], ML_CHAMPION["f05"],
        ML_CHAMPION["p50"], ML_CHAMPION["p100"], ML_CHAMPION["auc"], note="← beat this")
    row(LR_BASELINE["name"],  LR_BASELINE["ap"],  LR_BASELINE["f05"],
        LR_BASELINE["p50"],  LR_BASELINE["p100"],  LR_BASELINE["auc"],  note="← LR bar")
    print("─" * 78)

    for m in all_metrics:
        row(m["model_name"], m["avg_precision"], m["f1_at_05"],
            m["precision_at_50"], m["precision_at_100"], m["auc_roc"],
            mean_p=m.get("mean_prob"))

    print("─" * 78)
    row("Random baseline", 0.008, 0.0, 0.008, 0.008, 0.500, mean_p=0.008)
    print(sep)

    # Key question
    beats_lr = [m for m in all_metrics if m["avg_precision"] > LR_BASELINE["ap"]]
    beats_ml = [m for m in all_metrics if m["avg_precision"] > ML_CHAMPION["ap"]]
    print("\nKey question: Does any vanilla LLM beat LR Baseline (AP=0.044)?")
    if beats_lr:
        print(f"  ✓ YES — {[m['model_name'] for m in beats_lr]}")
        print("  → LLMs extract real signal from structured launch metrics.")
    else:
        print("  ✗ NO — structured ML is strictly better on numerical signals.")
    if beats_ml:
        print(f"  ✓ Beats ML champion too: {[m['model_name'] for m in beats_ml]}")


# ── Main ──────────────────────────────────────────────────────────────────────

def _confirm(prompt: str, auto_yes: bool) -> bool:
    if auto_yes:
        print(f"{prompt} [auto-yes]")
        return True
    return input(prompt).strip().lower() == "y"


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip all interactive confirmations")
    parser.add_argument("--model", "-m", type=str, default=None,
                        help="Run a specific model only (e.g. models/gemini-2.5-pro). "
                             "If omitted, runs the single best auto-discovered model.")
    args = parser.parse_args()
    AUTO_YES = args.yes
    FORCE_MODEL = args.model

    print("=" * 60)
    print("PHBench — Vanilla LLM Evaluation")
    print("Anonymized numerical signals only")
    print("=" * 60)

    # ── Discover models ───────────────────────────────────────
    gemini_key = os.environ.get("GEMINI_API_KEY", "")
    openai_key = os.environ.get("OPENAI_API_KEY", "")

    models_to_run: list[tuple[str, callable, object]] = []  # (name, call_fn, client)

    if gemini_key:
        try:
            from google import genai as _genai
            gemini_client = _genai.Client(api_key=gemini_key)
            if FORCE_MODEL:
                gemini_models = [FORCE_MODEL]
                print(f"\nUsing specified model: {FORCE_MODEL}")
            else:
                discovered = get_gemini_models(gemini_client)
                gemini_models = discovered[:1]   # default: single best model only
                print(f"\nSelected model: {gemini_models[0]}")
                print("  (use --model <name> to run a specific model)")
            for m in gemini_models:
                models_to_run.append((m, call_gemini, gemini_client))
        except ImportError:
            print("google-genai not installed. Run: pip install google-genai")
    else:
        print("No GEMINI_API_KEY found in .env")

    if not models_to_run and openai_key:
        try:
            import openai
            client = openai.OpenAI(api_key=openai_key)
            print("\nFalling back to OpenAI GPT-4o")
            models_to_run.append(("gpt-4o", call_openai, client))
        except ImportError:
            print("openai not installed. Run: pip install openai")

    if not models_to_run:
        print("\nERROR: No LLM API keys found. Add GEMINI_API_KEY or OPENAI_API_KEY to .env")
        sys.exit(1)

    # ── Load data ─────────────────────────────────────────────
    print("\nLoading validation set...")
    val = pd.read_csv("data/benchmark/phbench_validation.csv", dtype=str)
    y_true = val["label_series_a_within_18m"].astype(int).values

    # Merge with engineered features to get maker_count, maker_followers_total
    print("Engineering features...")
    try:
        from phbench.features import engineer_features
        val_feat = engineer_features(val)
        # engineer_features renames 'id' → 'post_id'; raw val uses 'id'
        # Add post_id alias to val so we can merge
        val_with_pid = val.copy()
        if "post_id" not in val_with_pid.columns:
            val_with_pid["post_id"] = val_with_pid["id"]
        extra_cols = [c for c in val_feat.columns
                      if c not in val_with_pid.columns or c == "post_id"]
        val_merged = val_with_pid.merge(val_feat[extra_cols], on="post_id", how="left")
    except Exception as e:
        print(f"  Warning: feature engineering failed ({e}), using raw val only")
        val_merged = val.copy()
        if "post_id" not in val_merged.columns:
            val_merged["post_id"] = val_merged["id"]
        val_merged["maker_count"] = 0
        val_merged["maker_followers_total"] = 0

    # Numeric coerce for safety
    for col in ["votesCount", "commentsCount", "reviewsCount", "reviewsRating",
                "maker_count", "maker_followers_total", "dailyRank"]:
        if col in val_merged.columns:
            val_merged[col] = pd.to_numeric(val_merged[col], errors="coerce")

    id_col   = "post_id" if "post_id" in val_merged.columns else "id"
    post_ids = val_merged[id_col].tolist()
    n_total  = len(val_merged)
    print(f"  {n_total:,} posts loaded | {int(y_true.sum())} positives")

    # ── Anonymize ─────────────────────────────────────────────
    print("\nAnonymizing posts...")
    signals = [anonymize_post(row) for _, row in val_merged.iterrows()]

    # Verify with 3 samples
    print("\n" + "─" * 60)
    print("ANONYMIZATION VERIFICATION — 3 sample prompts")
    print("─" * 60)
    for idx in [0, len(signals)//2, len(signals)-1]:
        print(f"\n  [Sample {idx}]")
        print(build_prompt(signals[idx]))
        print()

    if not _confirm("Do these look fully anonymized? No company names, no identifying text? (y/n): ", AUTO_YES):
        print("Aborting. Check anonymize_post() and TOPIC_MAP.")
        sys.exit(1)

    # ── Cost estimate ─────────────────────────────────────────
    tokens_per_call = 220  # prompt ~170 + response ~50
    n_models        = len(models_to_run)
    # Approximate costs: Gemini Flash ~$0.075/1M tokens, Pro ~$1.25/1M
    cost_lo = n_total * tokens_per_call * n_models * 0.075 / 1_000_000
    cost_hi = n_total * tokens_per_call * n_models * 1.25  / 1_000_000
    print(f"\nCost estimate: ${cost_lo:.2f}–${cost_hi:.2f} for {n_models} model(s) × {n_total:,} posts")
    print(f"  ({n_total * tokens_per_call * n_models:,} tokens total)")
    if not _confirm("Proceed? (y/n): ", AUTO_YES):
        print("Aborted.")
        sys.exit(0)

    # ── Run models ────────────────────────────────────────────
    all_metrics: list[dict] = []
    all_probs:   dict[str, np.ndarray] = {}
    all_reasons: dict[str, list[str]]  = {}

    for model_name, call_fn, client in models_to_run:
        short = model_name.replace("models/", "").replace("/", "-")
        ckpt_path = OUT_DIR / f"llm_vanilla_ckpt_{short}.csv"

        print(f"\n{'─'*60}")
        print(f"Running: {model_name}")
        print(f"Checkpoint: {ckpt_path}")
        print(f"{'─'*60}")

        probs, reasons = run_model(
            model_name, call_fn, client,
            signals, post_ids, y_true, ckpt_path,
        )

        # Evaluate
        metrics = evaluate_submission(y_true, probs, model_name=f"{short} Vanilla")
        metrics["mean_prob"] = float(probs.mean())
        metrics["overconfidence_ratio"] = float(probs.mean() / BASE_RATE)
        all_metrics.append(metrics)
        all_probs[short]   = probs
        all_reasons[short] = reasons

        # Calibration report
        print(f"\n  Calibration:")
        print(f"    Mean predicted probability : {probs.mean():.4f}")
        print(f"    True base rate             : {BASE_RATE:.4f}")
        print(f"    Overconfidence ratio       : {probs.mean()/BASE_RATE:.1f}×")

    # ── Analysis ──────────────────────────────────────────────
    model_probs_named = {m["model_name"]: all_probs[m["model_name"].split(" Vanilla")[0]]
                         for m in all_metrics}

    category_breakdown(val_merged, signals, model_probs_named, y_true)
    year_breakdown(val_merged, signals, model_probs_named, y_true)
    rank_signal_test(val_merged, signals, model_probs_named, y_true)

    # ── Comparison table ──────────────────────────────────────
    print_comparison_table(all_metrics)

    # ── Save outputs ──────────────────────────────────────────
    print(f"\nSaving results to {RESULTS_CSV}...")
    result_rows = []
    for i, (pid, sig, label) in enumerate(zip(post_ids, signals, y_true)):
        row = {
            "post_id":              pid,
            "true_label":           int(label),
            "anonymized_category":  sig["category"],
            "anonymized_period":    sig["launch_period"],
        }
        for short, probs in all_probs.items():
            row[f"{short}_prob"] = round(float(probs[i]), 6)
        for short, reasons in all_reasons.items():
            row[f"{short}_reasoning"] = reasons[i]
        result_rows.append(row)
    pd.DataFrame(result_rows).to_csv(RESULTS_CSV, index=False)

    summary = {
        "run_date": datetime.utcnow().isoformat() + "Z",
        "type": "LLM-VANILLA",
        "notes": "No company names, no text. Pure numerical signals. temperature=0. Base rate hint provided.",
        "n_posts": n_total,
        "n_positives": int(y_true.sum()),
        "base_rate": BASE_RATE,
        "ml_champion": ML_CHAMPION,
        "lr_baseline": LR_BASELINE,
        "models": all_metrics,
    }
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary to {SUMMARY_JSON}")

    # ── Sample reasonings ─────────────────────────────────────
    for short, reasons in all_reasons.items():
        print(f"\n── 10 Sample Reasonings [{short}] ────────────────────")
        positives = [i for i, l in enumerate(y_true) if l == 1]
        sample_idx = positives[:5] + list(range(0, 5))
        for idx in sample_idx[:10]:
            prob_str = f"{all_probs[short][idx]:.3f}"
            label_str = "✓ POSITIVE" if y_true[idx] else "  negative"
            print(f"  [{idx}] {label_str} | pred={prob_str} | {reasons[idx][:100]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
