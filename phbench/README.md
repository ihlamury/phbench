# PHBench — Quick Start for Participants

**Task:** Binary classification — predict whether a Product Hunt launch leads to a Series A funding round within 18 months.

**Primary metric:** F0.5 (precision-weighted)
**Champion AUC-ROC:** 0.8499 (ENS_ISO — ensemble + isotonic calibration, F0.5=0.2893, AP lift=14.5×)
**ML baseline AUC-ROC:** 0.8249 (Logistic Regression on 62 engineered features)
**LLM baseline AUC-ROC:** 0.7130 (Gemini 3 Flash, anonymized numerical signals only)

---

## Setup

```bash
git clone https://github.com/ihlamury/vc-market
cd vc-market
pip install -r requirements.txt
```

## Data Files

Email **ihlamuryagiz@gmail.com** with subject `PHBench Data Access` to receive the dataset,
or visit [phbench.com](https://phbench.com).

Place the files in `data/benchmark/` and you are ready to go:

| File | What to do with it |
|---|---|
| `phbench_public_train.csv` | Train your model on this (47,071 posts + labels) |
| `phbench_public_validation.csv` | Measure your own performance locally (6,753 posts + labels) |
| `phbench_public_test.csv` | Generate predictions on this (13,468 posts, no labels) |
| `phbench_public_sample_submission.csv` | Shows the exact format to submit |

All files use `anon_id` instead of real Product Hunt post IDs — company identities are anonymized.
The test labels are held privately by the benchmark maintainer for official scoring.

## Train the Baseline

```bash
PYTHONPATH=. python phbench/baseline.py
```

Trains Logistic Regression, Random Forest, and XGBoost on the 63 engineered features. Prints validation metrics, saves model pkl files to `models/`, and generates figures to `figures/`.

## Engineer Features

```python
import pandas as pd
from phbench.features import engineer_features

train = pd.read_csv("data/benchmark/public/phbench_public_train.csv", dtype=str)
X = engineer_features(train)   # DataFrame with 62 features + anon_id
```

Features are deterministic and null-safe. Run `python phbench/features.py` to see a full feature summary with statistics.

## Generate a Submission

Your submission must be a CSV with two columns:

```
anon_id,series_a_prob
10b1063b80cd7671,0.042
a09417f6495c5837,0.011
...
```

- **anon_id**: must match IDs in `phbench_public_test.csv`
- **series_a_prob**: predicted probability in [0.0, 1.0]
- All 13,468 test anon_ids must be present (missing rows are filled with 0.0)

Example using the XGBoost baseline:

```python
import pickle, json, pandas as pd
from phbench.features import engineer_features

test = pd.read_csv("data/benchmark/public/phbench_public_test.csv", dtype=str)
X_test = engineer_features(test)
feat_cols = [c for c in X_test.columns if c != "anon_id"]

with open("models/phbench_baseline_xgb.pkl", "rb") as f:
    model = pickle.load(f)

prob = model.predict_proba(X_test[feat_cols].values)[:, 1]

submission = pd.DataFrame({
    "anon_id": X_test["anon_id"],
    "series_a_prob": prob.round(6),
})
submission.to_csv("my_submission.csv", index=False)
```

## Validate Your Submission Locally

Score against the validation labels (public):

```python
from phbench.evaluate import evaluate_submission
import pandas as pd

val = pd.read_csv("data/benchmark/public/phbench_public_validation.csv", dtype=str)
my_sub = pd.read_csv("my_submission_val.csv")   # predictions on val set

merged = val.merge(my_sub, on="anon_id", how="left")
evaluate_submission(
    y_true=merged["label_series_a_within_18m"].astype(int).values,
    y_prob=merged["series_a_prob"].fillna(0).values,
    model_name="My Model",
)
```

## Submit for Official Scoring

Send your submission CSV to the benchmark maintainer (Yagiz Ihlamur).
It will be scored with:

```bash
PYTHONPATH=. python phbench/score_submission.py \
    --submission your_submission.csv \
    --team "Your Team" \
    --model "Short model description"
```

## Evaluation Metrics

| Metric | Description |
|---|---|
| **AUC-ROC** (primary) | Area under ROC curve |
| Avg Precision | Area under precision-recall curve |
| Precision@50 | Precision among top 50 highest-prob predictions |
| Precision@100 | Precision among top 100 |
| Precision@200 | Precision among top 200 |
| F1 @0.5 | F1 at 0.5 threshold |

## Leaderboard (Validation Set)

6,753 posts | 53 positives | 0.78% base rate

| # | Model | AUC-ROC | Avg Prec | AP Lift | P@50 | P@100 | P@200 | F0.5 |
|---|---|---|---|---|---|---|---|---|
| 1 | **ENS_ISO** — avg(XGB FS4 + ENS_LR Stack + LR FS6) + isotonic | **0.8499** | **0.1130** | **14.5×** | 0.10 | 0.13 | 0.09 | **0.2893** |
| 2 | ENS_avg — avg(XGB FS4 + ENS_LR Stack + LR FS6) | 0.8358 | 0.0940 | 12.1× | 0.08 | 0.09 | 0.07 | 0.2713 |
| 3 | LGBM FS3 + ISO — LightGBM 34 features + isotonic | 0.7932 | 0.0659 | 8.5× | 0.06 | 0.08 | 0.06 | 0.2475 |
| 4 | XGB FS4 + ISO — XGBoost 62 features + isotonic | 0.8448 | 0.0737 | 9.4× | 0.07 | 0.10 | 0.07 | 0.2367 |
| 5 | XGB FS4 — XGBoost 62 features | 0.8293 | 0.0705 | 9.0× | 0.07 | 0.10 | 0.07 | 0.2229 |
| 6 | LR FS4 — Logistic Regression 62 features (ML baseline) | 0.8249 | 0.0471 | 6.0× | 0.04 | 0.06 | 0.05 | 0.1274 |
| 7 `LLM` | Gemini 3 Flash — vanilla prompt, anonymized signals | 0.7130 | 0.0342 | 4.4× | 0.12 | 0.06 | 0.055 | 0.0000 |
| 8 `LLM` | Gemini 2.5 Flash — vanilla prompt, anonymized signals | 0.6970 | 0.0217 | 2.8× | 0.00 | 0.06 | 0.00 | 0.0000 |

AP Lift = Avg Precision / base rate (0.0078). Champion ENS_ISO achieves **14.5×** lift over random, driven by isotonic calibration on top of a 3-model ensemble.

## Tips for Beating the Baseline

1. **The rank features are strong.** `daily_rank` and `rank_bucket` are the most predictive single features. Rank #1 has a 2.22% conversion rate vs 0.78% baseline.
2. **Maker follower count is surprisingly weak.** Use maker_count over raw followers.
3. **Tuesday–Thursday launches are ~2× better.** `is_prime_window` is meaningful.
4. **AI topic × year is growing.** AI-tagged posts in recent years have higher rates.
5. **Class imbalance is severe (1:126).** Always use class weights or scale_pos_weight.
6. **Try calibration.** The XGBoost baseline is poorly calibrated — isotonic regression or Platt scaling on the validation set can improve Avg Precision significantly.
7. **Text features have headroom.** The current baseline uses only surface statistics (length, word count). Tagline embeddings or LLM scoring should improve results.

## LLM Vanilla Evaluation

`llm_vanilla.py` evaluates frontier LLMs using only anonymized numerical signals — no company names, product names, or text. This isolates how much signal exists in the raw quantitative features alone.

**Signals passed to LLM:**
- Category (PH topic)
- Launch period (year + quarter)
- Day of week
- Prime launch window (Tue/Wed/Thu)
- Upvotes (rounded)
- Comments (rounded)
- Daily rank
- Number of makers
- Total maker followers (rounded)

```bash
# Run with any Gemini or OpenAI model
PYTHONPATH=. python3 -u phbench/llm_vanilla.py --yes --model models/gemini-2.5-flash
PYTHONPATH=. python3 -u phbench/llm_vanilla.py --yes --model models/gemini-3-flash-preview
PYTHONPATH=. python3 -u phbench/llm_vanilla.py --yes --model gpt-4o

# List available Gemini models
PYTHONPATH=. python3 phbench/llm_vanilla.py --list-models
```

Checkpoints are saved every 100 posts to `data/experiments/llm_vanilla_{model}.csv`. Re-running resumes from where it stopped.

## Repository Structure

```
phbench/
├── features.py          # Feature engineering (62 features)
├── evaluate.py          # Official evaluation function
├── baseline.py          # Train LR, RF, XGBoost baselines
├── score_submission.py  # Score + append to leaderboard
├── split_dataset.py     # Reproduce the train/val/test split
├── llm_vanilla.py       # LLM evaluation with anonymized signals
└── README.md            # This file

data/benchmark/
├── phbench_train.csv
├── phbench_validation.csv
├── phbench_test_features.csv
├── phbench_sample_submission.csv
├── phbench_baseline_submission.csv
├── feature_importance.csv
├── leaderboard.csv
└── data_card.md

models/
├── phbench_baseline_xgb.pkl
├── phbench_baseline_lr.pkl
├── phbench_baseline_rf.pkl
└── feature_names.json

figures/
├── 08_baseline_comparison.png
├── 09_feature_importance.png
├── 10_precision_recall_curve.png
├── 11_roc_curve.png
└── 12_calibration.png

notebooks/
├── 01_eda.ipynb             # Exploratory data analysis
└── 02_getting_started.ipynb # End-to-end quickstart
```
