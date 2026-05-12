#!/usr/bin/env python3
"""
Build notebooks/02_getting_started.ipynb programmatically.
Run: python notebooks/build_getting_started.py
"""

import json
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()

# Metadata
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12.0"},
}

cells = []


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


# ── Title ─────────────────────────────────────────────────────────────────────
cells.append(md("""
# PHBench — Getting Started

This notebook walks you end-to-end through PHBench:
1. Load the training data
2. Engineer features
3. Train a simple model
4. Generate predictions on the test set
5. Build a submission file
6. Check your score against the validation labels locally

**Time to complete:** ~5 minutes
**Requires:** `data/benchmark/` files, `pip install -r requirements.txt`
"""))

# ── 0. Setup ──────────────────────────────────────────────────────────────────
cells.append(md("## 0. Setup"))

cells.append(code("""
import os, sys
from pathlib import Path

# Navigate to repo root so all relative paths work
notebook_dir = Path(os.getcwd())
root = notebook_dir
while root != root.parent:
    if (root / "data").exists() and (root / "phbench").exists():
        break
    root = root.parent

os.chdir(root)
if str(root) not in sys.path:
    sys.path.insert(0, str(root))

print(f"Working directory: {root}")
"""))

cells.append(code("""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from phbench.features import engineer_features, feature_summary
from phbench.evaluate import evaluate_submission

print("All imports OK")
"""))

# ── 1. Load Data ──────────────────────────────────────────────────────────────
cells.append(md("""
## 1. Load the Training Data

PHBench provides three splits:
- **train** (47,071 posts, 372 positives) — use this for training
- **validation** (6,753 posts, 53 positives) — use this for model selection
- **test** (13,468 posts, labels withheld) — submit predictions here

The primary label is `label_series_a_within_18m`:
`1` if the company raised Series A within 18 months of the PH launch, `0` otherwise.
"""))

cells.append(code("""
# Load all three splits (dtype=str prevents mixed-type column issues)
train = pd.read_csv("data/benchmark/phbench_train.csv",      dtype=str, low_memory=False)
val   = pd.read_csv("data/benchmark/phbench_validation.csv", dtype=str, low_memory=False)
test  = pd.read_csv("data/benchmark/phbench_test_features.csv", dtype=str, low_memory=False)

print(f"Train      : {len(train):,} rows | {train['label_series_a_within_18m'].astype(int).sum()} positives")
print(f"Validation : {len(val):,} rows | {val['label_series_a_within_18m'].astype(int).sum()} positives")
print(f"Test       : {len(test):,} rows | labels withheld")
print(f"\\nColumns in train: {len(train.columns)}")
print(train.dtypes.head(10))
"""))

# ── 2. Feature Engineering ────────────────────────────────────────────────────
cells.append(md("""
## 2. Feature Engineering

`engineer_features()` transforms the raw CSV into 63 model-ready features.
It is deterministic, handles nulls gracefully, and works identically on train and test sets.
"""))

cells.append(code("""
X_train = engineer_features(train)
X_val   = engineer_features(val)
X_test  = engineer_features(test)

feat_cols = [c for c in X_train.columns if c != "post_id"]
print(f"Feature matrix shape: {X_train[feat_cols].shape}")
print(f"\\nSample features:")
print(X_train[feat_cols].head(3).to_string())
"""))

cells.append(code("""
# Print full feature summary
feature_summary(X_train)
"""))

# ── 3. Extract labels ─────────────────────────────────────────────────────────
cells.append(md("""
## 3. Extract Labels
"""))

cells.append(code("""
y_train = pd.to_numeric(train["label_series_a_within_18m"], errors="coerce").fillna(0).astype(int).values
y_val   = pd.to_numeric(val["label_series_a_within_18m"],   errors="coerce").fillna(0).astype(int).values

print(f"Train positives: {y_train.sum()} / {len(y_train)}  ({y_train.mean():.2%})")
print(f"Val   positives: {y_val.sum()} / {len(y_val)}  ({y_val.mean():.2%})")

X_tr = X_train[feat_cols].values
X_v  = X_val[feat_cols].values
X_te = X_test[feat_cols].values
"""))

# ── 4. Train a simple model ───────────────────────────────────────────────────
cells.append(md("""
## 4. Train a Simple Model

We start with Logistic Regression — it's fast, interpretable, and surprisingly
strong on this benchmark (AUC-ROC ~0.82).

Key tip: **always use `class_weight='balanced'`** due to the 1:126 class imbalance.
"""))

cells.append(code("""
model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )),
])

model.fit(X_tr, y_train)
print("Model trained.")
"""))

# ── 5. Evaluate on validation ─────────────────────────────────────────────────
cells.append(md("""
## 5. Evaluate on Validation Set

Use the official `evaluate_submission()` function to compute all PHBench metrics.
This is exactly the same function used for official scoring.
"""))

cells.append(code("""
val_prob = model.predict_proba(X_v)[:, 1]

metrics = evaluate_submission(
    y_true=y_val,
    y_prob=val_prob,
    model_name="Logistic Regression (quickstart)",
)
"""))

cells.append(code("""
# Visualize score distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
ax.hist(val_prob[y_val == 0], bins=50, alpha=0.6, label="Negative (no SA)", color="#2196F3", density=True)
ax.hist(val_prob[y_val == 1], bins=20, alpha=0.8, label="Positive (SA within 18m)", color="#FF5722", density=True)
ax.set_xlabel("Predicted probability")
ax.set_ylabel("Density")
ax.set_title("Score distribution by label")
ax.legend()

ax = axes[1]
from sklearn.metrics import precision_recall_curve
prec, rec, _ = precision_recall_curve(y_val, val_prob)
ax.plot(rec, prec, color="#2196F3", linewidth=2)
ax.axhline(y_val.mean(), color="gray", linestyle="--", label=f"Baseline rate ({y_val.mean():.2%})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve")
ax.legend()

fig.tight_layout()
plt.show()
"""))

# ── 6. Generate submission ────────────────────────────────────────────────────
cells.append(md("""
## 6. Generate a Submission File

Apply the trained model to the test features and save predictions.
"""))

cells.append(code("""
test_prob = model.predict_proba(X_te)[:, 1]

submission = pd.DataFrame({
    "post_id": X_test["post_id"],
    "series_a_prob": test_prob.round(6),
})

out_path = "data/benchmark/my_quickstart_submission.csv"
submission.to_csv(out_path, index=False)

print(f"Submission saved: {out_path}")
print(f"Rows: {len(submission):,}")
print(f"\\nSample:")
print(submission.head())
"""))

# ── 7. Validate locally ───────────────────────────────────────────────────────
cells.append(md("""
## 7. Validate Against Validation Labels

Before submitting to the official scorer, check your model on the validation set
using the same format as the test submission.
"""))

cells.append(code("""
# Build a validation submission (same format as test)
val_submission = pd.DataFrame({
    "post_id": X_val["post_id"],
    "series_a_prob": val_prob.round(6),
})

val_labels = pd.DataFrame({
    "post_id": X_val["post_id"],
    "label_series_a_within_18m": y_val,
})

merged = val_labels.merge(val_submission, on="post_id", how="left")
merged["series_a_prob"] = merged["series_a_prob"].fillna(0.0)

print("Official score on validation set:")
metrics_val = evaluate_submission(
    y_true=merged["label_series_a_within_18m"].values,
    y_prob=merged["series_a_prob"].values,
    model_name="My Model (validation check)",
)
"""))

# ── 8. Next steps ─────────────────────────────────────────────────────────────
cells.append(md("""
## 8. Next Steps

You've successfully run an end-to-end PHBench pipeline. Here are ideas for
improving on the Logistic Regression baseline (AUC-ROC ~0.82):

### Quick wins
- **XGBoost with scale_pos_weight** — see `phbench/baseline.py` for full implementation
- **Calibrate probabilities** — LR and XGBoost outputs are poorly calibrated;
  isotonic regression on val set typically improves Avg Precision
- **Feature selection** — try dropping the 10 weakest features to reduce noise

### Medium effort
- **Tagline embeddings** — encode `tagline` with a sentence transformer and add
  top-k PCA components as features
- **LLM-scored taglines** — prompt an LLM to rate tagline quality/clarity on [0,1]
- **Temporal trends** — add rolling average of vote counts for similar topics in
  the same quarter (external signal about market heat)

### High effort
- **Graph features** — maker co-launch network; if maker A and B co-launched a
  successful product before, their next launch should score higher
- **Founder signal** — cross-reference maker IDs with LinkedIn/Twitter profiles
  to get prior founding experience, exits, and follower count
- **Full text model** — fine-tune a small LM on (tagline, description) pairs with
  the binary SA label

### Official submission
Once you're happy with validation performance:
```bash
# Score against private test labels (maintainer only):
PYTHONPATH=. python phbench/score_submission.py \\
    --submission data/benchmark/my_quickstart_submission.csv \\
    --team "Your Team Name" \\
    --model "Logistic Regression quickstart"
```

See `phbench/README.md` for the full benchmark guide.
"""))

nb.cells = cells

out = Path("notebooks/02_getting_started.ipynb")
out.write_text(json.dumps(nbf.writes(nb), indent=1))
# nbformat writes as string, so just use nbf directly:
with open(out, "w") as f:
    nbf.write(nb, f)

print(f"Written: {out}")
