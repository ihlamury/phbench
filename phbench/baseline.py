#!/usr/bin/env python3
"""
PHBench — Baseline Model Training

Trains three models on phbench_train.csv, evaluates on validation set,
generates figures, saves model pkl files, and writes the baseline submission.

Models:
    A) Logistic Regression  (StandardScaler, balanced class_weight, C=0.1)
    B) Random Forest        (n=500, max_depth=8, balanced)
    C) XGBoost              (n=500, max_depth=4, lr=0.05, scale_pos_weight, early stopping)

Outputs:
    models/phbench_baseline_lr.pkl
    models/phbench_baseline_rf.pkl
    models/phbench_baseline_xgb.pkl
    models/feature_names.json
    data/benchmark/phbench_baseline_submission.csv
    data/benchmark/feature_importance.csv
    figures/08_baseline_comparison.png
    figures/09_feature_importance.png
    figures/10_precision_recall_curve.png
    figures/11_roc_curve.png
    figures/12_calibration.png

Usage:
    python phbench/baseline.py
"""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_curve, precision_recall_curve, average_precision_score, roc_auc_score
)
from xgboost import XGBClassifier

from phbench.features import engineer_features
from phbench.evaluate import evaluate_submission

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR   = Path("data/benchmark")
MODEL_DIR  = Path("models")
FIG_DIR    = Path("figures")

TRAIN_FILE = DATA_DIR / "phbench_train.csv"
VAL_FILE   = DATA_DIR / "phbench_validation.csv"
TEST_FILE  = DATA_DIR / "phbench_test_features.csv"
LABEL_FILE = DATA_DIR / "phbench_test_labels.csv"


def load_split(path: Path, label_col: str = "label_series_a_within_18m"):
    df = pd.read_csv(path, dtype=str, low_memory=False)
    X  = engineer_features(df)
    feat_cols = [c for c in X.columns if c != "post_id"]
    if label_col in df.columns:
        y = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int).values
    else:
        y = None
    return X[feat_cols].values, y, X["post_id"].values, feat_cols


def build_models(scale_pos_weight: float):
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=0.1,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
        )),
    ])

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    xgb = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=42,
        verbosity=0,
        n_jobs=-1,
    )

    return {"lr": lr, "rf": rf, "xgb": xgb}


def train_models(models, X_tr, y_tr, X_val, y_val):
    print("\nTraining models...")
    fitted = {}

    for name, model in models.items():
        print(f"  Training {name.upper()}...", end=" ", flush=True)
        if name == "xgb":
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            n_trees = model.best_iteration + 1 if hasattr(model, "best_iteration") else model.n_estimators
            print(f"done (best iteration: {n_trees})")
        else:
            model.fit(X_tr, y_tr)
            print("done")
        fitted[name] = model

    return fitted


def get_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def compute_all_metrics(fitted, X_val, y_val, feat_cols):
    results = {}
    for name, model in fitted.items():
        prob = get_proba(model, X_val)
        metrics = evaluate_submission(
            y_true=y_val, y_prob=prob,
            model_name=name.upper(), print_results=True,
        )
        results[name] = {"prob": prob, "metrics": metrics}
    return results


def extract_feature_importance(fitted, feat_cols):
    rows = []

    # Logistic Regression: |coef|
    lr_clf = fitted["lr"].named_steps["clf"]
    lr_imp = np.abs(lr_clf.coef_[0])
    for f, imp in zip(feat_cols, lr_imp):
        rows.append({"feature": f, "model": "lr", "importance": imp})

    # Random Forest: mean decrease impurity
    rf_imp = fitted["rf"].feature_importances_
    for f, imp in zip(feat_cols, rf_imp):
        rows.append({"feature": f, "model": "rf", "importance": imp})

    # XGBoost: gain
    xgb_imp = fitted["xgb"].feature_importances_
    for f, imp in zip(feat_cols, xgb_imp):
        rows.append({"feature": f, "model": "xgb", "importance": imp})

    df = pd.DataFrame(rows)
    # Normalize per model to [0,1]
    df["importance_norm"] = df.groupby("model")["importance"].transform(
        lambda x: (x - x.min()) / (x.max() - x.min() + 1e-9)
    )
    return df


# ── Figures ────────────────────────────────────────────────────────────────────

COLORS = {"lr": "#2196F3", "rf": "#4CAF50", "xgb": "#FF5722"}
LABELS = {"lr": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}


def fig_baseline_comparison(results, y_val, out_path):
    metrics_list = [
        ("AUC-ROC",        "auc_roc"),
        ("Avg Precision",  "avg_precision"),
        ("Precision@100",  "precision_at_100"),
        ("F1 @0.5",        "f1_at_05"),
    ]
    names  = list(results.keys())
    x      = np.arange(len(metrics_list))
    width  = 0.22

    fig, ax = plt.subplots(figsize=(11, 5))
    for i, name in enumerate(names):
        vals = [results[name]["metrics"][mk] for _, mk in metrics_list]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=LABELS[name],
                      color=COLORS[name], alpha=0.85, edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in metrics_list])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("PHBench — Baseline Model Comparison (Validation Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def fig_feature_importance(imp_df, out_path, top_n=20):
    # Use XGBoost importance, normalized
    xgb_imp = (
        imp_df[imp_df["model"] == "xgb"]
        .sort_values("importance_norm", ascending=False)
        .head(top_n)
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, model_name in zip(axes, ["xgb", "rf", "lr"]):
        sub = (
            imp_df[imp_df["model"] == model_name]
            .sort_values("importance_norm", ascending=False)
            .head(top_n)
        )
        ax.barh(sub["feature"][::-1], sub["importance_norm"][::-1],
                color=COLORS[model_name], alpha=0.85)
        ax.set_xlabel("Normalized importance")
        ax.set_title(LABELS[model_name], fontweight="bold")
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle(f"PHBench — Top {top_n} Feature Importances", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def fig_precision_recall(results, y_val, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    base_rate = y_val.mean()
    ax.axhline(base_rate, color="gray", linestyle="--", linewidth=1,
               label=f"Baseline (rate={base_rate:.3%})")

    for name, res in results.items():
        prec, rec, _ = precision_recall_curve(y_val, res["prob"])
        ap = res["metrics"]["avg_precision"]
        ax.plot(rec, prec, color=COLORS[name], linewidth=2,
                label=f"{LABELS[name]} (AP={ap:.4f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("PHBench — Precision-Recall Curves (Validation Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def fig_roc_curve(results, y_val, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random")

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_val, res["prob"])
        auc = res["metrics"]["auc_roc"]
        ax.plot(fpr, tpr, color=COLORS[name], linewidth=2,
                label=f"{LABELS[name]} (AUC={auc:.4f})")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("PHBench — ROC Curves (Validation Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


def fig_calibration(results, y_val, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Perfect calibration")

    for name, res in results.items():
        frac_pos, mean_pred = calibration_curve(y_val, res["prob"], n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", color=COLORS[name], linewidth=2,
                label=LABELS[name])

    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("PHBench — Calibration Curves (Validation Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading data...")
    X_tr, y_tr, _, feat_cols = load_split(TRAIN_FILE)
    X_val, y_val, _, _       = load_split(VAL_FILE)
    X_te, _, post_ids_te, _  = load_split(TEST_FILE)

    n_pos  = y_tr.sum()
    n_neg  = len(y_tr) - n_pos
    spw    = n_neg / max(n_pos, 1)

    print(f"  Train : {len(y_tr):,} rows | {n_pos} positives | scale_pos_weight={spw:.1f}")
    print(f"  Val   : {len(y_val):,} rows | {y_val.sum()} positives")
    print(f"  Test  : {len(X_te):,} rows (labels withheld)")
    print(f"  Features: {len(feat_cols)}")

    # Train
    models = build_models(scale_pos_weight=spw)
    fitted = train_models(models, X_tr, y_tr, X_val, y_val)

    # Evaluate on validation
    print("\n" + "=" * 60)
    print("Validation results:")
    results = compute_all_metrics(fitted, X_val, y_val, feat_cols)

    # Save models
    print("\nSaving models...")
    for name, model in fitted.items():
        pkl_path = MODEL_DIR / f"phbench_baseline_{name}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)
        print(f"  Saved: {pkl_path}")

    feat_json = MODEL_DIR / "feature_names.json"
    with open(feat_json, "w") as f:
        json.dump(feat_cols, f, indent=2)
    print(f"  Saved: {feat_json}")

    # Baseline submission: use XGBoost predictions on test set
    print("\nGenerating baseline submission (XGBoost on test set)...")
    xgb_prob_te = get_proba(fitted["xgb"], X_te)
    submission = pd.DataFrame({
        "post_id": post_ids_te,
        "series_a_prob": xgb_prob_te.round(6),
    })
    sub_path = DATA_DIR / "phbench_baseline_submission.csv"
    submission.to_csv(sub_path, index=False)
    print(f"  Saved: {sub_path}  ({len(submission):,} rows)")

    # Evaluate baseline on test set (using labels file)
    if LABEL_FILE.exists():
        print("\nEvaluating XGBoost baseline on test set:")
        labels  = pd.read_csv(LABEL_FILE)
        labels["post_id"]     = labels["post_id"].astype(str)
        submission["post_id"] = submission["post_id"].astype(str)
        merged  = labels.merge(submission, on="post_id", how="left")
        missing = merged["series_a_prob"].isna().sum()
        if missing:
            print(f"  WARNING: {missing} missing predictions — filling 0")
            merged["series_a_prob"] = merged["series_a_prob"].fillna(0.0)
        evaluate_submission(
            y_true=merged["label_series_a_within_18m"].values,
            y_prob=merged["series_a_prob"].values,
            model_name="XGBoost baseline (Test set)",
        )

    # Feature importance
    print("\nComputing feature importances...")
    imp_df = extract_feature_importance(fitted, feat_cols)
    imp_path = DATA_DIR / "feature_importance.csv"
    imp_df.to_csv(imp_path, index=False)
    print(f"  Saved: {imp_path}")

    # Figures
    print("\nGenerating figures...")
    fig_baseline_comparison(results, y_val, FIG_DIR / "08_baseline_comparison.png")
    fig_feature_importance(imp_df, FIG_DIR / "09_feature_importance.png")
    fig_precision_recall(results, y_val, FIG_DIR / "10_precision_recall_curve.png")
    fig_roc_curve(results, y_val, FIG_DIR / "11_roc_curve.png")
    fig_calibration(results, y_val, FIG_DIR / "12_calibration.png")

    print("\n" + "=" * 60)
    print("Baseline training complete.")


if __name__ == "__main__":
    main()
