"""
Track B — Purchase-Intent Classification.

Target: high_value_basket (1 = basket total >= 75th percentile).

Models:
  1. Logistic Regression (baseline)
  2. Random Forest
  3. XGBoost

Pipeline:
  - Stratified 80/20 train/test split
  - SMOTE on training partition only
  - 5-fold stratified cross-validation (within training) for model selection
  - Metrics: Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
  - Feature importance plots

Reads:  code/data/processed/baskets.csv
Writes: code/results/tables/classification_*.csv
        code/results/figures/clf_*.png
        code/results/models/clf_*.pkl
"""

import pickle
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parents[2]
PROC    = ROOT / "code" / "data" / "processed"
TABLES  = ROOT / "code" / "results" / "tables"
FIGURES = ROOT / "code" / "results" / "figures"
MODELS  = ROOT / "code" / "results" / "models"

FEATURE_COLS = [
    "num_line_items", "total_quantity", "avg_unit_price",
    "max_unit_price", "min_unit_price",
    "category_diversity", "unique_products",
    "day_of_week", "is_weekend", "week_of_month", "month",
    "store_kisimenti", "customer_type",
]
CAT_COLS = [c for c in [
    "cat_BREAD", "cat_PASTRY", "cat_CAKE", "cat_SAVORY",
    "cat_COOKIE", "cat_SANDWICH", "cat_BEVERAGE",
    "cat_CHICKEN", "cat_SPECIALTY", "cat_SAWACITI", "cat_OTHER",
]]
TARGET = "high_value"


def load_baskets() -> pd.DataFrame:
    df = pd.read_csv(PROC / "baskets.csv")
    return df


def prepare_features(df: pd.DataFrame):
    all_features = FEATURE_COLS + [c for c in CAT_COLS if c in df.columns]
    # Fill any missing category dummies with 0
    for c in all_features:
        if c not in df.columns:
            df[c] = 0
    X = df[all_features].fillna(0).values
    y = df[TARGET].values
    feature_names = all_features
    return X, y, feature_names


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_true, y_prob),
    }


# ── Models definition ──────────────────────────────────────────────────────

def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None,
            min_samples_split=5, random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1, verbosity=0,
        ),
    }


# ── Training + evaluation ──────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test,
                       feature_names) -> tuple[pd.DataFrame, dict, dict]:
    """
    For each model:
      1. Apply SMOTE to training set only
      2. 5-fold stratified CV on (SMOTE-augmented) training set
      3. Evaluate on held-out test set
    """
    models = build_models()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Apply SMOTE on training data only
    sm = SMOTE(random_state=42)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"[classification] SMOTE: {y_train.sum()}/{len(y_train)} -> "
          f"{y_train_res.sum()}/{len(y_train_res)} positive examples")

    results = []
    trained_models = {}
    test_predictions = {}

    for name, model in models.items():
        print(f"\n[classification] Training: {name}")

        # 5-fold CV on resampled training data
        cv_scores = cross_validate(
            model, X_train_res, y_train_res,
            cv=cv, scoring=["accuracy", "f1", "roc_auc"],
            return_train_score=False, n_jobs=-1,
        )
        cv_f1  = cv_scores["test_f1"].mean()
        cv_auc = cv_scores["test_roc_auc"].mean()
        print(f"  CV F1={cv_f1:.4f}  CV AUC={cv_auc:.4f}")

        # Final fit on all resampled training data
        model.fit(X_train_res, y_train_res)
        trained_models[name] = model

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        test_predictions[name] = (y_pred, y_prob)

        m = compute_metrics(y_test, y_pred, y_prob)
        results.append({
            "Model":     name,
            "CV_F1":     round(cv_f1, 4),
            "CV_AUC":    round(cv_auc, 4),
            "Accuracy":  round(m["accuracy"],  4),
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"],    4),
            "F1":        round(m["f1"],        4),
            "ROC_AUC":   round(m["roc_auc"],   4),
        })
        print(f"  Test  Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
              f"R={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f}")

        # Save model
        with open(MODELS / f"clf_{name.lower().replace(' ', '_')}.pkl", "wb") as f:
            pickle.dump(model, f)

    results_df = pd.DataFrame(results)
    return results_df, trained_models, test_predictions


# ── Visualisations ─────────────────────────────────────────────────────────

def plot_confusion_matrices(y_test, test_predictions):
    names = list(test_predictions.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        y_pred, _ = test_predictions[name]
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Standard", "High-Value"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)

    plt.tight_layout()
    path = FIGURES / "clf_confusion_matrices.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[classification] Saved: {path}")


def plot_roc_curves(y_test, test_predictions):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    for (name, (_, y_prob)), color in zip(test_predictions.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Purchase-Intent Classification")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    path = FIGURES / "clf_roc_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[classification] Saved: {path}")


def plot_feature_importance(trained_models, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, name in zip(axes, ["Random Forest", "XGBoost"]):
        model = trained_models[name]
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            continue

        idx = np.argsort(importances)[-15:]
        ax.barh(np.array(feature_names)[idx], importances[idx],
                color="#1f77b4", alpha=0.8)
        ax.set_title(f"Feature Importance — {name}")
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = FIGURES / "clf_feature_importance.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[classification] Saved: {path}")


def plot_model_comparison(results_df: pd.DataFrame):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#1f77b4", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (_, row) in enumerate(results_df.iterrows()):
        vals = [row[m] for m in metrics]
        ax.bar(x + i * width, vals, width, label=row["Model"], color=colors[i], alpha=0.85)
        for xi, v in zip(x + i * width, vals):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7, rotation=45)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Performance Comparison — Test Set")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = FIGURES / "clf_model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[classification] Saved: {path}")


# ── Entry point ────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("CLASSIFICATION — Purchase-Intent Prediction")
    print("=" * 60)

    df = load_baskets()
    X, y, feature_names = prepare_features(df)

    print(f"[classification] Dataset: {X.shape[0]} baskets | "
          f"{X.shape[1]} features | "
          f"class balance = {y.mean():.1%} high-value")

    # Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[classification] Train: {len(X_train)} | Test: {len(X_test)}")

    results_df, trained_models, test_predictions = train_and_evaluate(
        X_train, X_test, y_train, y_test, feature_names
    )

    results_df.to_csv(TABLES / "classification_results.csv", index=False)
    print("\nResults Summary:")
    print(results_df.to_string(index=False))

    # Detailed classification reports
    for name, (y_pred, _) in test_predictions.items():
        report = classification_report(y_test, y_pred,
                                       target_names=["Standard", "High-Value"])
        with open(TABLES / f"clf_report_{name.lower().replace(' ', '_')}.txt", "w") as f:
            f.write(f"Classification Report — {name}\n")
            f.write("=" * 60 + "\n")
            f.write(report)

    plot_confusion_matrices(y_test, test_predictions)
    plot_roc_curves(y_test, test_predictions)
    plot_feature_importance(trained_models, feature_names)
    plot_model_comparison(results_df)

    best_model = results_df.loc[results_df["ROC_AUC"].idxmax(), "Model"]
    print(f"\n[classification] Best model: {best_model} "
          f"(AUC={results_df.loc[results_df['ROC_AUC'].idxmax(),'ROC_AUC']:.4f})")
    print("[classification] Done.")
    return results_df, trained_models


if __name__ == "__main__":
    run()
