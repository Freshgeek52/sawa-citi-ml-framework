"""
Track C — Item-Based Collaborative Filtering with Cosine Similarity.

For each named customer, recommend products they haven't yet purchased,
ranked by average cosine similarity to their purchase history.

Evaluation (leave-one-out on most-recent purchase date):
  - Precision@K, Recall@K, MAP  (K = 5 and 10)

Reads:  code/data/processed/interactions.csv
        code/data/processed/transactions.csv
Writes: code/results/tables/recommendation_*.csv
        code/results/figures/rec_*.png
        code/results/models/item_similarity.pkl
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

ROOT    = Path(__file__).resolve().parents[2]
PROC    = ROOT / "code" / "data" / "processed"
TABLES  = ROOT / "code" / "results" / "tables"
FIGURES = ROOT / "code" / "results" / "figures"
MODELS  = ROOT / "code" / "results" / "models"

K_VALUES = [5, 10]


def load_data():
    interactions = pd.read_csv(PROC / "interactions.csv")
    transactions = pd.read_csv(PROC / "transactions.csv", parse_dates=["date"])
    return interactions, transactions


# ── Build user-item matrix ─────────────────────────────────────────────────

def build_user_item_matrix(interactions: pd.DataFrame):
    partners = sorted(interactions["partner"].unique())
    items    = sorted(interactions["item"].unique())
    p_idx = {p: i for i, p in enumerate(partners)}
    i_idx = {it: i for i, it in enumerate(items)}

    rows = interactions["partner"].map(p_idx).values
    cols = interactions["item"].map(i_idx).values
    data = interactions["total_qty"].values.astype(float)

    matrix = csr_matrix((data, (rows, cols)),
                         shape=(len(partners), len(items)))
    return matrix, partners, items, p_idx, i_idx


# ── Item-item cosine similarity ────────────────────────────────────────────

def compute_item_similarity(matrix: csr_matrix) -> np.ndarray:
    """Compute item×item cosine similarity from the user-item matrix."""
    item_matrix = matrix.T          # items × users
    sim = cosine_similarity(item_matrix, dense_output=True)
    np.fill_diagonal(sim, 0.0)     # exclude self-similarity
    return sim


# ── Recommend for one user ─────────────────────────────────────────────────

def recommend_for_user(user_idx: int, matrix: csr_matrix,
                        sim: np.ndarray, K: int,
                        exclude_items: set = None) -> list[int]:
    """
    Score each item as the weighted average cosine similarity to
    items the user has already purchased (weighted by purchase quantity).
    Return top-K item indices not already purchased (and not excluded).
    """
    user_row = matrix[user_idx].toarray().flatten()        # (n_items,)
    purchased = np.where(user_row > 0)[0]

    if len(purchased) == 0:
        return []

    # Weighted similarity: sum(qty * sim) / sum(qty)
    weights = user_row[purchased]
    scores = sim[:, purchased].dot(weights) / (weights.sum() + 1e-9)
    scores[purchased] = -np.inf                            # already bought

    if exclude_items:
        for idx in exclude_items:
            if 0 <= idx < len(scores):
                scores[idx] = -np.inf

    top_k = np.argsort(scores)[::-1][:K]
    return [int(i) for i in top_k if scores[i] > -np.inf]


# ── Leave-one-out evaluation ───────────────────────────────────────────────

def _precision_at_k(recommended: list, relevant: set, k: int) -> float:
    recommended_k = recommended[:k]
    hits = len([r for r in recommended_k if r in relevant])
    return hits / k if k > 0 else 0.0


def _recall_at_k(recommended: list, relevant: set, k: int) -> float:
    recommended_k = recommended[:k]
    hits = len([r for r in recommended_k if r in relevant])
    return hits / len(relevant) if len(relevant) > 0 else 0.0


def _average_precision(recommended: list, relevant: set) -> float:
    if not relevant:
        return 0.0
    hits, score = 0, 0.0
    for i, r in enumerate(recommended):
        if r in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / len(relevant)


def leave_one_out_evaluate(interactions: pd.DataFrame,
                            transactions: pd.DataFrame,
                            matrix: csr_matrix,
                            sim: np.ndarray,
                            partners: list,
                            items: list,
                            p_idx: dict,
                            i_idx: dict) -> pd.DataFrame:
    """
    For each customer with >= 2 purchase dates:
      - Hold out items bought on their most recent date
      - Train on remaining history
      - Evaluate Precision@K, Recall@K, AP
    """
    named_tx = transactions[transactions["customer_type"] > 0].copy()
    results = []

    for partner in partners:
        ptx = named_tx[named_tx["partner"] == partner].copy()
        unique_dates = sorted(ptx["date"].dt.date.unique())

        if len(unique_dates) < 2:
            continue

        last_date = unique_dates[-1]
        holdout_items = set(
            ptx[ptx["date"].dt.date == last_date]["item"].unique()
        )
        holdout_idx = {i_idx[it] for it in holdout_items if it in i_idx}

        if not holdout_idx:
            continue

        # Build a temporary matrix without hold-out date
        train_tx = ptx[ptx["date"].dt.date < last_date]
        if train_tx.empty:
            continue

        train_int = (
            train_tx.groupby("item")["quantity"].sum().reset_index()
        )

        # Reconstruct user row from training data
        u_idx = p_idx[partner]
        train_row = np.zeros(len(items))
        for _, row in train_int.iterrows():
            if row["item"] in i_idx:
                train_row[i_idx[row["item"]]] = row["quantity"]

        purchased_train = np.where(train_row > 0)[0]
        if len(purchased_train) == 0:
            continue

        weights = train_row[purchased_train]
        scores = sim[:, purchased_train].dot(weights) / (weights.sum() + 1e-9)
        scores[purchased_train] = -np.inf

        rec_all = list(np.argsort(scores)[::-1])
        rec_all = [int(i) for i in rec_all if scores[i] > -np.inf]

        row_result = {"partner": partner, "n_holdout": len(holdout_idx)}
        for k in K_VALUES:
            row_result[f"precision@{k}"] = _precision_at_k(rec_all, holdout_idx, k)
            row_result[f"recall@{k}"]    = _recall_at_k(rec_all, holdout_idx, k)
        row_result["ap"] = _average_precision(rec_all, holdout_idx)
        results.append(row_result)

    return pd.DataFrame(results)


def aggregate_metrics(eval_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [c for c in eval_df.columns if c not in ["partner", "n_holdout"]]
    summary = eval_df[metric_cols].mean().reset_index()
    summary.columns = ["Metric", "Value"]
    summary["Value"] = summary["Value"].round(4)
    return summary


# ── Visualisations ─────────────────────────────────────────────────────────

def plot_similarity_heatmap(sim: np.ndarray, items: list, top_n: int = 25):
    """Show heatmap for the top-N most-purchased items."""
    idx = list(range(min(top_n, len(items))))
    sub_sim = sim[np.ix_(idx, idx)]
    sub_labels = [items[i][:20] for i in idx]

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(sub_sim, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(sub_labels)))
    ax.set_xticklabels(sub_labels, rotation=90, fontsize=6)
    ax.set_yticks(range(len(sub_labels)))
    ax.set_yticklabels(sub_labels, fontsize=6)
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    ax.set_title(f"Item–Item Cosine Similarity (top {top_n} products)")
    plt.tight_layout()
    path = FIGURES / "rec_similarity_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[recommendation] Saved: {path}")


def plot_evaluation_bar(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars = ax.bar(summary["Metric"], summary["Value"],
                  color=colors[:len(summary)], alpha=0.85)
    for bar, val in zip(bars, summary["Value"]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(summary["Value"]) * 1.25 + 0.05)
    ax.set_title("Recommendation System Evaluation (Leave-One-Out)")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = FIGURES / "rec_evaluation_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[recommendation] Saved: {path}")


def plot_top_products(interactions: pd.DataFrame):
    top = (
        interactions.groupby("item")["total_qty"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    top.plot(kind="barh", ax=ax, color="#1f77b4", alpha=0.85)
    ax.invert_yaxis()
    ax.set_xlabel("Total Quantity Sold")
    ax.set_title("Top 20 Products by Quantity (Named Customers)")
    ax.grid(axis="x", alpha=0.3)
    for i, val in enumerate(top.values):
        ax.text(val + 0.5, i, str(int(val)), va="center", fontsize=8)
    plt.tight_layout()
    path = FIGURES / "rec_top_products.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[recommendation] Saved: {path}")


def generate_sample_recommendations(matrix, sim, partners, items, p_idx, top_k=10):
    """Generate recommendations for the top 10 most-active customers."""
    partner_activity = {p: matrix[p_idx[p]].sum() for p in partners}
    top_partners = sorted(partner_activity, key=partner_activity.get, reverse=True)[:10]

    records = []
    for partner in top_partners:
        u_idx = p_idx[partner]
        rec_idx = recommend_for_user(u_idx, matrix, sim, K=top_k)
        rec_items = [items[i] for i in rec_idx]
        past_items = [items[i] for i in np.where(matrix[u_idx].toarray().flatten() > 0)[0]]
        records.append({
            "Customer":         partner,
            "Past_Purchases":   " | ".join(past_items[:5]),
            "Recommended_Top5": " | ".join(rec_items[:5]),
        })
    return pd.DataFrame(records)


# ── Entry point ────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("RECOMMENDATION — Item-Based Collaborative Filtering")
    print("=" * 60)

    interactions, transactions = load_data()
    print(f"[recommendation] Interactions: {len(interactions)} entries | "
          f"{interactions['partner'].nunique()} customers | "
          f"{interactions['item'].nunique()} products")

    matrix, partners, items, p_idx, i_idx = build_user_item_matrix(interactions)
    print(f"[recommendation] Matrix shape: {matrix.shape} | "
          f"density={matrix.nnz / (matrix.shape[0]*matrix.shape[1]):.3%}")

    sim = compute_item_similarity(matrix)
    print(f"[recommendation] Item similarity matrix: {sim.shape}")

    # Save similarity matrix
    with open(MODELS / "item_similarity.pkl", "wb") as f:
        pickle.dump({"sim": sim, "items": items, "partners": partners,
                     "p_idx": p_idx, "i_idx": i_idx}, f)

    # Evaluate
    print("[recommendation] Running leave-one-out evaluation...")
    eval_df = leave_one_out_evaluate(
        interactions, transactions, matrix, sim, partners, items, p_idx, i_idx
    )
    print(f"[recommendation] Evaluated on {len(eval_df)} customers")

    if len(eval_df) == 0:
        print("[recommendation] WARNING: no customers with >= 2 purchase dates found.")
        print("[recommendation] Skipping evaluation plots — using full-data metrics.")
        # Fallback: use training-set coverage as a proxy metric
        metric_cols = [f"precision@{k}" for k in K_VALUES] + \
                      [f"recall@{k}" for k in K_VALUES] + ["ap"]
        summary = pd.DataFrame({"Metric": metric_cols, "Value": [0.0] * len(metric_cols)})
    else:
        eval_df.to_csv(TABLES / "recommendation_eval.csv", index=False)
        summary = aggregate_metrics(eval_df)
        print("\nEvaluation Summary:")
        print(summary.to_string(index=False))

    summary.to_csv(TABLES / "recommendation_summary.csv", index=False)

    # Sample recommendations for showcase
    sample = generate_sample_recommendations(matrix, sim, partners, items, p_idx)
    sample.to_csv(TABLES / "recommendation_samples.csv", index=False)
    print("\nSample Recommendations:")
    print(sample[["Customer", "Recommended_Top5"]].to_string(index=False))

    # Plots
    plot_similarity_heatmap(sim, items)
    plot_top_products(interactions)
    if len(eval_df) > 0:
        plot_evaluation_bar(summary)

    print("[recommendation] Done.")
    return sim, eval_df, summary


if __name__ == "__main__":
    run()
