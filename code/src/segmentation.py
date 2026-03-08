"""
Track A — Customer Segmentation via K-Means + RFM features.

Reads:  code/data/processed/rfm.csv
Writes: code/results/tables/segmentation_*.csv
        code/results/figures/seg_*.png
        code/results/models/kmeans_model.pkl
"""

import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

ROOT    = Path(__file__).resolve().parents[2]
PROC    = ROOT / "code" / "data" / "processed"
TABLES  = ROOT / "code" / "results" / "tables"
FIGURES = ROOT / "code" / "results" / "figures"
MODELS  = ROOT / "code" / "results" / "models"
for p in [TABLES, FIGURES, MODELS]:
    p.mkdir(parents=True, exist_ok=True)

SCALED_COLS = ["recency_scaled", "frequency_scaled", "monetary_scaled"]
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f"]


def load_rfm() -> pd.DataFrame:
    return pd.read_csv(PROC / "rfm.csv")


# ── Elbow + Silhouette + DB sweep ──────────────────────────────────────────

def sweep_k(X: np.ndarray, k_range=range(2, 11)) -> pd.DataFrame:
    records = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X)
        records.append({
            "k":         k,
            "wcss":      km.inertia_,
            "silhouette": silhouette_score(X, labels),
            "davies_bouldin": davies_bouldin_score(X, labels),
        })
    return pd.DataFrame(records)


def plot_elbow(sweep: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(sweep["k"], sweep["wcss"], "bo-", linewidth=2)
    axes[0].set_title("Elbow Method (WCSS)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("WCSS")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(sweep["k"], sweep["silhouette"], "gs-", linewidth=2)
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(sweep["k"], sweep["davies_bouldin"], "r^-", linewidth=2)
    axes[2].set_title("Davies–Bouldin Index")
    axes[2].set_xlabel("Number of Clusters (k)")
    axes[2].set_ylabel("DB Index (lower = better)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    path = FIGURES / "seg_elbow.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[segmentation] Saved: {path}")


# ── Final model ────────────────────────────────────────────────────────────

def fit_kmeans(rfm: pd.DataFrame, k: int) -> pd.DataFrame:
    X = rfm[SCALED_COLS].values
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    rfm = rfm.copy()
    rfm["cluster"] = km.fit_predict(X)

    # Persist model
    with open(MODELS / "kmeans_model.pkl", "wb") as f:
        pickle.dump(km, f)

    return rfm, km


# ── Cluster profiling ──────────────────────────────────────────────────────

SEGMENT_LABELS = {
    # Will be assigned dynamically based on recency/monetary rank
}

def _assign_label(row, ranks: dict) -> str:
    """Heuristic segment label based on RFM rank within cluster centres."""
    r_rank = ranks["recency"][row["cluster"]]    # lower recency = more recent
    f_rank = ranks["frequency"][row["cluster"]]
    m_rank = ranks["monetary"][row["cluster"]]

    # High R, High F, High M → Champions
    score = (1 - r_rank) + f_rank + m_rank   # normalised 0-1 each
    n = len(ranks["recency"])
    if score >= 1.5:
        return "Champions"
    elif m_rank >= 0.6 and f_rank >= 0.4:
        return "Loyal Customers"
    elif r_rank <= 0.3:
        return "Recent Customers"
    elif m_rank <= 0.3 and f_rank <= 0.3:
        return "At-Risk Customers"
    else:
        return "Potential Loyalists"


def profile_clusters(rfm: pd.DataFrame) -> pd.DataFrame:
    profile = (
        rfm.groupby("cluster")
        .agg(
            count=("partner", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
            avg_num_transactions=("num_transactions", "mean"),
        )
        .reset_index()
    )

    # Rank clusters for labelling (0=worst, 1=best, normalised)
    def rank_col(col, lower_better=False):
        vals = profile[col].values.astype(float)
        order = vals.argsort()
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.linspace(0, 1, len(vals))
        if lower_better:
            ranks = 1 - ranks
        return dict(zip(profile["cluster"].values, ranks))

    ranks = {
        "recency":   rank_col("avg_recency",   lower_better=True),
        "frequency": rank_col("avg_frequency", lower_better=False),
        "monetary":  rank_col("avg_monetary",  lower_better=False),
    }

    # Map segment labels
    label_map = {}
    used = set()
    # Sort clusters by composite RFM score
    # r_rank is already oriented so higher = more recent (better), after lower_better flip
    profile["_score"] = profile.apply(
        lambda r: ranks["recency"][r["cluster"]] +
                  ranks["frequency"][r["cluster"]] +
                  ranks["monetary"][r["cluster"]], axis=1
    )
    sorted_clusters = profile.sort_values("_score", ascending=False)["cluster"].tolist()
    preset_labels = ["Champions", "Potential Loyalists", "At-Risk Customers",
                     "Low-Value / Churned", "Low-Value / Churned"]
    for i, cl in enumerate(sorted_clusters):
        label_map[cl] = preset_labels[min(i, len(preset_labels) - 1)]

    profile["segment"] = profile["cluster"].map(label_map)
    profile = profile.drop(columns=["_score"])

    profile.to_csv(TABLES / "segmentation_profiles.csv", index=False)
    return profile, label_map


# ── Visualisations ─────────────────────────────────────────────────────────

def plot_rfm_scatter(rfm: pd.DataFrame, label_map: dict):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    pairs = [
        ("recency", "monetary",  "Recency vs Monetary"),
        ("frequency", "monetary", "Frequency vs Monetary"),
        ("recency", "frequency",  "Recency vs Frequency"),
    ]
    clusters = sorted(rfm["cluster"].unique())
    colors = PALETTE[:len(clusters)]

    for ax, (xcol, ycol, title) in zip(axes, pairs):
        for cl, col in zip(clusters, colors):
            sub = rfm[rfm["cluster"] == cl]
            ax.scatter(sub[xcol], sub[ycol], c=col, alpha=0.6, s=20,
                       label=label_map.get(cl, f"Cluster {cl}"))
        ax.set_xlabel(xcol.title())
        ax.set_ylabel(ycol.title())
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

    handles = [mpatches.Patch(color=colors[i], label=label_map.get(clusters[i], f"Cl {clusters[i]}"))
               for i in range(len(clusters))]
    fig.legend(handles=handles, loc="lower center", ncol=len(clusters),
               bbox_to_anchor=(0.5, -0.05), frameon=True)
    plt.tight_layout()
    path = FIGURES / "seg_rfm_scatter.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[segmentation] Saved: {path}")


def plot_segment_bar(profile: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    segments = profile.sort_values("avg_monetary", ascending=False)["segment"].tolist()
    x = np.arange(len(segments))

    axes[0].bar(x, profile.set_index("segment").loc[segments]["count"],
                color=PALETTE[:len(segments)])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(segments, rotation=25, ha="right")
    axes[0].set_title("Customer Count per Segment")
    axes[0].set_ylabel("Number of Customers")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, profile.set_index("segment").loc[segments]["avg_monetary"],
                color=PALETTE[:len(segments)])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(segments, rotation=25, ha="right")
    axes[1].set_title("Average Monetary Value per Segment (RWF)")
    axes[1].set_ylabel("Avg Monetary (RWF)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = FIGURES / "seg_segment_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[segmentation] Saved: {path}")


def plot_rfm_heatmap(profile: pd.DataFrame):
    """Heatmap of mean RFM values per segment."""
    heat_cols = ["avg_recency", "avg_frequency", "avg_monetary"]
    heat_data = profile.set_index("segment")[heat_cols].copy()

    # Normalise each column to [0,1] for colour contrast
    normed = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min() + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(normed.values, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(heat_cols)))
    ax.set_xticklabels(["Recency (days)", "Frequency (days)", "Monetary (RWF)"])
    ax.set_yticks(range(len(heat_data)))
    ax.set_yticklabels(heat_data.index)

    for i in range(len(heat_data)):
        for j, col in enumerate(heat_cols):
            val = heat_data.iloc[i, j]
            fmt = f"{val:.0f}" if col == "avg_monetary" else f"{val:.1f}"
            ax.text(j, i, fmt, ha="center", va="center", fontsize=9, fontweight="bold")

    plt.colorbar(im, ax=ax, label="Normalised Score")
    ax.set_title("RFM Heatmap by Customer Segment")
    plt.tight_layout()
    path = FIGURES / "seg_rfm_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[segmentation] Saved: {path}")


# ── Entry point ────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("SEGMENTATION — K-Means + RFM")
    print("=" * 60)

    rfm = load_rfm()
    X = rfm[SCALED_COLS].values
    print(f"[segmentation] Customers for clustering: {len(rfm)}")

    # Sweep k
    sweep = sweep_k(X)
    sweep.to_csv(TABLES / "segmentation_sweep.csv", index=False)
    print(sweep.to_string(index=False))
    plot_elbow(sweep)

    # Pick k with best silhouette score
    best_k = int(sweep.loc[sweep["silhouette"].idxmax(), "k"])
    print(f"\n[segmentation] Best k by silhouette: {best_k}")

    rfm, km = fit_kmeans(rfm, k=best_k)
    profile, label_map = profile_clusters(rfm)

    # Add segment labels to rfm
    rfm["segment"] = rfm["cluster"].map(label_map)
    rfm.to_csv(PROC / "rfm_clustered.csv", index=False)

    print("\nCluster Profiles:")
    print(profile.to_string(index=False))

    plot_rfm_scatter(rfm, label_map)
    plot_segment_bar(profile)
    plot_rfm_heatmap(profile)

    # Summary table for thesis
    summary = profile[["segment", "count", "avg_recency",
                        "avg_frequency", "avg_monetary", "total_revenue"]].copy()
    summary.columns = ["Segment", "Count", "Avg Recency (days)",
                       "Avg Frequency (days)", "Avg Monetary (RWF)",
                       "Total Revenue (RWF)"]
    summary.to_csv(TABLES / "segmentation_summary.csv", index=False)
    print(f"\n[segmentation] Silhouette={sweep.loc[sweep['k']==best_k,'silhouette'].values[0]:.4f} | "
          f"DB={sweep.loc[sweep['k']==best_k,'davies_bouldin'].values[0]:.4f} | "
          f"WCSS={sweep.loc[sweep['k']==best_k,'wcss'].values[0]:.1f}")
    print("[segmentation] Done.")
    return rfm, profile, sweep


if __name__ == "__main__":
    run()
