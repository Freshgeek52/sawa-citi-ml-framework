"""
Final evaluation report — aggregates results from all three tracks and
produces the combined summary tables and figures needed for Chapter 4.

Run after preprocessing, segmentation, classification, and recommendation
have all completed successfully.

Reads:  code/results/tables/*.csv
Writes: code/results/tables/final_summary.csv
        code/results/figures/eval_*.png
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

ROOT    = Path(__file__).resolve().parents[2]
TABLES  = ROOT / "code" / "results" / "tables"
FIGURES = ROOT / "code" / "results" / "figures"


def load_results() -> dict:
    results = {}

    seg_sweep = pd.read_csv(TABLES / "segmentation_sweep.csv")
    seg_prof  = pd.read_csv(TABLES / "segmentation_profiles.csv")
    seg_sum   = pd.read_csv(TABLES / "segmentation_summary.csv")
    results["seg_sweep"]   = seg_sweep
    results["seg_profile"] = seg_prof
    results["seg_summary"] = seg_sum

    clf = pd.read_csv(TABLES / "classification_results.csv")
    results["clf"] = clf

    rec_sum = pd.read_csv(TABLES / "recommendation_summary.csv")
    results["rec_summary"] = rec_sum

    return results


def print_banner(title: str):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


# ── Dashboard figure ───────────────────────────────────────────────────────

def plot_dashboard(results: dict):
    """4-panel summary figure for thesis Chapter 4."""
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # ── Panel 1: Silhouette sweep ──────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    sweep = results["seg_sweep"]
    ax1.plot(sweep["k"], sweep["silhouette"], "bo-", linewidth=2, markersize=6)
    best_k = sweep.loc[sweep["silhouette"].idxmax(), "k"]
    ax1.axvline(best_k, color="red", linestyle="--", alpha=0.7,
                label=f"Optimal k={int(best_k)}")
    ax1.set_title("Track A: Silhouette Score vs k")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Silhouette Score")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: Segment size ──────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    seg = results["seg_summary"].sort_values("Avg Monetary (RWF)", ascending=False)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"][:len(seg)]
    bars = ax2.bar(range(len(seg)), seg["Count"], color=colors, alpha=0.85)
    ax2.set_xticks(range(len(seg)))
    ax2.set_xticklabels(seg["Segment"], rotation=20, ha="right", fontsize=9)
    ax2.set_title("Track A: Customer Count by Segment")
    ax2.set_ylabel("Number of Customers")
    ax2.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, seg["Count"]):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(int(v)), ha="center", va="bottom", fontsize=8)

    # ── Panel 3: Classification ROC-AUC comparison ─────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    clf = results["clf"]
    model_colors = ["#1f77b4", "#2ca02c", "#d62728"]
    x = np.arange(len(clf))
    bars3 = ax3.bar(x, clf["ROC_AUC"], color=model_colors[:len(clf)], alpha=0.85)
    ax3.set_xticks(x)
    ax3.set_xticklabels(clf["Model"], rotation=15, ha="right")
    ax3.set_ylim(0.5, 1.05)
    ax3.set_title("Track B: ROC-AUC by Model")
    ax3.set_ylabel("ROC-AUC")
    ax3.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Random baseline")
    ax3.legend()
    ax3.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars3, clf["ROC_AUC"]):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # ── Panel 4: Recommendation metrics ───────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    rec = results["rec_summary"]
    bar_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars4 = ax4.bar(rec["Metric"], rec["Value"],
                    color=bar_colors[:len(rec)], alpha=0.85)
    ax4.set_title("Track C: Recommendation Metrics")
    ax4.set_ylabel("Score")
    ax4.set_ylim(0, max(rec["Value"].max() * 1.3 + 0.01, 0.1))
    ax4.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars4, rec["Value"]):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                 f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    plt.suptitle("Sawa Citi Supermarket — ML Pipeline Results Dashboard",
                 fontsize=14, fontweight="bold", y=1.01)

    path = FIGURES / "eval_dashboard.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[evaluation] Saved: {path}")


def generate_final_summary(results: dict):
    """Write a single-sheet CSV that can be pasted into the thesis tables."""
    rows = []

    # Track A
    rows.append({"Track": "A — Segmentation", "Metric": "Optimal k", "Value": ""})
    sweep = results["seg_sweep"]
    best_k = int(sweep.loc[sweep["silhouette"].idxmax(), "k"])
    best_row = sweep[sweep["k"] == best_k].iloc[0]
    rows.append({"Track": "A — Segmentation", "Metric": "Best k",
                 "Value": str(best_k)})
    rows.append({"Track": "A — Segmentation", "Metric": "Silhouette Score",
                 "Value": f"{best_row['silhouette']:.4f}"})
    rows.append({"Track": "A — Segmentation", "Metric": "Davies–Bouldin Index",
                 "Value": f"{best_row['davies_bouldin']:.4f}"})
    rows.append({"Track": "A — Segmentation", "Metric": "WCSS",
                 "Value": f"{best_row['wcss']:.2f}"})

    seg = results["seg_summary"]
    for _, r in seg.iterrows():
        rows.append({"Track": "A — Segmentation",
                     "Metric": f"Segment '{r['Segment']}' — Count",
                     "Value": str(int(r["Count"]))})
        rows.append({"Track": "A — Segmentation",
                     "Metric": f"Segment '{r['Segment']}' — Avg Monetary (RWF)",
                     "Value": f"{r['Avg Monetary (RWF)']:.0f}"})

    # Track B
    clf = results["clf"]
    for _, r in clf.iterrows():
        for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]:
            rows.append({"Track": "B — Classification",
                         "Metric": f"{r['Model']} — {metric}",
                         "Value": f"{r[metric]:.4f}"})

    # Track C
    rec = results["rec_summary"]
    for _, r in rec.iterrows():
        rows.append({"Track": "C — Recommendation",
                     "Metric": r["Metric"],
                     "Value": f"{r['Value']:.4f}"})

    summary_df = pd.DataFrame(rows)
    path = TABLES / "final_summary.csv"
    summary_df.to_csv(path, index=False)
    print(f"[evaluation] Final summary saved: {path}")
    return summary_df


# ── Entry point ────────────────────────────────────────────────────────────

def run():
    print("=" * 60)
    print("EVALUATION — Final Results Aggregation")
    print("=" * 60)

    results = load_results()

    print_banner("Track A — Segmentation")
    print(results["seg_summary"].to_string(index=False))

    print_banner("Track B — Classification")
    print(results["clf"].to_string(index=False))

    print_banner("Track C — Recommendation")
    print(results["rec_summary"].to_string(index=False))

    plot_dashboard(results)
    summary_df = generate_final_summary(results)

    print("\n[evaluation] All done. Results in:", TABLES)
    return summary_df


if __name__ == "__main__":
    run()
