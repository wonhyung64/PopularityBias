# Figure and table for simulation.py (Mac only).
#   python analysis/plot_simulation.py <simulation_sweep.csv> <figure dir>
import sys
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv_path, fig_dir = sys.argv[1], sys.argv[2]
os.makedirs(fig_dir, exist_ok=True)
d = pd.read_csv(csv_path)
METHODS = ["vanilla", "uniform", "static", "hawkes", "oracle"]
LABEL = {"vanilla": "Vanilla (uniform neg.)", "uniform": "Ours, uniform neg.", "static": "Ours, static-frequency neg.",
         "hawkes": "Ours, Hawkes neg. (proposed)", "oracle": "Ours, true-exposure neg."}
COLOR = {"vanilla": "#4C72B0", "uniform": "#8C95A3", "static": "#E8A93D", "hawkes": "#DD8452", "oracle": "#3AA69B"}
STYLE = {"vanilla": "-", "uniform": "--", "static": "--", "hawkes": "-", "oracle": ":"}
METRICS = [("recall_10", "Recall@10 vs. true $f^*$ ranking"), ("spearman", "Spearman corr. with $f^*$"),
           ("pop_corr", "corr. with log popularity (leakage)")]
n_seeds = d.seed.nunique()

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (metric, title) in zip(axes, METRICS):
    for m in METHODS:
        g = d[d.method == m].groupby("rho")[metric]
        mean, sem = g.mean(), g.std() / np.sqrt(n_seeds)
        ax.errorbar(mean.index, mean.values, yerr=sem.values, marker="o", ms=4, capsize=3, lw=2 if m == "hawkes" else 1.5,
                    ls=STYLE[m], color=COLOR[m], label=LABEL[m])
    ax.set_xlabel(r"popularity strength $\rho$"); ax.set_title(title)
    ax.grid(color="#e5e5e5", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle(f"Semi-synthetic sweep, ranking by the learned score alone ($\\omega=0$); mean ± SEM over {n_seeds} seeds", fontsize=10)
fig.tight_layout()
fig.savefig(f"{fig_dir}/simulation_sweep.png", dpi=170, bbox_inches="tight")
fig.savefig(f"{fig_dir}/simulation_sweep.pdf", bbox_inches="tight")

print("| ρ | " + " | ".join(LABEL[m] for m in METHODS) + " |")
print("|---|" + "---|" * len(METHODS))
for metric, _ in METRICS:
    print(f"| **{metric}** |" + " |" * len(METHODS))
    for rho, g in d.groupby("rho"):
        cells = [f"{g[g.method == m][metric].mean():.4f} ± {g[g.method == m][metric].std():.4f}" for m in METHODS]
        print(f"| {rho:g} | " + " | ".join(cells) + " |")
