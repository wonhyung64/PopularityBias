# Figures and tables for the daily Results note (Mac only: reads CSVs copied from gate2, no GPU).
#   python analysis/plot_results.py <results dir> <figure dir>
# The results dir holds exposure_*.csv, scoredist_*.csv, vanilla_*.csv (any subset); each figure is
# drawn only when its inputs exist, and the markdown tables are printed to stdout.
import sys
import glob
import os
import re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MODELS = ["mf", "grurec", "sasrec", "tisasrec", "fearec", "bsarec"]
DATASETS = ["kuairand", "micro_video", "ml-1m"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "lines.linewidth": 2})

res_dir, fig_dir = sys.argv[1], sys.argv[2]
os.makedirs(fig_dir, exist_ok=True)


def load(pattern):
    out = {}
    for path in sorted(glob.glob(os.path.join(res_dir, pattern))):
        out[os.path.basename(path)] = pd.read_csv(path)
    return out


exposure = load("exposure_*.csv")
scoredist = load("scoredist_*.csv")
vanilla = pd.concat(load("vanilla_*.csv").values()) if load("vanilla_*.csv") else None


def curve(df):
    return df[df.policy == "A"].sort_values("omega")


# 1. tau: omega trade-off curves of KuaiRand SASRec at each tau, on one pair of axes
taus = {}
for name, df in exposure.items():
    m = re.match(r"exposure_kuairand_sasrec(?:_tau([\d.]+))?_seed0\.csv", name)
    if m:
        taus[float(m.group(1) or 0.1)] = curve(df)
if len(taus) > 1:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    print("\n### tau: KuaiRand SASRec seed 0, policy A\n")
    print("| tau | selected omega | valid R@10 | test R@10 | test N@10 | head R@10 | tail R@10 | omega=0 test / tail R@10 |")
    print("|---|---|---|---|---|---|---|---|")
    for i, tau in enumerate(sorted(taus)):
        c = taus[tau]
        for ax, y, lab in [(axes[0], "tail_overall_recall_10", "tail R@10"), (axes[1], "valid_recall_10", "valid R@10")]:
            x = c.omega if ax is axes[1] else c.test_recall_10
            ax.plot(x, c[y], marker="o", ms=5, color=SERIES[i], label=f"tau={tau}")
            ax.set_ylabel(lab)
        sel = c[c.selected == True].iloc[0]
        z = c[c.omega == 0].iloc[0]
        axes[0].scatter([sel.test_recall_10], [sel.tail_overall_recall_10], s=90, facecolors="none", edgecolors=SERIES[i], linewidths=2)
        print(f"| {tau} | {sel.omega} | {sel.valid_recall_10} | {sel.test_recall_10} | {sel.test_ndcg_10} | "
              f"{sel.head_overall_recall_10} | {sel.tail_overall_recall_10} | {z.test_recall_10} / {z.tail_overall_recall_10} |")
    axes[0].set_xlabel("test R@10 (overall)"); axes[0].set_title("omega trade-off (circle = selected omega)")
    axes[1].set_xlabel("omega"); axes[1].set_title("validation R@10 vs omega")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{fig_dir}/tau_omega_curves.png", dpi=150); plt.close(fig)

# 2. tau: score saturation histograms of tau * f*
dists = {}
for name, df in scoredist.items():
    m = re.match(r"scoredist_kuairand_sasrec(?:_tau([\d.]+))?_seed0\.csv", name)
    if m:
        dists[float(m.group(1) or 0.1)] = df
if dists:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    print("\n### tau: score saturation (cosine = tau * f*)\n")
    print("| tau | share of all items with abs(cos) >= 0.9 | share of held-out items with abs(cos) >= 0.9 | held-out median cos |")
    print("|---|---|---|---|")
    for i, tau in enumerate(sorted(dists)):
        d = dists[tau]
        mid = (d.bin_lo + d.bin_hi) / 2
        for ax, col in [(axes[0], "all_items"), (axes[1], "held_out")]:
            ax.plot(mid, d[col] / d[col].sum(), color=SERIES[i], label=f"tau={tau}")
        ends = (d.bin_lo >= 0.9) | (d.bin_hi <= -0.9)
        cum = (d.held_out.cumsum() / d.held_out.sum())
        med = mid[cum >= 0.5].iloc[0]
        print(f"| {tau} | {d.all_items[ends].sum() / d.all_items.sum():.4f} | {d.held_out[ends].sum() / d.held_out.sum():.4f} | {med:.3f} |")
    axes[0].set_title("all items"); axes[1].set_title("held-out test item")
    for ax in axes:
        ax.set_xlabel("cosine = tau * f*"); ax.set_ylabel("share")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{fig_dir}/tau_score_hist.png", dpi=150); plt.close(fig)

# 3. omega trade-off per dataset (tau=0.1 Hawkes checkpoints), with vanilla points when available
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, ds in zip(axes, DATASETS):
    for i, model in enumerate(MODELS):
        name = f"exposure_{ds}_{model}_seed0.csv"
        if name not in exposure:
            continue
        c = curve(exposure[name])
        ax.plot(c.test_recall_10, c.tail_overall_recall_10, marker="o", ms=4, color=SERIES[i], label=model)
        z = c[c.omega == 0].iloc[0]
        ax.scatter([z.test_recall_10], [z.tail_overall_recall_10], marker="s", s=50, color=SERIES[i], edgecolors="white", linewidths=1.5, zorder=3)
        sel = c[c.selected == True].iloc[0]
        ax.scatter([sel.test_recall_10], [sel.tail_overall_recall_10], s=110, facecolors="none", edgecolors=SERIES[i], linewidths=2, zorder=3)
        if vanilla is not None:
            v = vanilla[(vanilla.dataset == ds) & (vanilla.model == model)]
            if len(v):
                ax.scatter(v.test_recall_10, v.tail_overall_recall_10, marker="X", s=80, color=SERIES[i], edgecolors="white", linewidths=1, zorder=4)
    ax.set_title(ds); ax.set_xlabel("test R@10 (overall)"); ax.set_ylabel("tail R@10")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=SERIES[i], marker="o") for i in range(len(MODELS))], MODELS,
           loc="lower center", ncol=len(MODELS), frameon=False, fontsize=9)
fig.subplots_adjust(bottom=0.2)
fig.suptitle("omega trade-off, one checkpoint per model (square = omega 0, circle = selected omega, X = vanilla)", fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{fig_dir}/omega_tradeoff.png", dpi=150); plt.close(fig)

# 4. omega=0 vs selected omega vs vanilla, head/tail table
print("\n### omega=0 vs vanilla (seed 0, policy A, R@10)\n")
print("| dataset | model | vanilla test / head / tail | omega=0 test / head / tail | selected omega | selected test / head / tail |")
print("|---|---|---|---|---|---|")
for ds in DATASETS:
    for model in MODELS:
        name = f"exposure_{ds}_{model}_seed0.csv"
        if name not in exposure:
            continue
        c = curve(exposure[name])
        z = c[c.omega == 0].iloc[0]
        sel = c[c.selected == True].iloc[0]
        vs = "–"
        if vanilla is not None:
            v = vanilla[(vanilla.dataset == ds) & (vanilla.model == model)]
            if len(v):
                v = v.iloc[0]; vs = f"{v.test_recall_10:.4f} / {v.head_overall_recall_10:.4f} / {v.tail_overall_recall_10:.4f}"
        print(f"| {ds} | {model} | {vs} | {z.test_recall_10:.4f} / {z.head_overall_recall_10:.4f} / {z.tail_overall_recall_10:.4f} | "
              f"{sel.omega} | {sel.test_recall_10:.4f} / {sel.head_overall_recall_10:.4f} / {sel.tail_overall_recall_10:.4f} |")

# 5. matched control: same model and inference, only the training negatives differ (step10)
SAMPLERS = [("", "Hawkes (proposed)"), ("_negstatic", "static frequency"), ("_neguniform", "uniform")]
mc = [ds for ds in DATASETS if f"exposure_{ds}_sasrec_neguniform_seed0.csv" in exposure]
if mc:
    fig, axes = plt.subplots(1, len(mc), figsize=(5 * len(mc), 4.2), squeeze=False)
    print("\n### matched control: SASRec seed 0, policy A, omega selected on validation\n")
    print("| dataset | negatives | selected omega | valid R@10 | test R@10 | head R@10 | tail R@10 | omega=0 test / tail |")
    print("|---|---|---|---|---|---|---|---|")
    for ax, ds in zip(axes[0], mc):
        for i, (tag, label) in enumerate(SAMPLERS):
            name = f"exposure_{ds}_sasrec{tag}_seed0.csv"
            if name not in exposure:
                continue
            c = curve(exposure[name])
            ax.plot(c.test_recall_10, c.tail_overall_recall_10, marker="o", ms=4, color=SERIES[i], label=label)
            sel = c[c.selected == True].iloc[0]; z = c[c.omega == 0].iloc[0]
            ax.scatter([sel.test_recall_10], [sel.tail_overall_recall_10], s=110, facecolors="none", edgecolors=SERIES[i], linewidths=2, zorder=3)
            print(f"| {ds} | {label} | {sel.omega} | {sel.valid_recall_10} | {sel.test_recall_10} | {sel.head_overall_recall_10} | "
                  f"{sel.tail_overall_recall_10} | {z.test_recall_10} / {z.tail_overall_recall_10} |")
        ax.set_title(f"{ds} SASRec"); ax.set_xlabel("test R@10 (overall)"); ax.set_ylabel("tail R@10")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("matched control: only the training negatives change (circle = selected omega)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{fig_dir}/matched_control.png", dpi=150); plt.close(fig)

# 6. pop^-alpha baseline: vanilla score + beta * log pop (beta < 0 = popularity penalty), vs ours
popadj = load("vanilla_popadj_*.csv")
if popadj:
    print("\n### pop^-alpha baseline (vanilla + beta * log pop) vs ours, seed 0, R@10 test / head / tail\n")
    print("| dataset | model | vanilla | best penalty beta<0 | best beta (any sign) | ours, selected omega |")
    print("|---|---|---|---|---|---|")
    fmt = lambda r: f"{r.test_recall_10:.4f} / {r.head_overall_recall_10:.4f} / {r.tail_overall_recall_10:.4f}"
    for ds in DATASETS:
        for model in MODELS:
            name = f"vanilla_popadj_{ds}_{model}_seed0.csv"
            if name not in popadj:
                continue
            p = popadj[name]
            v = p[p.beta == 0].iloc[0]; pen = p[p.selected_penalty == True].iloc[0]; best = p[p.selected == True].iloc[0]
            ours = "–"
            if f"exposure_{ds}_{model}_seed0.csv" in exposure:
                c = curve(exposure[f"exposure_{ds}_{model}_seed0.csv"]); ours = fmt(c[c.selected == True].iloc[0])
            print(f"| {ds} | {model} | {fmt(v)} | β={pen.beta}: {fmt(pen)} | β={best.beta}: {fmt(best)} | {ours} |")
    # trade-off figure: ours (omega curve) vs vanilla + beta curve, SASRec and BSARec
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, ds in zip(axes, DATASETS):
        for i, model in enumerate(["sasrec", "bsarec"]):
            col = SERIES[MODELS.index(model)]
            if f"exposure_{ds}_{model}_seed0.csv" in exposure:
                c = curve(exposure[f"exposure_{ds}_{model}_seed0.csv"])
                ax.plot(c.test_recall_10, c.tail_overall_recall_10, marker="o", ms=4, color=col, label=f"{model} ours (omega)")
            name = f"vanilla_popadj_{ds}_{model}_seed0.csv"
            if name in popadj:
                p = popadj[name].sort_values("beta")
                ax.plot(p.test_recall_10, p.tail_overall_recall_10, marker="^", ms=5, ls="--", lw=1.5, color=col, label=f"{model} vanilla + beta log pop")
        ax.set_title(ds); ax.set_xlabel("test R@10 (overall)"); ax.set_ylabel("tail R@10")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("ours (omega sweep) vs post-hoc popularity correction of vanilla (beta sweep, -4..4)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{fig_dir}/popadj_vs_ours.png", dpi=150); plt.close(fig)
