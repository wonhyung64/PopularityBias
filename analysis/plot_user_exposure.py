# User-level exposure (kappa_u, policy G) results: tables and figures (Mac only).
#   python analysis/plot_user_exposure.py <results dir> <figure dir>
# Reads user_conformity_*.csv (eval_user_conformity.py) and absorption_*.csv (eval_absorption.py).
# Head/tail bar figure follows the original paper style (ldr_rec2/plot_head_tail.py): Overall / Recent 3d / 7d.
import sys
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res_dir, fig_dir = sys.argv[1], sys.argv[2]
os.makedirs(fig_dir, exist_ok=True)
DATASETS = ["kuairand", "micro_video", "ml-1m"]
DS_TITLE = {"micro_video": "Micro Video", "ml-1m": "MovieLens-1M", "kuairand": "KuaiRand"}
MODELS = ["mf", "grurec", "sasrec", "tisasrec", "fearec", "bsarec"]
MODEL_LABEL = {"mf": "MF", "grurec": "GRU", "sasrec": "SASRec", "tisasrec": "TiSASRec", "fearec": "FEARec", "bsarec": "BSARec"}
# paper colours of the eta line plot (ldr_rec2), extended for MF/GRU
MODEL_COLOR = {"mf": "#4C72B0", "grurec": "#94A84C", "sasrec": "#3AA69B", "tisasrec": "#8C95A3", "fearec": "#DB7396", "bsarec": "#E8A93D"}
SCHEMES = ["A", "G", "GEB", "GL", "GD", "GS"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6})


def load(ds, model, suffix=""):
    path = f"{res_dir}/user_conformity_{ds}_{model}{suffix}_seed0.csv"
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    d = d[d.group.astype(str) == "all"].copy()
    d["om"] = pd.to_numeric(d.omega, errors="coerce")
    return d


def selected(d, scheme):
    x = d[(d.scheme == scheme) & (d.om > 0)]
    return x.loc[x.valid_recall_10.idxmax()] if len(x) else None


# 1. main table: valid-selected omega per scheme
print("### A vs G variants, seed 0, omega selected on validation R@10 (test R@10 / tail R@10)\n")
print("| data | model | " + " | ".join(SCHEMES) + " | AQ |")
print("|---|---|" + "---|" * (len(SCHEMES) + 1))
gain = {s: [] for s in SCHEMES[1:]}
rows = []
for ds in DATASETS:
    for m in MODELS:
        d = load(ds, m)
        if d is None:
            continue
        cells = []
        a = selected(d, "A")
        for s in SCHEMES:
            r = selected(d, s)
            if r is None:
                cells.append("–"); continue
            cells.append(f"{r.test_recall_10:.4f} / {r.tail_recall_10:.4f}")
            rows.append({"dataset": ds, "model": m, "scheme": s, "test": r.test_recall_10, "tail": r.tail_recall_10,
                         "valid": r.valid_recall_10, "omega": r.om})
            if s != "A":
                gain[s].append((r.test_recall_10 / a.test_recall_10 - 1, r.tail_recall_10 - a.tail_recall_10))
        aq = d[d.scheme == "AQ"]
        cells.append(f"{aq.test_recall_10.iloc[0]:.4f} / {aq.tail_recall_10.iloc[0]:.4f}" if len(aq) else "–")
        print(f"| {ds} | {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")
print("\nmean over checkpoints vs A: relative test change, absolute tail change, share of checkpoints with higher tail")
for s, g in gain.items():
    g = np.array(g)
    print(f"  {s}: test {100 * g[:, 0].mean():+.2f}%, tail {g[:, 1].mean():+.4f}, tail up in {(g[:, 1] > 0).mean():.0%} of {len(g)}")
pd.DataFrame(rows).to_csv(f"{fig_dir}/user_exposure_selected.csv", index=False)

# 2. tail at matched overall accuracy: max tail with test >= (1 - x) * A's selected test
print("\n### best tail with overall test R@10 within x% of A (all omegas)\n")
print("| data | model | A 2% | GEB 2% | GD 2% | A 5% | GEB 5% | GD 5% |")
print("|---|---|---|---|---|---|---|---|")
for ds in DATASETS:
    for m in MODELS:
        d = load(ds, m)
        if d is None:
            continue
        ref = selected(d, "A").test_recall_10
        cells = []
        for x in [0.02, 0.05]:
            for s in ["A", "GEB", "GD"]:
                c = d[(d.scheme == s) & (d.om > 0) & (d.test_recall_10 >= (1 - x) * ref)]
                cells.append(f"{c.tail_recall_10.max():.4f}" if len(c) else "–")
        cells = cells[0:3] + cells[3:6]
        print(f"| {ds} | {MODEL_LABEL[m]} | " + " | ".join(cells) + " |")

# 3. trade-off curves A vs GEB vs GD, SASRec and BSARec
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, ds in zip(axes, DATASETS):
    for m in ["sasrec", "bsarec"]:
        d = load(ds, m)
        if d is None:
            continue
        for s, ls, mk in [("A", "-", "o"), ("GEB", "--", "^"), ("GD", ":", "s")]:
            c = d[d.scheme == s].sort_values("om")
            ax.plot(c.test_recall_10, c.tail_recall_10, ls=ls, marker=mk, ms=4, lw=1.8, color=MODEL_COLOR[m],
                    label=f"{MODEL_LABEL[m]} {s}")
    ax.set_title(DS_TITLE[ds]); ax.set_xlabel("test R@10 (overall)"); ax.set_ylabel("tail R@10")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("omega sweep: A (global omega) vs GEB (user-level, shrunk) vs GD (user-level on the dynamic part only)", fontsize=10)
fig.tight_layout(); fig.savefig(f"{fig_dir}/g_tradeoff.png", dpi=150); plt.close(fig)

# 4. gamma curve (A = 0, GEB = 1), validation-selected omega, mean over models
gam = {"A": 0.0, "GEB_g0.5": 0.5, "GEB": 1.0, "GEB_g1.5": 1.5, "GEB_g2": 2.0}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
print("\n### gamma curve (mean over models, selected omega): test R@10 / tail R@10\n")
for i, ds in enumerate(DATASETS):
    tests, tails = [], []
    for s in gam:
        t, l = [], []
        for m in MODELS:
            d = load(ds, m)
            r = selected(d, s) if d is not None else None
            if r is not None:
                t.append(r.test_recall_10); l.append(r.tail_recall_10)
        tests.append(np.mean(t)); tails.append(np.mean(l))
    print(f"| {ds} | " + " | ".join(f"γ={g}: {a:.4f} / {b:.4f}" for g, a, b in zip(gam.values(), tests, tails)) + " |")
    col = ["#257de0", "#f47230", "#00b894"][i]
    axes[0].plot(list(gam.values()), np.array(tests) / tests[0], marker="o", color=col, label=DS_TITLE[ds])
    axes[1].plot(list(gam.values()), np.array(tails) / tails[0], marker="o", color=col, label=DS_TITLE[ds])
axes[0].set_ylabel("test R@10 / A"); axes[1].set_ylabel("tail R@10 / A")
for ax in axes:
    ax.set_xlabel("gamma (0 = A, 1 = GEB)"); ax.axhline(1, color="#9c9c9c", lw=0.8)
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{fig_dir}/g_gamma.png", dpi=150); plt.close(fig)

# 5. head/tail bars in the paper style: A vs GEB, selected omega, Overall / Recent 3d / Recent 7d
periods = [("Overall", "", ""), ("Recent 3d", "_3d", "_3d"), ("Recent 7d", "_7d", "_7d")]
fig, axes = plt.subplots(2 * len(DATASETS), 3, figsize=(13, 2.3 * 2 * len(DATASETS)))
for i, ds in enumerate(DATASETS):
    for j, (pname, hs, ts) in enumerate(periods):
        for k, part in enumerate(["head", "tail"]):
            ax = axes[2 * i + k, j]
            xs, w = np.arange(len(MODELS)), 0.38
            for o, s, shade in [(-w / 2, "A", 0.55), (w / 2, "GEB", 0.0)]:
                vals = []
                for m in MODELS:
                    d = load(ds, m)
                    r = selected(d, s) if d is not None else None
                    vals.append(r[f"{part}{hs if part == 'head' else ts}_recall_10"] if r is not None else np.nan)
                ax.bar(xs + o, vals, w, color=[MODEL_COLOR[m] for m in MODELS], alpha=1 - shade * 0.6,
                       edgecolor="black", linewidth=0.5, label=s)
            ax.set_xticks(xs); ax.set_xticklabels([MODEL_LABEL[m] for m in MODELS], fontsize=8)
            ax.set_title(f"{DS_TITLE[ds]} {part}, {pname}", fontsize=9); ax.grid(axis="x", visible=False)
axes[0, 0].legend(["A (light)", "GEB (dark)"], frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(f"{fig_dir}/g_head_tail_bars.png", dpi=150); plt.close(fig)

# 6. matched-control checkpoints with A and GEB
print("\n### matched control x policy (SASRec, selected omega): test / tail\n")
print("| data | negatives | A | GEB | GD |")
print("|---|---|---|---|---|")
for ds in DATASETS:
    for tag, label in [("", "Hawkes"), ("_negstatic", "static"), ("_neguniform", "uniform")]:
        d = load(ds, "sasrec", tag)
        if d is None:
            continue
        cells = []
        for s in ["A", "GEB", "GD"]:
            r = selected(d, s)
            cells.append(f"{r.test_recall_10:.4f} / {r.tail_recall_10:.4f}")
        print(f"| {ds} | {label} | " + " | ".join(cells) + " |")

# 7. absorption summary
print("\n### absorption (E3): slope of f on static / dynamic log pi, mean and by head-share quartile\n")
print("| data | model | negatives | static mean | static Q1→Q4 | corr(static, h) | dynamic mean | dynamic Q1→Q4 | corr(dynamic, h) |")
print("|---|---|---|---|---|---|---|---|---|")
for path in sorted(glob.glob(f"{res_dir}/absorption_*_seed0.csv")):
    name = os.path.basename(path)[len("absorption_"):-len("_seed0.csv")]
    neg = "uniform" if name.endswith("_neguniform") else "Hawkes"
    name = name.replace("_neguniform", "")
    ds = next(x for x in DATASETS if name.startswith(x))
    m = name[len(ds) + 1:]
    a = pd.read_csv(path)
    q = np.digitize(a.head_share, np.quantile(a.head_share, [0.25, 0.5, 0.75]))
    st = [a.slope_static[q == g].mean() for g in range(4)]
    dy = [a.slope_dynamic[q == g].mean() for g in range(4)]
    print(f"| {ds} | {MODEL_LABEL[m]} | {neg} | {a.slope_static.mean():.3f} | {st[0]:.3f} → {st[3]:.3f} | "
          f"{np.corrcoef(a.slope_static, a.head_share)[0, 1]:.2f} | {a.slope_dynamic.mean():.3f} | {dy[0]:.3f} → {dy[3]:.3f} | "
          f"{np.corrcoef(a.slope_dynamic, a.head_share)[0, 1]:.2f} |")
