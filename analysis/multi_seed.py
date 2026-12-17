# Seed-averaged comparison of inference policies (A vs user-level omega), Mac only.
#   python analysis/multi_seed.py <results dir> <figure dir>
# Reads user_conformity_{dataset}_{model}_seed{0..4}.csv. omega is selected on validation R@10 (N@10 ties) for every
# policy, model and seed. Tests are paired by seed: per model (n = seeds), and per dataset on the seed-wise mean
# over models (n = seeds), so the models of one seed are not counted as independent samples.
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res, fig_dir = sys.argv[1:3]
os.makedirs(fig_dir, exist_ok=True)
DATASETS, MODELS = ["kuairand", "micro_video", "ml-1m"], ["mf", "grurec", "sasrec", "tisasrec", "fearec", "bsarec"]
TITLE = {"kuairand": "KuaiRand", "micro_video": "Micro Video", "ml-1m": "MovieLens-1M"}
LABEL = dict(zip(MODELS, ["MF", "GRU", "SASRec", "TiSASRec", "FEARec", "BSARec"]))
POL = ["A", "GEB", "GS", "GD", "GR"]
rows, missing = [], []
for ds in DATASETS:
    for m in MODELS:
        for s in range(5):
            f = f"{res}/user_conformity_{ds}_{m}_seed{s}.csv"
            if not os.path.exists(f):
                missing.append((ds, m, s)); continue
            d = pd.read_csv(f); d = d[d.group.astype(str) == "all"].copy(); d["om"] = pd.to_numeric(d.omega, errors="coerce")
            for p in POL:
                x = d[(d.scheme == p) & (d.om > 0)].sort_values(["valid_recall_10", "valid_ndcg_10"])
                if len(x):
                    r = x.iloc[-1]
                    rows.append(dict(ds=ds, m=m, seed=s, p=p, omega=r.om, valid=r.valid_recall_10, test=r.test_recall_10,
                                     ndcg=r.test_ndcg_10, head=r.head_recall_10, tailr=r.tail_recall_10))
D = pd.DataFrame(rows); D.to_csv(f"{fig_dir}/multi_seed_selected.csv", index=False)
print("missing:", missing)
num = lambda x: f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"
for metric, name in [("test", "overall R@10"), ("ndcg", "overall N@10"), ("head", "head R@10"), ("tailr", "tail R@10")]:
    print(f"\n### {name} (mean ± sd over seeds)\n\n| data | model | " + " | ".join(POL) + " |\n|---|---|" + "---|" * len(POL))
    for ds in DATASETS:
        for m in MODELS:
            g = D[(D.ds == ds) & (D.m == m)]
            print(f"| {TITLE[ds]} | {LABEL[m]} | " + " | ".join(num(g[g.p == p][metric]) for p in POL) + " |")
print("\n### per dataset: seed-wise mean over models, paired t vs A (n = seeds)\n")
print("| data | policy | overall A → policy | diff | p | tail A → policy | diff | p | tail up (model x seed) |\n|---|---|---|---|---|---|---|---|---|")
for ds in DATASETS:
    W = {k: D[D.ds == ds].pivot_table(index=["seed", "m"], columns="p", values=k) for k in ("test", "tailr")}
    for p in POL[1:]:
        c = []
        for k in ("test", "tailr"):
            w = W[k][["A", p]].dropna(); sm = w.groupby("seed").mean()
            t = stats.ttest_rel(sm[p], sm["A"]).pvalue
            c += [f"{sm['A'].mean():.4f} → {sm[p].mean():.4f}", f"{sm[p].mean()-sm['A'].mean():+.4f} ({100*(sm[p].mean()/sm['A'].mean()-1):+.1f}%)", f"{t:.1e}"]
        w = W["tailr"][["A", p]].dropna()
        print(f"| {TITLE[ds]} | {p} | " + " | ".join(c) + f" | {(w[p] > w['A']).sum()}/{len(w)} |")
print("\n### GS vs GEB and GR vs GEB on the same checkpoints (seed-wise mean over models, paired t)")
for ds in DATASETS:
    for p in ("GS", "GR"):
        out = []
        for k in ("valid", "test", "tailr"):
            w = D[D.ds == ds].pivot_table(index=["seed", "m"], columns="p", values=k)[["GEB", p]].dropna(); sm = w.groupby("seed").mean()
            out.append(f"{k} {sm['GEB'].mean():.4f} → {sm[p].mean():.4f} (p={stats.ttest_rel(sm[p], sm['GEB']).pvalue:.1e})")
        print(f"{ds} {p}: " + "; ".join(out))
COL = {"A": "#8C95A3", "GEB": "#257de0", "GS": "#f47230"}
fig, axes = plt.subplots(2, 3, figsize=(14, 6.4))
for j, ds in enumerate(DATASETS):
    for i, (k, lab) in enumerate([("test", "overall R@10"), ("tailr", "tail R@10")]):
        ax = axes[i, j]
        for q, p in enumerate(COL):
            g = [D[(D.ds == ds) & (D.m == m) & (D.p == p)][k] for m in MODELS]
            ax.bar(np.arange(6) + (q - 1) * 0.27, [x.mean() for x in g], 0.25, yerr=[x.std(ddof=1) for x in g], color=COL[p],
                   label=p, capsize=2, error_kw=dict(lw=0.8, ecolor="#555555"))
        ax.set_xticks(range(6)); ax.set_xticklabels([LABEL[m] for m in MODELS], fontsize=8); ax.set_title(f"{TITLE[ds]}: {lab}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{fig_dir}/multi_seed_bars.png", dpi=160)
