# Summary tables of simulation_ranking_recovery.py: mean, sample SD and paired statistics (ours - method) over the seeds.
#   python simulation_ranking_recovery_summary.py [results/simulation_ranking_recovery]
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/simulation_ranking_recovery"
SET = ["score", "rho", "n0", "delta"]
LABEL = {"uniform": "Uniform", "uniform_post": "Uniform + Post-hoc", "hawkes": "Ours", "oracle": "Oracle"}
raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/raw/*/seed*.csv"))], ignore_index=True)
assert not raw.duplicated(SET + ["seed", "method"]).any() and not raw.isna().any().any()
assert raw.groupby("seed").F_sum_abs.nunique().max() == 1, "the preference differs between settings"
raw.to_csv(f"{OUT}/all_raw.csv", index=False)


def table(name, x, by, metrics):
    rows = []
    for key, g in x.groupby(SET):
        for m, lab in LABEL.items():
            y = g[g.method == m]
            r = dict(zip(SET, key), method=m, label=lab, seeds=len(y))
            for k in metrics:
                r[f"{k}_mean"], r[f"{k}_sd"] = y[k].mean(), y[k].std(ddof=1)
                if m != "hawkes":
                    w = g.pivot(index="seed", columns="method", values=k)
                    d = w["hawkes"] - w[m]
                    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                    r.update({f"{k}_ours_diff": d.mean(), f"{k}_ours_ci95_low": d.mean() - h, f"{k}_ours_ci95_high": d.mean() + h,
                              f"{k}_ours_wilcoxon_p": stats.wilcoxon(d)[1] if (d != 0).any() else 1.0, f"{k}_ours_better_seeds": int((d > 0).sum())})
            r.update(hit_cap_seeds=int(y.hit_cap.sum()), hawkes_hit_cap_seeds=int(y.hawkes_hit_cap.sum()), hawkes_kl_mean=y.hawkes_kl.mean(),
                     **{f"{c}_mean": y[c].mean() for c in ["n_events"] + [c for c in y if c.startswith("user_events")] + (["int_recall10_max"] if "int_recall10" in metrics else [])})
            rows.append(r)
    t = pd.DataFrame(rows).sort_values(by, kind="stable")
    for c in t:
        if c.endswith("_better_seeds"):
            t[c] = t[c].astype("Int64")
    t.to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n{name}: seeds {sorted(t.seeds.unique())}, fits at the step cap {t.hit_cap_seeds.sum()}, Hawkes at the cap {t.hawkes_hit_cap_seeds.sum()}")
    for k in metrics:
        print(k); print(t.pivot(index="label", columns=by, values=f"{k}_mean").reindex(LABEL.values()).round(4).to_string())


both = ["spearman", "pref_recall10"]
dot = raw[raw.score == "dot"]
table("Q1_recovery", dot[(dot.n0 == 400) & (dot.delta == 0)], "rho", both)
table("Q2_sample_size", dot[(dot.rho == 1) & (dot.delta == 0)], "n0", both)
table("Q3_popularity_change", dot[(dot.rho == 1) & (dot.n0 == 400)], "delta", both + ["int_recall10"])
if (raw.score == "cos").any():
    table("Q2_cosine", raw[raw.score == "cos"], "n0", both)
