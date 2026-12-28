# Aggregates the per-seed files of simulation_density_ratio.py. Means, sample SDs and paired statistics over the seeds.
#   python simulation_density_ratio_summary.py [results/simulation_density_ratio]
# Q1_recovery.csv, Q2_sample_size.csv, Q3_popularity_change.csv, Q2_cosine.csv: one row per setting and method; <metric>_ours_* compares ours with the method.
# paired_comparisons.csv: all named pairs, long format (difference = a - b). all_raw.csv: every seed. error_diagnosis.csv: mean over the diagnosis seeds.
import sys
import glob
import numpy as np
import pandas as pd
from scipy import stats

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/simulation_density_ratio"
SET, METRICS = ["score", "rho", "n0", "delta"], ["rmse", "rmse_popw", "spearman", "recall10"]
LABEL = {"uniform": "Uniform", "uniform_offset": "Uniform + Offset", "uniform_post": "Uniform + Post-hoc", "hawkes": "Ours",
         "oracle": "Oracle", "oracle_offset": "Oracle + Offset", "zero": "Zero", "truth": "Ground truth"}
BETTER = {"rmse": -1, "rmse_popw": -1, "spearman": 1, "recall10": 1}


def paired(a, b, metric):
    d = (a - b).dropna()
    if len(d) < 2:
        return {}
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(diff=d.mean(), ci95_low=d.mean() - h, ci95_high=d.mean() + h, wilcoxon_p=stats.wilcoxon(d)[1] if (d != 0).any() else 1.0,
                better_seeds=int((d * BETTER[metric] > 0).sum()))


raw = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/raw/*/seed*.csv"))], ignore_index=True)
assert not raw.duplicated(SET + ["seed", "method"]).any()
assert raw.groupby("seed").sd_F.nunique().max() == 1, "F differs between settings"
raw.to_csv(f"{OUT}/all_raw.csv", index=False)
rows, pairs = [], []
for key, g in raw.groupby(SET):
    w = {m: g.pivot(index="seed", columns="method", values=m) for m in METRICS}
    one = g[g.method == "uniform"]
    ctx = dict(hawkes_kl_mean=one.hawkes_kl.mean(), hawkes_kl_sd=one.hawkes_kl.std(ddof=1), sd_F_mean=one.sd_F.mean(),
               **{c + "_mean": one[c].mean() for c in one if c.startswith(("user_events", "users_without"))},
               n_events_mean=one.n_events.mean(), hawkes_hit_cap_seeds=int(one.hawkes_hit_cap.sum()))
    for m, lab in LABEL.items():
        x = g[g.method == m]
        r = dict(zip(SET, key), method=m, label=lab, seeds=len(x))
        for k in METRICS:
            r[f"{k}_mean"], r[f"{k}_sd"] = x[k].mean(), x[k].std(ddof=1)
            if m != "hawkes":
                r.update({f"{k}_ours_{a}": b for a, b in paired(w[k]["hawkes"], w[k][m], k).items()})
        rows.append({**r, "best_step_mean": x.best_step.mean(), "hit_cap_seeds": x.hit_cap.sum(min_count=1), **ctx})
    for a, b in [("hawkes", o) for o in LABEL if o != "hawkes"] + [("oracle", "oracle_offset"), ("hawkes", "oracle"), ("uniform_offset", "oracle_offset"),
                                                                 ("uniform_offset", "uniform_post"), ("oracle", "zero"), ("uniform_offset", "zero"), ("oracle_offset", "zero")]:
        for k in METRICS:
            p = paired(w[k][a], w[k][b], k)
            if p:
                pairs.append(dict(zip(SET, key), a=LABEL[a], b=LABEL[b], metric=k, seeds=len(w[k]), a_mean=w[k][a].mean(), b_mean=w[k][b].mean(), **p))
t = pd.DataFrame(rows)
for c in t:
    if c.endswith("_seeds"):
        t[c] = t[c].astype("Int64")
pd.DataFrame(pairs).drop_duplicates(SET + ["a", "b", "metric"]).to_csv(f"{OUT}/paired_comparisons.csv", index=False, encoding="utf-8-sig")
dot = t[t.score == "dot"]
for name, x, by in (("Q1_recovery", dot[(dot.n0 == 400) & (dot.delta == 0)], "rho"), ("Q2_sample_size", dot[(dot.rho == 1) & (dot.delta == 0)], "n0"),
                    ("Q3_popularity_change", dot[(dot.rho == 1) & (dot.n0 == 400)], "delta"), ("Q2_cosine", t[t.score == "cos"], "n0")):
    x.sort_values(by, kind="stable").to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n{name}: seeds per row {sorted(x.seeds.unique())}, recommender fits at the step cap {x.hit_cap_seeds.sum()}, Hawkes fits at the cap {x.hawkes_hit_cap_seeds.sum()}")
    for k in METRICS:
        print(k); print(x.pivot(index="label", columns=by, values=f"{k}_mean").reindex(LABEL.values()).round(4).to_string())
f = sorted(glob.glob(f"{OUT}/diagnose/*/seed*.csv"))
if f:
    d = pd.concat([pd.read_csv(x) for x in f], ignore_index=True)
    d["stage"] = pd.Categorical(d.stage, ["population", "exact_neg", "sampled", "init1", "lr0.001"], ordered=True)
    d.groupby(SET + ["method", "stage"], observed=True).agg(seeds=("seed", "size"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), dist_to=("dist_to", "first"),
              dist_mean=("dist", "mean"), dist_sd=("dist", "std"), hit_cap_seeds=("hit_cap", "sum")).reset_index().to_csv(f"{OUT}/error_diagnosis.csv", index=False)
