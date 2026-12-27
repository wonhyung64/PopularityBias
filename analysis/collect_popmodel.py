# Collect step 12 (results/popmodel/*.csv) into the "ours" block layout of the SIGIR sheet (table1 tabs:
# mf, 4 empty ncf rows, grurec, sasrec, tisasrec, fearec, bsarec; seeds 1-4) and print a comparison with Hawkes.
#   python analysis/collect_popmodel.py HAWKES_CSV [results/popmodel] [out_dir]
# HAWKES_CSV = table1_ours_omega1.csv (all 72 Hawkes runs, same columns). Unfinished runs are listed and left empty.
# The last column test_nll is the held-out item NLL of the popularity model (results/mark_nll_*.csv).
import os
import sys
import csv
from statistics import mean, stdev

hawkes_csv = sys.argv[1]
src = sys.argv[2] if len(sys.argv) > 2 else "results/popmodel"
out = sys.argv[3] if len(sys.argv) > 3 else "results/popmodel_sheet"
DATASETS = ["micro_video", "ml-1m", "kuairand"]
MODELS = ["mf", "ncf", "grurec", "sasrec", "tisasrec", "fearec", "bsarec"]
SEEDS = ["1", "2", "3", "4"]
FIELDS = ["Name", "State", "dataset", "seed", "test_recall_10", "test_ndcg_10", "model_name", "omega", "eta", "test_nll"]
TIME_SPAN = {"micro_video": 512, "ml-1m": 2048, "kuairand": 2048}

runs = {}    # (pop, dataset, model, seed) -> sheet row
for r in csv.DictReader(open(hawkes_csv)):
    runs["hawkes", r["dataset"], r["model_name"], r["seed"]] = r
for name in sorted(os.listdir(src)):
    r = next(csv.DictReader(open(f"{src}/{name}")))
    if r["epoch"] != "500" or r["pop_model"] == "hawkes" or float(r["eta"]) != 0.5:
        continue
    ts = f"_ts{TIME_SPAN[r['dataset']]}" if r["model"] == "tisasrec" else ""
    runs[r["pop_model"], r["dataset"], r["model"], r["seed"]] = {
        "Name": f"proposed_{r['model']}_tau0.1_h1000_pop{r['pop_model']}{ts}_e500_seed{r['seed']}", "State": "finished",
        "dataset": r["dataset"], "seed": r["seed"], "test_recall_10": r["test_recall_10"],
        "test_ndcg_10": r["test_ndcg_10"], "model_name": r["model"], "omega": "1.0", "eta": "0.5"}

# held-out item NLL of the popularity model itself (analysis/mark_nll.py): one value per dataset for static / window,
# one per run for Hawkes (its parameters are learned with the backbone)
nll = {}
for d in DATASETS:
    for r in csv.DictReader(open(f"results/mark_nll_{d}.csv")):
        nll[r["estimator"], d, r["run"]] = f"{float(r['test_nll']):.4f}"
for (pop, d, m, s), r in runs.items():
    pop = "window3_pseudo0.3 (valid-selected)" if pop == "window3s0.3" else pop    # name in mark_nll_*.csv
    r["test_nll"] = nll[pop, d, f"{m}_seed{s}" if pop == "hawkes" else "-"]

os.makedirs(out, exist_ok=True)
pops = ["hawkes"] + sorted({k[0] for k in runs} - {"hawkes"})
for pop in pops:
    everything = []
    for d in DATASETS:
        rows = [runs.get((pop, d, m, s), {}) for m in MODELS for s in SEEDS]
        everything += [r for r in rows if r]
        for path, body in ((f"{out}/table_{pop}_omega1_{d}.csv", rows), (f"{out}/table_{pop}_omega1_all.csv", everything)):
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(body)
    missing = [(d, m, s) for d in DATASETS for m in MODELS if m != "ncf" for s in SEEDS if (pop, d, m, s) not in runs]
    print(f"{pop}: {len(everything)}/72 runs" + (f", missing {missing}" if missing else ""))


def cell(pop, d, m, col):
    v = [float(runs[pop, d, m, s][col]) for s in SEEDS if (pop, d, m, s) in runs]
    if not v:
        return "-"
    return f"{mean(v):.4f}" + (f" ± {stdev(v):.4f}" if len(v) > 1 else "") + ("" if len(v) == 4 else f" (n={len(v)})")


for d in DATASETS:
    print(f"\n### {d}\n| backbone | " + " | ".join(f"{p} {k}" for k in ("R@10", "N@10") for p in pops) + " |\n" + "|---" * (1 + 2 * len(pops)) + "|")
    for m in MODELS:
        if m != "ncf":
            print(f"| {m} | " + " | ".join(cell(p, d, m, c) for c in ("test_recall_10", "test_ndcg_10") for p in pops) + " |")
