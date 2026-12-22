# Popularity estimation accuracy: negative log-likelihood of the held-out item mark (Mac, no training)
#   L_mark = - mean_i log pi_hat(v_i | t_i)   over the test (and validation) events
#   PYTHONPATH=. python analysis/mark_nll.py DATASET HAWKES_PARAMS.npz [out.csv]
# for the popularity models exactly as used in the recommendation runs at inference:
#   hawkes  lambda_v(t) / sum_k lambda_k(t), parameters of every trained checkpoint (npz: "<model>_seed<s>|mu/alpha/beta")
#   static  training frequency (+ 1e-12, module/count_popularity.py)
#   window  frequency in [t - 3 days, t) + 1e-9 per item
# Only events strictly before t enter the history of a query at t. The split is chronological
# (train < validation < test), so neither the fitted parameters nor the counts see the future of a test event.
# The unsmoothed window has no mass on items without a recent event, so its NLL is set by the 1e-9 there. Hence also:
#   *_nz    the same events for every estimator, restricted to window count > 0
#   window / static with a pseudo-count per item chosen on validation NLL (reference only)
import csv
import sys
import numpy as np
import torch
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory

WINDOW, EPS, CAP = 3.0, 1e-9, 1000    # CAP = --pop-hist-len: events per item in the Hawkes intensity
PSEUDO = [1e-9, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]

name, params_file = sys.argv[1], sys.argv[2]
d = UserItemTime("./data", name, "d", 50)
N = int(d.m_item)
ev_item = np.array([v for v, _ in d.all_events])
ev_time = np.array([t for _, t in d.all_events], dtype=np.float64)

P = np.load(params_file)
runs = sorted({k.split("|")[0] for k in P.files})
mu = np.stack([P[r + "|mu"] for r in runs], 1).astype(np.float64)          # [N, M]
alpha = np.stack([P[r + "|alpha"] for r in runs], 1).astype(np.float64)
beta = np.array([float(P[r + "|beta"]) for r in runs])
assert mu.shape[0] == N

splits = {"valid": d.valid_user_item_time, "test": d.test_user_item_time}
q_split = np.concatenate([[s] * len(x) for s, x in splits.items()])
q_item = np.array([v for x in splits.values() for (_, v) in x])
q_time = np.array([t for x in splits.values() for t in x.values()], dtype=np.float64)
assert max(d.train_user_item_time.values()) <= q_time[q_split == "valid"].min()
assert q_time[q_split == "valid"].max() <= q_time[q_split == "test"].min()


def hawkes_log_prob():
    """log pi_hat(v_i|t_i) [Q, M]. One decay rate per run, so S_v and sum_v alpha_v S_v follow a recursion."""
    S, last = np.zeros_like(mu), np.full(N, ev_time[0])
    total, now = np.zeros(len(runs)), ev_time[0]
    past = [[] for _ in range(N)]
    base = mu.sum(0)
    out = np.empty((len(q_time), len(runs)))
    e = 0
    for i in np.argsort(q_time, kind="stable"):
        t = q_time[i]
        while e < len(ev_time) and ev_time[e] < t:
            v, s = ev_item[e], ev_time[e]
            gain = np.ones(len(runs))
            if len(past[v]) >= CAP:      # the oldest event leaves the capped history
                gain -= np.exp(-beta * (s - past[v][-CAP]))
            S[v] = S[v] * np.exp(-beta * (s - last[v])) + gain
            total = total * np.exp(-beta * (s - now)) + alpha[v] * gain
            last[v] = now = s
            past[v].append(s)
            e += 1
        v = q_item[i]
        lam = mu[v] + alpha[v] * S[v] * np.exp(-beta * (t - last[v]))
        out[i] = np.log(lam) - np.log(base + total * np.exp(-beta * (t - now)))
    return out


def check(log_p, n=20):
    """compare with the intensity of the training / inference code on random queries"""
    history = ItemEventHistory(d.user_interactions, N, CAP, "cpu")
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in rng.choice(len(q_time), n, replace=False):
        delta, mask = history.elapsed(np.arange(N), q_time[i])
        m = int(rng.integers(len(runs)))
        lam = torch.tensor(mu[:, m]) + torch.tensor(alpha[:, m]) * (torch.exp(-beta[m] * delta.double()) * mask).sum(-1)
        worst = max(worst, abs(float(torch.log(lam[q_item[i]] / lam.sum())) - log_p[i, m]))
    print(f"max |difference| to the inference code: {worst:.2e}")
    assert worst < 1e-3


hawkes = hawkes_log_prob()
check(hawkes)

# counts of the queried item and of all items in the window
lo, hi = np.searchsorted(ev_time, q_time - WINDOW), np.searchsorted(ev_time, q_time)
order = np.lexsort((ev_time, ev_item))
start = np.searchsorted(ev_item[order], np.arange(N + 1))
t_sorted = ev_time[order]
n_v = np.array([np.searchsorted(t_sorted[start[v]:start[v + 1]], t) - np.searchsorted(t_sorted[start[v]:start[v + 1]], t - WINDOW)
                for v, t in zip(q_item, q_time)])
n_all = hi - lo
train = np.bincount(d.trainItem, minlength=N).astype(float)


def window_lp(c):
    return np.log((n_v + c) / (n_all + c * N))


def static_lp(c):
    return np.log((train[q_item] + c) / (train.sum() + c * N))


valid, test = q_split == "valid", q_split == "test"
best_w = min(PSEUDO, key=lambda c: -window_lp(c)[valid].mean())
best_s = min(PSEUDO, key=lambda c: -static_lp(c)[valid].mean())
est = {
    "static": np.log(train[q_item] / train.sum() + 1e-12),
    "window3": window_lp(EPS),
    f"static_pseudo{best_s:g} (valid-selected)": static_lp(best_s),
    f"window3_pseudo{best_w:g} (valid-selected)": window_lp(best_w),
}
nz = n_v > 0
rows = [{"dataset": name, "estimator": "uniform", "run": "-", "valid_nll": np.log(N), "test_nll": np.log(N), "test_nll_nz": np.log(N)}]
for k, lp in [(f"hawkes|{r}", hawkes[:, j]) for j, r in enumerate(runs)] + list(est.items()):
    rows.append({"dataset": name, "estimator": k.split("|")[0], "run": k.split("|")[1] if "|" in k else "-",
                 "valid_nll": -lp[valid].mean(), "test_nll": -lp[test].mean(), "test_nll_nz": -lp[test & nz].mean()})
out = sys.argv[3] if len(sys.argv) > 3 else f"results/mark_nll_{name}.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print(f"## {name}: N={N}, test events {test.sum()}, window count = 0 for {1 - nz[test].mean():.3f} of them")
print("| estimator | valid NLL | test NLL | test NLL, window count > 0 |\n|---|---|---|---|")
h = [r for r in rows if r["estimator"] == "hawkes"]
print("| hawkes (mean ± sd of %d fits) | " % len(h) + " | ".join(f"{np.mean([r[c] for r in h]):.4f} ± {np.std([r[c] for r in h], ddof=1):.4f}" for c in ("valid_nll", "test_nll", "test_nll_nz")) + " |")
for r in rows:
    if r["estimator"] != "hawkes":
        print(f"| {r['estimator']} | {r['valid_nll']:.4f} | {r['test_nll']:.4f} | {r['test_nll_nz']:.4f} |")

# is the difference stable over time? events of one day are correlated, so compare whole test days
day = np.floor(q_time[test] - q_time[test].min()).astype(int)
for k, lp in est.items():
    diff = -(hawkes.mean(1) - lp)[test]
    per_day = np.array([diff[day == x].mean() for x in np.unique(day)])
    print(f"hawkes - {k}: {diff.mean():+.4f}; hawkes lower on {(per_day < 0).sum()} of {len(per_day)} test days, on {(diff < 0).mean():.3f} of the events")
