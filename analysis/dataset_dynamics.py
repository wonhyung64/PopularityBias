# How much does item popularity, and its change over time, tell about the held-out item? (Mac, no model)
#   PYTHONPATH=. python analysis/dataset_dynamics.py [n_sample_events]
# Per dataset: size, popularity skew, timestamp structure, and a popularity-only ranker on the test
# events with (a) static train frequency and (b) recent-window frequency (sliding window of W days before
# the event, add-one smoothed with the static share). If (b) is no better than (a), a time-varying
# popularity estimate (Hawkes) has little to add over a static one.
import sys
import numpy as np
from module.dataset import UserItemTime

N_SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
WINDOWS = [1, 7, 30]
rng = np.random.default_rng(0)


def gini(x):
    x = np.sort(x.astype(float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


for name in ["kuairand", "micro_video", "ml-1m"]:
    d = UserItemTime("./data", name, "d", 50)
    N = d.m_item
    count = np.bincount(d.trainItem, minlength=N).astype(float)
    static = (count + 1) / (count + 1).sum()
    head = count > np.quantile(count, 0.8)
    test = list(d.test_user_item_time.items())
    test_items = np.array([v for (_, v), _ in test])

    ev_items = np.array([v for v, _ in d.all_events])
    ev_times = np.array([t for _, t in d.all_events], dtype=float)
    span = ev_times.max() - ev_times.min()

    # timestamp structure per user: gaps between consecutive events, events at the same timestamp
    gaps, same, user_span = [], 0, []
    for evs in d.user_interactions.values():
        ts = np.sort(np.array([t for t, _ in evs], dtype=float))
        if len(ts) > 1:
            g = np.diff(ts)
            gaps.append(g)
            same += int((g == 0).sum())
        user_span.append(ts.max() - ts.min() if len(ts) else 0.0)
    gaps = np.concatenate(gaps)
    user_span = np.array(user_span)

    # popularity-only ranking of the held-out test item, excluding the user's known positives
    idx = rng.choice(len(test), size=min(N_SAMPLE, len(test)), replace=False)
    res = {"static": [], **{f"recent{w}d": [] for w in WINDOWS}}
    lift = {k: [] for k in res}
    for i in idx:
        (u, v), t = test[i]
        seen = np.asarray(list(d._allPos[u]), dtype=int)
        qs = {"static": static}
        for w in WINDOWS:
            lo, hi = np.searchsorted(ev_times, t - w), np.searchsorted(ev_times, t)
            recent = np.bincount(ev_items[lo:hi], minlength=N).astype(float)
            q = recent + static * N * 0.1          # add-one style smoothing toward the static share
            qs[f"recent{w}d"] = q / q.sum()
        for k, q in qs.items():
            s = q.copy()
            s[seen[seen != v]] = -1
            res[k].append(int((s > s[v]).sum()))
            lift[k].append(np.log(N * q[v]))

    n_test = len(test)
    print(f"\n## {name}")
    print(f"users {d.n_user}, items {N}, train events {d.trainDataSize}, test events {n_test}, "
          f"density {d.trainDataSize / (d.n_user * N):.4f}")
    print(f"popularity Gini {gini(count):.3f}, test events on head items {head[test_items].mean():.3f}, "
          f"std of log(N p_v) over test items {np.log(N * static[test_items]).std():.2f} "
          f"(range of the cosine logit is 2/tau = 20)")
    print(f"time span {span:.0f} days, median gap between a user's consecutive events {np.median(gaps) * 86400:.0f} s, "
          f"share of gaps = 0 s {same / len(gaps):.3f}, share of gaps < 60 s {(gaps * 86400 < 60).mean():.3f}, "
          f"median user active span {np.median(user_span):.1f} days, users active < 1 day {(user_span < 1).mean():.3f}")
    print("| popularity estimate | R@10 | R@100 | mean log(N q(v)) of held-out item |")
    print("|---|---|---|---|")
    for k in res:
        r = np.array(res[k])
        print(f"| {k} | {(r < 10).mean():.4f} | {(r < 100).mean():.4f} | {np.mean(lift[k]):.3f} |")
    p = 0.107
    print(f"binomial SE of a test R@10 near {p}: {np.sqrt(p * (1 - p) / n_test):.4f} (n = {n_test})")
