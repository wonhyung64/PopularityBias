# Semi-synthetic simulation: does popularity-aware *training* recover the preference f*, separately from
# restoring popularity at *inference*? (meta-review point 1). CPU only, MF backbone.
#
# Data (same generator as TempoRec/synthetic_simulation.py): f*(u, v) = UTILITY_SCALE * z_u . w_v is known;
# items have a Zipf base popularity and a Gaussian trend window, log pi0(v|t); each user draws
# EVENTS_PER_USER items without replacement with logits rho * log pi0(v|t) + f*(u, v). rho is the strength of
# the time-varying popularity confound (rho = 0: none, rho = 1: the paper's model lambda_u pi0 exp f*).
# The generator is NOT a Hawkes process, so our Hawkes estimator is misspecified on purpose.
#
# Methods (all trained on the identical data for a given (rho, seed)):
#   vanilla  cf.py: dot product, uniform negatives (the backbone as usually trained)
#   uniform  our model (cos/tau, Hawkes head trained by ell_pop), uniform negatives      (matched control)
#   static   our model, negatives from the static train frequency                       (matched control)
#   hawkes   our model, negatives from the learned Hawkes pi_hat(v|t), exact sampler    (proposed)
#   oracle   our model, negatives from the true pi0(v|t)^rho                             (upper bound)
# Evaluation at omega = 0 (eta = 0), i.e. the learned score alone, against the ground truth f*:
#   recall_10 / ndcg_10: top-10 of f* among items the user has not interacted with in train (as TempoRec)
#   spearman: mean per-user rank correlation between the learned score and f* over all items
#   pop_corr: mean per-user correlation between the learned score and log base popularity (popularity leakage)
#
#   python simulation.py --rhos 0 0.5 1 2 4 --seeds 1-30 --workers 32 --out results/simulation
#   python simulation.py --pilot          # 2 rhos x 2 seeds, few epochs
import os
import csv
import time
import argparse
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.sparse import csr_matrix

from module.utils import set_seed
from module.dataset import UserItemTime
from module.model import MODEL_REGISTRY, score_pair, score_all
from module.debias import build_debias_model
from module.event_history import ItemEventHistory
from module.sampler import make_prior_snapshot, sample_epoch_negatives

N_USER, N_ITEM, D_TRUE = 800, 200, 16
T_DAYS, EVENTS_PER_USER = 30.0, 25
POP_WIDTH, POP_ZIPF_EXP, UTILITY_SCALE = 4.0, 0.8, 3.0
RECDIM, TAU, BATCH_SIZE, CONTRAST_SIZE = 32, 0.1, 512, 8
LR = 1e-2    # each user has ~20 training events: at 1e-3 an N(0, 1) embedding row barely moves (pilot 12/15)
EPOCHS, RESET_INTERVAL, POP_HIST_LEN, TOPK = 50, 5, 1000, 10
METHODS = ["vanilla", "uniform", "static", "hawkes", "oracle"]
device = "cpu"


def generate_events(rho, rng):
    z = rng.normal(size=(N_USER, D_TRUE)) / np.sqrt(D_TRUE)
    w = rng.normal(size=(N_ITEM, D_TRUE)) / np.sqrt(D_TRUE)
    true_utility = UTILITY_SCALE * (z @ w.T)
    zipf = 1.0 / np.arange(1, N_ITEM + 1) ** POP_ZIPF_EXP
    perm = rng.permutation(N_ITEM)
    base_pop = np.empty(N_ITEM)
    base_pop[perm] = zipf
    log_base_pop = np.log(base_pop / base_pop.sum())
    trend_center = rng.uniform(0, T_DAYS, size=N_ITEM)

    def log_pi0(t):
        return log_base_pop - (t - trend_center) ** 2 / (2 * POP_WIDTH ** 2)

    events = []
    for u in range(N_USER):
        seen = np.zeros(N_ITEM, dtype=bool)
        for t in np.sort(rng.uniform(0, T_DAYS, size=EVENTS_PER_USER)):
            logits = np.where(seen, -np.inf, rho * log_pi0(t) + true_utility[u])
            p = np.exp(logits - logits.max())
            v = int(rng.choice(N_ITEM, p=p / p.sum()))
            seen[v] = True
            events.append((u, v, float(t)))
    events.sort(key=lambda e: e[2])
    return events, true_utility, log_pi0, log_base_pop


class SyntheticData(UserItemTime):
    """the attributes of UserItemTime that training and evaluation use, built from (user, item, day) events"""

    def __init__(self, events, seq_len=10):
        n = len(events)
        splits = events[:int(0.8 * n)], events[int(0.8 * n):int(0.9 * n)], events[int(0.9 * n):]
        self.time_unit = "d"
        self.time_dict = {}
        for (u, v, t) in events:
            self.time_dict.setdefault(u, {})[v] = t * 86400.0
        dicts = []
        for part in splits:
            d = {}
            for (u, v, _t) in part:
                d.setdefault(u, []).append(v)
            dicts.append(d)
        self.train_dict, self.valid_dict, self.test_dict = dicts
        self.trainUniqueUsers, self.trainUser, self.trainItem, self.trainDataSize = self.load_set(self.train_dict)
        self.m_item, self.n_user = N_ITEM, N_USER
        self.UserItemNet = csr_matrix((np.ones(self.trainDataSize), (self.trainUser, self.trainItem)), shape=(N_USER, N_ITEM))
        self._allPos = self.getUserPosItems(list(range(N_USER)), self.UserItemNet)
        self.train_user_item_time = self.set_to_pair(self.train_dict, self.time_dict, "d")
        self.user_interactions = self.build_user_interactions(self.time_dict, "d")
        self.split_train_hot_n_cold()
        self.all_events = sorted(((v, t) for ev in self.user_interactions.values() for (t, v) in ev), key=lambda x: x[1])


def batches(data, k):
    """per epoch: shuffled hot + cold events in mini-batches of (user, pos, index arrays)"""
    users = np.concatenate([data.cold_user_list, data.hot_user_list])
    items = np.concatenate([data.cold_item_list, data.hot_item_list])
    times = np.concatenate([data.cold_event_time_list, data.hot_event_time_list])
    order = np.random.permutation(len(users))
    mb = BATCH_SIZE // CONTRAST_SIZE
    for s in range(0, len(order), mb):
        idx = order[s:s + mb]
        yield idx, users[idx], items[idx], times[idx]


def uniform_negatives(pos, k):
    neg = np.random.randint(0, N_ITEM - 1, size=(len(pos), k))
    return neg + (neg >= pos[:, None])


def train(data, method, seed, rho, log_pi0, epochs):
    set_seed(seed)
    k = CONTRAST_SIZE - 1
    all_events_uvt = [(u, v, t) for (u, v, t) in data.train_cold_events] + [(u, v, t) for (u, v, t) in data.train_hot_events]
    users = np.concatenate([data.cold_user_list, data.hot_user_list])
    items = np.concatenate([data.cold_item_list, data.hot_item_list])
    times = np.concatenate([data.cold_event_time_list, data.hot_event_time_list])
    dummy_hist = torch.full((BATCH_SIZE, 10), N_ITEM, dtype=torch.long)

    if method == "vanilla":
        model = MODEL_REGISTRY["mf"](num_users=N_USER, num_items=N_ITEM, embedding_k=RECDIM, device=device, tau=TAU,
                                     depth=0, max_seq_len=10, n_heads=1, dropout=0.0)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        for _ in range(epochs):
            for idx, u, v, _t in batches(data, k):
                ut = torch.tensor(u); pos = torch.tensor(v)
                neg = torch.tensor(uniform_negatives(v, k))
                ue = model.encode_user(None, ut)
                ps = (ue * model.get_item_repr(pos)).sum(-1, keepdim=True)
                ns = (ue.unsqueeze(1) * model.get_item_repr(neg)).sum(-1)
                loss = -(F.logsigmoid(ps) + F.logsigmoid(-ns).sum(-1, keepdim=True)).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return model

    model = build_debias_model(MODEL_REGISTRY["mf"])(num_users=N_USER, num_items=N_ITEM, embedding_k=RECDIM, device=device,
                                                     tau=TAU, depth=1, max_seq_len=10, n_heads=1, dropout=0.0)
    util_opt = torch.optim.Adam(model.utility_parameters(), lr=LR)
    hawkes_opt = torch.optim.Adam(model.hawkes_parameters(), lr=LR)
    history = ItemEventHistory(data.user_interactions, N_ITEM, POP_HIST_LEN, device)
    freq = np.bincount(data.trainItem, minlength=N_ITEM).astype(float) + 1.0
    freq /= freq.sum()

    def draw_negatives():
        if method == "uniform":
            return None
        if method == "static":
            neg = np.random.choice(N_ITEM, size=(len(items), k), p=freq)
        elif method == "oracle":
            neg = np.empty((len(items), k), dtype=np.int64)
            for i, t in enumerate(times):
                p = np.exp(rho * log_pi0(t)); p /= p.sum()
                neg[i] = np.random.choice(N_ITEM, size=k, p=p)
        else:  # hawkes: exact sampler from the frozen snapshot, cold events first then hot (the order of `items`)
            snap = make_prior_snapshot(model)
            cold = sample_epoch_negatives(snap, data.train_cold_events, N_ITEM, k, history_events=data.all_events)
            hot = sample_epoch_negatives(snap, data.train_hot_events, N_ITEM, k, history_events=data.all_events)
            neg = np.concatenate([cold, hot])
        clash = neg == items[:, None]
        if clash.any():    # a negative equal to the positive is replaced by a uniform non-positive item
            rows = np.where(clash)[0]
            neg[clash] = uniform_negatives(items[rows], 1)[:, 0]
        return neg

    negs = draw_negatives()
    for epoch in range(1, epochs + 1):
        model.train()
        for idx, u, v, t in batches(data, k):
            ut, pos = torch.tensor(u), torch.tensor(v)
            neg = torch.tensor(uniform_negatives(v, k) if negs is None else negs[idx])
            hist = dummy_hist[:len(u)]
            ps = score_pair(model, pos, hist, ut)
            ns = score_pair(model, neg, hist, ut)
            loss = -(F.logsigmoid(ps) + F.logsigmoid(-ns).sum(-1, keepdim=True)).mean()
            util_opt.zero_grad(); loss.backward(); util_opt.step()
            # ell_pop: sampled softmax of the Hawkes intensity, uniform negatives
            cand = torch.cat([pos.unsqueeze(-1), torch.tensor(uniform_negatives(v, k))], -1)
            td, tm = history.elapsed(cand, torch.tensor(t)[:, None])
            lam = model.prior(cand, td, tm)
            pop_loss = -torch.log_softmax(torch.log(lam + 1e-9), -1)[:, 0].mean()
            hawkes_opt.zero_grad(); pop_loss.backward(); hawkes_opt.step()
        if epoch % RESET_INTERVAL == 0 and method == "hawkes":
            negs = draw_negatives()
    return model


@torch.no_grad()
def evaluate(model, method, data, true_utility, log_base_pop):
    model.eval()
    ut = torch.arange(N_USER)
    if method == "vanilla":
        scores = (model.encode_user(None, ut) @ model.get_item_repr(torch.arange(N_ITEM)).T).numpy()
    else:
        scores = score_all(model, torch.full((N_USER, 10), N_ITEM, dtype=torch.long), ut).numpy()
    rec, ndcg, sp, pc = [], [], [], []
    disc = 1.0 / np.log2(np.arange(2, TOPK + 2))
    for u in range(N_USER):
        seen = np.asarray(data._allPos[u], dtype=int)
        mask = np.ones(N_ITEM, dtype=bool); mask[seen] = False
        cand = np.where(mask)[0]
        if len(cand) < 2 * TOPK:
            continue
        true_top = set(cand[np.argsort(-true_utility[u, cand])[:TOPK]])
        pred = cand[np.argsort(-scores[u, cand])[:TOPK]]
        hits = np.array([p in true_top for p in pred], dtype=float)
        rec.append(hits.mean())
        ndcg.append((hits * disc).sum() / disc.sum())
        sp.append(stats.spearmanr(scores[u], true_utility[u])[0])
        pc.append(np.corrcoef(scores[u], log_base_pop)[0, 1])
    return dict(recall_10=float(np.mean(rec)), ndcg_10=float(np.mean(ndcg)), spearman=float(np.nanmean(sp)),
                pop_corr=float(np.nanmean(pc)))


def run(task):
    rho, seed, epochs, lr = task
    globals()["LR"] = lr
    torch.set_num_threads(1)
    rng = np.random.default_rng(1000 * seed + int(round(100 * rho)))
    events, true_utility, log_pi0, log_base_pop = generate_events(rho, rng)
    data = SyntheticData(events)
    out = []
    for method in METHODS:
        t0 = time.time()
        model = train(data, method, seed, rho, log_pi0, epochs)
        res = evaluate(model, method, data, true_utility, log_base_pop)
        out.append(dict(rho=rho, seed=seed, method=method, seconds=round(time.time() - t0, 1), **{k: round(v, 5) for k, v in res.items()}))
    return out


def significance(rows, rhos, seeds):
    lines = []
    key = {(r["rho"], r["seed"], r["method"]): r for r in rows}
    for metric in ["recall_10", "ndcg_10", "spearman", "pop_corr"]:
        lines.append(f"\n--- {metric}: mean (sd) per method, and paired tests of hawkes vs each other method ---")
        for rho in rhos:
            vals = {m: np.array([key[(rho, s, m)][metric] for s in seeds]) for m in METHODS}
            desc = "  ".join(f"{m}={vals[m].mean():.4f}({vals[m].std():.4f})" for m in METHODS)
            tests = []
            for m in METHODS:
                if m == "hawkes":
                    continue
                d = vals["hawkes"] - vals[m]
                p_t = stats.ttest_rel(vals["hawkes"], vals[m]).pvalue if len(seeds) > 1 else float("nan")
                try:
                    p_w = stats.wilcoxon(vals["hawkes"], vals[m]).pvalue
                except ValueError:
                    p_w = float("nan")
                tests.append(f"vs {m}: {d.mean():+.4f} (t p={p_t:.1e}, w p={p_w:.1e})")
            lines.append(f"rho={rho}: {desc}\n        " + "; ".join(tests))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--seeds", type=str, default="1-30")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--out", type=str, default="results/simulation")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--lr", type=float, default=LR)
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-")) if "-" in a.seeds else (int(a.seeds), int(a.seeds))
    seeds = list(range(lo, hi + 1))
    rhos, epochs = a.rhos, a.epochs
    globals()["LR"] = a.lr
    if a.pilot:
        rhos, seeds = [0.0, 1.0, 4.0], [1, 2]
    os.makedirs(a.out, exist_ok=True)
    tasks = [(rho, s, epochs, a.lr) for rho in rhos for s in seeds]
    print(f"{len(tasks)} (rho, seed) tasks x {len(METHODS)} methods, {a.workers} workers, {epochs} epochs", flush=True)
    rows = []
    with mp.Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(run, tasks), 1):
            rows += res
            r = {x["method"]: x for x in res}
            print(f"[{i}/{len(tasks)}] rho={res[0]['rho']} seed={res[0]['seed']}: " +
                  " ".join(f"{m}={r[m]['recall_10']:.3f}/{r[m]['seconds']}s" for m in METHODS), flush=True)
    rows.sort(key=lambda r: (r["rho"], r["seed"], METHODS.index(r["method"])))
    tag = (f"pilot_lr{a.lr}_e{epochs}" if a.pilot else "sweep")
    with open(f"{a.out}/simulation_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report = significance(rows, rhos, seeds)
    print(report)
    with open(f"{a.out}/simulation_{tag}_tests.txt", "w") as fh:
        fh.write(report + "\n")


if __name__ == "__main__":
    main()
