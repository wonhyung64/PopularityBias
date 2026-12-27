# Semi-synthetic simulation 2: does popularity-aware negative sampling recover the density-ratio component f*?
#   Q1 recovery            RMSE / Spearman to the true f*, over the popularity strength rho
#   Q2 estimation accuracy RMSE over the number of events per user
#   Q3 popularity changes  RMSE and final-ranking Recall@10 on future events, over the drift amplitude delta
#
# DGP: event (u, t) has mark v ~ p(v|u,t) = pi0(v|t)^rho exp f*(u,v) / Z, drawn WITH replacement (the paper's model
# exactly, and the sample size can grow beyond the catalogue).
#   f*(u,v) = 3 z_u . w_v (rank 16);  log pi0(v|t) = Zipf(0.8) base + delta * sin(2 pi t / 30d + phase_v)
# simulation.py used a Gaussian trend window whose log range is ~28: most items are then never observable at a given
# time and f* itself is not recoverable by any method. The bounded drift keeps every item observable.
# Train/validation are a random 90/10 split of the first 80% of the time range, test is the last 20%.
#
# Estimators (same cosine/tau MF, same positives, same loss, same number of negatives K = 7, positive excluded):
#   uniform         uniform negatives, learned score s used as is (standard contrastive learning)
#   uniform_post    same model, s(u,v) - mean_t log pi_hat(v|t) over the training events (post-hoc correction)
#   uniform_offset  uniform negatives, logit = f + log(N pi_hat(v|t)) in the loss: targets the same f* as ours, so
#                   the only difference from "hawkes" is the noise distribution
#   static          negatives from the train frequency
#   hawkes          negatives from the learned Hawkes pi_hat(v|t)  (proposed)
#   oracle          negatives from the true pi0(v|t)^rho
# The Hawkes model is trained only by ell_pop, so it does not depend on the recommender. It is therefore fitted
# first and shared by all estimators of a (setting, seed). Every model stops at its own best validation loss.
#
# f is identified up to a user-specific constant, so RMSE is computed after centring both scores per user over the
# items; no scale is fitted. rmse_zero (predicting f = 0) is the reference for "learned something".
#
#   python simulation_recovery.py --rho 1 --n 200 --delta 1 --seeds 1-30 --workers 30 --out results/simulation_recovery
import os
import csv
import time
import argparse
import multiprocessing as mp
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from module.utils import set_seed
from module.model import MODEL_REGISTRY, score_all, score_pair
from module.debias import build_debias_model
from module.event_history import ItemEventHistory

N_USER, N_ITEM, D_TRUE = 800, 200, 16
T_DAYS, PERIOD, ZIPF, UTILITY_SCALE = 30.0, 30.0, 0.8, 3.0
RECDIM, TAU, K, BATCH, TOPK, HIST_LEN = 32, 0.1, 7, 512, 10, 1000
MAX_STEPS, EVAL_EVERY, PATIENCE = 20000, 250, 8
HAWKES_STEPS, HAWKES_PATIENCE = 4000, 5
N_TEST = 4000


def generate(rho, n, delta, rng):
    z = rng.normal(size=(N_USER, D_TRUE)) / np.sqrt(D_TRUE)
    w = rng.normal(size=(N_ITEM, D_TRUE)) / np.sqrt(D_TRUE)
    f = UTILITY_SCALE * z @ w.T
    base = -ZIPF * np.log(np.arange(1, N_ITEM + 1))[rng.permutation(N_ITEM)]
    phase = rng.uniform(0, 2 * np.pi, N_ITEM)

    def log_pi0(t):    # (E, N), normalised log pi0^rho
        x = rho * (base + delta * np.sin(2 * np.pi * np.asarray(t)[:, None] / PERIOD + phase))
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))

    t = np.sort(rng.uniform(0, T_DAYS, N_USER * n))
    u = rng.permutation(np.repeat(np.arange(N_USER), n))
    v = np.empty(len(t), dtype=np.int64)
    for s in range(0, len(t), 20000):
        lp = log_pi0(t[s:s + 20000]) + f[u[s:s + 20000]]
        v[s:s + 20000] = np.argmax(lp + rng.gumbel(size=lp.shape), 1)
    return u, v, t, f, log_pi0


def hawkes_log_pi(model, u_hist_v, hist_t, query_t):
    """log pi_hat(v|t) over all items at every (sorted) query time, from all events strictly before it"""
    with torch.no_grad():
        mu, alpha, beta = (x.numpy().astype(np.float64) for x in model.prior_parameters_from_embeddings())
    out = np.empty((len(query_t), N_ITEM), dtype=np.float32)
    h, prev, j = np.zeros(N_ITEM), 0.0, 0
    for i, t in enumerate(query_t):
        while j < len(hist_t) and hist_t[j] < t:
            h *= np.exp(-beta * (hist_t[j] - prev)); prev = hist_t[j]
            h[u_hist_v[j]] += 1.0; j += 1
        lam = mu + alpha * h * np.exp(-beta * (t - prev))
        out[i] = np.log(lam / lam.sum())
    return out


def uniform_neg(pos, rng):
    neg = rng.integers(0, N_ITEM - 1, size=(len(pos), K))
    return neg + (neg >= pos[:, None])


def sample_neg(log_q, pos, rng):
    """K draws from q(.|t) with the positive excluded, i.e. what the rejection step of the sampler produces"""
    p = np.exp(log_q, dtype=np.float64)
    p[np.arange(len(pos)), pos] = 0.0
    cdf = np.cumsum(p, 1)
    r = rng.random((len(pos), K)) * cdf[:, -1:]
    return np.minimum((cdf[:, None, :] <= r[:, :, None]).sum(-1), N_ITEM - 1)


def new_model():
    return build_debias_model(MODEL_REGISTRY["mf"])(num_users=N_USER, num_items=N_ITEM, embedding_k=RECDIM, device="cpu",
                                                   tau=TAU, depth=1, max_seq_len=10, n_heads=1, dropout=0.0)


def fit(params, loss_fn, tr, va_loss, rng, lr, max_steps, patience, state):
    opt = torch.optim.Adam(params, lr=lr)
    best, best_state, bad, best_step, step = np.inf, None, 0, 0, 0
    while step < max_steps and bad < patience:
        order = rng.permutation(tr)
        for s in range(0, len(order), BATCH):
            loss = loss_fn(order[s:s + BATCH])
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if step % EVAL_EVERY == 0:
                with torch.no_grad():
                    cur = va_loss()
                if cur < best - 1e-5:
                    best, best_step, bad = cur, step, 0
                    best_state = {k: v.clone() for k, v in state.state_dict().items()}
                else:
                    bad += 1
                if bad >= patience or step >= max_steps:
                    break
    state.load_state_dict(best_state)
    return best_step


def run(task):
    rho, n, delta, seed, lr = task
    torch.set_num_threads(1)
    t0 = time.time()
    rng = np.random.default_rng([seed, int(100 * rho), n, int(100 * delta)])
    u, v, t, f, log_pi0 = generate(rho, n, delta, rng)
    past = np.where(t < 0.8 * T_DAYS)[0]
    perm = rng.permutation(past)
    va, tr = np.sort(perm[:len(past) // 10]), np.sort(perm[len(past) // 10:])
    te = np.where(t >= 0.8 * T_DAYS)[0]
    te = np.sort(rng.choice(te, min(N_TEST, len(te)), replace=False))
    U, V = torch.tensor(u), torch.tensor(v)
    hist_dummy = torch.full((max(BATCH, len(va)), 10), N_ITEM, dtype=torch.long)

    # popularity model, ell_pop with uniform negatives. History = every observed event before t, as in training code
    set_seed(seed)
    pop = new_model()
    history = ItemEventHistory({0: list(zip(t.tolist(), v.tolist()))}, N_ITEM, HIST_LEN, "cpu")

    def pop_loss(idx, r):
        cand = torch.cat([V[idx][:, None], torch.tensor(uniform_neg(v[idx], r))], -1)
        td, tm = history.elapsed(cand, torch.tensor(t[idx])[:, None])
        return -torch.log_softmax(torch.log(pop.prior(cand, td, tm) + 1e-9), -1)[:, 0].mean()

    sub = va[:2000] if len(va) <= 2000 else np.sort(rng.choice(va, 2000, replace=False))
    hawkes_step = fit(pop.hawkes_parameters(), lambda i: pop_loss(i, rng), tr,
                      lambda: float(pop_loss(sub, np.random.default_rng(0))), rng, lr, HAWKES_STEPS, HAWKES_PATIENCE, pop)
    log_hat = hawkes_log_pi(pop, v, t, t[past])                 # (past events, items)
    row = np.full(len(t), -1); row[past] = np.arange(len(past))
    log_hat_te = hawkes_log_pi(pop, v, t, t[te])
    freq = np.bincount(v[tr], minlength=N_ITEM) + 1.0
    log_static = np.log(freq / freq.sum())
    log_true_te = log_pi0(t[te])
    hawkes_kl = float((np.exp(log_true_te) * (log_true_te - log_hat_te)).sum(1).mean())
    mean_log_hat = log_hat[row[tr]].mean(0)

    def negatives(kind, idx, r):
        if kind.startswith("uniform"):
            return uniform_neg(v[idx], r)
        q = {"hawkes": lambda: log_hat[row[idx]], "oracle": lambda: log_pi0(t[idx]),
             "static": lambda: np.broadcast_to(log_static, (len(idx), N_ITEM))}[kind]()
        return sample_neg(q, v[idx], r)

    def train(kind):
        set_seed(seed)      # same initialisation for every estimator
        model, r = new_model(), np.random.default_rng([seed, 7])

        def dr_loss(idx, rr, neg=None):
            neg = negatives(kind, idx, rr) if neg is None else neg
            items = np.concatenate([v[idx][:, None], neg], 1)
            s = score_pair(model, torch.tensor(items), hist_dummy[:len(idx)], U[idx])
            if kind == "uniform_offset":
                s = s + torch.tensor(np.log(N_ITEM) + np.take_along_axis(log_hat[row[idx]], items, 1))
            return -(F.logsigmoid(s[:, 0]) + F.logsigmoid(-s[:, 1:]).sum(-1)).mean()

        va_neg = negatives(kind, va, np.random.default_rng([seed, 9]))
        step = fit(model.utility_parameters(), lambda i: dr_loss(i, r), tr, lambda: float(dr_loss(va, None, va_neg)),
                   r, lr, MAX_STEPS, PATIENCE, model)
        model.eval()
        with torch.no_grad():
            return score_all(model, hist_dummy[:1].expand(N_USER, -1), torch.arange(N_USER)).numpy().astype(np.float64), step

    # ---- evaluation ----
    fc = f - f.mean(1, keepdims=True)
    lp_te = log_true_te + f[u[te]]
    lp_te -= lp_te.max(1, keepdims=True)
    p_te = np.exp(lp_te); p_te /= p_te.sum(1, keepdims=True)
    w = np.exp(log_pi0(np.linspace(0, T_DAYS, 200))).mean(0)     # time-averaged true popularity

    def exp_recall(score):      # exact expected Recall@10 of the next item under the true p(v|u,t)
        top = np.argpartition(-score, TOPK, 1)[:, :TOPK]
        return float(np.take_along_axis(p_te, top, 1).sum(1).mean())

    def metrics(name, fhat, final, step):
        d = fhat - fhat.mean(1, keepdims=True) - fc
        dw = (fhat - (fhat * w).sum(1, keepdims=True)) - (f - (f * w).sum(1, keepdims=True))
        top_true, top_hat = np.argsort(-f, 1)[:, :TOPK], np.argsort(-fhat, 1)[:, :TOPK]
        return dict(rho=rho, n_per_user=n, delta=delta, seed=seed, method=name,
                    rmse=np.sqrt((d ** 2).mean()), rmse_popw=np.sqrt((dw ** 2 * w).sum(1).mean()),
                    spearman=np.mean([stats.spearmanr(fhat[i], f[i])[0] for i in range(N_USER)]),
                    recall10_fstar=np.mean([len(np.intersect1d(a, b)) / TOPK for a, b in zip(top_true, top_hat)]),
                    recall10_future=exp_recall(final), best_step=step)

    s_uni, st = train("uniform")
    a = u[te]
    post = s_uni - mean_log_hat
    rows = [metrics("uniform", s_uni, s_uni[a], st),
            metrics("uniform_plus_pop", s_uni, s_uni[a] + log_hat_te, st),
            metrics("uniform_post", post, post[a] + log_hat_te, st)]
    for kind in ["uniform_offset", "static", "hawkes", "oracle"]:
        s, st = train(kind)
        rows.append(metrics(kind, s, s[a] + (log_true_te if kind == "oracle" else log_hat_te), st))
    rows.append(metrics("truth", f, f[a] + log_true_te, 0))
    zero = np.zeros_like(f)
    rows.append(metrics("zero", zero + 1e-12 * rng.normal(size=f.shape), zero[a] + log_hat_te, 0))
    for r_ in rows:
        r_.update(hawkes_kl=hawkes_kl, hawkes_step=hawkes_step, seconds=round(time.time() - t0, 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--seeds", type=str, default="1-30")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--out", type=str, default="results/simulation_recovery")
    a = ap.parse_args()
    lo, hi = (int(x) for x in (a.seeds.split("-") * 2)[:2])
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/rho{a.rho:g}_n{a.n}_delta{a.delta:g}_lr{a.lr:g}.csv"
    rows = []
    with mp.Pool(a.workers) as pool:
        for res in pool.imap_unordered(run, [(a.rho, a.n, a.delta, s, a.lr) for s in range(lo, hi + 1)]):
            rows += res
            print(f"seed {res[0]['seed']} {res[0]['seconds']}s KL={res[0]['hawkes_kl']:.4f} " + " ".join(
                f"{r['method']}={r['rmse']:.3f}/{r['spearman']:.3f}/{r['recall10_future']:.4f}@{r['best_step']}" for r in res), flush=True)
    rows.sort(key=lambda r: r["seed"])
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
