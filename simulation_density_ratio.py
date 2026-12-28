# Synthetic simulation for the density-ratio theory: do logistic contrastive estimators recover f*(u,t,v)?
#   Q1 preference recovery   rho   in {0,1,2}            n0 = 400, delta = 0
#   Q2 estimation accuracy   n0    in {25,100,400,1600}  rho = 1,  delta = 0   (also with the cosine/tau score)
#   Q3 temporal popularity   delta in {0,1,2}            rho = 1,  n0 = 400
#
# DGP (800 users, 200 items, T = 30 days)
#   g_uv = 3 z_u.w_v,  z_u, w_v ~ N(0, I_16/16);   F_uv = g_uv - log mean_u' exp(g_u'v),  so mean_u exp(F_uv) = 1 for every v
#   pi0(v|t) = softmax_v rho * a_v(t),   a_v(t) = -0.8 log r_v + delta sin(2 pi t/T + phi_v)
#   lambda_uv(t) = n0/T pi0(v|t) exp(F_uv)   =>   lambda_v(t)/lambda(t) = pi0(v|t) exactly
#   sampled as N ~ Poisson(U n0), t ~ U(0,T), v ~ pi0(.|t), u ~ exp(F_uv)/U
#   f*(u,t,v) = F_uv - log sum_v' pi0(v'|t) exp(F_uv'),  equal to F_uv after centring over the items
#
# Score, the same for every estimator:  s(u,t,v) = h_u.z_v + b_v + c_u(t),  c_u(t) = constant + 4 sine/cosine harmonics of period T
# (--score cos replaces h_u.z_v by cos(h_u, z_v)/tau). The evaluated preference is s without c_u(t).
#
# Estimators: K independent negatives from q, which may equal the positive.
#   uniform         q = 1/N
#   uniform_offset  q = 1/N, logit s + log(N pi_hat(v|t))
#   uniform_post    the uniform model minus log mean_{training events} pi_hat(v|t_i)      (heuristic when delta > 0)
#   hawkes          q = pi_hat(v|t)   (ours)
#   oracle          q = pi0(v|t)
#   oracle_offset   q = 1/N, logit s + log(N pi0(v|t))
#   zero, truth     references
# pi_hat is a Hawkes model fitted first with ell_pop, then frozen and shared.
#
#   python simulation_density_ratio.py --rho 1 --n0 400 --delta 0 --seeds 1-30 --workers 30
# Every finished seed is stored in its own file and skipped on a rerun.
import os
import csv
import json
import time
import argparse
import multiprocessing as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

from module.model import MODEL_REGISTRY
from module.debias import build_debias_model

CONFIG = dict(n_user=800, n_item=200, d_true=16, t_days=30.0, preference_scale=3.0, zipf=0.8, train_fraction=0.8, valid_fraction=0.1,
              dim=32, init_sd=0.05, harmonics=4, tau=0.1, negatives=7, lr=0.01, batch=512, optimizer="Adam", max_steps=20000,
              eval_every=250, patience=8, hawkes_max_steps=20000, hawkes_patience=8, hawkes_bin_days=0.05, hawkes_valid_events=5000,
              topk=10, test_contexts=4000, seeds="1-30")
N_USER, N_ITEM, T_DAYS = CONFIG["n_user"], CONFIG["n_item"], CONFIG["t_days"]
T_TRAIN, K, TAU, BIN = CONFIG["train_fraction"] * T_DAYS, CONFIG["negatives"], CONFIG["tau"], CONFIG["hawkes_bin_days"]
KINDS = ("uniform", "uniform_offset", "hawkes", "oracle", "oracle_offset")
# separate random streams; none depends on rho, n0 or delta
S_PREF, S_POP, S_EVENT, S_SPLIT, S_TEST, S_HAWKES, S_TRAIN, S_VAL, S_INIT = range(1, 10)


# ---- data ----
def make_truth(seed):
    r = np.random.default_rng([seed, S_PREF])
    d = CONFIG["d_true"]
    g = CONFIG["preference_scale"] * (r.normal(size=(N_USER, d)) @ r.normal(size=(N_ITEM, d)).T) / d
    F_uv = g - np.log(np.exp(g).mean(0))
    r = np.random.default_rng([seed, S_POP])
    return F_uv, -CONFIG["zipf"] * np.log(r.permutation(N_ITEM) + 1), r.uniform(0, 2 * np.pi, N_ITEM)


def make_log_pi0(base, phase, rho, delta):
    def log_pi0(t):             # (E,) -> (E, N)
        x = rho * (base + delta * np.sin(2 * np.pi * np.asarray(t)[:, None] / T_DAYS + phase))
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    return log_pi0


def draw(log_q, x):
    """inverse-CDF draws from every row of exp(log_q); x ~ U(0,1) has shape (rows, draws)"""
    cdf = np.cumsum(np.exp(log_q, dtype=np.float64), 1)
    x = x * cdf[:, -1:]
    out = np.empty(x.shape, dtype=np.int64)
    for j in range(x.shape[1]):
        out[:, j] = (cdf <= x[:, j:j + 1]).sum(1)
    return np.minimum(out, log_q.shape[1] - 1)


def make_events(seed, n0, F_uv, log_pi0):
    r = np.random.default_rng([seed, S_EVENT])
    t = np.sort(r.uniform(0, T_DAYS, r.poisson(N_USER * n0)))
    v = np.concatenate([draw(log_pi0(c), r.random((len(c), 1)))[:, 0] for c in np.array_split(t, len(t) // 20000 + 1)])
    cdf = np.cumsum(np.exp(F_uv), 0)
    x, u = r.random(len(t)), np.empty(len(t), dtype=np.int64)
    for i in range(N_ITEM):
        k = v == i
        u[k] = np.minimum(np.searchsorted(cdf[:, i], x[k] * cdf[-1, i], side="right"), N_USER - 1)
    return u, v, t


# ---- popularity model ----
class Popularity:
    """pi_hat(v|t) prop. to mu_v + alpha_v sum_{t_j<t} exp(-beta (t-t_j)). Fitting and inference use the same history: all
    events in the complete bins before t, placed at the bin centres; nothing is truncated and nothing at or after t is used"""

    def __init__(self, v, t):
        nb = int(round(T_DAYS / BIN))
        c = np.zeros((nb, N_ITEM), dtype=np.float32)
        np.add.at(c, (np.minimum((t / BIN).astype(int), nb - 1), v), 1.0)
        self.count, self.mid = torch.tensor(c), torch.tensor((np.arange(nb) + 0.5) * BIN, dtype=torch.float32)
        self.net = build_debias_model(MODEL_REGISTRY["mf"])(num_users=1, num_items=N_ITEM, embedding_k=CONFIG["dim"], device="cpu",
                                                            tau=TAU, depth=1, max_seq_len=10, n_heads=1, dropout=0.0)

    def log_lambda(self, t):
        mu, alpha, beta = self.net.prior_parameters_from_embeddings()
        dt = torch.as_tensor(np.asarray(t), dtype=torch.float32)[:, None] - self.mid
        return torch.log(mu + alpha * ((torch.exp(-beta * dt.clamp(min=0)) * (dt >= BIN / 2)) @ self.count) + 1e-12)

    def log_pi(self, t):
        with torch.no_grad():
            return torch.log_softmax(self.log_lambda(t).double(), 1).numpy()

    def fit(self, seed, v, t, tr, va):
        def loss(idx, r):       # ell_pop: the positive against K uniformly drawn other items
            neg = r.integers(0, N_ITEM - 1, size=(len(idx), K))
            items = torch.tensor(np.concatenate([v[idx][:, None], neg + (neg >= v[idx][:, None])], 1))
            return -torch.log_softmax(self.log_lambda(t[idx]).gather(1, items), 1)[:, 0].mean()
        r, m = np.random.default_rng([seed, S_HAWKES]), CONFIG["hawkes_valid_events"]
        sub = va if len(va) <= m else np.sort(r.choice(va, m, replace=False))
        return optimise(self.net.hawkes_parameters(), lambda i: loss(i, r), lambda: float(loss(sub, np.random.default_rng([seed, S_HAWKES, 1]))),
                        tr, r, max_steps=CONFIG["hawkes_max_steps"], patience=CONFIG["hawkes_patience"])


# ---- recommender ----
class MF(nn.Module):
    def __init__(self, score, seed):
        super().__init__()
        g = torch.Generator().manual_seed(1000 * S_INIT + seed)
        self.score = score
        self.h, self.z = (nn.Parameter(CONFIG["init_sd"] * torch.randn(m, CONFIG["dim"], generator=g)) for m in (N_USER, N_ITEM))
        self.b, self.c = nn.Parameter(torch.zeros(N_ITEM)), nn.Parameter(torch.zeros(N_USER, 2 * CONFIG["harmonics"] + 1))

    @staticmethod
    def basis(t):
        x = 2 * np.pi * np.asarray(t)[:, None] * np.arange(1, CONFIG["harmonics"] + 1) / T_DAYS
        return torch.tensor(np.concatenate([np.ones((len(x), 1)), np.sin(x), np.cos(x)], 1), dtype=torch.float32)

    def vectors(self, u):
        h = self.h if u is None else self.h[u]
        return (h, self.z) if self.score == "dot" else (F.normalize(h, dim=-1) / TAU, F.normalize(self.z, dim=-1))

    def pair(self, u, phi, items):              # s(u,t,v) for the listed items
        h, z = self.vectors(u)
        return (h[:, None] * z[items]).sum(-1) + self.b[items] + (self.c[u] * phi).sum(-1, keepdim=True)

    def all(self, u, phi):                      # s(u,t,v) for all items
        h, z = self.vectors(u)
        return h @ z.T + self.b + (self.c[u] * phi).sum(-1, keepdim=True)

    def preference(self):                       # item-dependent part, users x items
        with torch.no_grad():
            h, z = self.vectors(None)
            return (h @ z.T + self.b).double().numpy()


def optimise(params, loss_fn, va_loss, tr, rng, max_steps, patience, lr=None, eval_every=None):
    """Adam with early stopping on the validation loss; keeps the parameters of the best check"""
    params = list(params)
    opt = torch.optim.Adam(params, lr=lr or CONFIG["lr"])
    eval_every = eval_every or CONFIG["eval_every"]
    best, best_p, best_step, step, bad = np.inf, None, 0, 0, 0
    while step < max_steps and bad < patience:
        order = rng.permutation(tr)
        for s in range(0, len(order), CONFIG["batch"]):
            opt.zero_grad(); loss_fn(order[s:s + CONFIG["batch"]]).backward(); opt.step()
            step += 1
            if step % eval_every == 0:
                with torch.no_grad():
                    cur = va_loss()
                if cur < best - 1e-5:
                    best, best_p, best_step, bad = cur, [p.detach().clone() for p in params], step, 0
                else:
                    bad += 1
                if bad >= patience or step >= max_steps:
                    break
    with torch.no_grad():
        for p, q in zip(params, best_p):
            p.copy_(q)
    return dict(best_step=best_step, last_step=step, hit_cap=int(bad < patience), val_loss=best)


class Data:
    """one (setting, seed): truth, events, split and the frozen popularity estimate shared by all estimators"""

    def __init__(self, rho, n0, delta, seed):
        self.seed = seed
        self.F, base, phase = make_truth(seed)
        self.log_pi0 = make_log_pi0(base, phase, rho, delta)
        self.u, self.v, self.t = make_events(seed, n0, self.F, self.log_pi0)
        past = np.where(self.t < T_TRAIN)[0]
        perm, nv = np.random.default_rng([seed, S_SPLIT]).permutation(past), int(len(past) * CONFIG["valid_fraction"])
        self.va, self.tr = np.sort(perm[:nv]), np.sort(perm[nv:])
        te = np.where(self.t >= T_TRAIN)[0]
        self.te = np.sort(np.random.default_rng([seed, S_TEST]).choice(te, min(CONFIG["test_contexts"], len(te)), replace=False))
        torch.manual_seed(seed)
        self.pop = Popularity(self.v, self.t)
        self.pop_info = self.pop.fit(seed, self.v, self.t, self.tr, self.va)
        self.mean_hat = sum(np.exp(self.pop.log_pi(self.t[c])).sum(0) for c in np.array_split(self.tr, len(self.tr) // 5000 + 1)) / len(self.tr)

    def design(self, kind):     # (log q of the negatives, log popularity of the offset); None = uniform / no offset
        return {"uniform": (None, None), "uniform_offset": (None, self.pop.log_pi), "hawkes": (self.pop.log_pi, None),
                "oracle": (self.log_pi0, None), "oracle_offset": (None, self.log_pi0)}[kind]

    def fit(self, kind, score="dot", exact=False, init=None, **opt):
        """exact=True replaces the K drawn negatives by their expectation, K sum_v q(v|t) log sigma(-logit_v)"""
        log_q, log_o = self.design(kind)
        u, v, t = torch.tensor(self.u), self.v, self.t
        model, r = MF(score, self.seed if init is None else init), np.random.default_rng([self.seed, S_TRAIN])
        opt = {**dict(max_steps=CONFIG["max_steps"], patience=CONFIG["patience"]), **opt}

        def make(idx, x):       # the same batches and the same uniforms x for every estimator
            neg = np.minimum((x * N_ITEM).astype(np.int64), N_ITEM - 1) if log_q is None else draw(log_q(t[idx]), x)
            items = np.concatenate([v[idx][:, None], neg], 1)
            off = 0.0 if log_o is None else torch.tensor(np.log(N_ITEM) + np.take_along_axis(log_o(t[idx]), items, 1), dtype=torch.float32)
            return torch.tensor(items), off, model.basis(t[idx])

        def loss(idx, items, off, phi):
            s = model.pair(u[idx], phi, items) + off
            return -(F.logsigmoid(s[:, 0]) + F.logsigmoid(-s[:, 1:]).sum(-1)).mean()

        def exact_loss(idx):
            s = model.all(u[idx], model.basis(t[idx]))
            if log_o is not None:
                s = s + torch.tensor(np.log(N_ITEM) + log_o(t[idx]), dtype=torch.float32)
            q = torch.full_like(s, 1 / N_ITEM) if log_q is None else torch.tensor(np.exp(log_q(t[idx])), dtype=torch.float32)
            return -(F.logsigmoid(s.gather(1, torch.tensor(v[idx])[:, None])[:, 0]) + K * (q * F.logsigmoid(-s)).sum(-1)).mean()

        if exact:
            sub = np.array_split(self.va, len(self.va) // 5000 + 1)
            info = optimise(model.parameters(), exact_loss, lambda: float(sum(exact_loss(c) * len(c) for c in sub) / len(self.va)), self.tr, r, **opt)
        else:
            chunks = [(c, *make(c, np.random.default_rng([self.seed, S_VAL, i]).random((len(c), K))))
                      for i, c in enumerate(np.array_split(self.va, len(self.va) // 20000 + 1))]
            info = optimise(model.parameters(), lambda i: loss(i, *make(i, r.random((len(i), K)))),
                            lambda: float(sum(loss(*c) * len(c[0]) for c in chunks) / len(self.va)), self.tr, r, **opt)
        return model.preference(), info


# ---- evaluation ----
def rmse(a, b):
    d = a - b
    return float(np.sqrt(((d - d.mean(1, keepdims=True)) ** 2).mean()))


def run(rho, n0, delta, seed, score):
    t0 = time.time()
    d = Data(rho, n0, delta, seed)
    Fuv, a, t_te = d.F, d.u[d.te], d.t[d.te]
    lt, lh = d.log_pi0(t_te), d.pop.log_pi(t_te)
    p_te = np.exp(lt + Fuv[a]); p_te /= p_te.sum(1, keepdims=True)
    w = np.exp(d.log_pi0((np.arange(600) + 0.5) * T_DAYS / 600)).mean(0)        # time-averaged true popularity
    cnt, ctr = np.bincount(d.u, minlength=N_USER), np.bincount(d.u[d.tr], minlength=N_USER)
    common = dict(sd_F=float((Fuv - Fuv.mean(1, keepdims=True)).std()), hawkes_kl=float((np.exp(lt) * (lt - lh)).sum(1).mean()),
                  hawkes_best_step=d.pop_info["best_step"], hawkes_hit_cap=d.pop_info["hit_cap"], n_events=len(d.t), n_train=len(d.tr),
                  user_events_min=cnt.min(), user_events_q05=np.quantile(cnt, .05), user_events_median=np.median(cnt),
                  user_events_q95=np.quantile(cnt, .95), user_events_max=cnt.max(), user_events_sd=cnt.std(ddof=1), users_without_train=int((ctr == 0).sum()))

    def row(name, s, pop, info):
        e = s - Fuv
        e = e - (e * w).sum(1, keepdims=True)
        final = s[a] if pop is None else s[a] + pop
        top = np.argpartition(-final, CONFIG["topk"], 1)[:, :CONFIG["topk"]]
        return dict(rho=rho, n0=n0, delta=delta, score=score, seed=seed, method=name, rmse=rmse(s, Fuv),
                    rmse_popw=float(np.sqrt((e ** 2 * w).sum(1).mean())),
                    spearman=np.nan if name == "zero" else float(np.mean([stats.spearmanr(s[i], Fuv[i])[0] for i in range(N_USER)])),
                    recall10=float(np.take_along_axis(p_te, top, 1).sum(1).mean()),
                    **{k: info.get(k, "") for k in ("best_step", "last_step", "hit_cap", "val_loss")}, **common)
    rows = []
    for kind in KINDS:
        s, info = d.fit(kind, score)
        rows.append(row(kind, s, None if kind == "uniform" else lt if kind.startswith("oracle") else lh, info))
        if kind == "uniform":
            rows.append(row("uniform_post", s - np.log(d.mean_hat), lh, info))
    rows += [row("zero", np.zeros_like(Fuv), lh, {}), row("truth", Fuv, lt, {})]
    for x in rows:
        x["seconds"] = round(time.time() - t0, 1)
    return rows


def write_csv(path, rows):
    with open(path + ".tmp", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    os.replace(path + ".tmp", path)


def job(task):
    mode, args, path = task
    torch.set_num_threads(1)
    if mode == "main":
        rows = run(*args)
    else:
        from simulation_density_ratio_diagnose import diagnose
        rows = diagnose(*args)
    write_csv(path, rows)
    return path, rows[0]["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--n0", type=int, default=400)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--score", choices=["dot", "cos"], default="dot")
    ap.add_argument("--mode", choices=["main", "diagnose"], default="main")
    ap.add_argument("--seeds", type=str, default=CONFIG["seeds"])
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--out", type=str, default="results/simulation_density_ratio")
    a = ap.parse_args()
    lo, hi = (int(x) for x in (a.seeds.split("-") * 2)[:2])
    folder = f"{a.out}/{'raw' if a.mode == 'main' else 'diagnose'}/{a.score}_rho{a.rho:g}_n{a.n0}_delta{a.delta:g}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{a.out}/config.json", "w") as fh:
        json.dump({**CONFIG, "numpy": np.__version__, "torch": torch.__version__}, fh, indent=1)
    tasks = [(a.mode, (a.rho, a.n0, a.delta, s, a.score), f"{folder}/seed{s:02d}.csv") for s in range(lo, hi + 1)]
    todo = [x for x in tasks if not os.path.exists(x[2])]
    print(f"{folder}: {len(tasks) - len(todo)} seeds already done, {len(todo)} to run", flush=True)
    if todo:
        with mp.Pool(min(a.workers, len(todo)), maxtasksperchild=1) as pool:
            for path, sec in pool.imap_unordered(job, todo):
                print(f"{path} {sec}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
