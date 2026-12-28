# Synthetic simulation: is the preference ranking induced by f*(u,t,v) recovered by a plain inner-product MF?
#   Q1 rho in {0,1,2}, n0=400, delta=0 | Q2 n0 in {25,100,400,1600}, rho=1, delta=0 | Q3 delta in {0,1,2}, rho=1, n0=400
# Score of every method:  s(u,v) = h_u.z_v   (dimension 32; no item, user, global or temporal intercept)
# Data generation, popularity model, batches, initial embeddings and optimisation are those of simulation_density_ratio.py, unchanged.
# Methods: uniform; uniform_post = uniform - log mean_{training events} pi_hat(v|t_i); hawkes (ours); oracle (negatives from pi0)
# Metrics
#   spearman, preference_recall10   learned score against F_uv, averaged over the users; no popularity calibration
#   interaction_recall10            only in the Q3 settings: E_(u,t) sum of p0(v|u,t) over the top 10 of the inference score, i.e.
#                                   uniform: s,  uniform_post: s_post + log pi_hat,  hawkes: s + log pi_hat,  oracle: s + log pi0
#   interaction_recall10_max        the same when ranking by p0 itself (largest attainable value)
#
#   python simulation_mf_ranking.py --rho 1 --n0 400 --delta 0 --seeds 1-30 --workers 30
# Finished seeds are skipped on a rerun. Learned scores and the Hawkes parameters are stored next to each csv (.npz).
import simulation_density_ratio as base
from simulation_density_ratio import *

TOP = CONFIG["topk"]


class PlainMF(nn.Module):
    """h_u.z_v with the interface Data.fit expects; the time argument phi is unused"""

    def __init__(self, score, seed):
        super().__init__()
        assert score == "dot"
        g = torch.Generator().manual_seed(1000 * S_INIT + seed)         # same initial embeddings as the earlier model
        self.h, self.z = (nn.Parameter(CONFIG["init_sd"] * torch.randn(m, CONFIG["dim"], generator=g)) for m in (N_USER, N_ITEM))

    @staticmethod
    def basis(t):
        return None

    def pair(self, u, phi, items):
        return (self.h[u][:, None] * self.z[items]).sum(-1)

    def all(self, u, phi):
        return self.h[u] @ self.z.T

    def preference(self):
        with torch.no_grad():
            return (self.h @ self.z.T).double().numpy()


base.MF = PlainMF       # Data.fit builds its model from this name


def topk(s):
    return np.argpartition(-s, TOP, 1)[:, :TOP]


def spearman(s, truth):
    return float(np.mean([stats.spearmanr(s[i], truth[i])[0] for i in range(len(s))]))


def preference_recall(s, truth):
    best = np.zeros(truth.shape, bool); np.put_along_axis(best, topk(truth), True, 1)
    return float(np.take_along_axis(best, topk(s), 1).mean())


def run(rho, n0, delta, seed, path):
    torch.set_num_threads(1)
    t0, d = time.time(), Data(rho, n0, delta, seed)
    a, t_te = d.u[d.te], d.t[d.te]                                      # the same test contexts for every method
    lt, lh = d.log_pi0(t_te), d.pop.log_pi(t_te)
    p_te = np.exp(lt + d.F[a]); p_te /= p_te.sum(1, keepdims=True)
    q3 = rho == 1 and n0 == 400

    def interaction(final):
        return float(np.take_along_axis(p_te, topk(final), 1).sum(1).mean()) if q3 else ""
    cnt = np.bincount(d.u, minlength=N_USER)
    common = dict(interaction_recall10_max=interaction(p_te), hawkes_kl=float((np.exp(lt) * (lt - lh)).sum(1).mean()),
                  hawkes_best_step=d.pop_info["best_step"], hawkes_last_step=d.pop_info["last_step"], hawkes_hit_cap=d.pop_info["hit_cap"],
                  n_events=len(d.t), n_train=len(d.tr), user_events_min=cnt.min(), user_events_q05=np.quantile(cnt, .05), user_events_median=np.median(cnt),
                  user_events_q95=np.quantile(cnt, .95), user_events_max=cnt.max(), user_events_sd=cnt.std(ddof=1), F_sum_abs=float(np.abs(d.F).sum()))
    fits = {k: d.fit(k) for k in ("uniform", "hawkes", "oracle")}
    fits["uniform_post"] = (fits["uniform"][0] - np.log(d.mean_hat), fits["uniform"][1])
    rows = []
    for name, add in (("uniform", 0.0), ("uniform_post", lh), ("hawkes", lh), ("oracle", lt)):
        s, info = fits[name]
        rows.append(dict(rho=rho, n0=n0, delta=delta, seed=seed, method=name, spearman=spearman(s, d.F), preference_recall10=preference_recall(s, d.F),
                         interaction_recall10=interaction(s[a] + add), **{k: info[k] for k in ("best_step", "last_step", "hit_cap", "val_loss")}, **common))
    np.savez_compressed(path.replace(".csv", ".npz"), log_mean_pi_hat=np.log(d.mean_hat),
                        **{f"hawkes_param{i}": p.detach().numpy() for i, p in enumerate(d.pop.net.hawkes_parameters())},
                        **{k: fits[k][0].astype(np.float32) for k in ("uniform", "hawkes", "oracle")})
    for x in rows:
        x["seconds"] = round(time.time() - t0, 1)
    write_csv(path, rows)
    return path, rows[0]["seconds"]


def job(args):
    return run(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--n0", type=int, default=400)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--seeds", type=str, default="1-30")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--out", type=str, default="results/simulation_mf_ranking")
    a = ap.parse_args()
    lo, hi = (int(x) for x in (a.seeds.split("-") * 2)[:2])
    folder = f"{a.out}/raw/rho{a.rho:g}_n{a.n0}_delta{a.delta:g}"
    os.makedirs(folder, exist_ok=True)
    cfg = {k: v for k, v in CONFIG.items() if k not in ("harmonics", "tau")}
    with open(f"{folder}/config.json", "w") as fh:
        json.dump({**cfg, "score": "h_u.z_v, no intercepts", "rho": a.rho, "n0": a.n0, "delta": a.delta, "numpy": np.__version__, "torch": torch.__version__}, fh, indent=1)
    todo = [(a.rho, a.n0, a.delta, s, f"{folder}/seed{s:02d}.csv") for s in range(lo, hi + 1) if not os.path.exists(f"{folder}/seed{s:02d}.csv")]
    print(f"{folder}: {len(todo)} seeds to run", flush=True)
    if todo:
        with mp.Pool(min(a.workers, len(todo)), maxtasksperchild=1) as pool:
            for path, sec in pool.imap_unordered(job, todo):
                print(f"{path} {sec}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
