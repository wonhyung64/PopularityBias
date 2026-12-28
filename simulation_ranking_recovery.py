# Synthetic simulation for preference-ranking recovery: is the ranking induced by f*(u,t,v) recovered?
# Data generation, popularity model, score s = h_u.z_v + b_v + c_u(t) and training are those of simulation_density_ratio.py.
#   Q1 rho in {0,1,2}, n0=400, delta=0 | Q2 n0 in {25,100,400,1600}, rho=1, delta=0 | Q3 delta in {0,1,2}, rho=1, n0=400
# Methods: uniform, uniform_post (uniform minus log mean training popularity), hawkes (ours), oracle (negatives from the true popularity)
# Metrics
#   spearman, pref_recall10   learned preference against F_uv, per user; no popularity is added at ranking time
#   int_recall10              E_(u,t) sum of p0(v|u,t) over the top 10 of the final ranking score at the test contexts:
#                             uniform = raw score, uniform_post and hawkes = preference + log pi_hat, oracle = preference + log pi0
#   int_recall10_max          the same for the true p0, i.e. the largest attainable value
#
#   python simulation_ranking_recovery.py --rho 1 --n0 400 --delta 0 --seeds 1-30 --workers 30
# Finished seeds are skipped on a rerun. Learned preferences are stored next to them (.npz), so another metric needs no refit.
from simulation_density_ratio import *

TOP = CONFIG["topk"]


def topk(s):
    return np.argpartition(-s, TOP, 1)[:, :TOP]


def run(rho, n0, delta, seed, score, path):
    t0 = time.time()
    d = Data(rho, n0, delta, seed)
    a, t_te = d.u[d.te], d.t[d.te]
    lt, lh = d.log_pi0(t_te), d.pop.log_pi(t_te)
    p_te = np.exp(lt + d.F[a]); p_te /= p_te.sum(1, keepdims=True)
    best = np.zeros(d.F.shape, bool); np.put_along_axis(best, topk(d.F), True, 1)
    cnt = np.bincount(d.u, minlength=N_USER)
    common = dict(int_recall10_max=float(np.take_along_axis(p_te, topk(p_te), 1).sum(1).mean()), hawkes_kl=float((np.exp(lt) * (lt - lh)).sum(1).mean()),
                  hawkes_best_step=d.pop_info["best_step"], hawkes_hit_cap=d.pop_info["hit_cap"], n_events=len(d.t), n_train=len(d.tr),
                  user_events_min=cnt.min(), user_events_q05=np.quantile(cnt, .05), user_events_median=np.median(cnt),
                  user_events_q95=np.quantile(cnt, .95), user_events_max=cnt.max(), user_events_sd=cnt.std(ddof=1), F_sum_abs=float(np.abs(d.F).sum()))
    fits = {k: d.fit(k, score) for k in ("uniform", "hawkes", "oracle")}
    fits["uniform_post"] = (fits["uniform"][0] - np.log(d.mean_hat), fits["uniform"][1])
    rows = []
    for name, add in (("uniform", 0.0), ("uniform_post", lh), ("hawkes", lh), ("oracle", lt)):
        s, info = fits[name]
        rows.append(dict(rho=rho, n0=n0, delta=delta, score=score, seed=seed, method=name,
                         spearman=float(np.mean([stats.spearmanr(s[i], d.F[i])[0] for i in range(N_USER)])),
                         pref_recall10=float(np.take_along_axis(best, topk(s), 1).mean()),
                         int_recall10=float(np.take_along_axis(p_te, topk(s[a] + add), 1).sum(1).mean()),
                         **{k: info[k] for k in ("best_step", "last_step", "hit_cap", "val_loss")}, **common))
    np.savez_compressed(path.replace(".csv", ".npz"), log_mean_pi_hat=np.log(d.mean_hat), **{k: fits[k][0].astype(np.float32) for k in ("uniform", "hawkes", "oracle")})
    for x in rows:
        x["seconds"] = round(time.time() - t0, 1)
    write_csv(path, rows)
    return path, rows[0]["seconds"]


def job(args):
    torch.set_num_threads(1)
    return run(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--n0", type=int, default=400)
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--score", choices=["dot", "cos"], default="dot")
    ap.add_argument("--seeds", type=str, default="1-30")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--out", type=str, default="results/simulation_ranking_recovery")
    a = ap.parse_args()
    lo, hi = (int(x) for x in (a.seeds.split("-") * 2)[:2])
    folder = f"{a.out}/raw/{a.score}_rho{a.rho:g}_n{a.n0}_delta{a.delta:g}"
    os.makedirs(folder, exist_ok=True)
    with open(f"{a.out}/config.json", "w") as fh:
        json.dump({**CONFIG, "numpy": np.__version__, "torch": torch.__version__}, fh, indent=1)
    todo = [(a.rho, a.n0, a.delta, s, a.score, f"{folder}/seed{s:02d}.csv") for s in range(lo, hi + 1) if not os.path.exists(f"{folder}/seed{s:02d}.csv")]
    print(f"{folder}: {len(todo)} seeds to run", flush=True)
    if todo:
        with mp.Pool(min(a.workers, len(todo)), maxtasksperchild=1) as pool:
            for path, sec in pool.imap_unordered(job, todo):
                print(f"{path} {sec}s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
