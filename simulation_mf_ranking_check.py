# Population-level checks for the inner-product MF, run before the main experiment (exact expectations over all items).
#   python simulation_mf_ranking_check.py            -> results/simulation_mf_ranking/sanity_check.csv
# Checks 1-4 concern the data generation, 5-7 the population minimisers in the static settings (delta = 0). For delta > 0 a time-invariant
# score need not equal the minimiser at every time, so those rows are recorded without a pass criterion.
import sys
from simulation_mf_ranking import *

GRID, ROWS = 24, []


def population_mf(F_uv, log_pi0, static, log_q=None, log_o=None, steps=4000, lr=0.02):
    """MF fitted to the exact population risk over the training period; contexts are weighted by lambda_u(t)"""
    ts = np.array([0.0]) if static else (np.arange(GRID) + 0.5) * T_TRAIN / GRID
    P = torch.tensor(np.exp(log_pi0(ts))[:, None] * np.exp(F_uv), dtype=torch.float32)            # (T,U,V), sums to Z_u(t)
    Z = P.sum(-1, keepdim=True)
    q = torch.full((len(ts), 1, N_ITEM), 1 / N_ITEM) if log_q is None else torch.tensor(np.exp(log_q(ts)), dtype=torch.float32)[:, None]
    o = 0.0 if log_o is None else torch.tensor(np.log(N_ITEM) + log_o(ts), dtype=torch.float32)[:, None]
    m = PlainMF("dot", 1)
    opt = torch.optim.Adam(m.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        s = (m.h @ m.z.T)[None] + o
        loss = -(P * F.logsigmoid(s) + K * Z * q * F.logsigmoid(-s)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return m.preference()


def check(item, name, value, limit=None):
    ok = "" if limit is None else bool(value < limit)
    ROWS.append(dict(item=item, check=name, value=float(value), limit="" if limit is None else limit, passed=ok))
    print(f"{'INFO' if limit is None else 'PASS' if ok else 'FAIL'}  [{item}] {name}: {value:.4g}" + ("" if limit is None else f" (limit {limit:g})"), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    settings = [(0, 0), (1, 0), (2, 0), (1, 1), (1, 2)]
    ts = np.linspace(0, T_DAYS, 61)
    truths = {s: make_truth(s) for s in range(1, 31)}
    check(1, "max |mean_u exp F - 1|, 30 seeds", max(np.abs(np.exp(f).mean(0) - 1).max() for f, _, _ in truths.values()), 1e-10)
    e2 = e3 = 0
    for f, b, p in truths.values():
        for rho, delta in settings:
            lp = make_log_pi0(b, p, rho, delta)(ts); pi = np.exp(lp)
            lam = pi * np.exp(f).sum(0)
            e2 = max(e2, np.abs(lam / lam.sum(1, keepdims=True) / pi - 1).max())
            for i in (0, 20, 47):
                p0 = pi[i] * np.exp(f); p0 /= p0.sum(1, keepdims=True)
                e3 = max(e3, rmse(np.log(p0) - lp[i], f))
    check(2, "max |lambda_v(t)/lambda(t) / pi0 - 1|, 30 seeds x 5 settings", e2, 1e-10)
    check(3, "max centred RMSE between f*(u,t,v) and F, 30 seeds x 5 settings", e3, 1e-10)
    Fuv, b, p = truths[1]
    lp = make_log_pi0(b, p, 1, 2)
    u, v, t = make_events(1, 400, Fuv, lp)
    z = []
    for a in range(0, 30, 3):
        k = (t >= a) & (t < a + 3); e = np.exp(lp(t[k])).sum(0); z.append((np.bincount(v[k], minlength=N_ITEM) - e) / np.sqrt(e))
    check(2, "generated events: |mean squared standardised item count - 1|, 3-day windows", abs((np.concatenate(z) ** 2).mean() - 1), 0.1)
    e = 400 / 600 * np.exp(lp((np.arange(600) + .5) * T_DAYS / 600)).sum(0) * np.exp(Fuv); o = np.zeros_like(e); np.add.at(o, (u, v), 1)
    check(2, "generated events: |mean squared standardised (user,item) count - 1|", abs(((o - e) ** 2 / e).mean() - 1), 0.05)
    ref, diff = {}, 0
    for rho, n0, delta in ((0, 400, 0), (1, 25, 0), (1, 400, 2)):       # the truth held by Data itself, after drawing the events and fitting pi_hat
        for seed in (1, 2):
            order = np.argsort(Data(rho, n0, delta, seed).F, 1)
            diff += (order != ref.setdefault(seed, order)).sum()
    check(4, "rank positions that differ between settings for the same seed (seeds 1-2, 3 settings)", diff, 1)
    for rho, delta in settings:
        l0, st, lab = make_log_pi0(b, p, rho, delta), delta == 0, f"rho={rho} delta={delta}"
        s = {"oracle": population_mf(Fuv, l0, st, log_q=l0), "uniform": population_mf(Fuv, l0, st)}
        if st:
            off, pi = population_mf(Fuv, l0, True, log_o=l0), l0(np.zeros(1))[0]
            check(5, f"{lab}: oracle vs oracle with offset, centred RMSE", rmse(s["oracle"], off), 0.02)
            check(6, f"{lab}: oracle vs F, centred RMSE", rmse(s["oracle"], Fuv), 0.02)
            check(6, f"{lab}: 1 - Spearman(oracle, F)", 1 - spearman(s["oracle"], Fuv), 0.001)
            check(7, f"{lab}: uniform vs F + log pi0, centred RMSE", rmse(s["uniform"], Fuv + pi), 0.02)
        for k, x in s.items():
            check("info", f"{lab}: {k} population fit, Spearman with F", spearman(x, Fuv))
            check("info", f"{lab}: {k} population fit, preference recall@10", preference_recall(x, Fuv))
    os.makedirs("results/simulation_mf_ranking", exist_ok=True)
    write_csv("results/simulation_mf_ranking/sanity_check.csv", ROWS)
    print("ALL PASS" if all(r["passed"] in ("", True) for r in ROWS) else "SOME CHECKS FAILED")
