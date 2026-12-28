# Population-level checks of simulation_density_ratio.py, run before the main experiment. No sampled negatives: every expectation is exact.
#   python simulation_density_ratio_check.py            -> results/simulation_density_ratio/sanity_check.csv
import sys
from simulation_density_ratio import *

GRID = 24
ROWS = []


def population_mf(F_uv, log_pi0, log_q=None, log_o=None, seed=1, score="dot", steps=4000, lr=0.02, delta0=False):
    """MF + c_u(t) fitted to the exact population risk on a time grid over the training period. Contexts are weighted by lambda_u(t)."""
    ts = np.array([0.0]) if delta0 else (np.arange(GRID) + 0.5) * T_TRAIN / GRID
    P = torch.tensor(np.exp(log_pi0(ts))[:, None] * np.exp(F_uv), dtype=torch.float32)            # (T,U,V), sums to Z_u(t)
    Z = P.sum(-1, keepdim=True)
    q = torch.full((len(ts), 1, N_ITEM), 1 / N_ITEM) if log_q is None else torch.tensor(np.exp(log_q(ts)), dtype=torch.float32)[:, None]
    o = 0.0 if log_o is None else torch.tensor(np.log(N_ITEM) + log_o(ts), dtype=torch.float32)[:, None]
    m = MF(score, seed)
    phi = m.basis(ts)
    opt = torch.optim.Adam(m.parameters(), lr=lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def full():
        h, z = m.vectors(None)
        return (h @ z.T + m.b)[None] + (phi @ m.c.T)[:, :, None]
    for _ in range(steps):
        s = full() + o
        loss = -(P * F.logsigmoid(s) + K * Z * q * F.logsigmoid(-s)).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        return m.preference(), full().double().numpy(), ts


def check(item, name, value, limit):
    ROWS.append(dict(item=item, check=name, value=float(value), limit=limit, passed=bool(value < limit)))
    print(f"{'PASS' if value < limit else 'FAIL'}  [{item}] {name}: {value:.3g} (limit {limit:g})", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    ts = np.linspace(0, T_DAYS, 61)
    truths = {s: make_truth(s) for s in range(1, 31)}
    check(1, "max over 30 seeds and items |mean_u exp F - 1|", max(np.abs(np.exp(f).mean(0) - 1).max() for f, _, _ in truths.values()), 1e-10)
    Fuv, base, phase = truths[1]
    settings = [(0, 0), (1, 0), (2, 0), (1, 1), (1, 2)]
    e2 = e3 = 0
    for f, b, p in truths.values():
        for rho, delta in settings:
            lp = make_log_pi0(b, p, rho, delta)(ts); pi = np.exp(lp)
            lam_v = pi * np.exp(f).sum(0)                                           # sum_u lambda_uv(t), up to n0/T
            e2 = max(e2, np.abs(lam_v / lam_v.sum(1, keepdims=True) / pi - 1).max())
            for i in (0, 20, 47):
                p0 = pi[i] * np.exp(f); p0 /= p0.sum(1, keepdims=True)
                e3 = max(e3, rmse(np.log(p0) - lp[i], f))                           # f* from its definition log p0/pi0
    check(2, "max |lambda_v(t)/lambda(t) / pi0 - 1|, 30 seeds x 5 settings", e2, 1e-10)
    check(3, "max centred RMSE between f*(u,t,v) and F, 30 seeds x 5 settings", e3, 1e-10)
    lp = make_log_pi0(base, phase, 1, 2)
    u, v, t = make_events(1, 400, Fuv, lp)
    z, zu = [], []
    for a in range(0, 30, 3):
        k = (t >= a) & (t < a + 3); e = np.exp(lp(t[k])).sum(0); z.append((np.bincount(v[k], minlength=N_ITEM) - e) / np.sqrt(e))
    e = 400 / 600 * np.exp(lp((np.arange(600) + .5) * T_DAYS / 600)).sum(0) * np.exp(Fuv); o = np.zeros_like(e); np.add.at(o, (u, v), 1)
    check(2, "generated events, |mean squared standardised item count - 1| in 3-day windows", abs((np.concatenate(z) ** 2).mean() - 1), 0.1)
    check(2, "generated events, |mean squared standardised (user,item) count - 1|", abs(((o - e) ** 2 / e).mean() - 1), 0.05)
    diff = 0
    for rho, n0, delta in ((0, 400, 0), (1, 25, 0), (1, 1600, 0), (1, 400, 2)):
        torch.manual_seed(0); diff = max(diff, np.abs(make_truth(1)[0] - Fuv).max())
    check(4, "max |F - F| of the same seed across settings (the preference stream takes only the seed)", diff, 1e-300)
    c = np.bincount(draw(make_log_pi0(base, phase, 2, 0)(np.zeros(200000)), np.random.default_rng(0).random((200000, 1)))[:, 0], minlength=N_ITEM)
    e = 2e5 * np.exp(make_log_pi0(base, phase, 2, 0)(np.zeros(1)))[0]
    check("neg", "chi2/dof of draws from q", ((c - e) ** 2 / e).sum() / (N_ITEM - 1), 1.35)
    for rho, delta in settings:
        l0, st = make_log_pi0(base, phase, rho, delta), delta == 0
        s1, full1, tg = population_mf(Fuv, l0, log_q=l0, delta0=st); s2, _, _ = population_mf(Fuv, l0, log_o=l0, delta0=st)
        lab = f"rho={rho} delta={delta}"
        check(5, f"{lab} oracle vs oracle_offset, population fits", rmse(s1, s2), 0.01)
        check(6, f"{lab} oracle vs F", rmse(s1, Fuv), 0.01); check(6, f"{lab} oracle_offset vs F", rmse(s2, Fuv), 0.01)
        target = Fuv - np.log((np.exp(l0(tg))[:, None] * np.exp(Fuv)).sum(-1, keepdims=True)) - np.log(K)
        check(6, f"{lab} oracle, uncentred s(u,t,v) vs f* - log M", np.sqrt(((full1 - target) ** 2).mean()), 0.02)
        if st:
            s3, _, _ = population_mf(Fuv, l0, delta0=True)
            check(7, f"{lab} uniform vs F + log pi0", rmse(s3, Fuv + l0(np.zeros(1))[0]), 0.01)
            print(f"      {lab} uniform vs F: {rmse(s3, Fuv):.4f}; sd of log pi0: {l0(np.zeros(1))[0].std():.4f}")
            s4, _, _ = population_mf(Fuv, l0, log_q=l0, delta0=True, score="cos")
            print(f"      {lab} cosine/tau score, oracle vs F (information only): {rmse(s4, Fuv):.4f}", flush=True)
    os.makedirs("results/simulation_density_ratio", exist_ok=True)
    write_csv("results/simulation_density_ratio/sanity_check.csv", ROWS)
    print("ALL PASS" if all(r["passed"] for r in ROWS) else "SOME CHECKS FAILED")
