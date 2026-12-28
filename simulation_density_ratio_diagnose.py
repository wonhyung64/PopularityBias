# Where does the estimation error come from? One factor is changed at a time (simulation_density_ratio.py --mode diagnose).
# This is a diagnosis only; the settings of the main experiment are not changed by it.
#   population  MF + c_u(t) fitted to the exact population risk with the popularity the method uses
#                                                          rmse     = popularity estimation (+ model approximation) error
#   exact_neg   observed positives, exact expectation over the negatives        - population = finite sample of positives (+ optimisation)
#   sampled     the estimator of the main experiment                            - exact_neg  = negative sampling noise
#   init1       another initialisation                                          - sampled    = optimisation
#   lr0.001     learning rate 0.001 instead of 0.01                             - sampled    = optimisation
# dist is the centred RMSE to the fit named in dist_to; the distances do not add up to the total RMSE.
from simulation_density_ratio import *
from simulation_density_ratio_check import population_mf


def diagnose(rho, n0, delta, seed, score):
    t0, rows = time.time(), []
    d = Data(rho, n0, delta, seed)

    def add(kind, stage, s, to=None, other=None, info=None):
        rows.append(dict(rho=rho, n0=n0, delta=delta, score=score, seed=seed, method=kind, stage=stage, rmse=rmse(s, d.F), dist_to=to or "",
                         dist="" if to is None else rmse(s, other), **{k: (info or {}).get(k, "") for k in ("best_step", "last_step", "hit_cap", "val_loss")}))
        return s
    for kind in KINDS:
        q, o = d.design(kind)
        pop = add(kind, "population", population_mf(d.F, d.log_pi0, q, o, seed=seed, score=score, steps=1500)[0])
        s, i = d.fit(kind, score, exact=True); ex = add(kind, "exact_neg", s, "population", pop, i)
        s, i = d.fit(kind, score); main = add(kind, "sampled", s, "exact_neg", ex, i)
        s, i = d.fit(kind, score, init=1000 + seed); add(kind, "init1", s, "sampled", main, i)
        s, i = d.fit(kind, score, lr=0.001); add(kind, "lr0.001", s, "sampled", main, i)
    for r in rows:
        r["seconds"] = round(time.time() - t0, 1)
    return rows
