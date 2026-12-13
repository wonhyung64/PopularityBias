#%%
# Diagnostic for user-level popularity sensitivity (evaluation only, no training).
# Users are split into quartiles of h_u, the share of their *training* interactions on head items
# (top 20% by training frequency). Rankings use  f*_uv + omega * g_u * L_v(t),  L_v(t) = log(N pi_hat(v|t)):
#   A    g_u = 1                     (global omega, = the eta mixture)
#   G    g_u = h_u / mean(h)         (popularity follows the user's head share)
#   G2   g_u = (h_u / mean(h))^2     (sharper)
#   AQ   g_u = 1 but omega chosen separately per quartile on validation (the oracle-free upper check)
#   R    g_u = rho_u, the learned exponent (only with --learn-rho=true, checkpoint *_exact_rho_*)
# If the best omega differs clearly across quartiles and G / AQ beat A, a learned user exponent
# rho_u (lambda_u * pi0^rho_u * exp(f*)) is worth training. Pass the same arguments as in training.
import os
import csv
import torch
import numpy as np
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device


OMEGAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
SCHEMES = ["A", "G", "G2"]
N_GROUPS = 4
KS = [10, 20]


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"

learn_rho = args.learn_rho == "true"
if learn_rho:
    SCHEMES = SCHEMES + ["R"]
weight_file = None
for sampler_tag in (["_exact_rho"] if learn_rho else ["_exact", ""]):
    run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{sampler_tag}" + (f"_ts{args.time_span}" if is_tisasrec else "")
    candidate = f"{args.weights_path}/{args.dataset}/proposed_{run_tag}_e{args.epochs}_seed{args.seed}.pt"
    if os.path.exists(candidate):
        weight_file = candidate
        break
if weight_file is None:
    raise FileNotFoundError(f"no checkpoint for {args.dataset} {args.model_name}")
checkpoint = torch.load(weight_file, map_location=args.device)
print(f"MODEL LOADED! {weight_file}")


#%%
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
history = ItemEventHistory(dataset.user_interactions, dataset.m_item, args.pop_hist_len, args.device)
N = dataset.m_item
all_items = torch.arange(N, device=args.device)

model_kwargs = {}
if is_tisasrec:
    model_kwargs = {"time_span": args.time_span}
elif args.model_name == "bsarec":
    model_kwargs = {"c": args.c, "alpha": args.alpha}

model = build_debias_model(MODEL_REGISTRY[args.model_name])(
    num_users=dataset.n_user,
    num_items=N,
    embedding_k=args.recdim,
    device=args.device,
    tau=args.tau,
    depth=args.depth,
    max_seq_len=args.max_seq_len,
    n_heads=args.n_heads,
    dropout=args.dropout,
    learn_rho=learn_rho,
    **model_kwargs,
    ).to(args.device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
mu, alpha, beta = model.prior_parameters_from_embeddings()


#%%
# user head share from training interactions only
train_count = np.bincount(dataset.trainItem, minlength=N)
is_head = train_count > np.quantile(train_count, 0.8)
user_total = np.bincount(dataset.trainUser, minlength=dataset.n_user)
user_head = np.bincount(dataset.trainUser, weights=is_head[dataset.trainItem].astype(float), minlength=dataset.n_user)
h = np.where(user_total > 0, user_head / np.maximum(user_total, 1), np.nan)
h_mean = np.nanmean(h)
h = np.nan_to_num(h, nan=h_mean)
edges = np.quantile(h[user_total > 0], np.linspace(0, 1, N_GROUPS + 1)[1:-1])
group = np.digitize(h, edges)    # 0 = most tail-leaning users
ratio = h / h_mean
gains = {"A": np.ones_like(ratio), "G": ratio, "G2": ratio ** 2}
if learn_rho:
    with torch.no_grad():
        rho = model.user_rho(torch.arange(dataset.n_user, device=args.device)).squeeze(-1).cpu().numpy()
    gains["R"] = rho
    corr = np.corrcoef(rho[user_total > 0], h[user_total > 0])[0, 1]
    print(f"rho_u mean {rho.mean():.3f} std {rho.std():.3f}, corr(rho_u, head share) {corr:.3f}")
    print("rho_u mean per head-share quartile:", [round(float(rho[group == g].mean()), 3) for g in range(N_GROUPS)])
omegas = torch.tensor(OMEGAS, device=args.device).view(1, -1, 1)


@torch.no_grad()
def ranks_of(user_item_time):
    """rank of the held-out item for every event, scheme and omega: {(user, item): [S, W] tensor}"""
    ranks = {}
    for (user, item), t in user_item_time.items():
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [t]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        if is_tisasrec:
            additional_feat = torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device)
        else:
            additional_feat = torch.tensor([user], dtype=torch.long, device=args.device)
        f = score_all(model, hist_item_t, additional_feat).squeeze(0)

        time_delta, time_mask = history.elapsed(all_items, t)
        intensity = mu + alpha * (torch.exp(-beta * time_delta) * time_mask).sum(-1)
        L = torch.log(N * intensity / intensity.sum())

        g = torch.tensor([gains[s][user] for s in SCHEMES], dtype=torch.float32, device=args.device)
        score = f.view(1, 1, -1) + omegas * g.view(-1, 1, 1) * L.view(1, 1, -1)    # [S, W, N]
        exclude = torch.zeros(N, dtype=torch.bool, device=args.device)
        exclude[torch.as_tensor(dataset._allPos[user], dtype=torch.long, device=args.device)] = True
        if exclude[item]:
            r = torch.full(score.shape[:2], N, device=args.device)
        else:
            r = ((score > score[..., item:item + 1]) & ~exclude).sum(-1)
        ranks[(user, item)] = r.cpu()
    return ranks


def metrics(r):
    """r: [E, ...] ranks -> {metric: tensor[...]}"""
    r = r.float()
    out = {}
    for k in KS:
        hit = (r < k).float()
        out[f"recall_{k}"] = hit.mean(0)
        out[f"ndcg_{k}"] = (hit / torch.log2(r + 2)).mean(0)
    return out


valid_ranks = ranks_of(dataset.valid_user_item_time)
test_ranks = ranks_of(dataset.test_user_item_time)
valid_events = list(dataset.valid_user_item_time)
splits = {
    "test": dataset.test_dict,
    "head": dataset.test_head_overall_dict,
    "tail": dataset.test_tail_overall_dict,
}
test_events = {name: [(u, i) for u in split for i in split[u]] for name, split in splits.items()}


def stack(ranks, events):
    return torch.stack([ranks[e] for e in events]) if events else torch.zeros(0, len(SCHEMES), len(OMEGAS))


#%%
rows = []
# per scheme x user group (group "all" = every user) x omega
for gname in ["all"] + list(range(N_GROUPS)):
    keep = (lambda e: True) if gname == "all" else (lambda e, g=gname: group[e[0]] == g)
    v_ev = [e for e in valid_events if keep(e)]
    v = metrics(stack(valid_ranks, v_ev))
    t = {name: metrics(stack(test_ranks, [e for e in evs if keep(e)])) for name, evs in test_events.items()}
    n_test = sum(1 for e in test_events["test"] if keep(e))
    h_grp = float(np.mean(h[user_total > 0] if gname == "all" else h[(group == gname) & (user_total > 0)]))
    for s, scheme in enumerate(SCHEMES):
        for w, omega in enumerate(OMEGAS):
            row = {"dataset": args.dataset, "model": args.model_name, "scheme": scheme, "group": gname,
                   "head_share": round(h_grp, 4), "n_test": n_test, "omega": omega,
                   **{f"valid_{m}": round(float(x[s, w]), 4) for m, x in v.items()}}
            for name, res in t.items():
                row.update({f"{name}_{m}": round(float(x[s, w]), 4) for m, x in res.items()})
            rows.append(row)

for scheme in SCHEMES:
    print(f"== {scheme}: best omega per user group (valid R@10), test R@10 / tail R@10 at that omega")
    for gname in ["all"] + list(range(N_GROUPS)):
        cand = [r for r in rows if r["scheme"] == scheme and r["group"] == gname and r["omega"] > 0]
        best = max(cand, key=lambda r: (r["valid_recall_10"], r["valid_ndcg_10"]))
        print(f"   group {gname} (head share {best['head_share']}, n={best['n_test']}): omega={best['omega']} "
              f"test={best['test_recall_10']} head={best['head_recall_10']} tail={best['tail_recall_10']}")

# AQ: scheme A with omega chosen per user group on validation, evaluated on every test event
a = SCHEMES.index("A")
chosen = {}
for g in range(N_GROUPS):
    cand = [r for r in rows if r["scheme"] == "A" and r["group"] == g and r["omega"] > 0]
    chosen[g] = OMEGAS.index(max(cand, key=lambda r: (r["valid_recall_10"], r["valid_ndcg_10"]))["omega"])


def per_group_ranks(ranks, events):
    return torch.stack([ranks[e][a, chosen[group[e[0]]]] for e in events])


aq_valid = metrics(per_group_ranks(valid_ranks, valid_events))
aq_row = {"dataset": args.dataset, "model": args.model_name, "scheme": "AQ", "group": "all",
          "omega": "/".join(str(OMEGAS[chosen[g]]) for g in range(N_GROUPS)),
          **{f"valid_{m}": round(float(x), 4) for m, x in aq_valid.items()}}
for name, evs in test_events.items():
    aq_row.update({f"{name}_{m}": round(float(x), 4) for m, x in metrics(per_group_ranks(test_ranks, evs)).items()})
rows.append(aq_row)
print(f"== AQ omegas per group {aq_row['omega']}: test={aq_row['test_recall_10']} "
      f"head={aq_row['head_recall_10']} tail={aq_row['tail_recall_10']}")

os.makedirs("./results", exist_ok=True)
fields = list(rows[0])
for r in rows:
    fields += [k for k in r if k not in fields]
with open(f"./results/user_conformity_{args.dataset}_{args.model_name}{'_rho' if learn_rho else ''}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
