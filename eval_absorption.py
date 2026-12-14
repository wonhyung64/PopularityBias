#%%
# E3 absorption diagnostic (evaluation only): does the learned score f already carry a user-specific
# popularity slope? If it did, adding omega_u * log pi_hat at inference (policy G) would count it twice.
# Under exposure e_u ∝ pi0^kappa_u, training with shared pi_hat negatives gives
#   f_uv(t) = f*_uv + (kappa_u - 1) log pi0(v|t) + c_u(t),
# so a user-specific slope of f on log pi that grows with the user's head share h_u means absorption.
# log N pi_hat(v|t) is split into a static part a_v (train frequency) and a dynamic part b_v(t) = rest;
# for one test event per user, f over all items is regressed on [1, a_v, b_v(t)] and the slopes are
# related to h_u. A uniform-negative checkpoint (--neg-sampler=uniform) is the positive control: it has to
# absorb popularity, so its slopes are large. Pass the same arguments as in training.
# Results: results/absorption_{dataset}_{model}[_neg...]_seed{seed}.csv (one row per user) and a summary print.
import os
import csv
import torch
import numpy as np
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device, sampler_tag

MAX_USERS = 5000

#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"
neg_tag = sampler_tag(args)
weight_file = None
for tag in ([neg_tag, ""] if args.neg_sampler == "hawkes" else [neg_tag]):
    run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{tag}" + (f"_ts{args.time_span}" if is_tisasrec else "")
    candidate = f"{args.weights_path}/{args.dataset}/proposed_{run_tag}_e{args.epochs}_seed{args.seed}.pt"
    if os.path.exists(candidate):
        weight_file = candidate
        break
if weight_file is None:
    raise FileNotFoundError(f"no checkpoint for {args.dataset} {args.model_name} {neg_tag}")
checkpoint = torch.load(weight_file, map_location=args.device)
print(f"MODEL LOADED! {weight_file}")

dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
history = ItemEventHistory(dataset.user_interactions, dataset.m_item, args.pop_hist_len, args.device)
N = dataset.m_item
all_items = torch.arange(N, device=args.device)
model_kwargs = {"time_span": args.time_span} if is_tisasrec else ({"c": args.c, "alpha": args.alpha} if args.model_name == "bsarec" else {})
model = build_debias_model(MODEL_REGISTRY[args.model_name])(
    num_users=dataset.n_user, num_items=N, embedding_k=args.recdim, device=args.device, tau=args.tau,
    depth=args.depth, max_seq_len=args.max_seq_len, n_heads=args.n_heads, dropout=args.dropout, **model_kwargs,
    ).to(args.device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
mu, alpha, beta = model.prior_parameters_from_embeddings()

train_count = np.bincount(dataset.trainItem, minlength=N)
is_head = train_count > np.quantile(train_count, 0.8)
user_total = np.bincount(dataset.trainUser, minlength=dataset.n_user)
user_head = np.bincount(dataset.trainUser, weights=is_head[dataset.trainItem].astype(float), minlength=dataset.n_user)
a_static = torch.tensor(np.log(N * (train_count + 1) / (train_count + 1).sum()), dtype=torch.float32, device=args.device)

# one test event per user (the first), at most MAX_USERS users
first = {}
for (u, v), t in dataset.test_user_item_time.items():
    if u not in first and user_total[u] > 0:
        first[u] = (v, t)
users = sorted(first)
rng = np.random.default_rng(args.seed)
if len(users) > MAX_USERS:
    users = sorted(rng.choice(users, size=MAX_USERS, replace=False).tolist())

rows = []
with torch.no_grad():
    for u in users:
        v, t = first[u]
        hist_item_np, hist_time_np = dataset.build_histories(zip([u], [0], [t]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        feat = (torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device) if is_tisasrec
                else torch.tensor([u], dtype=torch.long, device=args.device))
        f = score_all(model, hist_item_t, feat).squeeze(0)
        time_delta, time_mask = history.elapsed(all_items, t)
        intensity = mu + alpha * (torch.exp(-beta * time_delta) * time_mask).sum(-1)
        L = torch.log(N * intensity / intensity.sum())
        b = L - a_static
        X = torch.stack([torch.ones_like(a_static), a_static, b], 1)          # [N, 3]
        coef = torch.linalg.lstsq(X, f.unsqueeze(1)).solution.squeeze(1)       # [3]
        coef_L = torch.linalg.lstsq(torch.stack([torch.ones_like(L), L], 1), f.unsqueeze(1)).solution.squeeze(1)
        rows.append({"user": u, "head_share": round(user_head[u] / user_total[u], 4), "n_train": int(user_total[u]),
                     "slope_static": float(coef[1]), "slope_dynamic": float(coef[2]), "slope_logpi": float(coef_L[1]),
                     "sd_b": float(b.std())})

h = np.array([r["head_share"] for r in rows])
q = np.quantile(h, [0.25, 0.5, 0.75])
grp = np.digitize(h, q)
print(f"users {len(rows)}; slope of f (= cos/tau) on log pi parts, overall mean / corr with head share / mean per head-share quartile:")
for key in ["slope_logpi", "slope_static", "slope_dynamic"]:
    s = np.array([r[key] for r in rows])
    print(f"  {key}: mean {s.mean():.3f}, corr(h) {np.corrcoef(s, h)[0, 1]:.3f}, by quartile "
          f"{[round(float(s[grp == g].mean()), 3) for g in range(4)]}")

os.makedirs("./results", exist_ok=True)
suffix = "" if args.neg_sampler == "hawkes" else neg_tag
with open(f"./results/absorption_{args.dataset}_{args.model_name}{suffix}_seed{args.seed}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
