#%%
# Compares inference-time exposure policies of a trained debiased model (evaluation only).
# Every policy ranks items by  f*_uv + omega * gate_v(t) * bonus_v(t), the log intensity of the same
# Hawkes model under a counterfactual exposure pi_omega(v|t) (lambda_u * pi_omega * exp(f*)), where
# L_v(t) = log(N * pi_hat(v|t)) is the Hawkes popularity relative to uniform exposure 1/N:
#   A  global      gate 1                               bonus L       (= the eta mixture, omega = eta/(1-eta))
#   B  two-level   gate 1[v in top 20% train freq.]     bonus L
#   C  smooth      gate sigmoid(log(N * mu_v / sum mu)) bonus L
#   D  reliability gate n_v / (n_v + mean n)            bonus L
#   E  floor       gate 1                               bonus max(0, L)
#   F  recent-3d   gate 1[N * share of v in [t-3d, t) > 1]  bonus max(0, L)
# omega is selected per policy on validation Recall@10 (NDCG@10 breaks ties); omega=0 (f* alone) is
# reported but never selected. Pass the same arguments as in training.
import os
import csv
import torch
import numpy as np
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device, sampler_tag


OMEGAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
POLICIES = ["A", "B", "C", "D", "E", "F"]
RECENT_WINDOW = 3.0    # days (time_unit "d")
KS = [10, 20]


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"

# checkpoints trained with the exact sampler; ML-1M falls back to the earlier ones (its decay never
# reached the old 1e-12 floor, so the earlier sampler was already exact there). --neg-sampler picks a
# matched-control checkpoint instead (same model and inference, other training negatives).
weight_file = None
neg_tag = sampler_tag(args)
for tag in ([neg_tag, ""] if args.neg_sampler == "hawkes" else [neg_tag]):
    run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{tag}" + (f"_ts{args.time_span}" if is_tisasrec else "")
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
    **model_kwargs,
    ).to(args.device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


#%%
# static gates, all from training data or model parameters only
train_count = torch.tensor(np.bincount(dataset.trainItem, minlength=N), dtype=torch.float32, device=args.device)
head_cut = torch.quantile(train_count, 0.8)
gate_B = (train_count > head_cut).float()
mu, alpha, beta = model.prior_parameters_from_embeddings()
gate_C = torch.sigmoid(torch.log(N * mu / mu.sum()))
gate_D = train_count / (train_count + train_count.mean())

# every observed event in time order, for the recent-window counts of policy F
event_items = torch.tensor([v for (v, _) in dataset.all_events], dtype=torch.long, device=args.device)
event_times = torch.tensor([t for (_, t) in dataset.all_events], dtype=torch.float64, device=args.device)
omegas = torch.tensor(OMEGAS, device=args.device).view(1, -1, 1)


@torch.no_grad()
def ranks_of(user_item_time):
    """rank of the held-out item for every event, policy and omega: {(user, item): [P, W] tensor}"""
    ranks, gated = {}, []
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
        L_pos = L.clamp(min=0)

        lo = torch.searchsorted(event_times, torch.tensor([t - RECENT_WINDOW], dtype=torch.float64, device=args.device))
        hi = torch.searchsorted(event_times, torch.tensor([t], dtype=torch.float64, device=args.device))
        recent = torch.bincount(event_items[lo:hi], minlength=N).float()
        gate_F = (N * recent > recent.sum()).float() if recent.sum() > 0 else torch.zeros(N, device=args.device)

        bonus = torch.stack([L, gate_B * L, gate_C * L, gate_D * L, L_pos, gate_F * L_pos])    # [P, N]
        score = f.view(1, 1, -1) + omegas * bonus.unsqueeze(1)                                  # [P, W, N]
        exclude = torch.zeros(N, dtype=torch.bool, device=args.device)
        exclude[torch.as_tensor(dataset._allPos[user], dtype=torch.long, device=args.device)] = True
        if exclude[item]:
            r = torch.full(score.shape[:2], N, device=args.device)
        else:
            r = ((score > score[..., item:item + 1]) & ~exclude).sum(-1)
        ranks[(user, item)] = r.cpu()
        gated.append(torch.stack([(L > 0).float().mean(), gate_B.mean(), gate_C.mean(), gate_D.mean(), (L > 0).float().mean(), gate_F.mean()]).cpu())
    return ranks, torch.stack(gated).mean(0)


def metrics(ranks, events):
    r = torch.stack([ranks[e] for e in events]).float()    # [E, P, W]
    out = {}
    for k in KS:
        hit = (r < k).float()
        out[f"recall_{k}"] = hit.mean(0)
        out[f"ndcg_{k}"] = (hit / torch.log2(r + 2)).mean(0)
    return out


valid_ranks, _ = ranks_of(dataset.valid_user_item_time)
test_ranks, gated_frac = ranks_of(dataset.test_user_item_time)

splits = {
    "test": dataset.test_dict,
    "head_overall": dataset.test_head_overall_dict, "tail_overall": dataset.test_tail_overall_dict,
    "head_recent_3d": dataset.test_head_recent_3d_dict, "tail_recent_3d": dataset.test_tail_recent_3d_dict,
}
valid = metrics(valid_ranks, list(dataset.valid_user_item_time))
test = {name: metrics(test_ranks, [(u, i) for u in split for i in split[u]]) for name, split in splits.items()}


#%%
rows = []
for p, policy in enumerate(POLICIES):
    for w, omega in enumerate(OMEGAS):
        row = {"dataset": args.dataset, "model": args.model_name, "policy": policy, "omega": omega,
               "gated_frac": round(float(gated_frac[p]), 4),
               **{f"valid_{m}": round(float(v[p, w]), 4) for m, v in valid.items()}}
        for name, res in test.items():
            row.update({f"{name}_{m}": round(float(v[p, w]), 4) for m, v in res.items()})
        rows.append(row)
    candidates = [row for row in rows if row["policy"] == policy and row["omega"] > 0]
    best = max(candidates, key=lambda row: (row["valid_recall_10"], row["valid_ndcg_10"]))
    for row in candidates:
        row["selected"] = row is best
    print(f"{policy} omega={best['omega']} gated={best['gated_frac']} valid_R10={best['valid_recall_10']} "
          f"test_R10={best['test_recall_10']} N10={best['test_ndcg_10']} head={best['head_overall_recall_10']} "
          f"tail={best['tail_overall_recall_10']} tail3d={best['tail_recent_3d_recall_10']}")

os.makedirs("./results", exist_ok=True)
suffix = ("" if args.tau == 0.1 else f"_tau{args.tau}") + ("" if args.neg_sampler == "hawkes" else neg_tag)
fields = list(rows[0]) + ["selected"]
with open(f"./results/exposure_{args.dataset}_{args.model_name}{suffix}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({"selected": False, **row})


# score saturation: the cosine tau * f*_uv lies in [-1, 1], so f* is bounded by +-1/tau; a histogram of
# the cosine over all items (and of the held-out item) shows whether scores pile up at the ends
bins = torch.linspace(-1, 1, 41)
hist_all, hist_pos = torch.zeros(40), torch.zeros(40)
with torch.no_grad():
    for (user, item), t in list(dataset.test_user_item_time.items()):
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [t]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        if is_tisasrec:
            additional_feat = torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device)
        else:
            additional_feat = torch.tensor([user], dtype=torch.long, device=args.device)
        cos = (score_all(model, hist_item_t, additional_feat).squeeze(0) * args.tau).clamp(-1, 1).cpu()
        hist_all += torch.histc(cos, bins=40, min=-1, max=1)
        hist_pos += torch.histc(cos[item:item + 1], bins=40, min=-1, max=1)
with open(f"./results/scoredist_{args.dataset}_{args.model_name}{suffix}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["bin_lo", "bin_hi", "all_items", "held_out"])
    for b in range(40):
        writer.writerow([round(float(bins[b]), 3), round(float(bins[b + 1]), 3), int(hist_all[b]), int(hist_pos[b])])
share = lambda h, lo: float(h[(bins[:-1] >= lo) | (bins[1:] <= -lo)].sum() / h.sum())
print(f"score saturation (|cos| >= 0.9): all items {share(hist_all, 0.9):.4f}, held-out {share(hist_pos, 0.9):.4f}")
