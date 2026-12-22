#%%
# 2x2 ablation: popularity-aware negatives (yes/no) x popularity in the inference score (yes/no), every cell with the
# cosine/tau score. Evaluation only; one run scores one checkpoint with  f + omega * log(N pi_hat(v|t)):
#   --pop-model=uniform : trained with uniform negatives -> omega=0 "neither",       omega=1 "inference only"
#   --pop-model=hawkes  : the proposed model             -> omega=0 "sampling only", omega=1 "both" (= eta 0.5)
# pi_hat is always the Hawkes model of the proposed run with the same dataset, backbone and seed, read from
# {weights}/{dataset}/hawkes_from_ours/{model}_seed{seed}.pt (analysis/extract_hawkes.py), so both rows share it.
# Rank definition and exclusions are those of eval_exposure.py. Pass the same arguments as in training.
import os
import csv
import torch
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device, sampler_tag


OMEGAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
KS = [10, 20]


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
if args.pop_model not in ("uniform", "hawkes"):
    raise ValueError("--pop-model must be uniform or hawkes")
is_tisasrec = args.model_name == "tisasrec"
root = f"{args.weights_path}/{args.dataset}"
run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{sampler_tag(args)}" + (f"_ts{args.time_span}" if is_tisasrec else "")
weight_file = f"{root}/proposed_{run_tag}_e{args.epochs}_seed{args.seed}.pt"
state = torch.load(weight_file, map_location=args.device)["model_state_dict"]
hawkes = torch.load(f"{root}/hawkes_from_ours/{args.model_name}_seed{args.seed}.pt", map_location=args.device)
state.update(hawkes)
print(f"MODEL LOADED! {weight_file}, {len(hawkes)} Hawkes tensors from the proposed run")


#%%
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
history = ItemEventHistory(dataset.user_interactions, dataset.m_item, args.pop_hist_len, args.device)
N = dataset.m_item
all_items = torch.arange(N, device=args.device)
extra = {}
if is_tisasrec:
    extra = {"time_span": args.time_span}
elif args.model_name == "bsarec":
    extra = {"c": args.c, "alpha": args.alpha}
model = build_debias_model(MODEL_REGISTRY[args.model_name])(
    num_users=dataset.n_user, num_items=N, embedding_k=args.recdim, device=args.device, tau=args.tau, depth=args.depth,
    max_seq_len=args.max_seq_len, n_heads=args.n_heads, dropout=args.dropout, **extra).to(args.device)
model.load_state_dict(state)
model.eval()
with torch.no_grad():
    mu, alpha, beta = model.prior_parameters_from_embeddings()
omegas = torch.tensor(OMEGAS, device=args.device).view(-1, 1)


@torch.no_grad()
def ranks_of(user_item_time):
    """rank of the held-out item for every event and omega: {(user, item): [W] tensor}"""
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
        score = f.view(1, -1) + omegas * torch.log(N * intensity / intensity.sum()).view(1, -1)    # [W, N]
        exclude = torch.zeros(N, dtype=torch.bool, device=args.device)
        exclude[torch.as_tensor(dataset._allPos[user], dtype=torch.long, device=args.device)] = True
        if exclude[item]:
            ranks[(user, item)] = torch.full((len(OMEGAS),), N)
        else:
            ranks[(user, item)] = ((score > score[:, item:item + 1]) & ~exclude).sum(-1).cpu()
    return ranks


def metrics(ranks, events):
    r = torch.stack([ranks[e] for e in events]).float()    # [E, W]
    out = {}
    for k in KS:
        hit = (r < k).float()
        out[f"recall_{k}"] = hit.mean(0)
        out[f"ndcg_{k}"] = (hit / torch.log2(r + 2)).mean(0)
    return out


valid = metrics(ranks_of(dataset.valid_user_item_time), list(dataset.valid_user_item_time))
test_ranks = ranks_of(dataset.test_user_item_time)
splits = {"test": dataset.test_dict,
          "head_overall": dataset.test_head_overall_dict, "tail_overall": dataset.test_tail_overall_dict,
          "head_recent_3d": dataset.test_head_recent_3d_dict, "tail_recent_3d": dataset.test_tail_recent_3d_dict}
test = {name: metrics(test_ranks, [(u, i) for u in split for i in split[u]]) for name, split in splits.items()}

rows = []
for w, omega in enumerate(OMEGAS):
    row = {"dataset": args.dataset, "model": args.model_name, "seed": args.seed, "negatives": args.pop_model, "omega": omega,
           **{f"valid_{m}": round(float(v[w]), 4) for m, v in valid.items()}}
    for name, res in test.items():
        row.update({f"{name}_{m}": round(float(v[w]), 4) for m, v in res.items()})
    rows.append(row)
    print({k: row[k] for k in ("omega", "test_recall_10", "test_ndcg_10", "tail_overall_recall_10")})
os.makedirs("./results/ablation", exist_ok=True)
path = f"./results/ablation/{args.dataset}_{args.model_name}_{args.pop_model}_seed{args.seed}.csv"
with open(path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f"saved {path}")
