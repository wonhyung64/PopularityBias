#%%
# Head/tail evaluation of a vanilla (uniform-negative) backbone checkpoint, with exactly the ranking
# and metrics of eval_exposure.py, so vanilla and the proposed omega=0 / selected omega rows are
# directly comparable (the vanilla training scripts only report overall test metrics).
# Pass the same arguments as in vanilla training (cf.py / seq_rec.py / seq_rec_tisasrec.py).
# Results: results/vanilla_{dataset}_{model}_seed{seed}.csv (the plain vanilla score).
# Also the post-hoc popularity-correction baseline ("pop^-alpha", reviewer VShq): rank by
#   s_uv + beta * log(N * p_v),  p_v = train frequency share of v (add-one),
# i.e. scores multiplied by p_v^beta; beta < 0 penalises popular items (pop^-alpha, alpha = -beta), beta > 0
# re-injects static popularity into a uniform-negative model. beta is selected on validation R@10 like omega.
# Results: results/vanilla_popadj_{dataset}_{model}_seed{seed}.csv (one row per beta).
import os
import csv
import torch
from module.dataset import UserItemTime
from module.model import build_model
from module.bsarec import BSARec
from module.tisasrec import TiSASRec
from module.utils import parse_args, set_seed, set_device


KS = [10, 20]
BETAS = [-4.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"

# checkpoint names of cf.py, seq_rec.py and seq_rec_tisasrec.py
if is_tisasrec:
    ckpt_name = f"tisasrec_ts{args.time_span}"
elif args.model_name in ("bsarec", "fearec"):
    ckpt_name = f"{args.model_name}_fixed"
else:
    ckpt_name = args.model_name
sub = "" if args.vanilla_source == "here" else f"/from_{args.vanilla_source}"
weight_file = f"{args.weights_path}/{args.dataset}{sub}/backbone_{ckpt_name}_e{args.epochs}_seed{args.seed}.pt"
checkpoint = torch.load(weight_file, map_location=args.device)
print(f"MODEL LOADED! {weight_file}")


#%%
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
N = dataset.m_item
common = dict(num_users=dataset.n_user, num_items=N, embedding_k=args.recdim, device=args.device,
              tau=args.tau, max_seq_len=args.max_seq_len, n_heads=args.n_heads, dropout=args.dropout)
if is_tisasrec:
    # seq_rec_tisasrec.py passes depth=args.tau (kept here so the checkpoint loads the same model)
    model = TiSASRec(depth=args.tau, time_span=args.time_span, **common)
elif args.model_name == "bsarec":
    model = BSARec(depth=args.depth, c=args.c, alpha=args.alpha, **common)
else:
    model = build_model(args, dataset, args.batch_size // args.contrast_size)
model = model.to(args.device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


import numpy as np
train_count = torch.tensor(np.bincount(dataset.trainItem, minlength=N), dtype=torch.float32, device=args.device) + 1
log_pop = torch.log(N * train_count / train_count.sum())
betas = torch.tensor(BETAS, device=args.device).view(-1, 1)
B0 = BETAS.index(0.0)


@torch.no_grad()
def ranks_of(user_item_time):
    """rank of the held-out item for every event and beta: {(user, item): [B] tensor}"""
    ranks = {}
    v_all = model.get_item_repr(torch.arange(N, device=args.device))
    for (user, item), t in user_item_time.items():
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [t]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        if is_tisasrec:
            additional_feat = torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device)
        else:
            additional_feat = torch.tensor([user], dtype=torch.long, device=args.device)
        score = torch.matmul(model.encode_user(hist_item_t, additional_feat), v_all.T).squeeze(0)
        score = score.view(1, -1) + betas * log_pop.view(1, -1)                     # [B, N]
        exclude = torch.zeros(N, dtype=torch.bool, device=args.device)
        exclude[torch.as_tensor(dataset._allPos[user], dtype=torch.long, device=args.device)] = True
        if exclude[item]:
            ranks[(user, item)] = torch.full((len(BETAS),), N)
        else:
            ranks[(user, item)] = ((score > score[:, item:item + 1]) & ~exclude).sum(-1).cpu()
    return ranks


def metrics(ranks, events):
    r = torch.stack([ranks[e] for e in events]).float()    # [E, B]
    out = {}
    for k in KS:
        hit = (r < k).float()
        out[f"recall_{k}"] = hit.mean(0)
        out[f"ndcg_{k}"] = (hit / torch.log2(r + 2)).mean(0)
    return out


valid_ranks = ranks_of(dataset.valid_user_item_time)
test_ranks = ranks_of(dataset.test_user_item_time)
splits = {
    "test": dataset.test_dict,
    "head_overall": dataset.test_head_overall_dict, "tail_overall": dataset.test_tail_overall_dict,
    "head_recent_3d": dataset.test_head_recent_3d_dict, "tail_recent_3d": dataset.test_tail_recent_3d_dict,
}
valid = metrics(valid_ranks, list(dataset.valid_user_item_time))
test = {name: metrics(test_ranks, [(u, i) for u in split for i in split[u]]) for name, split in splits.items()}
rows = []
for b, beta in enumerate(BETAS):
    row = {"dataset": args.dataset, "model": args.model_name, "seed": args.seed, "source": args.vanilla_source, "beta": beta,
           **{f"valid_{m}": round(float(v[b]), 4) for m, v in valid.items()}}
    for name, res in test.items():
        row.update({f"{name}_{m}": round(float(v[b]), 4) for m, v in res.items()})
    rows.append(row)
best = max(rows, key=lambda row: (row["valid_recall_10"], row["valid_ndcg_10"]))
best_neg = max([row for row in rows if row["beta"] < 0], key=lambda row: (row["valid_recall_10"], row["valid_ndcg_10"]))
for row in rows:
    row["selected"] = row is best
    row["selected_penalty"] = row is best_neg
print("vanilla", {k: v for k, v in rows[B0].items() if k.startswith(("test_recall_10", "head_overall_recall_10", "tail_overall_recall_10"))})
print("best beta", best["beta"], best["test_recall_10"], best["tail_overall_recall_10"],
      "| best penalty beta", best_neg["beta"], best_neg["test_recall_10"], best_neg["tail_overall_recall_10"])

os.makedirs("./results", exist_ok=True)
plain = {k: v for k, v in rows[B0].items() if k not in ("beta", "selected", "selected_penalty")}
tag = "" if args.vanilla_source == "here" else f"_from_{args.vanilla_source}"
with open(f"./results/vanilla_{args.dataset}_{args.model_name}{tag}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(plain))
    writer.writeheader()
    writer.writerow(plain)
with open(f"./results/vanilla_popadj_{args.dataset}_{args.model_name}{tag}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
