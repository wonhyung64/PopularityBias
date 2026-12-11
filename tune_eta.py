#%%
# Tunes the calibration weight eta of a trained debiased model without any training: the final
# checkpoint is loaded once, every eta in ETA_GRID is scored on the validation and test sets, and
# the eta with the best validation Recall@10 is selected. Pass the same arguments as in training.
import os
import csv
import wandb
import torch
import inspect
from datetime import datetime
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.procedure import computeTopNAccuracy
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device, WANDB_PROJECT


ETA_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
# also scored and saved, but never selected: eta=0 is the learned score alone (no popularity prior)
DIAGNOSTIC_ETAS = [0.0]
METRICS = ["precision", "recall", "ndcg", "mrr"]


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"

run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}_exact" + (f"_ts{args.time_span}" if is_tisasrec else "")
weight_file = f"{args.weights_path}/{args.dataset}/proposed_{run_tag}_e{args.epochs}_seed{args.seed}.pt"
# fails here if step 2 has not finished for this configuration
checkpoint = torch.load(weight_file, map_location=args.device)
print(f"MODEL LOADED! {weight_file}")


wandb_login = False
file_dir = inspect.getfile(inspect.currentframe())
file_name = file_dir.split("/")[-1]
if file_name.endswith(".py"):
    try:
        wandb_login = wandb.login(key=open(f"{args.cred_path}/wandb_key.txt", 'r').readline())
    except Exception as e:
        print(f"wandb logging disabled: {type(e).__name__}")
        wandb_login = False


if wandb_login:
    expt_num = f'{datetime.now().strftime("%y%m%d_%H%M%S_%f")}'
    args.expt_name = f"{file_name.split('.')[-2]}_{args.model_name}_{expt_num}"
    # eta is what this run searches over, so it is logged as a result and not as a config value
    wandb_var = wandb.init(project=WANDB_PROJECT, config={k: v for k, v in vars(args).items() if k != "eta"})
    wandb.run.name = args.expt_name


#%%
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
history = ItemEventHistory(dataset.user_interactions, dataset.m_item, args.pop_hist_len, args.device)
all_items = torch.arange(dataset.m_item, device=args.device)

model_kwargs = {}
if is_tisasrec:
    model_kwargs = {"time_span": args.time_span}
elif args.model_name == "bsarec":
    model_kwargs = {"c": args.c, "alpha": args.alpha}

model = build_debias_model(MODEL_REGISTRY[args.model_name])(
    num_users=dataset.n_user,
    num_items=dataset.m_item,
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
@torch.no_grad()
def rank_all_etas(user_item_time):
    """Top-k items of every event for every eta: {eta: {(user, item): [top-k items]}}"""
    mu, alpha, beta = model.prior_parameters_from_embeddings()
    topk = {eta: {} for eta in DIAGNOSTIC_ETAS + ETA_GRID}

    for (user, item), pos_time_val in user_item_time.items():
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        if is_tisasrec:
            additional_feat = torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device)
        else:
            additional_feat = torch.tensor([user], dtype=torch.long, device=args.device)
        resid = score_all(model, hist_item_t, additional_feat).squeeze(0)

        # per-item Hawkes log-probability at the query time, as in the training scripts
        time_delta, time_mask = history.elapsed(all_items, pos_time_val)
        item_logits = mu + alpha * (torch.exp(-beta * time_delta) * time_mask).sum(-1)
        item_log_prob = torch.log(item_logits + 1e-12) - torch.log(item_logits.sum() + 1e-12)

        exclude_items = list(dataset._allPos[user])
        for eta in topk:
            pred = (item_log_prob * eta + resid * (1-eta)).cpu()
            pred[exclude_items] = -9999
            topk[eta][(user, item)] = torch.topk(pred, k=max(args.topks))[1].tolist()

    return topk


def evaluate(prefix, topk, events):
    results = computeTopNAccuracy([[item] for (_, item) in events], [topk[event] for event in events], args.topks)
    return {f"{prefix}_{metric}_{k}": v for metric, values in zip(METRICS, results) for k, v in zip(args.topks, values)}


valid_topk = rank_all_etas(dataset.valid_user_item_time)
test_topk = rank_all_etas(dataset.test_user_item_time)

# the head/tail splits are subsets of the test events, so their rankings are already available
test_splits = {"test": dataset.test_dict}
if args.debiased_eval == "true":
    test_splits.update({
        "test_head_overall": dataset.test_head_overall_dict,
        "test_head_recent_3d": dataset.test_head_recent_3d_dict,
        "test_head_recent_7d": dataset.test_head_recent_7d_dict,
        "test_tail_overall": dataset.test_tail_overall_dict,
        "test_tail_recent_3d": dataset.test_tail_recent_3d_dict,
        "test_tail_recent_7d": dataset.test_tail_recent_7d_dict,
    })

rows = []
for eta in DIAGNOSTIC_ETAS + ETA_GRID:
    row = {"eta": eta, **evaluate("valid", valid_topk[eta], list(dataset.valid_user_item_time))}
    for prefix, split in test_splits.items():
        row.update(evaluate(prefix, test_topk[eta], [(user, item) for user in split for item in split[user]]))
    rows.append(row)
    print(f"eta={eta} valid_recall_10={row['valid_recall_10']} test_recall_10={row['test_recall_10']}")
    if wandb_login:
        wandb_var.log(row)

# selected on validation Recall@10 only; NDCG@10 breaks ties of the 4-digit rounded recall
best = max((row for row in rows if row["eta"] in ETA_GRID), key=lambda row: (row["valid_recall_10"], row["valid_ndcg_10"]))
print(f"BEST eta={best['eta']}")
print({k: v for k, v in best.items() if k != "eta"})


#%%
os.makedirs("./results", exist_ok=True)
with open(f"./results/eta_{args.dataset}_{run_tag}_seed{args.seed}.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["dataset", "model", "time_span", "selected", *rows[0]])
    writer.writeheader()
    for row in rows:
        writer.writerow({
            "dataset": args.dataset,
            "model": args.model_name,
            "time_span": args.time_span if is_tisasrec else "",
            "selected": row is best,
            **row,
        })

if wandb_login:
    wandb_var.log({f"best_{k}": v for k, v in best.items()})
    wandb_var.finish()
