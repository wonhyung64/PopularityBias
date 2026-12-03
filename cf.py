#%%
# Backbone-only baseline trainer: standard logistic contrastive learning (BCE-style) with
# uniform negative sampling. No Hawkes popularity model involved -- this is what Corollary 1
# in the paper describes as retaining the item popularity term in the learned score.
import os
import wandb
import torch
import inspect
import numpy as np
import torch.nn.functional as F
from torch import optim
from pathlib import Path
from datetime import datetime
from module.model import build_model
from module.dataset import UserItemTime
from module.procedure import computeTopNAccuracy
from module.utils import parse_args, set_seed, set_device, get_epoch, WANDB_PROJECT


#%%
args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
args.save_path = f"{args.weights_path}/{args.dataset}"
os.makedirs(args.save_path, exist_ok=True)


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
    wandb_var = wandb.init(project=WANDB_PROJECT, config=vars(args))
    wandb.run.name = args.expt_name


#%%
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, 50, args.max_seq_len)

mini_batch = args.batch_size // args.contrast_size
batch_num = dataset.trainDataSize // mini_batch + 1
# each mini-batch mixes hot (has history) and cold (no history) events in proportion to the full data
hot_ratio = dataset.hotDataSize / dataset.trainDataSize
hot_mini_batch = round(mini_batch * hot_ratio)
hot_idxs = np.arange(dataset.hotDataSize)
cold_mini_batch = mini_batch - hot_mini_batch
cold_idxs = np.arange(dataset.coldDataSize)
all_item_idxs = np.arange(dataset.m_item)
epoch = 0


#%%
model = build_model(args, dataset, mini_batch)
optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)

# resume from the latest checkpoint for this backbone/seed if one exists
save_dir = Path(args.save_path)
pattern = f"backbone_{args.model_name}_e???_seed{args.seed}.pt"
matched_files = sorted(save_dir.glob(pattern))
if len(matched_files) > 0:
    recent_file = max(matched_files, key=get_epoch)
    checkpoint = torch.load(recent_file, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    print("MODEL LOADED!")


#%%
dataset.get_pair_item_uniform(k=args.contrast_size-1, w_time=True)

while epoch < args.epochs:
    epoch += 1
    torch.cuda.empty_cache()
    model.train()
    np.random.shuffle(hot_idxs)
    epoch_user_loss = 0.0


    for idx in range(batch_num):
        hot_sample_idx = hot_idxs[hot_mini_batch*idx : (idx + 1)*hot_mini_batch]
        hot_anchor_user = torch.tensor(dataset.hot_user_list[hot_sample_idx], dtype=torch.long, device=args.device)
        hot_pos_item = torch.tensor(dataset.hot_pos_item_list[hot_sample_idx], dtype=torch.long, device=args.device)
        hot_neg_item = torch.tensor(dataset.hot_neg_item_list[hot_sample_idx], dtype=torch.long, device=args.device)


        cold_sample_idx = cold_idxs[cold_mini_batch*idx : (idx + 1)*cold_mini_batch]
        cold_anchor_user = torch.tensor(dataset.cold_user_list[cold_sample_idx], dtype=torch.long, device=args.device)
        cold_pos_item = torch.tensor(dataset.cold_pos_item_list[cold_sample_idx], dtype=torch.long, device=args.device)
        cold_neg_item = torch.tensor(dataset.cold_neg_item_list[cold_sample_idx], dtype=torch.long, device=args.device)


        anchor_user = torch.cat([cold_anchor_user, hot_anchor_user], dim=0)
        anchor_hist_items = torch.tensor(dataset.train_hist_item_list[hot_sample_idx], dtype=torch.long, device=args.device)
        pos_item = torch.cat([cold_pos_item, hot_pos_item], dim=0)
        neg_item = torch.cat([cold_neg_item, hot_neg_item], dim=0)


        u = model.encode_user(anchor_hist_items, anchor_user)
        mini_batch, recdim = u.shape
        v = model.get_item_repr(pos_item).reshape(mini_batch, -1, recdim)
        pos_score = torch.sum(u.unsqueeze(1) * v, dim=-1)
        v = model.get_item_repr(neg_item).reshape(mini_batch, -1, recdim)
        neg_score = torch.sum(u.unsqueeze(1) * v, dim=-1)


        # logistic contrastive loss: -log sigmoid(pos) - sum log sigmoid(-neg)
        user_loss = -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(-1, keepdim=True)).sum()
        epoch_user_loss += user_loss.item()
        optimizer.zero_grad()
        user_loss.backward()
        optimizer.step()


    print(f"[Epoch {epoch:>4d} Train Loss] ldr: {epoch_user_loss / batch_num:.4f}")


    if epoch % 100 == 0:
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": epoch_user_loss,
        }, f"{args.save_path}/backbone_{args.model_name}_e{epoch}_seed{args.seed}.pt")


    if epoch % args.pair_reset_interval == 0:
        print("Reset uniform negative users")
        dataset.get_pair_item_uniform(k=args.contrast_size-1, w_time=True)


    if epoch % args.evaluate_interval == 0:
        pred_list, gt_list = [], []
        model.eval()

        for (user, item), pos_time_val in dataset.valid_user_item_time.items():
            hist_item_np, _ = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
            hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
            user_t = torch.tensor([user], dtype=torch.long, device=args.device)

            with torch.no_grad():
                u = model.encode_user(hist_item_t, user_t)
                v_all = model.get_item_repr(torch.arange(model.num_items, device=hist_item_t.device))
                pred = torch.matmul(u, v_all.T).squeeze(0).cpu()

            # full-ranking evaluation: score every item except ones already seen by the user
            exclude_items = list(dataset._allPos[user])
            pred[exclude_items] = -9999
            _, pred_k = torch.topk(pred, k=max(args.topks))
            pred_list.append(pred_k.cpu())
            gt_list.append([item])

        valid_results = computeTopNAccuracy(gt_list, pred_list, args.topks)

        print(dict(zip([f"valid_precision_{k}" for k in args.topks], valid_results[0])))
        print(dict(zip([f"valid_recall_{k}" for k in args.topks], valid_results[1])))
        print(dict(zip([f"valid_ndcg_{k}" for k in args.topks], valid_results[2])))
        print(dict(zip([f"valid_mrr_{k}" for k in args.topks], valid_results[3])))

        if wandb_login:
            wandb_var.log({
                "train_ldr": epoch_user_loss / batch_num,
            })
            wandb_var.log(dict(zip([f"valid_precision_{k}" for k in args.topks], valid_results[0])))
            wandb_var.log(dict(zip([f"valid_recall_{k}" for k in args.topks], valid_results[1])))
            wandb_var.log(dict(zip([f"valid_ndcg_{k}" for k in args.topks], valid_results[2])))
            wandb_var.log(dict(zip([f"valid_mrr_{k}" for k in args.topks], valid_results[3])))


pred_list, gt_list = [], []
model.eval()
for (user, item), pos_time_val in dataset.test_user_item_time.items():
    hist_item_np, _ = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
    hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
    user_t = torch.tensor([user], dtype=torch.long, device=args.device)

    with torch.no_grad():
        u = model.encode_user(hist_item_t, user_t)
        v_all = model.get_item_repr(torch.arange(model.num_items, device=hist_item_t.device))
        pred = torch.matmul(u, v_all.T).squeeze(0).cpu()

    exclude_items = list(dataset._allPos[user])
    pred[exclude_items] = -9999
    _, pred_k = torch.topk(pred, k=max(args.topks))
    pred_list.append(pred_k.cpu())
    gt_list.append([item])

test_results = computeTopNAccuracy(gt_list, pred_list, args.topks)

print(dict(zip([f"test_precision_{k}" for k in args.topks], test_results[0])))
print(dict(zip([f"test_recall_{k}" for k in args.topks], test_results[1])))
print(dict(zip([f"test_ndcg_{k}" for k in args.topks], test_results[2])))
print(dict(zip([f"test_mrr_{k}" for k in args.topks], test_results[3])))

if wandb_login:
    wandb_var.log(dict(zip([f"test_precision_{k}" for k in args.topks], test_results[0])))
    wandb_var.log(dict(zip([f"test_recall_{k}" for k in args.topks], test_results[1])))
    wandb_var.log(dict(zip([f"test_ndcg_{k}" for k in args.topks], test_results[2])))
    wandb_var.log(dict(zip([f"test_mrr_{k}" for k in args.topks], test_results[3])))


if wandb_login:
    wandb_var.finish()
