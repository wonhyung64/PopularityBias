#%%
# Proposed framework applied to sequential backbones (see debiased_cf.py for the non-sequential
# version). Same Hawkes-popularity + density-ratio training loop with separate optimizers, but
# encode_user takes the interaction history instead of a static user id.
import os
import wandb
import torch
import inspect
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from datetime import datetime
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.procedure import computeTopNAccuracy
from module.debias import build_debias_model
from module.count_popularity import build_count_popularity, save_popmodel_results
from module.model import score_pair, score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device, get_epoch, sampler_tag, WANDB_PROJECT
from module.sampler import make_prior_snapshot, sample_epoch_negatives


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
dataset = UserItemTime(args.data_path, args.dataset, args.time_unit, args.max_seq_len)
# past events of any item at any query time, for the Hawkes intensity
history = ItemEventHistory(dataset.user_interactions, dataset.m_item, args.pop_hist_len, args.device)
# None = Hawkes; otherwise a parameter-free popularity model that replaces it everywhere
count_pop = build_count_popularity(args, dataset)

mini_batch = args.batch_size // args.contrast_size
batch_num = dataset.trainDataSize // mini_batch + 1
hot_ratio = dataset.hotDataSize / dataset.trainDataSize
hot_mini_batch = round(mini_batch * hot_ratio)
hot_idxs = np.arange(dataset.hotDataSize)
cold_mini_batch = mini_batch - hot_mini_batch
cold_idxs = np.arange(dataset.coldDataSize)
all_item_idxs = np.arange(dataset.m_item)
epoch = 0


#%%
learn_rho = args.learn_rho == "true"
rho_tag = "_rho" if learn_rho else ""
neg_tag = sampler_tag(args)
if learn_rho and args.neg_sampler != "hawkes":
    raise ValueError("--learn-rho needs log q of the Hawkes sampler (--neg-sampler=hawkes)")
model_name = getattr(args, "model_name", "sasrec").lower()
if model_name not in MODEL_REGISTRY:
    raise ValueError(f"Unknown model_name={model_name}. Available: {list(MODEL_REGISTRY.keys())}")
model_class = MODEL_REGISTRY[model_name]
debiased_class = build_debias_model(model_class)

# BSARec needs its extra frequency-filter hyperparameters (c, alpha)
if args.model_name == "bsarec":
    model = debiased_class(
        num_users=dataset.n_user,
        num_items=dataset.m_item,
        embedding_k=args.recdim,
        device=args.device,
        tau=args.tau,
        learn_rho=learn_rho,
        depth=args.depth,
        max_seq_len=args.max_seq_len,
        n_heads=args.n_heads,
        dropout=args.dropout,
        c=args.c,
        alpha=args.alpha,
        ).to(args.device)
else:
    model = debiased_class(
        num_users=dataset.n_user,
        num_items=dataset.m_item,
        embedding_k=args.recdim,
        device=args.device,
        tau=args.tau,
        learn_rho=learn_rho,
        depth=args.depth,
        max_seq_len=args.max_seq_len,
        n_heads=args.n_heads,
        dropout=args.dropout,
        ).to(args.device)

# the two objectives share no parameters, so each one gets its own optimizer
utility_optimizer = torch.optim.Adam(
    model.utility_parameters(),
    lr=args.lr,
    weight_decay=args.decay,
)
hawkes_optimizer = torch.optim.Adam(
    model.hawkes_parameters(),
    lr=args.lr,
    weight_decay=args.decay,
)


save_dir = Path(args.save_path)
pattern = f"proposed_{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{neg_tag}{rho_tag}_e???_seed{args.seed}.pt"
matched_files = sorted(save_dir.glob(pattern))
if len(matched_files) > 0:
    recent_file = max(matched_files, key=get_epoch)
    checkpoint = torch.load(recent_file, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    utility_optimizer.load_state_dict(checkpoint["utility_optimizer_state_dict"])
    hawkes_optimizer.load_state_dict(checkpoint["hawkes_optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    print("MODEL LOADED!")


#%%
dataset.get_pair_item_uniform(k=args.contrast_size-1)
train_freq = np.bincount(dataset.trainItem, minlength=dataset.m_item).astype(np.float64)


def static_negatives():
    # matched control: negatives from the static train frequency, redrawn if equal to the positive
    p = train_freq / train_freq.sum()
    pos = dataset.hot_item_list.astype(np.int64)[:, None]
    negs = np.random.choice(dataset.m_item, size=(len(pos), args.contrast_size-1), p=p)
    for _ in range(20):
        clash = negs == pos
        if not clash.any():
            break
        negs[clash] = np.random.choice(dataset.m_item, size=int(clash.sum()), p=p)
    return negs


def epoch_negatives():
    # hot-event negatives for the density-ratio loss; uniform ones are redrawn every batch instead
    if count_pop is not None:
        return count_pop.sample(dataset.hot_event_time_list, dataset.hot_item_list, args.contrast_size-1), None
    if args.neg_sampler == "static":
        return static_negatives(), None
    if args.neg_sampler == "uniform":
        return None, None
    return sample_epoch_negatives(
        snapshot=make_prior_snapshot(model),
        train_events=dataset.train_hot_events,
        num_items=dataset.m_item,
        num_negatives=args.contrast_size-1,
        history_events=dataset.all_events,
        return_log_q=True,
    )


hot_negs, hot_log_q = epoch_negatives()


while epoch < args.epochs:
    epoch += 1
    torch.cuda.empty_cache()
    model.train()
    np.random.shuffle(hot_idxs)
    epoch_user_loss = 0.0
    epoch_item_loss = 0.0


    for idx in range(batch_num):
        user_loss = torch.zeros(1).to(args.device)
        hot_sample_idx = hot_idxs[hot_mini_batch*idx : (idx + 1)*hot_mini_batch]


        """USER"""
        # density-ratio loss: sequential backbones only train on hot events (real history)
        hot_anchor_user = torch.tensor(dataset.hot_user_list[hot_sample_idx], dtype=torch.long, device=args.device)
        hot_pos_item = torch.tensor(dataset.hot_pos_item_list[hot_sample_idx], dtype=torch.long, device=args.device)
        anchor_hist_items = torch.tensor(dataset.train_hist_item_list[hot_sample_idx], dtype=torch.long, device=args.device)

        neg_source = dataset.hot_neg_item_list if args.neg_sampler == "uniform" else hot_negs
        hot_neg_item = torch.tensor(neg_source[hot_sample_idx], dtype=torch.long, device=args.device)
        pos_score = score_pair(model, hot_pos_item, anchor_hist_items, hot_anchor_user)
        neg_score = score_pair(model, hot_neg_item, anchor_hist_items, hot_anchor_user)
        if learn_rho:
            # log-ratio against q = pi_hat: f* + (rho_u - 1) * log(N pi_hat(v|t)) (up to a per-event constant)
            log_q = torch.tensor(hot_log_q[hot_sample_idx], device=args.device)
            rho_shift = model.user_rho(hot_anchor_user) - 1.0
            pos_score = pos_score + rho_shift * log_q[:, :1]
            neg_score = neg_score + rho_shift * log_q[:, 1:]
        user_loss += -(F.logsigmoid(pos_score) + F.logsigmoid(-neg_score).sum(-1, keepdim=True)).mean()
        epoch_user_loss += user_loss.item()

        utility_optimizer.zero_grad()
        user_loss.backward()
        utility_optimizer.step()


        if count_pop is not None:
            continue    # nothing to fit: no popularity loss

        """ITEM"""
        # popularity loss ell_pop still pools hot + cold events, since it only needs item-event times
        cold_sample_idx = cold_idxs[cold_mini_batch*idx : (idx + 1)*cold_mini_batch]
        cold_pos_item = torch.tensor(dataset.cold_pos_item_list[cold_sample_idx], dtype=torch.long, device=args.device)
        pos_item = torch.cat([cold_pos_item, hot_pos_item], dim=0)

        hot_neg_item = torch.tensor(dataset.hot_neg_item_list[hot_sample_idx], dtype=torch.long, device=args.device)
        cold_neg_item = torch.tensor(dataset.cold_neg_item_list[cold_sample_idx], dtype=torch.long, device=args.device)
        neg_item = torch.cat([cold_neg_item, hot_neg_item], dim=0)

        # time since each past event of every item in the batch, seen from the positive's event time
        pos_time = np.concatenate([dataset.cold_event_time_list[cold_sample_idx], dataset.hot_event_time_list[hot_sample_idx]])

        batch_items = torch.concat([pos_item.unsqueeze(-1), neg_item], -1).reshape(pos_item.shape[0], -1)
        batch_time_delta, batch_time_mask = history.elapsed(batch_items, pos_time[:, None])

        logits = model.prior(batch_items, batch_time_delta, batch_time_mask)
        log_logits = torch.log(logits + 1e-9)
        item_loss = -nn.functional.log_softmax(log_logits, dim=-1)[:, 0].mean()
        epoch_item_loss += item_loss.item()

        hawkes_optimizer.zero_grad()
        item_loss.backward()
        hawkes_optimizer.step()

        dataset.get_pair_item_uniform(k=args.contrast_size-1)



    print(f"[Epoch {epoch:>4d} Train Loss] user: {epoch_user_loss / batch_num:.4f} / item: {epoch_item_loss / batch_num:.4f}")


    if epoch % 100 == 0:
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "utility_optimizer_state_dict": utility_optimizer.state_dict(),
            "hawkes_optimizer_state_dict": hawkes_optimizer.state_dict(),
            "loss": epoch_user_loss,
        }, f"{args.save_path}/proposed_{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{neg_tag}{rho_tag}_e{epoch}_seed{args.seed}.pt")


    if epoch % args.pair_reset_interval == 0:
        print("Reset negative users")
        hot_negs, hot_log_q = epoch_negatives()
        if learn_rho:
            rho_all = model.user_rho(torch.arange(dataset.n_user, device=args.device)).detach().squeeze(-1)
            print(f"rho_u: mean {rho_all.mean():.3f} std {rho_all.std():.3f} min {rho_all.min():.3f} max {rho_all.max():.3f}")
            if wandb_login:
                wandb_var.log({"rho_mean": rho_all.mean().item(), "rho_std": rho_all.std().item()})


if epoch % args.evaluate_interval == 0:
    pred_list, gt_list = [], []
    model.eval()
    with torch.no_grad():
        mu, alpha, beta = model.prior_parameters_from_embeddings()

    for (user, item), pos_time_val in dataset.valid_user_item_time.items():
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        user_t = torch.tensor([user], dtype=torch.long, device=args.device)

        with torch.no_grad():
            resid = score_all(model, hist_item_t, user_t).squeeze(0)

        item_logits_list = []
        for idx2 in range(dataset.m_item // args.batch_size + 1):
            item_idx = all_item_idxs[idx2 * args.batch_size: (idx2 + 1) * args.batch_size]
            if len(item_idx) == 0:
                continue

            batch_time_delta, batch_time_mask = history.elapsed(item_idx, pos_time_val)
            time_intensity = (torch.exp(-beta * batch_time_delta) * batch_time_mask).sum(-1, keepdim=True)
            logits = (mu[item_idx] + alpha[item_idx] * time_intensity.squeeze(-1)).flatten()
            item_logits_list.append(logits)

        item_logits = torch.concat(item_logits_list)
        item_log_prob = torch.log(item_logits + 1e-12) - torch.log(item_logits.sum() + 1e-12)
        if count_pop is not None:
            item_log_prob = count_pop.log_prob(pos_time_val)
        pred = (item_log_prob * args.eta * model.user_rho(user_t).squeeze().detach() + resid * (1-args.eta)).cpu()

        exclude_items = list(dataset._allPos[user])
        pred[exclude_items] = -9999
        _, pred_k = torch.topk(pred, k=max(args.topks))
        pred_list.append(pred_k.cpu())
        gt_list.append([item])

    valid_results = computeTopNAccuracy(gt_list, pred_list, args.topks)

    print(dict(zip([f"valid_precision_{k}_{epoch}" for k in args.topks], valid_results[0])))
    print(dict(zip([f"valid_recall_{k}_{epoch}" for k in args.topks], valid_results[1])))
    print(dict(zip([f"valid_ndcg_{k}_{epoch}" for k in args.topks], valid_results[2])))
    print(dict(zip([f"valid_mrr_{k}_{epoch}" for k in args.topks], valid_results[3])))

    if wandb_login:
        wandb_var.log(dict(zip([f"valid_precision_{k}_{epoch}" for k in args.topks], valid_results[0])))
        wandb_var.log(dict(zip([f"valid_recall_{k}_{epoch}" for k in args.topks], valid_results[1])))
        wandb_var.log(dict(zip([f"valid_ndcg_{k}_{epoch}" for k in args.topks], valid_results[2])))
        wandb_var.log(dict(zip([f"valid_mrr_{k}_{epoch}" for k in args.topks], valid_results[3])))


pred_list, gt_list = [], []
model.eval()
with torch.no_grad():
    mu, alpha, beta = model.prior_parameters_from_embeddings()

for (user, item), pos_time_val in dataset.test_user_item_time.items():
    hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
    hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
    user_t = torch.tensor([user], dtype=torch.long, device=args.device)

    with torch.no_grad():
        resid = score_all(model, hist_item_t, user_t).squeeze(0)

    item_logits_list = []
    for idx2 in range(dataset.m_item // args.batch_size + 1):
        item_idx = all_item_idxs[idx2 * args.batch_size: (idx2 + 1) * args.batch_size]
        if len(item_idx) == 0:
            continue

        batch_time_delta, batch_time_mask = history.elapsed(item_idx, pos_time_val)
        time_intensity = (torch.exp(-beta * batch_time_delta) * batch_time_mask).sum(-1, keepdim=True)
        logits = (mu[item_idx] + alpha[item_idx] * time_intensity.squeeze(-1)).flatten()
        item_logits_list.append(logits)

    item_logits = torch.concat(item_logits_list)
    item_log_prob = torch.log(item_logits + 1e-12) - torch.log(item_logits.sum() + 1e-12)
    if count_pop is not None:
        item_log_prob = count_pop.log_prob(pos_time_val)

    pred = (item_log_prob * args.eta * model.user_rho(user_t).squeeze().detach() + resid * (1-args.eta)).cpu()

    exclude_items = list(dataset._allPos[user])
    pred[exclude_items] = -9999
    _, pred_k = torch.topk(pred, k=max(args.topks))
    pred_list.append(pred_k.cpu())
    gt_list.append([item])

test_results = computeTopNAccuracy(gt_list, pred_list, args.topks)
all_results = {"test": test_results}

print(dict(zip([f"test_precision_{k}_{epoch}" for k in args.topks], test_results[0])))
print(dict(zip([f"test_recall_{k}_{epoch}" for k in args.topks], test_results[1])))
print(dict(zip([f"test_ndcg_{k}_{epoch}" for k in args.topks], test_results[2])))
print(dict(zip([f"test_mrr_{k}_{epoch}" for k in args.topks], test_results[3])))

if wandb_login:
    wandb_var.log(dict(zip([f"test_precision_{k}_{epoch}" for k in args.topks], test_results[0])))
    wandb_var.log(dict(zip([f"test_recall_{k}_{epoch}" for k in args.topks], test_results[1])))
    wandb_var.log(dict(zip([f"test_ndcg_{k}_{epoch}" for k in args.topks], test_results[2])))
    wandb_var.log(dict(zip([f"test_mrr_{k}_{epoch}" for k in args.topks], test_results[3])))


if args.debiased_eval == "true":
    eval_datasets = [
        ("head_overall", dataset.test_head_overall_dict),
        ("head_recent_3d", dataset.test_head_recent_3d_dict),
        ("head_recent_7d", dataset.test_head_recent_7d_dict),
        ("tail_overall", dataset.test_tail_overall_dict),
        ("tail_recent_3d", dataset.test_tail_recent_3d_dict),
        ("tail_recent_7d", dataset.test_tail_recent_7d_dict),
    ]


    for (split_name, data_split) in eval_datasets:
        pred_list, gt_list = [], []
        model.eval()

        for (user, item), pos_time_val in dataset.set_to_pair(data_split, dataset.time_dict, dataset.time_unit).items():
            hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [pos_time_val]), args.max_seq_len)
            hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
            user_t = torch.tensor([user], dtype=torch.long, device=args.device)

            with torch.no_grad():
                resid = score_all(model, hist_item_t, user_t).squeeze(0)

            item_logits_list = []
            for idx2 in range(dataset.m_item // args.batch_size + 1):
                item_idx = all_item_idxs[idx2 * args.batch_size: (idx2 + 1) * args.batch_size]
                if len(item_idx) == 0:
                    continue

                batch_time_delta, batch_time_mask = history.elapsed(item_idx, pos_time_val)
                time_intensity = (torch.exp(-beta * batch_time_delta) * batch_time_mask).sum(-1, keepdim=True)
                logits = (mu[item_idx] + alpha[item_idx] * time_intensity.squeeze(-1)).flatten()
                item_logits_list.append(logits)

            item_logits = torch.concat(item_logits_list)
            item_log_prob = torch.log(item_logits + 1e-12) - torch.log(item_logits.sum() + 1e-12)
            if count_pop is not None:
                item_log_prob = count_pop.log_prob(pos_time_val)
            pred = (item_log_prob * args.eta * model.user_rho(user_t).squeeze().detach() + resid * (1-args.eta)).cpu()

            exclude_items = list(dataset._allPos[user])
            pred[exclude_items] = -9999
            _, pred_k = torch.topk(pred, k=max(args.topks))
            pred_list.append(pred_k.cpu())
            gt_list.append([item])

        test_results = computeTopNAccuracy(gt_list, pred_list, args.topks)
        all_results[split_name] = test_results

        print(dict(zip([f"test_{split_name}_precision_{k}_{epoch}" for k in args.topks], test_results[0])))
        print(dict(zip([f"test_{split_name}_recall_{k}_{epoch}" for k in args.topks], test_results[1])))
        print(dict(zip([f"test_{split_name}_ndcg_{k}_{epoch}" for k in args.topks], test_results[2])))
        print(dict(zip([f"test_{split_name}_mrr_{k}_{epoch}" for k in args.topks], test_results[3])))

        if wandb_login:
            wandb_var.log(dict(zip([f"test_{split_name}_precision_{k}_{epoch}" for k in args.topks], test_results[0])))
            wandb_var.log(dict(zip([f"test_{split_name}_recall_{k}_{epoch}" for k in args.topks], test_results[1])))
            wandb_var.log(dict(zip([f"test_{split_name}_ndcg_{k}_{epoch}" for k in args.topks], test_results[2])))
            wandb_var.log(dict(zip([f"test_{split_name}_mrr_{k}_{epoch}" for k in args.topks], test_results[3])))


save_popmodel_results(args, epoch, all_results)

if wandb_login:
    wandb_var.finish()
