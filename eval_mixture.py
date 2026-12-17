#%%
# Using omega=0 for tail targets without knowing the target (evaluation only).
# Test events with a tail target are ranked far better by the preference score f* alone (omega = 0), while
# head targets need f* + omega log N pi_hat. Two ways to combine them:
#   MIX   exposure/preference mixture: an interaction comes from the exposure-driven regime
#         p1(v) ∝ pi_hat^omega exp(f*) with probability phi_u and from the preference-driven regime
#         p0(v) ∝ exp(f*) otherwise; rank by p(v) = phi_u p1(v) + (1 - phi_u) p0(v). phi_u = 1 is policy A.
#         phi_u: global phi, or user-level phi * h~_u / mean(h~) (h~ = beta-binomial head share, as GEB), clipped to [0, 1]
#   SLOT  list fusion: the first 10 - k slots from the omega list, the last k from the omega = 0 list (no duplicates)
# (omega, phi) and (omega, k) are chosen on validation Recall@10. Also reports the oracle that uses omega = 0
# exactly for tail targets. Pass the same arguments as in training. PILOT_EVENTS=n evaluates a random subset.
# Results: results/mixture_{dataset}_{model}_seed{seed}.csv
import os
import csv
import torch
import numpy as np
from module.dataset import UserItemTime
from module.event_history import ItemEventHistory
from module.debias import build_debias_model
from module.model import score_all, MODEL_REGISTRY
from module.utils import parse_args, set_seed, set_device

OMEGAS = [0.5, 1.0, 1.5, 2.0]
PHIS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9, 1.0]
SLOTS = [0, 1, 2, 3, 5]
K = 10

args = parse_args()
set_seed(args.seed)
args.device = set_device(args.device)
is_tisasrec = args.model_name == "tisasrec"
weight_file = None
for tag in ["_exact", ""]:
    run_tag = f"{args.model_name}_tau{args.tau}_h{args.pop_hist_len}{tag}" + (f"_ts{args.time_span}" if is_tisasrec else "")
    cand = f"{args.weights_path}/{args.dataset}/proposed_{run_tag}_e{args.epochs}_seed{args.seed}.pt"
    if os.path.exists(cand):
        weight_file = cand
        break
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

# user head share, beta-binomial shrinkage (same as GEB in eval_user_conformity.py)
train_count = np.bincount(dataset.trainItem, minlength=N)
is_head = train_count > np.quantile(train_count, 0.8)
user_total = np.bincount(dataset.trainUser, minlength=dataset.n_user)
user_head = np.bincount(dataset.trainUser, weights=is_head[dataset.trainItem].astype(float), minlength=dataset.n_user)
obs = user_total > 0
h = np.where(obs, user_head / np.maximum(user_total, 1), np.nan)
h_mean = np.nanmean(h)
h = np.nan_to_num(h, nan=h_mean)
n_u = np.maximum(user_total, 1).astype(float)
p_bar = float(np.average(h[obs], weights=n_u[obs]))
inv_n = float(np.mean(1.0 / n_u[obs]))
rho_bb = float(np.clip((np.var(h[obs]) - p_bar * (1 - p_bar) * inv_n) / (p_bar * (1 - p_bar) * (1 - inv_n)), 1e-4, 1 - 1e-4))
m_bb = 1.0 / rho_bb - 1.0
h_eb = (user_total * h + m_bb * h_mean) / (user_total + m_bb)
ratio = h_eb / h_mean

omegas = torch.tensor(OMEGAS, device=args.device).view(-1, 1)
phis = torch.tensor(PHIS, device=args.device).view(1, -1, 1)
n_pilot = int(os.environ.get("PILOT_EVENTS", "0"))
rng = np.random.default_rng(args.seed)


def subset(d):
    items = list(d.items())
    if n_pilot and len(items) > n_pilot:
        items = [items[i] for i in rng.choice(len(items), n_pilot, replace=False)]
    return dict(items)


@torch.no_grad()
def evaluate(user_item_time):
    """per event: rank under MIX (global/user phi) [W, P] x 2, hit under SLOT [W, S], rank at omega=0 and A [W]"""
    out = []
    for (user, item), t in user_item_time.items():
        hist_item_np, hist_time_np = dataset.build_histories(zip([user], [0], [t]), args.max_seq_len)
        hist_item_t = torch.tensor(hist_item_np, dtype=torch.long, device=args.device)
        feat = (torch.tensor(hist_time_np * 24 * 60 * 60, dtype=torch.long, device=args.device) if is_tisasrec
                else torch.tensor([user], dtype=torch.long, device=args.device))
        f = score_all(model, hist_item_t, feat).squeeze(0)
        time_delta, time_mask = history.elapsed(all_items, t)
        intensity = mu + alpha * (torch.exp(-beta * time_delta) * time_mask).sum(-1)
        L = torch.log(N * intensity / intensity.sum())
        exclude = torch.zeros(N, dtype=torch.bool, device=args.device)
        exclude[torch.as_tensor(dataset._allPos[user], dtype=torch.long, device=args.device)] = True
        target_seen = bool(exclude[item])
        exclude[item] = False
        neg_inf = torch.tensor(float("-inf"), device=args.device)

        s1 = torch.where(exclude, neg_inf, f.view(1, -1) + omegas * L.view(1, -1))       # [W, N]
        s0 = torch.where(exclude, neg_inf, f)                                             # [N]
        lp1 = torch.log_softmax(s1, -1)
        lp0 = torch.log_softmax(s0, -1)

        def rank(score):  # rank of the target along the last axis
            return (score > score[..., item:item + 1]).sum(-1)

        phi_g = phis.expand(len(OMEGAS), -1, 1)                                           # [W, P, 1]
        phi_u = (phis * float(ratio[user])).clamp(0, 1).expand(len(OMEGAS), -1, 1)
        mix_g = torch.logaddexp(torch.log(phi_g) + lp1.unsqueeze(1), torch.log1p(-phi_g.clamp(max=1 - 1e-7)) + lp0.view(1, 1, -1))
        mix_u = torch.logaddexp(torch.log(phi_u.clamp(min=1e-7)) + lp1.unsqueeze(1), torch.log1p(-phi_u.clamp(max=1 - 1e-7)) + lp0.view(1, 1, -1))
        r_mix_g, r_mix_u = rank(mix_g), rank(mix_u)                                         # [W, P]
        # SLOT: top (K - k) of the omega list, then the omega=0 list without duplicates
        top1 = torch.topk(s1, K, dim=-1).indices                                          # [W, K]
        top0 = torch.topk(s0, 3 * K).indices                                              # [3K]
        slot_hit = torch.zeros(len(OMEGAS), len(SLOTS), dtype=torch.bool)
        for w in range(len(OMEGAS)):
            for j, k in enumerate(SLOTS):
                head_part = top1[w, :K - k].tolist()
                chosen = set(head_part)
                for v in top0.tolist():
                    if len(chosen) >= K:
                        break
                    chosen.add(v)
                slot_hit[w, j] = item in chosen
        big = torch.full_like(r_mix_g, N)
        out.append({
            "user": user, "item": item,
            "mix_g": big.cpu() if target_seen else r_mix_g.cpu(),
            "mix_u": big.cpu() if target_seen else r_mix_u.cpu(),
            "slot": torch.zeros_like(slot_hit) if target_seen else slot_hit,
            "r0": N if target_seen else int(rank(s0)), "rA": torch.full((len(OMEGAS),), N) if target_seen else rank(s1).cpu(),
        })
    return out


valid = evaluate(subset(dataset.valid_user_item_time))
test = evaluate(subset(dataset.test_user_item_time))
tail_items = {(u, i) for u in dataset.test_tail_overall_dict for i in dataset.test_tail_overall_dict[u]}
head_items = {(u, i) for u in dataset.test_head_overall_dict for i in dataset.test_head_overall_dict[u]}


def hit(ev, key, idx=None):
    x = ev[key] if idx is None else ev[key][idx]
    return float(x) if key == "slot" else float(x < K)


def recall(evs, key, idx):
    return float(np.mean([hit(e, key, idx) for e in evs])) if evs else float("nan")


rows = []
test_t = [e for e in test if (e["user"], e["item"]) in tail_items]
test_h = [e for e in test if (e["user"], e["item"]) in head_items]
for key, grid in [("mix_g", PHIS), ("mix_u", PHIS), ("slot", SLOTS)]:
    for w, omega in enumerate(OMEGAS):
        for j, g in enumerate(grid):
            idx = (w, j)
            rows.append({"method": {"mix_g": "MIX global phi", "mix_u": "MIX user phi", "slot": "SLOT"}[key],
                         "omega": omega, "param": g, "valid_recall_10": round(recall(valid, key, idx), 4),
                         "test_recall_10": round(recall(test, key, idx), 4), "head_recall_10": round(recall(test_h, key, idx), 4),
                         "tail_recall_10": round(recall(test_t, key, idx), 4)})
# reference: A at each omega and omega = 0, and the oracle (omega = 0 exactly for tail targets)
for w, omega in enumerate(OMEGAS):
    rows.append({"method": "A", "omega": omega, "param": "", "valid_recall_10": round(float(np.mean([e["rA"][w] < K for e in valid])), 4),
                 "test_recall_10": round(float(np.mean([e["rA"][w] < K for e in test])), 4),
                 "head_recall_10": round(float(np.mean([e["rA"][w] < K for e in test_h])), 4),
                 "tail_recall_10": round(float(np.mean([e["rA"][w] < K for e in test_t])), 4)})
best_A = max([r for r in rows if r["method"] == "A"], key=lambda r: r["valid_recall_10"])
wA = OMEGAS.index(best_A["omega"])
oracle = np.mean([(e["r0"] < K) if (e["user"], e["item"]) in tail_items else (e["rA"][wA] < K) for e in test])
rows.append({"method": "oracle (omega=0 on tail targets)", "omega": best_A["omega"], "param": "", "valid_recall_10": "",
             "test_recall_10": round(float(oracle), 4), "head_recall_10": best_A["head_recall_10"],
             "tail_recall_10": round(float(np.mean([e["r0"] < K for e in test_t])), 4)})

print(f"events valid {len(valid)} test {len(test)} (tail {len(test_t)}, head {len(test_h)})")
for method in ["A", "MIX global phi", "MIX user phi", "SLOT"]:
    cand = [r for r in rows if r["method"] == method]
    b = max(cand, key=lambda r: r["valid_recall_10"])
    print(f"{method}: omega={b['omega']} param={b['param']} valid={b['valid_recall_10']} test={b['test_recall_10']} "
          f"head={b['head_recall_10']} tail={b['tail_recall_10']}")
print(f"oracle: test={rows[-1]['test_recall_10']} tail={rows[-1]['tail_recall_10']}")

os.makedirs("./results", exist_ok=True)
suffix = "_pilot" if n_pilot else ""
with open(f"./results/mixture_{args.dataset}_{args.model_name}{suffix}_seed{args.seed}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
