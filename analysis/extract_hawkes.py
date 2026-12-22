# Copy only the Hawkes tensors out of the proposed (exact sampler) checkpoints, for eval_ablation.py.
#   python analysis/extract_hawkes.py SRC_WEIGHTS OUT_WEIGHTS
# writes OUT_WEIGHTS/{dataset}/hawkes_from_ours/{model}_seed{seed}.pt
import os
import sys
import torch

src, out = sys.argv[1:3]
TIME_SPAN = {"micro_video": 512, "ml-1m": 2048, "kuairand": 2048}
PREFIXES = ("p_item_embedding.", "base_net.", "excitation_net.", "log_beta")
for d, ts in TIME_SPAN.items():
    os.makedirs(f"{out}/{d}/hawkes_from_ours", exist_ok=True)
    for m in ("mf", "grurec", "sasrec", "tisasrec", "fearec", "bsarec"):
        tag = f"_ts{ts}" if m == "tisasrec" else ""
        for s in range(1, 5):
            ckpt = torch.load(f"{src}/{d}/proposed_{m}_tau0.1_h1000_exact{tag}_e500_seed{s}.pt", map_location="cpu")
            part = {k: v.clone() for k, v in ckpt["model_state_dict"].items() if k.startswith(PREFIXES)}
            torch.save(part, f"{out}/{d}/hawkes_from_ours/{m}_seed{s}.pt")
            print(d, m, s, len(part))
