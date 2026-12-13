# rho_u figures for the Results note (Mac only).
#   python analysis/plot_rho.py <checkpoint.pt or rho.npy> <training log> <figure path> [dataset]
# Reads rho_u = exp(user_log_rho) from a --learn-rho=true checkpoint, the user head share from the
# training data (same definition as eval_user_conformity.py), and the "rho_u: mean ..." lines of the log.
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from module.dataset import UserItemTime

src, log_path, fig_path = sys.argv[1:4]
dataset_name = sys.argv[4] if len(sys.argv) > 4 else "kuairand"
if src.endswith(".npy"):
    rho = np.load(src)
else:
    import torch
    rho = np.exp(torch.load(src, map_location="cpu")["model_state_dict"]["user_log_rho.weight"].numpy().ravel())

d = UserItemTime("./data", dataset_name, "d", 50)
train_count = np.bincount(d.trainItem, minlength=d.m_item)
is_head = train_count > np.quantile(train_count, 0.8)
user_total = np.bincount(d.trainUser, minlength=d.n_user)
user_head = np.bincount(d.trainUser, weights=is_head[d.trainItem].astype(float), minlength=d.n_user)
m = user_total > 0
h = user_head[m] / user_total[m]
r = rho[m]

traj = [tuple(map(float, x)) for x in re.findall(r"rho_u: mean ([\d.]+) std ([\d.]+) min ([\d.]+) max ([\d.]+)", open(log_path).read())]
traj = np.array(traj)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(r, bins=60, color="#257de0")
axes[0].axvline(1, color="#6b6b6b", lw=1, ls="--")
axes[0].set_xlabel("rho_u"); axes[0].set_ylabel("users"); axes[0].set_title("rho_u distribution")

q = np.quantile(h, np.linspace(0, 1, 11))
g = np.clip(np.digitize(h, q[1:-1]), 0, 9)
mean = [r[g == i].mean() for i in range(10)]
lo = [np.quantile(r[g == i], 0.1) for i in range(10)]
hi = [np.quantile(r[g == i], 0.9) for i in range(10)]
x = [h[g == i].mean() for i in range(10)]
axes[1].fill_between(x, lo, hi, color="#257de0", alpha=0.2, lw=0, label="10-90%")
axes[1].plot(x, mean, marker="o", color="#257de0", label="mean")
axes[1].set_xlabel("user head share (train)"); axes[1].set_ylabel("rho_u")
axes[1].set_title(f"rho_u by head-share decile, r = {np.corrcoef(r, h)[0, 1]:.2f}")
axes[1].legend(frameon=False)

if len(traj):
    epochs = 5 * np.arange(1, len(traj) + 1)
    axes[2].plot(epochs, traj[:, 0], color="#257de0", label="mean")
    axes[2].plot(epochs, traj[:, 2], color="#f47230", label="min")
    axes[2].plot(epochs, traj[:, 3], color="#00b894", label="max")
    axes[2].set_xlabel("epoch"); axes[2].set_ylabel("rho_u"); axes[2].set_title("rho_u during training")
    axes[2].legend(frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(fig_path, dpi=150)
print(f"users {m.sum()}, rho mean {r.mean():.3f} std {r.std():.3f}, quantiles 1/50/99% "
      f"{np.quantile(r, [0.01, 0.5, 0.99]).round(3)}, share rho<0.5 {np.mean(r < 0.5):.3f}, share rho>1.5 {np.mean(r > 1.5):.3f}, "
      f"corr(head share) {np.corrcoef(r, h)[0, 1]:.3f}, corr(log activity) {np.corrcoef(r, np.log(user_total[m]))[0, 1]:.3f}")
