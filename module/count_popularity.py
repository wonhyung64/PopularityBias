import os
import csv
import torch
import numpy as np
from module.utils import window_tag


class CountPopularity:
    """
    Parameter-free popularity models that replace the Hawkes pi_hat(v|t) both in the negative sampling
    and in the inference score (--pop-model). Same definitions as the ablation of the AAAI'27 submission:
      static   pi(v)   ∝ number of training interactions of v (no time dependence)
      window   pi(v|t) ∝ number of interactions of v in [t - window, t) + smooth, over all observed events
               strictly before t (the same history the Hawkes intensity sees)
      uniform  pi(v) = 1/N: no popularity in training or inference. The 2x2 ablation (step 13) uses it as the
               cosine/tau model without popularity-aware negatives; negatives are refreshed as for the others
    window is in args.time_unit (days by default); smooth is 1e-9 there, i.e. items without a recent event
    are practically excluded (larger --pop-smooth values soften this). Negatives equal to the positive are redrawn, as in
    sample_epoch_negatives.
    """
    def __init__(self, kind, dataset, window, device, smooth=1e-9):
        self.kind = kind
        self.window = window
        self.smooth = smooth
        self.device = device
        self.num_items = int(dataset.m_item)
        if kind == "static":
            count = np.bincount(dataset.trainItem, minlength=self.num_items).astype(np.float64)
            self.p = count / count.sum()
            self.static_log_prob = torch.tensor(np.log(self.p + 1e-12), dtype=torch.float32, device=device)
        elif kind == "uniform":
            self.uniform_log_prob = torch.full((self.num_items,), -float(np.log(self.num_items)), device=device)
        elif kind == "window":
            # all_events is sorted by time, so the events of any window are one contiguous slice
            self.items = np.array([v for (v, _) in dataset.all_events], dtype=np.int64)
            self.times = np.array([t for (_, t) in dataset.all_events], dtype=np.float64)
        else:
            raise ValueError(f"unknown popularity model {kind}")

    def _bounds(self, t):
        return np.searchsorted(self.times, t - self.window, side="left"), np.searchsorted(self.times, t, side="left")

    def _draw(self, event_times, k):
        shape = (len(event_times), k)
        if self.kind == "static":
            return np.random.choice(self.num_items, size=shape, p=self.p)
        if self.kind == "uniform":
            return np.random.randint(0, self.num_items, size=shape)
        # mixture: a uniform event of the window (∝ counts) or, with the smoothing mass, a uniform item
        lo, hi = self._bounds(event_times)
        n = (hi - lo)[:, None]
        uniform = np.random.randint(0, self.num_items, size=shape)
        if len(self.items) == 0:
            return uniform
        picked = self.items[np.minimum(lo[:, None] + (np.random.rand(*shape) * n).astype(np.int64), len(self.items) - 1)]
        eps_mass = self.smooth * self.num_items
        return np.where(np.random.rand(*shape) < eps_mass / (eps_mass + n), uniform, picked)

    def sample(self, event_times, pos_items, k):
        event_times = np.asarray(event_times, dtype=np.float64)
        pos = np.asarray(pos_items, dtype=np.int64)[:, None]
        negs = self._draw(event_times, k)
        for _ in range(20):
            clash = negs == pos
            rows = np.flatnonzero(clash.any(1))
            if len(rows) == 0:
                return negs
            negs[rows] = np.where(clash[rows], self._draw(event_times[rows], k), negs[rows])
        # the window holds (almost) only the positive item: uniform over the other items
        clash = negs == pos
        other = np.random.randint(0, self.num_items - 1, size=negs.shape)
        other += other >= pos
        return np.where(clash, other, negs)

    def log_prob(self, t):
        """log pi(v|t) of every item, [num_items]"""
        if self.kind == "static":
            return self.static_log_prob
        if self.kind == "uniform":
            return self.uniform_log_prob
        lo, hi = self._bounds(t)
        count = np.bincount(self.items[lo:hi], minlength=self.num_items) + self.smooth
        return torch.tensor(np.log(count / count.sum()), dtype=torch.float32, device=self.device)


def build_count_popularity(args, dataset):
    """None for the Hawkes model (the proposed method)"""
    if args.pop_model == "hawkes":
        return None
    if args.neg_sampler != "hawkes" or args.learn_rho == "true":
        raise ValueError("--pop-model cannot be combined with --neg-sampler / --learn-rho")
    return CountPopularity(args.pop_model, dataset, args.pop_window, args.device, args.pop_smooth)


def pop_tag(args):
    """name of the popularity model in checkpoint and result files"""
    return window_tag(args) if args.pop_model == "window" else args.pop_model


def save_popmodel_results(args, epoch, results):
    """results: {split: computeTopNAccuracy output}; one row per run in results/popmodel/"""
    row = {"dataset": args.dataset, "model": args.model_name, "pop_model": pop_tag(args), "seed": args.seed,
           "epoch": epoch, "eta": args.eta, "omega": round(args.eta / (1 - args.eta), 6) if args.eta < 1 else "inf"}
    for split, (_, recall, ndcg, _) in results.items():
        for k, r, n in zip(args.topks, recall, ndcg):
            row[f"{split}_recall_{k}"], row[f"{split}_ndcg_{k}"] = r, n
    os.makedirs("./results/popmodel", exist_ok=True)
    path = f"./results/popmodel/{args.dataset}_{args.model_name}_{pop_tag(args)}_eta{args.eta:g}_seed{args.seed}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"saved {path}")
