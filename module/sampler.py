import math
import torch
import numpy as np
from dataclasses import dataclass


def sample_epoch_negatives(
    snapshot,
    train_events,
    num_items,
    num_negatives,
    history_events=None,
    return_log_q=False,
):
    """
    Pre-sample negatives for every training event from a frozen Hawkes snapshot,
    following pi(v|t) = lambda_v(t) / sum_k lambda_k(t) with lambda_v(t) = mu_v + alpha_v * excitation_v(t).

    Instead of recomputing the full intensity at every event, the mixture is sampled by first
    choosing base (prob ~ mu mass) vs excitation (prob ~ decayed alpha mass) and then sampling an
    item from whichever branch was picked. The excitation branch decays with a single running
    factor g = exp(-beta * elapsed_time), so past contributions can be rescaled in O(1) instead of
    being recomputed per item, and per-item excitation weights are tracked in a Fenwick tree for
    O(log num_items) weighted sampling.

    history_events: (item, time) of every observed event, sorted by time. The excitation at time t
    sums over all of them with time < t, exactly as the Hawkes intensity used in the popularity loss
    and at inference. Defaults to the train_events themselves.

    return_log_q: also return log(N * q(v|t)) of the positive and every negative, shape
    [events, 1 + num_negatives], where q is the snapshot intensity normalised over all items.
    """
    negatives = np.empty((len(train_events), num_negatives), dtype=np.int64)
    log_q = np.zeros((len(train_events), num_negatives + 1), dtype=np.float32)
    if len(train_events) == 0:
        return (negatives, log_q) if return_log_q else negatives
    if history_events is None:
        history_events = [(item, t) for (_, item, t) in train_events]
    tree = FenwickTree(num_items)
    c_weights = np.zeros(num_items, dtype=np.float64)
    total_c = 0.0
    g = 1.0
    prev_time = min(float(train_events[0][2]), float(history_events[0][1]))

    def sample_one_excluding(pos_item: int, rho: float) -> int:
        # rejection sampling: redraw if the sampled negative happens to be the positive item
        for _ in range(20):
            if np.random.rand() < rho or total_c <= 0.0:
                candidate = snapshot.base_sampler.sample()
            else:
                mass = np.random.rand() * tree.total()
                candidate = tree.sample(mass)
            if candidate != pos_item:
                return int(candidate)
        # prior mass too concentrated on pos_item after 20 tries, fall back to plain uniform
        candidate = np.random.randint(0, num_items - 1)
        candidate += candidate >= pos_item
        return int(candidate)

    def advance_to(t):
        # decay every stored contribution up to time t; once g gets small the stored weights are
        # rescaled by g and g is reset to 1, so the decay never underflows (it used to be clipped
        # at 1e-12, after which the excitation term silently vanished)
        nonlocal g, total_c, prev_time
        delta = t - prev_time
        if delta > 0.0:
            g *= math.exp(-snapshot.beta * delta)
            prev_time = t
        if g < 1e-6:
            c_weights[:] *= g
            total_c = float(c_weights.sum())
            tree.rebuild(c_weights)
            g = 1.0

    h, n_hist = 0, len(history_events)
    for idx, (_, item, t) in enumerate(train_events):
        t = float(t)
        # every event strictly before t contributes to the excitation
        while h < n_hist and float(history_events[h][1]) < t:
            past_item, past_t = history_events[h]
            advance_to(float(past_t))
            delta_c = snapshot.alpha[past_item] / g
            c_weights[past_item] += delta_c
            total_c += delta_c
            tree.add(past_item, delta_c)
            h += 1
        advance_to(t)

        excitation_mass = g * total_c
        rho = snapshot.base_mass / (snapshot.base_mass + excitation_mass)
        for j in range(num_negatives):
            negatives[idx, j] = sample_one_excluding(item, rho)
        if return_log_q:
            items = np.concatenate([[item], negatives[idx]])
            q = (snapshot.mu[items] + g * c_weights[items]) / (snapshot.base_mass + excitation_mass)
            log_q[idx] = np.log(num_items * q)

    return (negatives, log_q) if return_log_q else negatives


class FenwickTree:
    """Fenwick (binary indexed) tree over item weights, used for weighted sampling of the excitation term."""

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self.tree = np.zeros(self.size + 1, dtype=np.float64)

    def rebuild(self, weights: np.ndarray) -> None:
        # O(n) construction of the tree from per-item weights
        self.tree[:] = 0.0
        self.tree[1:] = weights
        for i in range(1, self.size + 1):
            j = i + (i & -i)
            if j <= self.size:
                self.tree[j] += self.tree[i]

    def add(self, index: int, delta: float) -> None:
        i = int(index) + 1
        while i <= self.size:
            self.tree[i] += delta
            i += i & -i

    def total(self) -> float:
        return float(self.prefix_sum(self.size - 1))

    def prefix_sum(self, index: int) -> float:
        i = int(index) + 1
        s = 0.0
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def sample(self, mass: float) -> int:
        # binary search over the tree for the smallest index whose prefix sum reaches `mass`
        if mass < 0.0 or mass >= self.total() + 1e-9:
            raise ValueError("mass must be in [0, total)")
        idx = 0
        bit_mask = 1 << (self.size.bit_length() - 1)
        running = 0.0
        while bit_mask != 0:
            nxt = idx + bit_mask
            if nxt <= self.size and running + self.tree[nxt] <= mass:
                idx = nxt
                running += self.tree[nxt]
            bit_mask >>= 1
        return min(idx, self.size - 1)


@torch.no_grad()
def make_prior_snapshot(model):
    # freeze the current mu/alpha/beta estimates into a lightweight numpy snapshot for sampling
    model.eval()
    mu_t, alpha_t, beta_t = model.prior_parameters_from_embeddings()
    mu = mu_t.detach().cpu().numpy().astype(np.float64)
    alpha = alpha_t.detach().cpu().numpy().astype(np.float64)
    beta = float(beta_t.detach().cpu().item())
    base_mass = float(mu.sum())
    return PriorSnapshot(
        mu=mu,
        alpha=alpha,
        beta=beta,
        base_mass=base_mass,
        base_sampler=BaseSampler(mu),
    )


class BaseSampler:
    """CDF sampler for the frozen base distribution p_base(v) ~ mu_v."""

    def __init__(self, weights: np.ndarray) -> None:
        weights = np.asarray(weights, dtype=np.float64)
        if weights.ndim != 1:
            raise ValueError("weights must be a 1D array")
        total = float(weights.sum())
        if total <= 0.0:
            raise ValueError("weights must sum to a positive value")
        self.cdf = np.cumsum(weights / total)
        self.cdf[-1] = 1.0

    def sample(self) -> int:
        u = np.random.rand()
        return int(np.searchsorted(self.cdf, u, side="right"))


@dataclass
class PriorSnapshot:
    mu: np.ndarray
    alpha: np.ndarray
    beta: float
    base_mass: float
    base_sampler: BaseSampler
