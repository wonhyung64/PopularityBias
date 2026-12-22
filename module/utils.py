import re
import sys
import torch
import random
import argparse
import numpy as np


# every training script logs its runs to this wandb project
WANDB_PROJECT = "PopularityBias"


def parse_args():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--data-path', type=str, default='./data',
                        help='the path to dataset')
    parser.add_argument('--cred-path', type=str, default='./assets',
                        help='the path to credential')
    parser.add_argument('--weights-path', type=str, default='./weights',
                        help='the path to credential')
    parser.add_argument('--device', type=str, default='none')
    parser.add_argument('--topks', type=list, default=[10, 20, 50, 100])
    parser.add_argument('--debiased-eval', type=str, default="true")
    parser.add_argument('--evaluate-interval', type=int, default=500)

    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--dataset', type=str,default='micro_video',
                        help="available datasets: ['micro_video', 'kuairand', 'ml-1m']")
    parser.add_argument('--time-unit', type=str, default="d")
    parser.add_argument('--pair-reset-interval', type=int, default=5)
    parser.add_argument('--model-name', type=str, default="mf")
    parser.add_argument('--batch-size', type=int,default=32384)
    parser.add_argument('--recdim', type=int,default=128,)
    parser.add_argument('--lr', type=float,default=0.001,)
    parser.add_argument('--decay', type=float,default=0.,)
    parser.add_argument('--epochs', type=int,default=500)
    parser.add_argument('--contrast-size', type=int, default=16)
    parser.add_argument('--depth', type=int, default=0)
    parser.add_argument('--max-seq-len', type=int, default=50)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--n-heads', type=int, default=1)
    parser.add_argument('--time-span', type=int, default=512)
    parser.add_argument('--alpha', type=float, default=0.5)
    parser.add_argument('--c', type=int, default=3)

    # tau: contrastive temperature, eta: inference-time popularity calibration weight
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--eta', type=float, default=0.5)
    # number of most recent past events per item that enter the Hawkes intensity
    parser.add_argument('--pop-hist-len', type=int, default=1000)
    # popularity model behind the negatives and the inference score: hawkes (proposed), static = training
    # frequency, window = frequency in the last --pop-window time units before t, uniform = no popularity at all
    # (module/count_popularity.py)
    parser.add_argument('--pop-model', type=str, default="hawkes", choices=["hawkes", "static", "window", "uniform"])
    parser.add_argument('--pop-window', type=float, default=3.0)
    # pseudo-count per item of the window model (1e-9 = the paper's definition)
    parser.add_argument('--pop-smooth', type=float, default=1e-9)
    # learn a per-user popularity exponent rho_u: lambda_uv = lambda_u * pi0(v|t)^rho_u * exp(f*)
    parser.add_argument('--learn-rho', type=str, default="false")
    # negatives of the density-ratio loss (matched control, debiased_seq_rec.py only): hawkes = pi_hat(v|t)
    # (the proposed method), uniform = 1/N, static = train frequency. Everything else (the Hawkes
    # popularity model, its loss, the score and the inference-time omega * log pi_hat) is unchanged.
    # where a vanilla checkpoint comes from (eval_vanilla.py): "here" = trained by this repo (weights/{dataset}/),
    # "ldr_rec_anova" = copied from ~/Github/ldr_rec_anova/weights (weights/{dataset}/from_ldr_rec_anova/)
    parser.add_argument('--vanilla-source', type=str, default="here", choices=["here", "ldr_rec_anova"])
    parser.add_argument('--neg-sampler', type=str, default="hawkes", choices=["hawkes", "uniform", "static"])


    if hasattr(sys, "ps1"):
        # interactive session (notebook/REPL): there are no CLI args, use the defaults
        return parser.parse_args([])
    # in a script, an unknown or misspelled argument must stop the run, not fall back to defaults
    return parser.parse_args()


def set_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def set_device(device="none"):
    if device == "none":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

    return device


def get_epoch(path):
    # extract the epoch number from a checkpoint filename like "..._e120_seed0.pt"
    match = re.search(r"_e(\d+)_", path.name)
    return int(match.group(1)) if match else -1


def window_tag(args):
    """window3 = 3 time units with the default smoothing, window3s1 = pseudo-count 1"""
    return f"window{args.pop_window:g}" + ("" if args.pop_smooth == 1e-9 else f"s{args.pop_smooth:g}")


def sampler_tag(args):
    """checkpoint tag of the negative sampler: _exact (Hawkes, the proposed method) or _neg<name> (matched control)"""
    if getattr(args, "pop_model", "hawkes") != "hawkes":
        return "_pop" + (window_tag(args) if args.pop_model == "window" else args.pop_model)
    neg_sampler = getattr(args, "neg_sampler", "hawkes")
    return "_exact" if neg_sampler == "hawkes" else f"_neg{neg_sampler}"
