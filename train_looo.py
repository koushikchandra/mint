"""Leave-one-organ-out: train on the other organs, test on the held-out one.

    python train_looo.py --splits_root data/looo_splits --seed 1

Expects <splits_root>/splits/{train,test}_<organ>.csv and <splits_root>/genes_<organ>.json.
"""
import os
import random

from mint.data import load_genes, read_split
from mint.engine import base_parser, prepare_run_dir, run_folds, set_seed, train_fold
from mint.evaluation import train_val_split


def main():
    p = base_parser(__doc__)
    p.set_defaults(eval_step=2, save_root="results/looo/mint")
    p.add_argument("--splits_root", default="data/looo_splits")
    p.add_argument("--folds", nargs="+", default=["breast", "pancreas", "prostate", "skin"])
    args = p.parse_args()
    split_dir = os.path.join(args.splits_root, "splits")
    save_dir = prepare_run_dir(args, f"LOOO_seed{args.seed}")
    set_seed(args.seed)

    def run_one(fold, fold_dir):
        outer_train, test = read_split(split_dir, fold)
        genes = load_genes(os.path.join(args.splits_root, f"genes_{fold}.json"))
        train, val = train_val_split(outer_train, args.seed + sum(map(ord, fold)), args.val_fraction)
        return train_fold(args, train, val, test, genes, fold_dir, random.shuffle)

    run_folds(save_dir, args.folds, run_one)


if __name__ == "__main__":
    main()
