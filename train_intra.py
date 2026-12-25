"""Within-organ experiments: cross-validation inside one HEST-bench cohort.

    python train_intra.py --cohort SKCM --seed 1
"""
import glob
import os

import numpy as np

from mint.data import load_genes, read_split
from mint.engine import base_parser, prepare_run_dir, run_folds, set_seed, train_fold
from mint.evaluation import train_val_split


def main():
    p = base_parser(__doc__)
    p.add_argument("--cohort", required=True, help="IDC, PAAD, PRAD or SKCM in the paper")
    p.add_argument("--gene_list", default="var_50genes.json")
    p.add_argument("--meta_root", default=None,
                   help="where <COHORT>/<gene_list> and <COHORT>/splits/ live, if not in source_dataroot")
    args = p.parse_args()
    root = os.path.join(args.meta_root or args.source_dataroot, args.cohort)
    split_dir = os.path.join(root, "splits")
    n_folds = len(glob.glob(os.path.join(split_dir, "train_*.csv")))
    if n_folds == 0:
        raise SystemExit(f"no train_*.csv in {split_dir}")
    genes = load_genes(os.path.join(root, args.gene_list))
    save_dir = prepare_run_dir(args, f"{args.cohort}_seed{args.seed}")
    set_seed(args.seed)

    def run_one(fold, fold_dir):
        outer_train, test = read_split(split_dir, fold)
        train, val = train_val_split(outer_train, args.seed + fold, args.val_fraction)
        return train_fold(args, train, val, test, genes, fold_dir, np.random.shuffle, args.cohort)

    run_folds(save_dir, range(n_folds), run_one)


if __name__ == "__main__":
    main()
