"""Mean +/- SD tables and paired significance tests.

    python analysis/summarize.py results/hvg50
    python analysis/summarize.py results/hvg100 --check reference_results/mint_per_seed.csv

Folds are averaged within a seed; mean and sample SD are then taken over seeds. For
leave-one-organ-out runs each held-out organ is its own column.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from common import LABELS, fold_results, methods


def load(root):
    rows = []
    for m in methods(root):
        for cohort, seed, r in fold_results(root, m):
            rows.append({"method": m, "cohort": r["fold"] if cohort == "LOOO" else cohort,
                         "seed": seed, "fold": str(r["fold"]), "PCC": r["pearson_mean"],
                         "MSE": r["mse"], "MAE": r["mae"]})
    if not rows:
        raise SystemExit(f"no finished folds under {root}")
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--check", metavar="CSV", help="compare MINT with the paper's per-seed PCC")
    a = p.parse_args()
    df = load(a.root)
    per_seed = df.groupby(["method", "cohort", "seed"], sort=False)[["PCC", "MSE", "MAE"]].mean()
    g = per_seed.groupby(["method", "cohort"], sort=False)
    mean, sd, n = g.mean(), g.std(), g.size()
    for metric in ("PCC", "MSE", "MAE"):
        table = pd.Series({i: f"{mean.loc[i, metric]:.3f} ± {sd.loc[i, metric]:.3f}"
                           for i in mean.index})
        print(f"\n{metric}\n{table.unstack().rename(index=LABELS).to_string()}")
    print(f"\nseeds per cell: {n.min()}" + (f" to {n.max()}" if n.min() != n.max() else ""))

    if "mint" in set(df.method) and df.method.nunique() > 1:
        wide = df.pivot_table(index=["cohort", "fold", "seed"], columns="method", values="PCC")
        print("\nMINT vs baselines, paired by cohort x fold x seed (two-sided Wilcoxon)")
        for m in wide.columns.drop("mint"):
            pair = wide[["mint", m]].dropna()
            d = pair["mint"] - pair[m]
            pv = wilcoxon(d).pvalue if len(d) and np.any(d != 0) else float("nan")
            print(f"  {LABELS.get(m, m):10s} dPCC {d.mean():+.3f}  p = {pv:.1e}  "
                  f"wins {(d > 0).sum()}/{len(d)}")

    if a.check:
        panel = os.path.basename(os.path.normpath(a.root))
        ref = pd.read_csv(a.check).query("panel == @panel")
        if ref.empty:
            raise SystemExit(f"{a.check} has no reference for panel {panel!r}")
        print(f"\nMINT PCC vs the paper's runs ({panel})")
        for cohort, r in ref.groupby("cohort"):
            if ("mint", cohort) in mean.index:
                ours = mean.loc[("mint", cohort), "PCC"]
                print(f"  {cohort:5s} here {ours:.3f}   paper {r.pcc.mean():.3f}   "
                      f"difference {ours - r.pcc.mean():+.3f}")


if __name__ == "__main__":
    main()
