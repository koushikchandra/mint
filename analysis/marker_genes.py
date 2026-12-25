"""Case study: per-gene PCC of cancer markers on the 200-gene panel, and spatial maps.

    python analysis/marker_genes.py results/hvg200 --figure markers.pdf
"""
import argparse

import numpy as np
from scipy.stats import pearsonr

from common import LABELS, methods, predictions

MARKERS = {"SKCM": ["MLANA", "MITF", "TYR", "S100B", "TYRP1", "PMEL", "DCT"],
           "IDC": ["KRT8", "EPCAM", "ERBB2", "GATA3", "KRT5", "ESR1", "PGR"]}
MAPS = {"SKCM": "MLANA", "IDC": "ERBB2"}


def marker_pcc(root, method, cohort):
    acc = {g: [] for g in MARKERS[cohort]}
    for _, _, d in predictions(root, method, cohort):
        genes = d["genes"].tolist()
        for g in acc:
            if g in genes:
                x, y = d["pred"][:, genes.index(g)], d["target"][:, genes.index(g)]
                if x.std() > 1e-8 and y.std() > 1e-8:
                    acc[g].append(pearsonr(x, y)[0])
    return {g: float(np.mean(v)) if v else float("nan") for g, v in acc.items()}


def slide_maps(root, method, cohort, gene, slide=None):
    """(slide, coords, predicted, measured) on `slide`, or on the largest held-out slide."""
    best = None
    for _, _, d in predictions(root, method, cohort, seed=1):
        genes = d["genes"].tolist()
        if gene not in genes:
            continue
        for s in np.unique(d["slide_ids"]):
            m = d["slide_ids"] == s
            if (slide is None or s == slide) and (best is None or m.sum() > len(best[1])):
                j = genes.index(gene)
                best = (s, d["coords"][m], d["pred"][m, j], d["target"][m, j])
    return best


def plot(root, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(MAPS), len(names) + 1, squeeze=False,
                             figsize=(2.05 * (len(names) + 1), 2.35 * len(MAPS)))
    for ax in axes.flat:
        ax.axis("off")
    for row, (cohort, gene) in zip(axes, MAPS.items()):
        ref = slide_maps(root, "mint" if "mint" in names else names[0], cohort, gene)
        if ref is None:
            continue
        panels = [(f"Measured {gene}", ref[1], ref[3])]
        for m in names:
            got = slide_maps(root, m, cohort, gene, ref[0])
            if got:
                panels.append((f"{LABELS.get(m, m)}\nr={pearsonr(got[2], got[3])[0]:.2f}", got[1], got[2]))
        for ax, (title, xy, v) in zip(row, panels):
            lo, hi = np.percentile(v, [2, 98])
            ax.scatter(xy[:, 0], -xy[:, 1], c=v, cmap="magma", s=3, vmin=lo, vmax=hi, linewidths=0)
            ax.set_aspect("equal")
            ax.set_title(title, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=250)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--figure")
    a = p.parse_args()
    names = methods(a.root)
    for cohort, genes in MARKERS.items():
        print(f"\n{cohort}\n{'gene':7s}" + "".join(f"{LABELS.get(m, m):>10s}" for m in names))
        cols = [marker_pcc(a.root, m, cohort) for m in names]
        for g in genes:
            print(f"{g:7s}" + "".join(f"{c[g]:10.3f}" for c in cols))
        means = [np.nanmean(list(c.values())) if not all(np.isnan(v) for v in c.values())
                 else float("nan") for c in cols]
        print(f"{'mean':7s}" + "".join(f"{v:10.3f}" for v in means))
    if a.figure:
        plot(a.root, names, a.figure)


if __name__ == "__main__":
    main()
