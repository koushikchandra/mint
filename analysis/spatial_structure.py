"""RQ4: do clusters of predicted expression match clusters of measured expression?

    python analysis/spatial_structure.py results/hvg50 --out results/spatial_structure.json
    python analysis/spatial_structure.py --plot results/spatial_structure.json --figure rq4.pdf

KMeans on standardized expression for each held-out slide; ARI/NMI averaged over seeds.
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from common import LABELS, methods, predictions


def cluster(x, k):
    return KMeans(k, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(x))


def per_slide(root, method, ks):
    """{k: {slide: (ARI, NMI)}}"""
    acc = {k: defaultdict(list) for k in ks}
    for _, _, d in predictions(root, method):
        for s in np.unique(d["slide_ids"]):
            m = d["slide_ids"] == s
            for k in ks:
                if m.sum() >= 5 * k:
                    t, q = cluster(d["target"][m], k), cluster(d["pred"][m], k)
                    acc[k][str(s)].append((adjusted_rand_score(t, q), normalized_mutual_info_score(t, q)))
    return {k: {s: tuple(np.mean(v, axis=0).tolist()) for s, v in acc[k].items()} for k in ks}


def report(per, main_k):
    for k, by_method in per.items():
        for name, slides in by_method.items():
            v = np.array(list(slides.values()))
            print(f"k={k:>2}  {name:12s} slides={len(v):3d}  ARI={v[:, 0].mean():.3f}  NMI={v[:, 1].mean():.3f}")
    by_method = per[main_k]
    ours = next((m for m in by_method if m.startswith("MINT")), None)
    for name in by_method:
        if ours is None or name == ours:
            continue
        shared = sorted(set(by_method[ours]) & set(by_method[name]))
        d = np.array([by_method[ours][s] for s in shared]) - np.array([by_method[name][s] for s in shared])
        for i, metric in enumerate(("ARI", "NMI")):
            pv = wilcoxon(d[:, i]).pvalue if np.any(d[:, i]) else float("nan")
            print(f"MINT vs {name:8s} {metric} wins {(d[:, i] > 0).sum()}/{len(d)}  p={pv:.2g}")


def plot(by_method, k, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(by_method)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for i, (ax, metric) in enumerate(zip(axes, ("ARI", "NMI"))):
        vals = [np.array([v[i] for v in by_method[n].values()]) for n in names]
        bars = ax.bar(names, [v.mean() for v in vals], yerr=[v.std() / np.sqrt(len(v)) for v in vals],
                      capsize=3, color=["#E07B62" if n.startswith("MINT") else "#9AA5B1" for n in names])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
        ax.set_ylabel(f"{metric} (k={k})")
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", help="experiment directory, e.g. results/hvg50")
    p.add_argument("--k", nargs="+", type=int, default=[4, 6, 8, 10])
    p.add_argument("--main_k", type=int, default=6)
    p.add_argument("--out")
    p.add_argument("--plot", metavar="JSON", help="use saved scores instead of computing them")
    p.add_argument("--figure")
    a = p.parse_args()
    if a.plot:
        with open(a.plot) as f:
            per = {int(k): v for k, v in json.load(f)["per_slide"].items()}
    elif a.root:
        ks = sorted(set(a.k) | {a.main_k})
        scores = {LABELS.get(m, m): per_slide(a.root, m, ks) for m in methods(a.root)}
        per = {k: {name: s[k] for name, s in scores.items()} for k in ks}
        if a.out:
            with open(a.out, "w") as f:
                json.dump({"per_slide": per}, f)
    else:
        p.error("give an experiment directory or --plot JSON")
    report(per, a.main_k)
    if a.figure:
        plot(per[a.main_k], a.main_k, a.figure)


if __name__ == "__main__":
    main()
