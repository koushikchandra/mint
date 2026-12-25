"""Find runs saved as <experiment>/<method>/<COHORT>_seed<S>/fold_<F>/test_predictions.npz."""
import glob
import json
import os
import re

import numpy as np

LABELS = {"stnet": "ST-Net", "hist2st": "Hist2ST", "bleep": "BLEEP", "merge": "MERGE",
          "stem": "STEM", "mint": "MINT"}
ORDER = list(LABELS)


def methods(root):
    found = [d for d in os.listdir(root) if glob.glob(os.path.join(root, d, "*_seed*"))]
    return sorted(found, key=lambda m: (ORDER.index(m) if m in ORDER else -1, m))


def runs(root, method, pattern):
    """Yield (cohort, seed, path) for files matching `pattern` inside each run directory."""
    for path in sorted(glob.glob(os.path.join(root, method, "*_seed*", pattern))):
        rel = os.path.relpath(path, os.path.join(root, method))
        cohort, seed = re.fullmatch(r"(.+)_seed(\d+)", rel.split(os.sep)[0]).groups()
        yield cohort, int(seed), path


def predictions(root, method, cohort=None, seed=None):
    for c, s, path in runs(root, method, "fold_*/test_predictions.npz"):
        if cohort in (None, c) and seed in (None, s):
            with np.load(path) as d:
                yield c, s, {k: d[k] for k in d.files}


def fold_results(root, method):
    for c, s, path in runs(root, method, "fold_*_results.json"):
        with open(path) as f:
            yield c, s, json.load(f)
