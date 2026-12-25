"""Write a small synthetic dataset for checking that the code runs (scores on it mean nothing).

    python scripts/make_demo_data.py --out data/demo
"""
import argparse
import json
import os

import anndata as ad
import h5py
import numpy as np
import pandas as pd


def make(out, n_spots=200, n_genes=50, dim=1536):
    rng = np.random.default_rng(0)
    genes = [f"GENE{i}" for i in range(n_genes)]
    to_feat, to_expr = rng.normal(size=(4, dim)), rng.normal(size=(4, n_genes)) * 0.5
    for d in ("source/DEMO/adata", "source/DEMO/splits", "looo/splits", "embed/DEMO/uni_conch/fp32"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    slides = ["S1", "S2", "S3"]
    side = int(np.ceil(np.sqrt(n_spots)))
    for s in slides:
        xy = np.stack(np.divmod(np.arange(n_spots), side), axis=1)
        phase = rng.uniform(0, 6, size=4)
        tissue = np.sin(xy @ rng.normal(size=(2, 4)) * 0.4 + phase)  # smooth spatial pattern
        barcodes = [f"{s}_{i}" for i in range(n_spots)]
        counts = rng.poisson(np.exp(1 + tissue @ to_expr)).astype(np.float32)
        ad.AnnData(counts, obs=pd.DataFrame(index=barcodes), var=pd.DataFrame(index=genes)).write_h5ad(
            os.path.join(out, "source/DEMO/adata", f"{s}.h5ad"))
        with h5py.File(os.path.join(out, "embed/DEMO/uni_conch/fp32", f"{s}.h5"), "w") as f:
            f["embeddings"] = (tissue @ to_feat + rng.normal(size=(n_spots, dim))).astype(np.float32)
            f["coords"] = xy * 224
            f["barcodes"] = np.array(barcodes, dtype="S")[:, None]
    for folder, prefix, panel in (("source/DEMO", "", "var_50genes.json"), ("looo", "DEMO/", "genes_demo.json")):
        with open(os.path.join(out, folder, panel), "w") as f:
            json.dump({"genes": genes}, f)
        fold = "demo" if prefix else "0"
        for part, ids in (("train", slides[:2]), ("test", slides[2:])):
            pd.DataFrame({"sample_id": ids,
                          "patches_path": [f"{prefix}patches/{s}.h5" for s in ids],
                          "expr_path": [f"{prefix}adata/{s}.h5ad" for s in ids]}).to_csv(
                os.path.join(out, folder, "splits", f"{part}_{fold}.csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/demo")
    make(p.parse_args().out)
