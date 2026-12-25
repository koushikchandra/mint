"""Load one slide: frozen features, coordinates and log1p expression (layout: README, "Data")."""
import functools
import json
import os
import warnings

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import torch

from .evaluation import spot_role_index

FEATURE_DIMS = {"uni_conch": 1536, "uni_v1_official": 1024, "conch_v1_official": 512}


def load_genes(path):
    with open(path) as f:
        return json.load(f)["genes"]


def load_expression(h5ad, genes, barcodes):
    """log1p of raw counts (no library-size normalization), ordered as barcodes x genes."""
    adata = ad.read_h5ad(h5ad)
    if len(adata.var_names) and adata.var_names[0].startswith("GRCm38_"):
        # HEST's prostate MEND slides carry this prefix on their gene names
        adata.var_names = adata.var_names.str.replace("GRCm38_", "", regex=False)
    present = [g for g in genes if g in adata.var_names]
    df = np.log1p(adata[barcodes, present].to_df())
    if len(present) < len(genes):
        warnings.warn(f"{os.path.basename(h5ad)}: {len(genes) - len(present)} of {len(genes)} "
                      "panel genes not measured; filled with zeros")
        df = df.reindex(columns=genes, fill_value=0.0)
    return df[list(genes)].to_numpy(dtype=np.float32)


@functools.lru_cache(maxsize=None)
def _load_slide(h5, h5ad, genes):
    with h5py.File(h5, "r") as f:
        barcodes = f["barcodes"][:].flatten().astype(str).tolist()
        coords, feats = f["coords"][:], f["embeddings"][:]
    return (feats.astype(np.float32), coords.astype(np.float32),
            load_expression(h5ad, genes, barcodes))


def load_sample(row, args, genes, cohort=None):
    """(feats [N,D], coords [N,2], expr [N,G]) on args.device for one row of a split CSV.

    Cross-organ CSVs prefix `patches_path` with the cohort ("PRAD/patches/..."); per-cohort CSVs
    do not, so the caller passes `cohort`."""
    cohort = cohort or row["patches_path"].split("/")[0]
    sid = row["sample_id"]
    arrays = _load_slide(
        os.path.join(args.embed_dataroot, cohort, args.feature_encoder, "fp32", f"{sid}.h5"),
        os.path.join(args.source_dataroot, cohort, "adata", f"{sid}.h5ad"), tuple(genes))
    idx = spot_role_index(row, len(arrays[0]))
    if idx is not None:
        arrays = [a[idx] for a in arrays]
    return tuple(torch.from_numpy(a).to(args.device) for a in arrays)


def read_split(split_dir, fold):
    return tuple(pd.read_csv(os.path.join(split_dir, f"{part}_{fold}.csv"))
                 for part in ("train", "test"))
