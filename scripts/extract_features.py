"""Embed HEST-bench patches with frozen UNI and CONCH, and write their concatenation.

Writes <out>/<COHORT>/{uni_v1_official,conch_v1_official,uni_conch}/fp32/<sample>.h5, each with
`embeddings`, `coords` and `barcodes`.

Both encoders are gated. Request access at huggingface.co/MahmoodLab/UNI and
huggingface.co/MahmoodLab/CONCH, run `huggingface-cli login`, then:

    pip install timm git+https://github.com/Mahmoodlab/CONCH.git
    python scripts/extract_features.py
"""
import argparse
import glob
import os

import h5py
import numpy as np
import torch
from PIL import Image


def load_uni(device):
    import timm
    from timm.data import create_transform, resolve_data_config
    model = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5,
                              dynamic_img_size=True).eval().to(device)
    return model, create_transform(**resolve_data_config(model.pretrained_cfg, model=model))


def load_conch(device):
    from conch.open_clip_custom import create_model_from_pretrained
    model, transform = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
    model = model.eval().to(device)
    return (lambda x: model.encode_image(x, proj_contrast=False, normalize=False)), transform


@torch.inference_mode()
def embed(encode, transform, imgs, batch_size, device):
    out = []
    for i in range(0, len(imgs), batch_size):
        batch = torch.stack([transform(Image.fromarray(x)) for x in imgs[i:i + batch_size]])
        out.append(encode(batch.to(device)).float().cpu().numpy())
    return np.concatenate(out)


def write_h5(path, embeddings, coords, barcodes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path + ".tmp", "w") as f:
        f["embeddings"], f["coords"], f["barcodes"] = embeddings, coords, barcodes
    os.replace(path + ".tmp", path)  # an interrupted run never leaves a partial file


def main(encoders=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/hest-bench")
    p.add_argument("--out", default="data/embeddings")
    p.add_argument("--cohorts", nargs="+", default=["IDC", "PAAD", "PRAD", "SKCM"])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    encoders = encoders or {"uni_v1_official": load_uni(a.device),
                            "conch_v1_official": load_conch(a.device)}
    for cohort in a.cohorts:
        files = sorted(glob.glob(os.path.join(a.data, cohort, "patches", "*.h5")))
        if not files:
            raise SystemExit(f"no patches for {cohort} in {a.data}; run scripts/download_data.py")
        for path in files:
            name = os.path.basename(path)
            target = os.path.join(a.out, cohort, "uni_conch", "fp32", name)
            if os.path.isfile(target):
                print("exists", target)
                continue
            with h5py.File(path, "r") as f:
                imgs, coords = f["img"][:], f["coords"][:]
                barcodes = f["barcodes" if "barcodes" in f else "barcode"][:]
            feats = []
            for enc, (encode, transform) in encoders.items():
                feats.append(embed(encode, transform, imgs, a.batch_size, a.device))
                write_h5(os.path.join(a.out, cohort, enc, "fp32", name), feats[-1], coords, barcodes)
            write_h5(target, np.concatenate(feats, axis=1), coords, barcodes)
            print("wrote", target, len(imgs), "spots", flush=True)


if __name__ == "__main__":
    main()
