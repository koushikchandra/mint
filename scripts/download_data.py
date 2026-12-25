"""Download the paper's four HEST-bench cohorts (expression, patches, splits, HVG@50 panels).

    python scripts/download_data.py                 # everything, about 18 GB
    python scripts/download_data.py --cohorts SKCM  # smallest cohort, about 0.5 GB
"""
import argparse

from huggingface_hub import snapshot_download

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cohorts", nargs="+", default=["IDC", "PAAD", "PRAD", "SKCM"])
    p.add_argument("--out", default="data/hest-bench")
    a = p.parse_args()
    patterns = [f"{c}/{x}" for c in a.cohorts
                for x in ("adata/*.h5ad", "patches/*.h5", "splits/*.csv", "*.json")]
    snapshot_download("MahmoodLab/hest-bench", repo_type="dataset", local_dir=a.out,
                      revision="b039b5965ed7092f280d4f336da7972ef9a10e1a", allow_patterns=patterns)
