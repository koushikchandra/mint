# MINT: Microenvironment-Informed Neighborhoods for Spatial Transcriptomic Prediction from Histology

[Project page](https://mint-oncology.github.io/)

MINT predicts the expression of a gene panel at every spot of an H&E slide. It describes each spot
by the average features of the tissue around it, links spots whose surroundings look alike even when
they are far apart, and combines those neighbors with a summary of the whole slide.

![MINT overview](assets/niche_overview.png)

*In the figure, k_niche is the `--k_sim` option (k_sim in the paper).*

## Install

```bash
git clone https://github.com/koushikchandra/mint.git && cd mint
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The tests train on small synthetic data on a CPU, so they need no downloads. To run a demo by hand:

```bash
python scripts/make_demo_data.py --out data/demo
python train_intra.py --cohort DEMO --epochs 5 \
  --source_dataroot data/demo/source --embed_dataroot data/demo/embed --save_root results/demo/mint
```

## Data

**1. Expression, patches, splits and the HVG@50 panels** come from the public
[HEST-bench](https://huggingface.co/datasets/MahmoodLab/hest-bench) dataset (about 18 GB):

```bash
python scripts/download_data.py
```

**2. Patch features** come from the frozen UNI and CONCH encoders. Both are gated: request access to
[UNI](https://huggingface.co/MahmoodLab/UNI) and [CONCH](https://huggingface.co/MahmoodLab/CONCH), then

```bash
huggingface-cli login
pip install timm git+https://github.com/Mahmoodlab/CONCH.git
python scripts/extract_features.py
```

**3. Other gene panels and the leave-one-organ-out splits** are not part of HEST-bench. They belong
in `data/meta/` and `data/looo_splits/`. Everything except `hvg50` and `ablations` needs them.

<details><summary>File layout</summary>

```
data/hest-bench/<COHORT>/adata/<sample>.h5ad              raw counts
data/hest-bench/<COHORT>/patches/<sample>.h5              224x224 patches
data/hest-bench/<COHORT>/splits/{train,test}_<fold>.csv   sample_id, patches_path, expr_path
data/hest-bench/<COHORT>/var_50genes.json                 {"genes": [...]}
data/embeddings/<COHORT>/<encoder>/fp32/<sample>.h5       embeddings, coords, barcodes
data/meta/<COHORT>/{*genes.json,splits/}                  all panels and splits used in the paper
data/looo_splits/{splits/{train,test}_<organ>.csv,genes_<organ>.json}
```

If `data/meta/` exists, `reproduce.sh` reads panels and splits from there instead of HEST-bench.
</details>

## Reproduce the paper

| Result | Run | Then |
|---|---|---|
| HVG@50 (main table) | `bash scripts/reproduce.sh hvg50` | `python analysis/summarize.py results/hvg50` |
| HVG@100/150/200, DEG@50, HMHVG@50 | `bash scripts/reproduce.sh panels` | `python analysis/summarize.py results/hvg100 --check reference_results/mint_per_seed.csv` |
| Ablations and neighbor counts | `bash scripts/reproduce.sh ablations` | `python analysis/summarize.py results/ablations` |
| Leave-one-organ-out | `bash scripts/reproduce.sh looo` | `python analysis/summarize.py results/looo` |
| Spatial structure (RQ4) | needs `hvg50` | `python analysis/spatial_structure.py results/hvg50 --figure rq4.pdf` |
| Marker genes | `PANELS=hvg200 bash scripts/reproduce.sh panels` | `python analysis/marker_genes.py results/hvg200 --figure markers.pdf` |

Every experiment runs seeds 1, 2 and 3 on IDC, PAAD, PRAD and SKCM. Start small with
`COHORTS=SKCM SEEDS=1 bash scripts/reproduce.sh hvg50`. Finished folds are skipped on a re-run.
Each fold saves its metrics and loss/validation curves (`fold_<i>_results.json`), test predictions
(`fold_<i>/test_predictions.npz`) and checkpoint (`fold_<i>/best_model.pt`).

Expected MINT results on HVG@50 (mean ± SD over three seeds):

| | IDC | PAAD | PRAD | SKCM |
|---|---|---|---|---|
| PCC | 0.585 ± 0.00 | 0.453 ± 0.02 | 0.402 ± 0.02 | 0.694 ± 0.01 |
| MSE | 2.329 ± 0.06 | 1.102 ± 0.20 | 0.516 ± 0.01 | 1.260 ± 0.09 |
| MAE | 1.115 ± 0.01 | 0.777 ± 0.06 | 0.539 ± 0.00 | 0.817 ± 0.03 |

`reference_results/` holds the paper's per-seed, per-fold PCC for HVG@100, HVG@150 and DEG@50. Expect small differences across GPUs and
library versions; compare means over seeds, not single runs.

### Details that affect the numbers

- Trainer defaults are the paper's settings: k = 6, k_sim = 8, 4 blocks, width 256, 4 heads,
  lambda = 1.0, AdamW (lr 1e-3, weight decay 0.01), cosine schedule, at most 100 epochs, patience 20.
- Each training step uses at most 3,000 random spots per slide, and builds the graph on those spots.
  Validation and testing use every spot.
- Targets are log1p of raw counts, with no library-size normalization.
- 15% of the training slides (at least one) are held out to pick the checkpoint. When a fold has a
  single training slide (SKCM), 15% of its spots are held out instead.
- Leave-one-organ-out validates every second epoch, so its patience of 20 means 40 epochs.
- The random seed is set once per run, so resuming a partly finished run can differ slightly from an
  uninterrupted one.
- This repository contains MINT only. The baselines and the grid-coordinate kNN ablation are not included.

## Code

| Path | Contents |
|---|---|
| `mint/model.py` | the model, graph construction and loss |
| `mint/engine.py` | training loop, evaluation, resuming |
| `mint/data.py`, `mint/evaluation.py` | loading, metrics, inner validation split |
| `train_intra.py`, `train_looo.py` | within-organ and leave-one-organ-out experiments |
| `analysis/` | tables, spatial structure, marker genes |

## Citation

```bibtex
@misc{howlader2027mint,
  title  = {Microenvironment-Informed Neighborhoods for Spatial Transcriptomic Prediction from Histology},
  author = {Howlader, Koushik and Roy, Tirtho and Islam, Md Tauhidul and Le, Wei},
  year   = {2027},
  note   = {Under review}
}
```

Please also cite [HEST-1k](https://github.com/mahmoodlab/HEST), [UNI](https://github.com/mahmoodlab/UNI)
and [CONCH](https://github.com/mahmoodlab/CONCH), whose data and encoders this work uses under their own licenses.
