#!/usr/bin/env bash
# MAINTAINERS: run on the machine that produced the paper's results. Copies the gene panels and
# split CSVs (small text files, no expression or images) into data/ so they can be committed.
#   bash scripts/collect_paper_files.sh <dataset_root> <LOOO directory with splits/ and genes_*.json>
set -euo pipefail
src=$1; looo=$2; here=$(cd "$(dirname "$0")/.." && pwd)
for c in IDC PAAD PRAD SKCM; do
  mkdir -p "$here/data/meta/$c/splits"
  cp "$src/$c"/splits/{train,test}_*.csv "$here/data/meta/$c/splits/"
  for g in var_50 var_100 var_150 var_200 deg_50 hmhvg_50; do
    cp "$src/$c/${g}genes.json" "$here/data/meta/$c/"
  done
done
mkdir -p "$here/data/looo_splits/splits"
for o in breast pancreas prostate skin; do
  cp "$looo/splits/train_$o.csv" "$looo/splits/test_$o.csv" "$here/data/looo_splits/splits/"
  cp "$looo/genes_$o.json" "$here/data/looo_splits/"
done
echo "Done. Review with: git status data/"
