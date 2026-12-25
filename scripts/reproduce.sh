#!/usr/bin/env bash
# Run one of the paper's experiments. Finished folds are skipped, so it is safe to re-run.
#   bash scripts/reproduce.sh <hvg50|panels|ablations|looo>
# Override through the environment, e.g.  COHORTS=SKCM SEEDS=1 bash scripts/reproduce.sh hvg50
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-data/hest-bench}; EMBED=${EMBED:-data/embeddings}; OUT=${OUT:-results}
META=${META:-$( [ -d data/meta ] && echo data/meta || echo "$DATA" )}
LOOO=${LOOO:-data/looo_splits}
read -ra COHORTS <<< "${COHORTS:-IDC PAAD PRAD SKCM}"
read -ra SEEDS <<< "${SEEDS:-1 2 3}"
read -ra PANELS <<< "${PANELS:-hvg100 hvg150 hvg200 deg50 hmhvg50}"
read -ra EXTRA <<< "${EXTRA:-}"   # appended to every command, e.g. EXTRA="--epochs 2"
roots=(--source_dataroot "$DATA" --embed_dataroot "$EMBED")

panel_file() { case $1 in
  hvg*) echo "var_${1#hvg}genes.json";; deg50) echo deg_50genes.json;;
  hmhvg50) echo hmhvg_50genes.json;; esac; }

intra() {  # intra <output dir> <panel> [flags...]
  local dir=$1 genes; genes=$(panel_file "$2"); shift 2
  for c in "${COHORTS[@]}"; do for s in "${SEEDS[@]}"; do
    python train_intra.py "${roots[@]}" --meta_root "$META" --cohort "$c" --seed "$s" \
      --gene_list "$genes" --save_root "$OUT/$dir" "$@" ${EXTRA[@]+"${EXTRA[@]}"}
  done; done; }

case ${1:-} in
  hvg50)  intra hvg50/mint hvg50 ;;
  panels) for p in "${PANELS[@]}"; do intra "$p/mint" "$p"; done ;;
  ablations)
    a=ablations
    intra $a/default        hvg50
    intra $a/nbr_spatial    hvg50 --neighborhood spatial
    intra $a/nbr_patch      hvg50 --neighborhood patch
    intra $a/nbr_random     hvg50 --neighborhood random
    intra $a/enc_uni        hvg50 --feature_encoder uni_v1_official
    intra $a/enc_conch      hvg50 --feature_encoder conch_v1_official
    intra $a/lambda_0       hvg50 --corr_weight 0
    intra $a/lambda_0.5     hvg50 --corr_weight 0.5
    intra $a/no_dist_bias   hvg50 --no_distance_bias
    intra $a/no_slide       hvg50 --no_slide
    intra $a/k6_ksim6       hvg50 --k 6 --k_sim 6
    intra $a/k8_ksim8       hvg50 --k 8 --k_sim 8
    intra $a/k8_ksim6       hvg50 --k 8 --k_sim 6 ;;
  looo)
    for s in "${SEEDS[@]}"; do
      python train_looo.py "${roots[@]}" --splits_root "$LOOO" --seed "$s" \
        --save_root "$OUT/looo/mint" ${EXTRA[@]+"${EXTRA[@]}"}
    done ;;
  *) sed -n '2,4p' "$0"; exit 1 ;;
esac
