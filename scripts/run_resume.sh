#!/bin/bash
# Resume SPAR-ReID training from an explicit checkpoint into a NEW output directory.
# Example: RESUME_CKPT=/path/to/ckpt_ep010.pth GPU=0 bash scripts/run_resume.sh
set -euo pipefail
set -C
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT"
export CONDA_PREFIX="${CONDA_PREFIX:-/data/miniconda3/envs/DinoV3_5090}"
export PATH="$CONDA_PREFIX/bin:$PATH"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
: "${PYTHON:=$CONDA_PREFIX/bin/python}"
: "${GPU:=0}"
: "${GPU_UUID:=}"
: "${STAGE1:=/data/weijiajie/code/HDCL/CLIP-ReID/outputs/whumars/WHU-MARS-1000_20261130_171601_251101/stage1_120.pth}"
: "${MQAS_DIR:=$PROJECT/MQAS-protocols/1000ID}"
: "${OUTPUT_ROOT:=$PROJECT/runs}"
: "${RESUME_CKPT:?Set RESUME_CKPT=/path/to/ckpt_epXXX.pth}"
test -x "$PYTHON" || { echo "Python not found: $PYTHON"; exit 1; }
test -f "$STAGE1" || { echo "Missing STAGE1: $STAGE1"; exit 1; }
test -d "$MQAS_DIR" || { echo "Missing MQAS_DIR: $MQAS_DIR"; exit 1; }
test -f "$RESUME_CKPT" || { echo "Missing RESUME_CKPT: $RESUME_CKPT"; exit 1; }
mkdir -p "$OUTPUT_ROOT"
export CUDA_VISIBLE_DEVICES="${GPU_UUID:-$GPU}"
export SPAR_MQAS_DIR="$MQAS_DIR"
export SPAR_STAGE1="$STAGE1"
prefix=$(mktemp -d "$OUTPUT_ROOT/run_spar_reid_resume_$(date +%Y%m%d_%H%M%S)_XXXX")
echo "output: $prefix"
echo "resume: $RESUME_CKPT"
echo "gpu: $CUDA_VISIBLE_DEVICES"
exec "$PYTHON" -u "$PROJECT/train.py" --output "$prefix/result" --resume "$RESUME_CKPT" \
  --mqas-dir "$MQAS_DIR" --config "$PROJECT/configs/person/vit_whumars.yml" --stage1 "$STAGE1" \
  --epochs 60 --warmup-epochs 5 --base-lr 5e-6 --head-lr-mult 10 --lr-min-ratio .02 \
  --drop-path .10 --film-start-block 8 --film-rank 16 --id-weight .50 --part-weight .15 \
  --metric-weight 1 --circle-margin .25 --circle-gamma 24 --circle-scale 1.5 \
  --sadl-lambda-d .30 --sadl-lambda-s .50 --sadl-mod-weight .50 \
  --mdo-weight .25 --mdo-tau .05 --mdo-vne-floor .25 --mdo-vne-weight .05 \
  --seed 1234 --workers 4 --ckpt-period 10 --eval-period 10 --eval-chunk 64 \
  --main-readout gp --fusion-beta 0.8 "$@" >"$prefix/console.log" 2>&1
