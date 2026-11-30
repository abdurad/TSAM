#!/usr/bin/env bash
# Run from the TSAM repository root. Edit paths and options below as needed.
set -euo pipefail

python3 -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node="${NUM_GPUS:-8}" train_tsam.py \
  --config configs/tsam.yaml \
  --output-dir runs/train \
  --device cuda
