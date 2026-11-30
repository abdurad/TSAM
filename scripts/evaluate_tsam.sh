#!/usr/bin/env bash
# Run from the TSAM repository root. Edit paths and options below as needed.
set -euo pipefail

python3 -m torch.distributed.run --standalone --nnodes=1 \
  --nproc-per-node="${NUM_GPUS:-1}" evaluate_tsam.py \
  --checkpoint checkpoints/tsam_vit_b.pt \
  --data-dir data/REFAVS \
  --text-features-dir text_features \
  --audio-features-dir audio_features \
  --split all \
  --output-dir runs/evaluation \
  --device cuda
