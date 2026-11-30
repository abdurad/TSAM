#!/usr/bin/env bash
# Run from the TSAM repository root. Edit paths and options below as needed.
set -euo pipefail

python3 extract_audio_features.py \
  --metadata data/REFAVS/metadata.csv \
  --media-dir data/REFAVS/media \
  --output-dir audio_features \
  --device cpu
