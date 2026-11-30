#!/usr/bin/env bash
# Run from the TSAM repository root. Edit paths and options below as needed.
set -euo pipefail

python3 extract_text_features.py \
  --metadata data/REFAVS/metadata.csv \
  --output-dir text_features \
  --revision fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b \
  --device cuda
