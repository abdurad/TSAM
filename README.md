<div align="center">


### Temporal SAM Augmented with Multimodal Prompts<br>for Referring Audio-Visual Segmentation

**CVPR 2025**

[Abduljalil Radman](https://www.aalto.fi/en/people/abduljalil-saif) & [Jorma Laaksonen](https://www.aalto.fi/en/people/jorma-laaksonen)<br>
Aalto University, Finland

[![Paper](https://img.shields.io/badge/Paper-CVPR%202025-b31b1b)](https://openaccess.thecvf.com/content/CVPR2025/papers/Radman_TSAM_Temporal_SAM_Augmented_with_Multimodal_Prompts_for_Referring_Audio-Visual_CVPR_2025_paper.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-3273dc)](https://abdurad.github.io/TSAM/)
[![Model Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Weights-ffd21e)](https://huggingface.co/abdurad/TSAM)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)

[Installation](#installation) · [Feature extraction](#feature-extraction) · [Evaluation](#evaluation) · [Training](#training) · [Citation](#citation)

</div>

This is the official implementation of **TSAM: Temporal SAM Augmented with Multimodal Prompts for Referring Audio-Visual Segmentation**.

TSAM segments the object described by a referring expression using video, audio, and text. It extends SAM with a temporal branch and multimodal sparse and dense prompts.

<p align="center">
  <img src="static/images/pipeline.jpg" alt="TSAM architecture: temporal modeling and multimodal prompts" width="100%">
</p>

## Installation

```bash
git clone https://github.com/abdurad/TSAM.git
cd TSAM
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12 and PyTorch 2.9.1. Install matching PyTorch, TorchVision, and TorchAudio builds for your CUDA or ROCm system.

## Feature extraction

Download the dataset and official metadata following [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS), and keep this layout:

```text
data/REFAVS/
├── metadata.csv
├── media/<media_id>/
│   ├── frames/{0..9}.jpg
│   └── audio.wav
└── gt_mask/<media_id>/fid_<fid>/{00000..00009}.png
```

### Text feature extraction

Extract DistilRoBERTa features for the complete metadata, using the revision associated with the released checkpoint:

```bash
bash scripts/extract_text_features.sh \
  --metadata data/REFAVS/metadata.csv --output-dir text_features \
  --revision fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b --device cuda
```

The `--revision` value fixes the text encoder to the version used for the released checkpoint. `--device cuda` uses a CUDA or ROCm GPU; use `--device cpu` for CPU extraction.

### Audio feature extraction

Extract VGGish audio features from the WAV files:

```bash
bash scripts/extract_audio_features.sh \
  --metadata data/REFAVS/metadata.csv \
  --media-dir data/REFAVS/media --output-dir audio_features
```

The audio extractor downloads the pretrained VGGish weights and saves ten 128-dimensional embeddings per clip to `audio_features/features/<media_id>/audio.npy`, together with a feature manifest. Both extractors require a new output directory.

## Evaluation

Download the released TSAM checkpoint from [Hugging Face](https://huggingface.co/abdurad/TSAM):

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='abdurad/TSAM', filename='tsam_vit_b.pt', local_dir='checkpoints')"
```

<!-- If the model repository is private, authenticate with a Hugging Face token that has access before downloading. --> Evaluate one checkpoint on the seen, unseen, and null test splits:

```bash
NUM_GPUS=1 bash scripts/evaluate_tsam.sh \
  --checkpoint checkpoints/tsam_vit_b.pt \
  --data-dir data/REFAVS --text-features-dir text_features \
  --audio-features-dir audio_features \
  --output-dir runs/evaluation
```

Results are saved to `runs/evaluation/metrics.json` using the Ref-AVS evaluation protocol.

| Released checkpoint | Seen J (%) | Seen F | Unseen J (%) | Unseen F | Null S ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TSAM (ViT-B) | 62.93 | 0.747 | 54.65 | 0.705 | 0.014 |

These results are for the released checkpoint selected at epoch 13. The paper reports seen J/F of 43.43/0.568, unseen J/F of 54.58/0.664, and null S of 0.017.

## Training

Download the original SAM ViT-B weights:

```bash
mkdir -p checkpoints
curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
  -o checkpoints/sam_vit_b_01ec64.pth
```

Set your dataset and feature paths in [configs/tsam.yaml](configs/tsam.yaml), including `audio_features_dir: audio_features` for the extracted audio features.

```bash
NUM_GPUS=8 bash scripts/train_tsam.sh --output-dir runs/train
```

<!--
The default configuration trains for 15 epochs with batch size 1 per GPU, five audio queries, and four temporal blocks. Validation IoU selects `runs/train/best.pt`; the final checkpoint is saved as `runs/train/last.pt`. Changing the GPU count changes the effective batch size. Training and evaluation require new output directories inside this repository.
-->

Under construction.

## Acknowledgements

We thank the authors of [Ref-AVS](https://github.com/GeWu-Lab/Ref-AVS) for making their dataset and code publicly available, and the authors of [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything) for releasing the model and implementation that TSAM builds on. Audio feature extraction uses the VGGish implementation from [TorchAudio](https://github.com/pytorch/audio).

## License

The implementation is released under the [Apache License 2.0](LICENSE). Upstream components retain their respective licenses; see [third-party notices](THIRD_PARTY_NOTICES.md) and [licenses](licenses/). The project website retains its separate attribution and license notice.

## Citation

If you use TSAM in your research, please cite:

```bibtex
@InProceedings{Radman_2025_CVPR,
  author    = {Radman, Abduljalil and Laaksonen, Jorma},
  title     = {TSAM: Temporal SAM Augmented with Multimodal Prompts for Referring Audio-Visual Segmentation},
  booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
  month     = {June},
  year      = {2025},
  pages     = {23947-23956}
}
```
