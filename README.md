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

This is the official implementation of **TSAM: Temporal SAM Augmented with Multimodal Prompts for Referring Audio-Visual Segmentation**. TSAM segments the object described by a referring expression using video, audio, and text. It extends SAM with a temporal branch and multimodal sparse and dense prompts.

<p align="center">
  <img src="static/images/pipeline.jpg" alt="TSAM architecture: temporal modeling and multimodal prompts" width="100%">
</p>

## Installation

Tested with Python 3.12 and PyTorch 2.9.1+rocm6.4 on AMD GPUs. A fresh installation from these requirements and NVIDIA CUDA execution have not yet been validated.

```bash
git clone https://github.com/abdurad/TSAM.git
cd TSAM
python3.12 -m venv .venv
source .venv/bin/activate
# Install the GPU builds described below before installing the requirements.
pip install -r requirements.txt
```

Install PyTorch 2.9.1, TorchVision 0.24.1, and TorchAudio 2.9.1 builds matching your GPU platform before running `pip install -r requirements.txt`. The tested AMD environment used ROCm 6.4; NVIDIA GPUs require CUDA builds.

Run all commands below from the repository root (`TSAM/`). Paths and options are specified inside each script; edit them before running if your layout differs.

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

Extract text features for the complete metadata, using the revision associated with the released checkpoint:

```bash
bash scripts/extract_text_features.sh
```

The script pins the text encoder revision used for the released checkpoint. It selects GPU extraction with `--device cuda`; edit this to `--device cpu` for CPU extraction.

### Audio feature extraction

Extract audio features from the WAV files:

```bash
bash scripts/extract_audio_features.sh
```

The audio extractor downloads the pretrained VGGish weights and saves ten 128-dimensional embeddings per clip to `audio_features/features/<media_id>/audio.npy`.

## Evaluation

Download the TSAM checkpoint from [Hugging Face](https://huggingface.co/abdurad/TSAM):

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='abdurad/TSAM', filename='tsam_vit_b.pt', local_dir='checkpoints')"
```

Evaluate on the seen, unseen, and null test splits:

```bash
NUM_GPUS=1 bash scripts/evaluate_tsam.sh
```

<!--
Results are saved to `runs/evaluation/metrics.json` using the Ref-AVS evaluation protocol.

| Released checkpoint | Seen J (%) | Seen F | Unseen J (%) | Unseen F | Null S ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| TSAM (ViT-B) | 62.93 | 0.747 | 54.65 | 0.705 | 0.014 |

The paper reports seen J/F of 43.43/0.568, unseen J/F of 54.58/0.664, and null S of 0.017.
-->

## Training

Download the original SAM ViT-B checkpoint (`sam_vit_b_01ec64.pth`) from the [official SAM repository](https://github.com/facebookresearch/segment-anything#model-checkpoints) and place it at `checkpoints/sam_vit_b_01ec64.pth`. Set Ref-AVS dataset and feature paths in [configs/tsam.yaml](configs/tsam.yaml).

Training uses **eight AMD GPUs in a distributed setup**, as described in Section 4.3 of the paper. To match the released training setup, keep the defaults in `configs/tsam.yaml` (15 epochs, batch size 1 per GPU, seed 42) and launch:

```bash
NUM_GPUS=8 bash scripts/train_tsam.sh
```

For one GPU, use `NUM_GPUS=1 bash scripts/train_tsam.sh`. This code path is supported, but a full single-GPU training run has not been validated. It changes the effective batch size and does not match the eight-AMD-GPU training setup.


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
