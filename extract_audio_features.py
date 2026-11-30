import argparse
import csv
import json
from pathlib import Path


SPLITS = ("train", "val", "test_s", "test_u", "test_n")
ROOT = Path(__file__).resolve().parent


def collect_media(metadata, splits):
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not {"uid", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Metadata must contain uid and split columns")
        media = {}
        for row in reader:
            if row["split"] not in splits:
                continue
            media_id = row["uid"].rsplit("_", 2)[0]
            if not media_id or Path(media_id).name != media_id or media_id in (".", ".."):
                raise ValueError(f"Invalid media identifier: {media_id!r}")
            media.setdefault(media_id, set()).add(row["split"])
    if not media:
        raise ValueError("No media found for the requested splits")
    return media


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--media-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=SPLITS)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".cache/vggish")
    parser.add_argument("--weights", type=Path, help="Existing official VGGish weights; checksum verified")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    media_dir = args.media_dir.resolve()
    output = args.output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if output.is_relative_to(media_dir):
        raise ValueError("Output must be separate from the input media directory")
    media = collect_media(args.metadata, args.splits)
    for media_id in media:
        path = media_dir / media_id / "audio.wav"
        if not path.is_file():
            raise FileNotFoundError(path)

    import numpy as np
    import scipy
    import torch
    import torchaudio
    from tsam.audio.features import AudioFeatureExtractor, WEIGHTS_SHA256, WEIGHTS_URL, sha256_file

    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm GPU requested but not available")
    extractor = AudioFeatureExtractor(args.cache_dir, args.device, args.weights, args.local_files_only)
    config = {"model": "VGGish", "implementation": "TorchAudio v2.5.1",
              "weights_url": WEIGHTS_URL, "weights_sha256": WEIGHTS_SHA256,
              "metadata": str(args.metadata.resolve()), "metadata_sha256": sha256_file(args.metadata),
              "media_dir": str(media_dir), "splits": list(args.splits), "media_count": len(media),
              "sample_rate": 16000, "window_seconds": 0.96, "hop_seconds": 0.96,
              "channel_policy": "first", "feature_shape": [10, 128], "feature_dtype": "float32",
              "device": args.device, "torch_version": str(torch.__version__),
              "torchaudio_version": torchaudio.__version__, "scipy_version": scipy.__version__}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "config.json").open("x") as handle:
        json.dump(config, handle, indent=2)
    with (output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        for index, (media_id, assigned_splits) in enumerate(media.items(), 1):
            waveform = media_dir / media_id / "audio.wav"
            features, info = extractor(waveform)
            relative = Path("features") / media_id / "audio.npy"
            (output / relative).parent.mkdir(parents=True, exist_ok=True)
            with (output / relative).open("xb") as handle:
                np.save(handle, features, allow_pickle=False)
            entry = {"media_id": media_id, "splits": sorted(assigned_splits),
                     "feature_path": relative.as_posix(), "waveform_sha256": sha256_file(waveform),
                     "audio": info}
            manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
            manifest.flush()
            print(f"Extracted {index}/{len(media)}: {media_id}", flush=True)
    (output / "COMPLETE").write_text(f"{len(media)}\n")
    print(f"Saved audio features to {output}")


if __name__ == "__main__":
    main()
