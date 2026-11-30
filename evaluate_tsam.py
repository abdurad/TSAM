import argparse
from pathlib import Path

from torch.utils.data import DataLoader, Subset

from tsam.data import TSAMDataset
from tsam.engine import evaluate
from tsam.runtime import (create_output_directory, load_checkpoint, setup_runtime,
                          shutdown_runtime, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "val", "test_s", "test_u", "test_n"), default="all")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--text-features-dir", type=Path)
    parser.add_argument("--audio-features-dir", type=Path)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    device, rank, world_size = setup_runtime(args.device)
    try:
        model, checkpoint = load_checkpoint(args.checkpoint, device)
        config = checkpoint["config"]
        data_dir = args.data_dir or config["data_dir"]
        features_dir = args.text_features_dir or config["text_features_dir"]
        audio_dir = args.audio_features_dir or config.get("audio_features_dir")
        output = create_output_directory(args.output_dir, rank)
        splits = ("test_s", "test_u", "test_n") if args.split == "all" else (args.split,)
        results = {"checkpoint": str(args.checkpoint.resolve()), "epoch": checkpoint["epoch"],
                   "model_spec": checkpoint["model_spec"], "metrics": {}}
        for split in splits:
            dataset = TSAMDataset(data_dir, features_dir, split, audio_dir)
            for key in ("model", "resolved_revision", "max_length", "feature_shape"):
                if dataset.feature_config.get(key) != checkpoint["text_feature_config"].get(key):
                    raise ValueError(f"Text encoder configuration differs from training: {key}")
            expected_audio = checkpoint.get("audio_feature_config")
            if expected_audio is not None:
                actual_audio = dataset.audio_feature_config
                for key in ("model", "weights_sha256", "sample_rate", "window_seconds", "hop_seconds", "channel_policy"):
                    if actual_audio is None or actual_audio.get(key) != expected_audio.get(key):
                        raise ValueError(f"Audio encoder configuration differs from training: {key}")
            shard = Subset(dataset, range(rank, len(dataset), world_size))
            loader_options = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda"}
            if args.num_workers > 0:
                loader_options["multiprocessing_context"] = "spawn"
            loader = DataLoader(shard, batch_size=1, shuffle=False, **loader_options)
            results["metrics"][split] = evaluate(model, loader, device, split)
            if rank == 0:
                print(split, results["metrics"][split], flush=True)
                write_json(output / "metrics.json", results)
    finally:
        shutdown_runtime()


if __name__ == "__main__":
    main()
