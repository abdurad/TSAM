from copy import deepcopy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODEL_SPEC = {
    "name": "TSAM", "format_version": 1, "backbone": "sam_vit_b",
    "num_temporal_blocks": 4, "num_audio_queries": 5,
    "image_size": 1024, "output_size": 224, "num_frames": 10,
    "text_combination": "average", "text_padding": "retain",
}


def load_config(path):
    path = Path(path).resolve()
    with path.open() as handle:
        config = yaml.safe_load(handle)
    expected = {"data_dir", "text_features_dir", "sam_checkpoint", "training"}
    if not expected.issubset(config) or set(config) - expected - {"audio_features_dir"}:
        raise ValueError(f"Configuration requires {sorted(expected)}; audio_features_dir is optional")
    config.setdefault("audio_features_dir", None)
    training_keys = {"epochs", "batch_size", "learning_rate", "weight_decay", "num_workers", "seed"}
    if set(config["training"]) != training_keys:
        raise ValueError(f"Training configuration must contain exactly: {sorted(training_keys)}")
    if config["training"]["epochs"] < 1 or config["training"]["batch_size"] < 1:
        raise ValueError("Epochs and batch size must be positive")
    if config["training"]["num_workers"] < 0 or config["training"]["learning_rate"] <= 0:
        raise ValueError("Worker count must be nonnegative and learning rate positive")
    for key in ("data_dir", "text_features_dir", "sam_checkpoint", "audio_features_dir"):
        if config[key] is None:
            continue
        value = Path(config[key]).expanduser()
        config[key] = str((ROOT / value).resolve() if not value.is_absolute() else value.resolve())
    return deepcopy(config)
