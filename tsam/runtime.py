import json
import os
import random
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .config import MODEL_SPEC, ROOT
from .model import TSAM


def setup_runtime(requested_device="cuda"):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA/ROCm GPU is required; use --device cpu only for small checks")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                timeout=timedelta(hours=2))
    return device, rank, world_size


def shutdown_runtime():
    if dist.is_initialized():
        dist.destroy_process_group()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_output_directory(path, rank=0):
    path = Path(path).resolve()
    error = None
    if rank == 0:
        try:
            if not path.is_relative_to(ROOT):
                raise ValueError("Output directories must be inside the TSAM repository")
            path.mkdir(parents=True, exist_ok=False)
        except (OSError, ValueError) as exc:
            error = str(exc)
    if dist.is_initialized():
        message = [error]
        dist.broadcast_object_list(message, src=0)
        error = message[0]
    if error:
        raise RuntimeError(error)
    return path


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def save_checkpoint(path, model, optimizer, epoch, best_iou, config, feature_config, audio_feature_config=None):
    checkpoint = {
        "model_spec": MODEL_SPEC, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "epoch": epoch, "best_iou": best_iou,
        "config": config, "text_feature_config": feature_config,
        "audio_feature_config": audio_feature_config,
        "torch_version": str(torch.__version__),
    }
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_spec") != MODEL_SPEC:
        raise ValueError("Checkpoint architecture does not match this TSAM implementation")
    model = TSAM()
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device), checkpoint
