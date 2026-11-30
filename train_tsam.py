import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset

from tsam.config import MODEL_SPEC, ROOT, load_config
from tsam.data import TSAMDataset
from tsam.engine import evaluate, train_epoch
from tsam.model import TSAM
from tsam.runtime import (create_output_directory, save_checkpoint, seed_everything,
                          setup_runtime, shutdown_runtime, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tsam.yaml")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = load_config(args.config)
    device, rank, world_size = setup_runtime(args.device)
    try:
        seed_everything(config["training"]["seed"])
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = args.output_dir or ROOT / "runs" / f"tsam_{timestamp}"
        if world_size > 1:
            import torch.distributed as dist
            shared_path = [str(output) if rank == 0 else None]
            dist.broadcast_object_list(shared_path, src=0)
            output = Path(shared_path[0])
        output = create_output_directory(output, rank)
        train_data = TSAMDataset(config["data_dir"], config["text_features_dir"], "train", config.get("audio_features_dir"))
        validation = TSAMDataset(config["data_dir"], config["text_features_dir"], "val", config.get("audio_features_dir"))
        validation = Subset(validation, range(rank, len(validation), world_size))
        settings = config["training"]
        sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank,
                                     seed=settings["seed"], shuffle=True) if world_size > 1 else None
        loader_options = {"num_workers": settings["num_workers"], "pin_memory": device.type == "cuda"}
        if settings["num_workers"] > 0:
            loader_options["multiprocessing_context"] = "spawn"
        train_loader = DataLoader(train_data, batch_size=settings["batch_size"], sampler=sampler,
                                  shuffle=sampler is None, **loader_options)
        val_loader = DataLoader(validation, batch_size=1, shuffle=False, **loader_options)
        model = TSAM()
        model.initialize_from_sam(config["sam_checkpoint"])
        model = model.to(device)
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                      lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
        if rank == 0:
            write_json(output / "config.json", {"model_spec": MODEL_SPEC, "config": config,
                       "text_feature_config": train_data.feature_config,
                       "audio_feature_config": train_data.audio_feature_config, "world_size": world_size,
                       "torch_version": str(torch.__version__)})
            print(f"Run directory: {output}\nWorld size: {world_size}", flush=True)
            print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}", flush=True)
        wrapped = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None,
                                          broadcast_buffers=False, find_unused_parameters=True) if world_size > 1 else model
        best_iou = float("-inf")
        for epoch in range(1, settings["epochs"] + 1):
            if sampler is not None:
                sampler.set_epoch(epoch)
            loss = train_epoch(wrapped, train_loader, optimizer, device, epoch, rank)
            metrics = evaluate(model, val_loader, device, "val")
            improved = metrics["J"] > best_iou
            best_iou = max(best_iou, metrics["J"])
            if rank == 0:
                record = {"epoch": epoch, "training_loss": loss, "validation": metrics,
                          "best_validation_J": best_iou}
                print(record, flush=True)
                with (output / "history.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                for filename in (["last.pt", "best.pt"] if improved else ["last.pt"]):
                    save_checkpoint(output / filename, model, optimizer, epoch, best_iou,
                                    config, train_data.feature_config, train_data.audio_feature_config)
    finally:
        shutdown_runtime()


if __name__ == "__main__":
    main()
