import argparse
import csv
import json
from pathlib import Path
from urllib.parse import quote


def read_records(metadata):
    with metadata.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"vid", "uid", "split", "fid", "exp"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Metadata must contain columns: {sorted(required)}")
        records = list(reader)
    if not records:
        raise ValueError("Metadata contains no expressions")
    for row_index, record in enumerate(records):
        uid = record["uid"]
        if not uid:
            raise ValueError(f"Empty expression UID at metadata row {row_index}")
        if not record["exp"].strip():
            raise ValueError(f"Empty expression for UID: {uid}")
        record["record_id"] = f"{row_index:06d}"
    return records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory; existing directories are never overwritten")
    parser.add_argument("--model", default="distilbert/distilroberta-base")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=25)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 2:
        parser.error("batch-size must be positive and max-length must be at least 2")
    return args


def main():
    args = parse_args()
    records = read_records(args.metadata)
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")

    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device requested but no GPU is available")

    model_options = {
        "revision": args.revision,
        "cache_dir": str(args.cache_dir) if args.cache_dir else None,
        "local_files_only": args.local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(args.model, **model_options)
    model = AutoModel.from_pretrained(args.model, **model_options).to(device).eval()
    if model.config.hidden_size != 768:
        raise ValueError("TSAM requires a text encoder with hidden size 768")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    features_dir = args.output_dir / "features"
    features_dir.mkdir()
    config = {
        "model": args.model,
        "requested_revision": args.revision,
        "resolved_revision": getattr(model.config, "_commit_hash", None),
        "metadata": str(args.metadata.resolve()),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "feature_shape": [1, args.max_length, 768],
        "feature_dtype": "float32",
        "expression_count": len(records),
    }
    with (args.output_dir / "config.json").open("x") as handle:
        json.dump(config, handle, indent=2)

    with (args.output_dir / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
        with torch.inference_mode():
            for start in range(0, len(records), args.batch_size):
                batch = records[start:start + args.batch_size]
                inputs = tokenizer(
                    [record["exp"] for record in batch],
                    max_length=args.max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                attention_masks = inputs["attention_mask"].tolist()
                inputs = {key: value.to(device) for key, value in inputs.items()}
                embeddings = model(**inputs).last_hidden_state.float().cpu().numpy()
                expected = (len(batch), args.max_length, 768)
                if embeddings.shape != expected or not np.isfinite(embeddings).all():
                    raise RuntimeError(f"Invalid encoder output: {embeddings.shape}")
                for index, record in enumerate(batch):
                    filename = record["record_id"] + "_" + quote(record["uid"], safe="") + ".npy"
                    relative_path = Path("features") / filename
                    with (args.output_dir / relative_path).open("xb") as handle:
                        np.save(handle, embeddings[index:index + 1], allow_pickle=False)
                    entry = dict(record)
                    entry["feature_path"] = relative_path.as_posix()
                    entry["attention_mask"] = attention_masks[index]
                    manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
                manifest.flush()
                print(f"Extracted {start + len(batch)}/{len(records)} expressions", flush=True)

    (args.output_dir / "COMPLETE").write_text(f"{len(records)}\n")
    print(f"Saved features and manifest to {args.output_dir}")


if __name__ == "__main__":
    main()
