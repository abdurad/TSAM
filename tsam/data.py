"""TSAM dataset loading adapted from Ref-AVS; see licenses/REF-AVS-LICENSE."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class TSAMDataset(Dataset):
    num_frames = 10
    num_text_tokens = 25

    def __init__(self, data_dir, text_features_dir, split, audio_features_dir=None):
        self.data_dir = Path(data_dir)
        self.text_features_dir = Path(text_features_dir)
        with (self.data_dir / "metadata.csv").open(newline="", encoding="utf-8-sig") as handle:
            metadata = list(csv.DictReader(handle))
        manifest_path = self.text_features_dir / "manifest.jsonl"
        with manifest_path.open(encoding="utf-8") as handle:
            manifest = [json.loads(line) for line in handle]
        complete = self.text_features_dir / "COMPLETE"
        if not complete.is_file() or complete.read_text().strip() != str(len(metadata)):
            raise ValueError("Text extraction is incomplete or belongs to different metadata")
        if len(manifest) != len(metadata):
            raise ValueError("Text manifest and metadata have different row counts")
        feature_config = json.loads((self.text_features_dir / "config.json").read_text())
        if feature_config["feature_shape"] != [1, 25, 768]:
            raise ValueError("TSAM requires text features with shape [1, 25, 768]")
        self.feature_config = feature_config
        self.records = []
        for index, (row, entry) in enumerate(zip(metadata, manifest)):
            if entry.get("record_id") != f"{index:06d}" or any(
                    entry.get(key) != row[key] for key in ("vid", "uid", "split", "fid", "exp")):
                raise ValueError(f"Text manifest does not match metadata row {index}")
            if row["split"] == split:
                self.records.append(entry)
        if not self.records:
            raise ValueError(f"No metadata records for split {split!r}")
        self.audio_feature_config = None
        self.audio_features = None
        if audio_features_dir is not None:
            audio_root = Path(audio_features_dir).resolve()
            with (audio_root / "manifest.jsonl").open(encoding="utf-8") as handle:
                entries = [json.loads(line) for line in handle]
            complete = audio_root / "COMPLETE"
            if not complete.is_file() or complete.read_text().strip() != str(len(entries)):
                raise ValueError("Audio extraction is incomplete")
            self.audio_feature_config = json.loads((audio_root / "config.json").read_text())
            if self.audio_feature_config.get("feature_shape") != [10, 128]:
                raise ValueError("TSAM requires audio features with shape [10, 128]")
            self.audio_features = {}
            for entry in entries:
                key = entry["media_id"]
                path = (audio_root / entry["feature_path"]).resolve()
                if key in self.audio_features or not path.is_relative_to(audio_root):
                    raise ValueError("Duplicate audio ID or invalid audio feature path")
                self.audio_features[key] = path
            required = {entry["uid"].rsplit("_", 2)[0] for entry in self.records}
            missing = required - self.audio_features.keys()
            if missing:
                raise ValueError(f"Audio features missing for {len(missing)} media directories: {sorted(missing)[:3]}")
        self.image_transform = transforms.Compose([
            transforms.Resize((1024, 1024), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        video_dir = record["uid"].rsplit("_", 2)[0]
        media = self.data_dir / "media" / video_dir
        mask_dir = self.data_dir / "gt_mask" / video_dir / f"fid_{record['fid']}"
        images, masks = [], []
        for frame in range(self.num_frames):
            with Image.open(media / "frames" / f"{frame}.jpg") as image:
                images.append(self.image_transform(image.convert("RGB")))
            with Image.open(mask_dir / f"{frame:05d}.png") as image:
                image = image.convert("P").resize((224, 224), Image.Resampling.NEAREST)
                masks.append(torch.from_numpy((np.array(image) > 0).astype(np.float32))[None])
        feature_path = (self.text_features_dir / record["feature_path"]).resolve()
        if not feature_path.is_relative_to(self.text_features_dir.resolve()):
            raise ValueError("Feature path must remain inside the text feature directory")
        audio_path = media / "audio.npy" if self.audio_features is None else self.audio_features[video_dir]
        audio = np.load(audio_path, allow_pickle=False).astype(np.float32)
        text = np.load(feature_path, allow_pickle=False).astype(np.float32)
        if audio.shape != (10, 128) or text.shape != (1, 25, 768):
            raise ValueError(f"Invalid audio/text shape for record {record['record_id']}")
        if not np.isfinite(audio).all() or not np.isfinite(text).all():
            raise ValueError(f"Non-finite features for record {record['record_id']}")
        return {
            "images": torch.stack(images), "masks": torch.stack(masks),
            "audio": torch.from_numpy(audio), "text": torch.from_numpy(text[0]),
            "attention_mask": torch.tensor(record["attention_mask"], dtype=torch.bool),
            "record_id": record["record_id"], "uid": record["uid"],
            "video_dir": video_dir, "expression": record["exp"],
        }
