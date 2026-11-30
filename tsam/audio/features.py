import hashlib
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile

from .vggish import VGGish, VGGishInputProcessor


WEIGHTS_URL = "https://download.pytorch.org/torchaudio/models/vggish.pt"
WEIGHTS_SHA256 = "bc27374c59edc2b5e6e6a9cf44a3fa38e3089ec5ff2e145cfa3f36d3f51c31e5"
SAMPLE_RATE = 16000


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_weights(cache_dir, weights=None, local_files_only=False):
    path = Path(weights) if weights is not None else Path(cache_dir) / "vggish.pt"
    if not path.is_file():
        if weights is not None or local_files_only:
            raise FileNotFoundError(f"VGGish weights not available: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with urllib.request.urlopen(WEIGHTS_URL, timeout=120) as response, temporary.open("wb") as handle:
                for chunk in iter(lambda: response.read(1024 * 1024), b""):
                    handle.write(chunk)
            if sha256_file(temporary) != WEIGHTS_SHA256:
                raise ValueError("Downloaded VGGish weights failed SHA-256 verification")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    if sha256_file(path) != WEIGHTS_SHA256:
        raise ValueError(f"VGGish weights failed SHA-256 verification: {path}")
    return path


def load_waveform(path):
    sample_rate, samples = wavfile.read(path)
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    sample_count = samples.shape[0]
    if sample_count == 0 or samples.ndim not in (1, 2):
        raise ValueError(f"Expected nonempty mono or stereo WAV audio: {path}")
    encoding = str(samples.dtype)
    if samples.ndim == 2:
        samples = samples[:, 0]
    if samples.dtype == np.uint8:
        samples = (samples.astype(np.float32) - 128) / 128
    elif np.issubdtype(samples.dtype, np.signedinteger):
        scale = float(2 ** (np.iinfo(samples.dtype).bits - 1))
        samples = samples.astype(np.float32) / scale
    elif np.issubdtype(samples.dtype, np.floating):
        samples = samples.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV encoding: {encoding}")
    if not np.isfinite(samples).all():
        raise ValueError(f"Non-finite waveform values: {path}")
    waveform = torch.from_numpy(np.ascontiguousarray(samples))
    waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    info = {"sample_rate": sample_rate, "channels": channels, "encoding": encoding,
            "duration_seconds": sample_count / sample_rate}
    return waveform, info


class AudioFeatureExtractor:
    def __init__(self, cache_dir, device="cpu", weights=None, local_files_only=False):
        self.device = torch.device(device)
        self.weights = get_weights(cache_dir, weights, local_files_only)
        self.model = VGGish().eval()
        self.model.load_state_dict(torch.load(self.weights, map_location="cpu", weights_only=True), strict=True)
        self.model = self.model.to(self.device)
        self.processor = VGGishInputProcessor()

    @torch.inference_mode()
    def __call__(self, waveform_path):
        waveform, info = load_waveform(waveform_path)
        if waveform.numel() < 15600:
            raise ValueError(f"Audio is too short for one VGGish window: {waveform_path}")
        inputs = self.processor(waveform)
        features = self.model(inputs.to(self.device)).float().cpu().numpy()
        if features.shape != (10, 128):
            raise ValueError(f"TSAM expects ten VGGish windows; got {features.shape} for {waveform_path}")
        if not np.isfinite(features).all():
            raise ValueError(f"Non-finite VGGish features: {waveform_path}")
        return features, info
