import torch
from torch import nn


class CachedMemory(nn.Module):
    """Scale each frame's features and subtract their running temporal mean."""

    def __init__(self):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(1))

    def forward(self, features):
        steps = torch.arange(1, features.shape[1] + 1, device=features.device,
                             dtype=features.dtype)
        steps = steps.reshape(1, -1, *([1] * (features.ndim - 2)))
        return (1 + self.beta) * features - features.cumsum(dim=1) / steps


class AudioTextFusion(nn.Module):
    """Joint self-attention on [batch, audio frames + text tokens, channels]."""

    def __init__(self, dim=256):
        super().__init__()
        self.audio_projection = nn.Sequential(
            nn.Linear(128, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
        self.text_projection = nn.Sequential(
            nn.Linear(768, 1536), nn.ReLU(), nn.Linear(1536, dim))
        self.attention = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.audio_memory = CachedMemory()

    def forward(self, audio, text):
        audio = self.audio_projection(audio)
        text = self.text_projection(text)
        combined = torch.cat((audio, text), dim=1)
        fused, _ = self.attention(combined, combined, combined, need_weights=False)
        audio_update, text_update = fused.split((audio.shape[1], text.shape[1]), dim=1)
        return self.audio_memory(audio_update), (text + text_update) / 2


def select_audio_queries(audio, text, count=5):
    """Choose audio frames with the largest similarity to any text token."""
    scores = (audio @ text.transpose(1, 2)).amax(dim=-1)
    indices = scores.topk(count, dim=1).indices
    return audio.gather(1, indices.unsqueeze(-1).expand(-1, -1, audio.shape[-1]))


class SparsePromptModule(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.attention = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(),
                                 nn.Linear(2 * dim, dim))

    def forward(self, audio_queries, visual):
        batch, count, dim = audio_queries.shape
        frames = visual.shape[0] // batch
        queries = audio_queries[:, None].expand(-1, frames, -1, -1)
        queries = queries.reshape(batch * frames, count, dim)
        visual = visual.flatten(2).transpose(1, 2)
        prompts, _ = self.attention(queries, visual, visual, need_weights=False)
        return self.ffn(prompts)


class DensePromptModule(nn.Module):
    """Visual queries attend to frame-aligned audio, then to reference text."""

    def __init__(self, dim=256):
        super().__init__()
        self.audio_attention = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.text_attention = nn.MultiheadAttention(dim, 8, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(),
                                 nn.Linear(2 * dim, dim))

    def forward(self, audio, visual, text):
        batch, frames, dim = audio.shape
        height, width = visual.shape[-2:]
        audio = audio.reshape(batch * frames, 1, dim)
        text = text[:, None].expand(-1, frames, -1, -1).reshape(batch * frames, -1, dim)
        queries = visual.flatten(2).transpose(1, 2)
        fused, _ = self.audio_attention(queries, audio, audio, need_weights=False)
        fused, _ = self.text_attention(fused, text, text, need_weights=False)
        return self.ffn(fused).transpose(1, 2).reshape(batch * frames, dim, height, width)
