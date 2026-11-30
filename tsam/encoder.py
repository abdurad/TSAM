"""Frozen SAM image encoder with a trainable parallel temporal branch."""

from copy import deepcopy
from functools import partial

import torch
from torch import nn

from .modules import CachedMemory
from .sam.image_encoder import ImageEncoderViT


class TemporalImageEncoder(ImageEncoderViT):
    num_temporal_blocks = 4

    def __init__(self):
        super().__init__(
            img_size=1024, patch_size=16, embed_dim=768, depth=12,
            num_heads=12, mlp_ratio=4, out_chans=256, qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6), use_rel_pos=True,
            window_size=14, global_attn_indexes=(2, 5, 8, 11))
        self.requires_grad_(False)
        self.temporal_blocks = nn.ModuleList(
            deepcopy(block).requires_grad_(True) for block in self.blocks[-self.num_temporal_blocks:])
        self.visual_memory = nn.ModuleList(CachedMemory() for _ in range(self.num_temporal_blocks))
        self.multimodal_adapters = nn.ModuleList(
            nn.Sequential(nn.Linear(256, 1536), nn.GELU(), nn.Linear(1536, 768))
            for _ in range(self.num_temporal_blocks))

    def initialize_temporal_blocks(self):
        for temporal, spatial in zip(self.temporal_blocks, self.blocks[-self.num_temporal_blocks:]):
            temporal.load_state_dict(spatial.state_dict())

    def forward(self, images, audio):
        batch, frames, channels, height, width = images.shape
        spatial = self.patch_embed(images.reshape(batch * frames, channels, height, width))
        spatial = spatial + self.pos_embed
        grid_height, grid_width = spatial.shape[1:3]
        temporal = torch.zeros_like(spatial)
        for index, block in enumerate(self.blocks):
            if index >= len(self.blocks) - self.num_temporal_blocks:
                branch_index = index - (len(self.blocks) - self.num_temporal_blocks)
                visual = spatial.reshape(batch, frames, grid_height, grid_width, -1)
                cached = self.visual_memory[branch_index](visual).reshape_as(spatial)
                conditioning = self.multimodal_adapters[branch_index](audio)
                conditioning = conditioning.reshape(batch * frames, 1, 1, -1)
                temporal = self.temporal_blocks[branch_index](temporal + cached + conditioning)
            spatial = block(spatial)
        return self.neck((spatial + temporal).permute(0, 3, 1, 2))
