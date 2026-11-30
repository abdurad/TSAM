from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import TemporalImageEncoder
from .modules import AudioTextFusion, DensePromptModule, SparsePromptModule, select_audio_queries
from .sam.mask_decoder import MaskDecoder
from .sam.position_encoding import PositionEmbeddingRandom
from .sam.transformer import TwoWayTransformer


class TSAM(nn.Module):
    num_audio_queries = 5
    num_temporal_blocks = TemporalImageEncoder.num_temporal_blocks
    image_size = 1024
    output_size = 224
    embedding_dim = 256

    def __init__(self):
        super().__init__()
        self.fusion = AudioTextFusion()
        self.image_encoder = TemporalImageEncoder()
        self.sparse_prompt = SparsePromptModule()
        self.dense_prompt = DensePromptModule()
        self.position_encoding = PositionEmbeddingRandom(128)
        self.mask_decoder = MaskDecoder(
            transformer_dim=256,
            transformer=TwoWayTransformer(depth=2, embedding_dim=256, num_heads=8, mlp_dim=2048),
            num_multimask_outputs=3, iou_head_depth=3, iou_head_hidden_dim=256)

    def initialize_from_sam(self, checkpoint):
        """Load SAM ViT-B, then initialize the temporal blocks from its last four blocks."""
        weights = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        encoder_weights = {key.removeprefix("image_encoder."): value
                           for key, value in weights.items() if key.startswith("image_encoder.")}
        result = self.image_encoder.load_state_dict(encoder_weights, strict=False)
        expected_missing = ("temporal_blocks.", "visual_memory.", "multimodal_adapters.")
        if result.unexpected_keys or any(not key.startswith(expected_missing) for key in result.missing_keys):
            raise ValueError(f"Incompatible SAM ViT-B image encoder: {result}")
        decoder_weights = {key.removeprefix("mask_decoder."): value
                           for key, value in weights.items() if key.startswith("mask_decoder.")}
        self.mask_decoder.load_state_dict(decoder_weights, strict=True)
        positional = weights["prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"]
        self.position_encoding.positional_encoding_gaussian_matrix.copy_(positional)
        self.image_encoder.initialize_temporal_blocks()

    def decode_masks(self, visual, sparse, dense):
        position = self.position_encoding(tuple(visual.shape[-2:])).unsqueeze(0)
        masks = []
        for index in range(visual.shape[0]):
            low_resolution, _ = self.mask_decoder(
                image_embeddings=visual[index:index + 1], image_pe=position,
                sparse_prompt_embeddings=sparse[index:index + 1],
                dense_prompt_embeddings=dense[index:index + 1], multimask_output=False)
            full_resolution = F.interpolate(low_resolution, (self.image_size, self.image_size),
                                            mode="bilinear", align_corners=False)
            masks.append(F.interpolate(full_resolution, (self.output_size, self.output_size),
                                       mode="bilinear", align_corners=False))
        return torch.cat(masks, dim=0)

    def forward(self, images, audio, text):
        """Return mask logits [B, T, 1, 224, 224] from images, audio and text features."""
        if images.ndim != 5 or images.shape[2:] != (3, 1024, 1024):
            raise ValueError("Images must have shape [B, T, 3, 1024, 1024]")
        batch, frames = images.shape[:2]
        if frames < self.num_audio_queries or audio.shape != (batch, frames, 128):
            raise ValueError("Audio must be [B, T, 128], with at least five frames")
        if text.ndim != 3 or text.shape[0] != batch or text.shape[-1] != 768:
            raise ValueError("Text must have shape [B, L, 768]")
        audio, text = self.fusion(audio, text)
        queries = select_audio_queries(audio, text, self.num_audio_queries)
        visual = self.image_encoder(images, audio)
        sparse = self.sparse_prompt(queries, visual)
        dense = self.dense_prompt(audio, visual, text)
        return self.decode_masks(visual, sparse, dense).reshape(batch, frames, 1, 224, 224)
