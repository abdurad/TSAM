"""Binary cross-entropy plus soft IoU, with equal weights."""

import torch
from torch.nn import functional as F


def segmentation_loss(logits, target):
    probability = logits.sigmoid().flatten(-2)
    target_pixels = target.flatten(-2)
    intersection = (probability * target_pixels).sum(dim=-1)
    union = (probability + target_pixels).sum(dim=-1) - intersection
    iou_loss = 1 - intersection / union.clamp_min(torch.finfo(probability.dtype).eps)
    return F.binary_cross_entropy_with_logits(logits, target) + iou_loss.mean()
