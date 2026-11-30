"""Ref-AVS evaluation metrics for TSAM; see licenses/REF-AVS-LICENSE."""

import torch


@torch.no_grad()
def mask_iou(logits, target):
    """Mean frame IoU at probability > 0.4, including empty-target background IoU."""
    prediction = (logits.sigmoid() > 0.4).flatten(1)
    target = target.flatten(1)
    intersection = (prediction * target).sum(dim=1)
    union = torch.maximum(prediction, target).sum(dim=1)
    empty = target.sum(dim=1) == 0
    background = ((1 - target) * (~prediction)).sum(dim=1)
    intersection = torch.where(empty, background, intersection)
    union = torch.where(empty, target.shape[1], union)
    return (intersection / (union + 1e-7)).mean()


@torch.no_grad()
def null_score(logits):
    """Square root of foreground fraction across all frames, at probability > 0.5."""
    return (logits.sigmoid() > 0.5).double().mean().sqrt()


@torch.no_grad()
def f_score(logits, target):
    """Maximum mean precision/recall F-score over 255 thresholds, beta squared 0.3."""
    prediction = logits.sigmoid().flatten(1)
    target = target.flatten(1)
    nonempty = target.sum(dim=1) > 0
    prediction, target = prediction[nonempty], target[nonempty]
    if prediction.shape[0] == 0:
        return logits.new_zeros(())
    thresholds = torch.linspace(0, 1 - 1e-10, 255, device=logits.device)
    best = logits.new_zeros(())
    for chunk in thresholds.split(16):
        binary = prediction[:, None] >= chunk[None, :, None]
        true_positive = (binary * target[:, None]).sum(dim=-1)
        precision = true_positive / (binary.sum(dim=-1) + 1e-20)
        recall = true_positive / (target.sum(dim=-1, keepdim=True) + 1e-20)
        scores = 1.3 * precision * recall / (0.3 * precision + recall)
        scores = torch.nan_to_num(scores, nan=0.0)
        best = torch.maximum(best, scores.mean(dim=0).max())
    return best
