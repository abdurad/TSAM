import torch
import torch.distributed as dist

from .losses import segmentation_loss
from .metrics import f_score, mask_iou, null_score


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


def train_epoch(model, loader, optimizer, device, epoch, rank):
    model.train()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for step, batch in enumerate(loader, 1):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["images"], batch["audio"], batch["text"])
        loss = segmentation_loss(prediction, batch["masks"])
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
        loss.backward()
        optimizer.step()
        count = prediction.shape[0]
        totals[0] += loss.detach().double() * count
        totals[1] += count
        if rank == 0 and (step == 1 or step % 50 == 0):
            print(f"Epoch {epoch} step {step}/{len(loader)} loss={loss.item():.6f}", flush=True)
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[0] / totals[1]).item()


@torch.inference_mode()
def evaluate(model, loader, device, split):
    """Average metrics per expression; distributed samplers must not pad records."""
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    for batch in loader:
        batch = move_batch(batch, device)
        prediction = model(batch["images"], batch["audio"], batch["text"])
        for logits, target in zip(prediction, batch["masks"]):
            if split == "test_n":
                totals[2] += null_score(logits)
            else:
                totals[0] += mask_iou(logits, target)
                totals[1] += f_score(logits, target)
            totals[3] += 1
    if dist.is_initialized():
        dist.all_reduce(totals)
    if totals[3] == 0:
        raise ValueError("Evaluation contains no records")
    result = {"expressions": int(totals[3].item())}
    if split == "test_n":
        result["S"] = (totals[2] / totals[3]).item()
    else:
        result["J"] = (totals[0] / totals[3]).item()
        result["F"] = (totals[1] / totals[3]).item()
    return result
