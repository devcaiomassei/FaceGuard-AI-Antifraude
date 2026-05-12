import os
from dataclasses import dataclass
from typing import Any

from app.ml.pytorch_models import require_torch


@dataclass(frozen=True)
class TrainingMetrics:
    loss: float
    batches: int


def train_epoch(model: Any, dataloader: Any, optimizer: Any, criterion: Any, device: str) -> TrainingMetrics:
    torch, _ = require_torch()
    model.train()
    total_loss = 0.0
    batches = 0
    for batch in dataloader:
        optimizer.zero_grad(set_to_none=True)
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach().cpu())
        batches += 1
    denominator = max(batches, 1)
    return TrainingMetrics(loss=total_loss / denominator, batches=batches)


def wrap_distributed(model: Any, device_id: int | None = None) -> Any:
    torch, _ = require_torch()
    if not torch.distributed.is_available():
        return model
    if not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        rank = int(os.getenv("RANK", "0"))
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        torch.distributed.init_process_group(backend=backend, rank=rank, world_size=world_size)
    from torch.nn.parallel import DistributedDataParallel

    if device_id is None:
        return DistributedDataParallel(model)
    return DistributedDataParallel(model, device_ids=[device_id])
