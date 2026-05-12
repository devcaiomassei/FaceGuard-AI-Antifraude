from typing import Any

from app.ml.pytorch_models import require_torch


def build_contrastive_loss(margin: float = 1.0) -> Any:
    torch, _ = require_torch()

    class ContrastiveDistance(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, left: Any, right: Any) -> Any:
            diff = left - right
            distance = torch.sqrt(torch.sum(diff * diff, dim=1) + 1e-8)
            ctx.save_for_backward(diff, distance)
            return distance

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any]:
            diff, distance = ctx.saved_tensors
            grad = grad_output.unsqueeze(1) * diff / distance.unsqueeze(1).clamp_min(1e-8)
            return grad, -grad

    class ContrastiveLoss(torch.nn.Module):
        def forward(self, left: Any, right: Any, label: Any) -> Any:
            distance = ContrastiveDistance.apply(left, right)
            positive = label * distance.pow(2)
            negative = (1 - label) * torch.clamp(margin - distance, min=0).pow(2)
            return torch.mean(positive + negative)

    return ContrastiveLoss()
