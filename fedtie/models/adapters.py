from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers.pytorch_utils import Conv1D
except Exception:  # pragma: no cover
    Conv1D = None


def _infer_in_out_features(base_layer: nn.Module) -> tuple[int, int]:
    if isinstance(base_layer, nn.Linear):
        return int(base_layer.in_features), int(base_layer.out_features)
    if Conv1D is not None and isinstance(base_layer, Conv1D):
        # GPT-2 Conv1D stores weight as [in_features, out_features].
        return int(base_layer.weight.shape[0]), int(base_layer.weight.shape[1])
    raise TypeError(f"Unsupported LoRA target module type: {type(base_layer)}")


class WarmupLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Module,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")

        in_features, out_features = _infer_in_out_features(base_layer)
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        param_dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=param_dtype))
        self.lora_B = nn.Parameter(torch.empty(out_features, rank, dtype=param_dtype))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base + delta


class UniLoRALinear(nn.Module):
    def __init__(
        self,
        base_layer: nn.Module,
        theta_d: nn.Parameter,
        index_a: torch.Tensor,
        index_b: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")

        _infer_in_out_features(base_layer)
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.theta_d = theta_d
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Keep these as plain attributes (not buffers) for Opacus compatibility.
        self.index_a = index_a.long()
        self.index_b = index_b.long()
        self.scale_a = scale_a.float()
        self.scale_b = scale_b.float()

    def _aligned_projection_tensors(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        theta = self.theta_d
        idx_a = self.index_a
        idx_b = self.index_b
        scl_a = self.scale_a
        scl_b = self.scale_b

        if idx_a.device != theta.device:
            idx_a = idx_a.to(theta.device)
            self.index_a = idx_a
        if idx_b.device != theta.device:
            idx_b = idx_b.to(theta.device)
            self.index_b = idx_b
        if scl_a.device != theta.device or scl_a.dtype != theta.dtype:
            scl_a = scl_a.to(device=theta.device, dtype=theta.dtype)
            self.scale_a = scl_a
        if scl_b.device != theta.device or scl_b.dtype != theta.dtype:
            scl_b = scl_b.to(device=theta.device, dtype=theta.dtype)
            self.scale_b = scl_b
        return idx_a, idx_b, scl_a, scl_b

    def _reconstruct(self) -> tuple[torch.Tensor, torch.Tensor]:
        idx_a, idx_b, scl_a, scl_b = self._aligned_projection_tensors()
        a = self.theta_d[idx_a] * scl_a
        b = self.theta_d[idx_b] * scl_b
        return a, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base_layer(x)
        a, b = self._reconstruct()
        delta = F.linear(F.linear(self.dropout(x), a), b) * self.scaling
        return base + delta

