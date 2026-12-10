from __future__ import annotations

import hashlib
from typing import Iterable

import torch
import torch.nn as nn

from federated_unilora.models.adapters import WarmupLoRALinear
from federated_unilora.models.state import (
    average_trainable_states,
    load_trainable_state_dict,
)


def _normalize_client_weights(weights: Iterable[float], expected_len: int) -> list[float]:
    values = [float(w) for w in weights]
    if len(values) != expected_len:
        raise ValueError("client_weights length mismatch")
    total = float(sum(values))
    if total <= 0:
        raise ValueError("client_weights sum must be positive")
    return [w / total for w in values]


def _is_classifier_param(name: str) -> bool:
    return "classifier" in name or ".score." in name


def _stable_sketch_seed(base_seed: int, layer_name: str, d_in: int, sketch_dim: int) -> int:
    payload = f"{base_seed}:{layer_name}:{d_in}:{sketch_dim}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) % (2**31 - 1)


def _get_client_param_or_global(
    key: str,
    state: dict[str, torch.Tensor],
    global_state: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    if key in state:
        return state[key].to(device=device, dtype=torch.float32)
    return global_state[key].to(device=device, dtype=torch.float32)


@torch.no_grad()
def aggregate_one_stage_fedavg(
    global_model: nn.Module,
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
    train_classifier: bool,
) -> None:
    """Weighted FedAvg over trainable params (existing baseline behavior)."""
    del train_classifier
    agg_state = average_trainable_states(client_states, client_weights)
    load_trainable_state_dict(global_model, agg_state)


@torch.no_grad()
def aggregate_one_stage_fedsvd(
    global_model: nn.Module,
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
    train_classifier: bool,
) -> None:
    """
    FedSVD server aggregation:
    1) Aggregate client LoRA B updates by weighted average.
    2) For each LoRA layer, compute SVD on (B_agg @ A_prev) and re-parameterize:
       B_new = U_r @ diag(S_r), A_new = V_r^T.
    3) Optionally aggregate classifier head with weighted average.
    """
    if not client_states:
        return

    weights = _normalize_client_weights(client_weights, len(client_states))
    device = next(global_model.parameters()).device
    global_state = global_model.state_dict()

    if train_classifier:
        for key in list(global_state.keys()):
            if not _is_classifier_param(key):
                continue
            if any(key not in state for state in client_states):
                continue
            agg = torch.zeros_like(global_state[key], dtype=torch.float32, device=device)
            for wk, state in zip(weights, client_states):
                agg.add_(state[key].to(device=device, dtype=torch.float32), alpha=wk)
            global_state[key] = agg.to(dtype=global_state[key].dtype)

    for module_name, module in global_model.named_modules():
        if not isinstance(module, WarmupLoRALinear):
            continue
        key_a = f"{module_name}.lora_A"
        key_b = f"{module_name}.lora_B"
        if key_a not in global_state or key_b not in global_state:
            continue
        if any(key_b not in state for state in client_states):
            continue

        a_prev = global_state[key_a].to(device=device, dtype=torch.float32)
        b_dtype = global_state[key_b].dtype
        a_dtype = global_state[key_a].dtype
        rank_target = int(global_state[key_b].shape[1])
        rank_target = max(1, rank_target)

        b_agg = torch.zeros_like(global_state[key_b], dtype=torch.float32, device=device)
        for wk, state in zip(weights, client_states):
            b_agg.add_(state[key_b].to(device=device, dtype=torch.float32), alpha=wk)

        m = b_agg @ a_prev
        u, s, vh = torch.linalg.svd(m, full_matrices=False)
        r_eff = max(1, min(rank_target, int(s.shape[0])))

        u_r = u[:, :r_eff]
        s_r = s[:r_eff]
        vh_r = vh[:r_eff, :]
        b_new = u_r * s_r.unsqueeze(0)
        a_new = vh_r

        if r_eff < rank_target:
            d_out, _ = b_new.shape
            _, d_in = a_new.shape
            pad = rank_target - r_eff
            b_new = torch.cat(
                [b_new, torch.zeros(d_out, pad, device=device, dtype=b_new.dtype)],
                dim=1,
            )
            a_new = torch.cat(
                [a_new, torch.zeros(pad, d_in, device=device, dtype=a_new.dtype)],
                dim=0,
            )

        global_state[key_b] = b_new.to(dtype=b_dtype)
        global_state[key_a] = a_new.to(dtype=a_dtype)

    global_model.load_state_dict(global_state, strict=True)


@torch.no_grad()
def aggregate_one_stage_fedask(
    global_model: nn.Module,
    client_states: list[dict[str, torch.Tensor]],
    client_weights: list[float],
    train_classifier: bool,
    over_sketching: int,
    sketch_seed: int,
    use_global_a: bool,
) -> None:
    """
    FedASK server aggregation with two-stage sketching.

    Stage 1:
      Y_k = B_k (A_k Omega), Y_agg = sum_k w_k Y_k, Q = qr(Y_agg)
    Stage 2:
      Y2_k = A_k^T (B_k^T Q), Y2_agg = sum_k w_k Y2_k
      SVD(Y2_agg^T) = U S V^T
      B_new = Q U_r S_r^{1/2}, A_new = S_r^{1/2} V_r^T

    Notes:
    - If `use_global_a=True`, each client sketch uses server global A.
      This follows the DP round behavior in FedASK where local A is fixed.
    - Classifier aggregation is optional and uses weighted averaging.
    """
    if not client_states:
        return
    if over_sketching < 0:
        raise ValueError("over_sketching must be non-negative")

    weights = _normalize_client_weights(client_weights, len(client_states))
    device = next(global_model.parameters()).device
    global_state = global_model.state_dict()

    if train_classifier:
        for key in list(global_state.keys()):
            if not _is_classifier_param(key):
                continue
            if any(key not in state for state in client_states):
                continue
            agg = torch.zeros_like(global_state[key], dtype=torch.float32, device=device)
            for wk, state in zip(weights, client_states):
                agg.add_(state[key].to(device=device, dtype=torch.float32), alpha=wk)
            global_state[key] = agg.to(dtype=global_state[key].dtype)

    for module_name, module in global_model.named_modules():
        if not isinstance(module, WarmupLoRALinear):
            continue

        key_a = f"{module_name}.lora_A"
        key_b = f"{module_name}.lora_B"
        if key_a not in global_state or key_b not in global_state:
            continue
        if any(key_b not in state for state in client_states):
            continue

        a_prev = global_state[key_a].to(device=device, dtype=torch.float32)
        b_prev = global_state[key_b].to(device=device, dtype=torch.float32)
        rank_target = max(1, int(b_prev.shape[1]))
        d_out = int(b_prev.shape[0])
        d_in = int(a_prev.shape[1])
        sketch_dim = max(1, rank_target + int(over_sketching))

        rng = torch.Generator()
        rng.manual_seed(_stable_sketch_seed(sketch_seed, module_name, d_in, sketch_dim))
        omega = torch.randn(d_in, sketch_dim, generator=rng, dtype=torch.float32)
        omega = omega.to(device=device)

        y_agg = torch.zeros(d_out, sketch_dim, device=device, dtype=torch.float32)
        for wk, state in zip(weights, client_states):
            a_k = a_prev if use_global_a else _get_client_param_or_global(
                key_a, state, global_state, device
            )
            b_k = _get_client_param_or_global(key_b, state, global_state, device)
            y_agg.add_(b_k @ (a_k @ omega), alpha=wk)

        q_layer, _ = torch.linalg.qr(y_agg, mode="reduced")
        q_dim = int(q_layer.shape[1])
        y2_agg = torch.zeros(d_in, q_dim, device=device, dtype=torch.float32)

        for wk, state in zip(weights, client_states):
            a_k = a_prev if use_global_a else _get_client_param_or_global(
                key_a, state, global_state, device
            )
            b_k = _get_client_param_or_global(key_b, state, global_state, device)
            y2_agg.add_(a_k.transpose(0, 1) @ (b_k.transpose(0, 1) @ q_layer), alpha=wk)

        u, s, vh = torch.linalg.svd(y2_agg.transpose(0, 1), full_matrices=False)
        r_eff = max(1, min(rank_target, int(s.shape[0])))
        sqrt_s = torch.sqrt(torch.clamp_min(s[:r_eff], 0.0))

        b_new = q_layer @ (u[:, :r_eff] * sqrt_s.unsqueeze(0))
        a_new = sqrt_s.unsqueeze(1) * vh[:r_eff, :]

        if r_eff < rank_target:
            pad = rank_target - r_eff
            b_new = torch.cat(
                [b_new, torch.zeros(d_out, pad, device=device, dtype=b_new.dtype)],
                dim=1,
            )
            a_new = torch.cat(
                [a_new, torch.zeros(pad, d_in, device=device, dtype=a_new.dtype)],
                dim=0,
            )

        global_state[key_b] = b_new.to(dtype=global_state[key_b].dtype)
        global_state[key_a] = a_new.to(dtype=global_state[key_a].dtype)

    global_model.load_state_dict(global_state, strict=True)
