from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

try:
    from transformers.pytorch_utils import Conv1D
except Exception:  # pragma: no cover
    Conv1D = None

from federated_unilora.data.glue import GLUE_TASKS
from federated_unilora.methods.hsip import AdapterSegment, HSIPProjectionPlan
from federated_unilora.models.adapters import UniLoRALinear, WarmupLoRALinear


def infer_num_labels(task_name: str) -> int:
    if task_name not in GLUE_TASKS:
        raise ValueError(f"Unsupported GLUE task: {task_name}")
    return GLUE_TASKS[task_name].num_labels


def _load_base_model(
    model_name: str,
    num_labels: int | None,
    cache_dir: str,
    local_files_only: bool,
    task_type: str,
) -> nn.Module:
    if task_type == "glue":
        if num_labels is None:
            raise ValueError("num_labels is required for GLUE tasks.")
        return AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    if task_type == "nlg":
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
        if getattr(model.config, "pad_token_id", None) is None:
            eos_id = getattr(model.config, "eos_token_id", None)
            if eos_id is not None:
                model.config.pad_token_id = int(eos_id)
        return model
    raise ValueError(f"Unsupported task_type: {task_type}")


def _get_parent_module(model: nn.Module, module_path: str) -> tuple[nn.Module, str]:
    parts = module_path.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def _get_module(model: nn.Module, module_path: str) -> nn.Module:
    module = model
    for p in module_path.split("."):
        module = getattr(module, p)
    return module


def _is_lora_compatible_module(module: nn.Module) -> bool:
    if isinstance(module, nn.Linear):
        return True
    if Conv1D is not None and isinstance(module, Conv1D):
        return True
    return False


def _iter_target_linear_names(
    model: nn.Module,
    target_modules: Iterable[str],
    task_type: str = "glue",
) -> list[str]:
    targets = list(target_modules)
    out = []
    for name, module in model.named_modules():
        if not _is_lora_compatible_module(module):
            continue
        leaf = name.split(".")[-1]
        if leaf in targets or any(name.endswith(t) for t in targets):
            out.append(name)
    if task_type == "nlg":
        # Align GPT-style NLG setup with attention-only LoRA injection.
        out = [name for name in out if ".attn." in name]
    return sorted(out)


def _set_classifier_trainable(model: nn.Module, trainable: bool) -> None:
    # Keep existing behavior for GLUE heads; LM head remains frozen by default.
    for name, param in model.named_parameters():
        if "classifier" in name or ".score." in name:
            param.requires_grad = trainable


def _set_lora_trainable(
    model: nn.Module,
    train_lora_a: bool,
    train_lora_b: bool,
) -> None:
    for module in model.modules():
        if not isinstance(module, WarmupLoRALinear):
            continue
        module.lora_A.requires_grad = train_lora_a
        module.lora_B.requires_grad = train_lora_b


def _freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def build_warmup_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_lora_a: bool = True,
    train_lora_b: bool = True,
    train_classifier: bool = True,
    task_type: str = "glue",
) -> tuple[nn.Module, list[AdapterSegment]]:
    model = _load_base_model(
        model_name=model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        task_type=task_type,
    )
    _freeze_all(model)

    layer_names = _iter_target_linear_names(model, target_modules, task_type=task_type)
    if not layer_names:
        raise RuntimeError(f"No target LoRA modules found for: {target_modules}")

    segments: list[AdapterSegment] = []
    cursor = 0
    for name in layer_names:
        parent, child_name = _get_parent_module(model, name)
        old_layer = getattr(parent, child_name)
        new_layer = WarmupLoRALinear(
            base_layer=old_layer,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        setattr(parent, child_name, new_layer)

        b_numel = int(new_layer.lora_B.numel())
        a_numel = int(new_layer.lora_A.numel())
        segments.append(
            AdapterSegment(
                layer_name=name,
                kind="B",
                shape=tuple(new_layer.lora_B.shape),
                start=cursor,
                end=cursor + b_numel,
            )
        )
        cursor += b_numel
        segments.append(
            AdapterSegment(
                layer_name=name,
                kind="A",
                shape=tuple(new_layer.lora_A.shape),
                start=cursor,
                end=cursor + a_numel,
            )
        )
        cursor += a_numel

    _set_lora_trainable(
        model,
        train_lora_a=train_lora_a,
        train_lora_b=train_lora_b,
    )
    _set_classifier_trainable(model, trainable=train_classifier)
    return model, segments


def build_ffa_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_classifier: bool,
    task_type: str = "glue",
) -> nn.Module:
    return build_lora_fedavg_model(
        model_name=model_name,
        num_labels=num_labels,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        train_lora_a=False,
        train_lora_b=True,
        train_classifier=train_classifier,
        task_type=task_type,
    )


def build_fedit_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_classifier: bool,
    task_type: str = "glue",
) -> nn.Module:
    return build_lora_fedavg_model(
        model_name=model_name,
        num_labels=num_labels,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        train_lora_a=True,
        train_lora_b=True,
        train_classifier=train_classifier,
        task_type=task_type,
    )


def build_fedsvd_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_classifier: bool,
    task_type: str = "glue",
) -> nn.Module:
    return build_lora_fedavg_model(
        model_name=model_name,
        num_labels=num_labels,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        train_lora_a=False,
        train_lora_b=True,
        train_classifier=train_classifier,
        task_type=task_type,
    )


def build_fedask_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_classifier: bool,
    train_lora_a: bool = True,
    task_type: str = "glue",
) -> nn.Module:
    return build_lora_fedavg_model(
        model_name=model_name,
        num_labels=num_labels,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        train_lora_a=train_lora_a,
        train_lora_b=True,
        train_classifier=train_classifier,
        task_type=task_type,
    )


def build_lora_fedavg_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    cache_dir: str,
    local_files_only: bool,
    train_lora_a: bool,
    train_lora_b: bool,
    train_classifier: bool,
    task_type: str = "glue",
) -> nn.Module:
    model, _ = build_warmup_model(
        model_name=model_name,
        num_labels=num_labels,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        dropout=dropout,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        train_lora_a=train_lora_a,
        train_lora_b=train_lora_b,
        train_classifier=train_classifier,
        task_type=task_type,
    )
    return model


def extract_warmup_high_dim_vector(model: nn.Module, segments: list[AdapterSegment]) -> np.ndarray:
    out = np.zeros(segments[-1].end if segments else 0, dtype=np.float32)
    for seg in segments:
        layer = _get_module(model, seg.layer_name)
        if not isinstance(layer, WarmupLoRALinear):
            raise TypeError(
                f"Expected WarmupLoRALinear for segment {seg.layer_name}, got {type(layer)}"
            )
        tensor = layer.lora_B if seg.kind == "B" else layer.lora_A
        out[seg.start : seg.end] = tensor.detach().cpu().numpy().reshape(-1).astype(np.float32)
    return out


def build_unilora_model(
    model_name: str,
    num_labels: int | None,
    target_modules: list[str],
    rank: int,
    alpha: float,
    dropout: float,
    projection: HSIPProjectionPlan,
    theta_d_init: np.ndarray | None,
    cache_dir: str,
    local_files_only: bool,
    train_classifier: bool = True,
    task_type: str = "glue",
) -> nn.Module:
    model = _load_base_model(
        model_name=model_name,
        num_labels=num_labels,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        task_type=task_type,
    )
    _freeze_all(model)

    theta_d = torch.zeros(projection.theta_d_length, dtype=torch.float32)
    if theta_d_init is not None:
        if theta_d_init.shape[0] != projection.theta_d_length:
            raise ValueError("theta_d_init shape mismatch.")
        theta_d.copy_(torch.from_numpy(theta_d_init.astype(np.float32)))
    shared_theta_d = nn.Parameter(theta_d)

    seg_map: dict[str, dict[str, AdapterSegment]] = defaultdict(dict)
    for seg in projection.segments:
        seg_map[seg.layer_name][seg.kind] = seg

    layer_names = _iter_target_linear_names(model, target_modules, task_type=task_type)
    if not layer_names:
        raise RuntimeError(f"No target LoRA modules found for: {target_modules}")

    for name in layer_names:
        if name not in seg_map or "A" not in seg_map[name] or "B" not in seg_map[name]:
            raise KeyError(f"Projection segments for layer {name} are missing.")
        seg_a = seg_map[name]["A"]
        seg_b = seg_map[name]["B"]
        idx_a_np, scl_a_np = projection.segment_arrays(seg_a)
        idx_b_np, scl_b_np = projection.segment_arrays(seg_b)

        parent, child_name = _get_parent_module(model, name)
        old_layer = getattr(parent, child_name)
        new_layer = UniLoRALinear(
            base_layer=old_layer,
            theta_d=shared_theta_d,
            index_a=torch.from_numpy(idx_a_np),
            index_b=torch.from_numpy(idx_b_np),
            scale_a=torch.from_numpy(scl_a_np),
            scale_b=torch.from_numpy(scl_b_np),
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        setattr(parent, child_name, new_layer)

    shared_theta_d.requires_grad = True
    _set_classifier_trainable(model, trainable=train_classifier)
    return model
