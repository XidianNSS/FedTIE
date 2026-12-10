from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from federated_unilora.config import ExperimentConfig

try:
    from opacus import PrivacyEngine
    from opacus.accountants.utils import get_noise_multiplier
except Exception:  # pragma: no cover
    PrivacyEngine = None
    get_noise_multiplier = None


def _build_optimizer(model: nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """Build AdamW with split learning rates for LoRA/theta and other params."""
    theta_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "theta_d" in name or "lora_" in name:
            theta_params.append(param)
        else:
            other_params.append(param)

    groups = []
    if theta_params:
        groups.append({"params": theta_params, "lr": cfg.lr_theta})
    if other_params:
        groups.append({"params": other_params, "lr": cfg.lr_classifier})
    if not groups:
        raise RuntimeError("No trainable parameters found for local training.")
    return torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_type: str,
    warmup_steps: int,
    warmup_ratio: float,
    total_steps: int,
):
    """Create LR scheduler with warmup."""
    if warmup_steps > 0:
        effective_warmup_steps = int(warmup_steps)
    else:
        effective_warmup_steps = int(total_steps * warmup_ratio)
    if scheduler_type == "linear-decay":
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=effective_warmup_steps,
            num_training_steps=total_steps,
        )
    if scheduler_type == "cosine-decay":
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=effective_warmup_steps,
            num_training_steps=total_steps,
        )
    if scheduler_type == "constant":
        return get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=effective_warmup_steps,
        )
    raise ValueError(f"Unsupported scheduler type: {scheduler_type}")


def _causal_lm_label_smoothed_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    smoothing: float,
) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    vocab_size = int(shift_logits.size(-1))

    flat_logits = shift_logits.view(-1, vocab_size)
    flat_labels = shift_labels.view(-1)
    if not torch.any(flat_labels != -100):
        return flat_logits.sum() * 0.0
    return F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=-100,
        label_smoothing=float(smoothing),
    )


def _compute_training_loss(
    cfg: ExperimentConfig,
    batch: dict[str, torch.Tensor],
    outputs,
) -> torch.Tensor:
    if (
        cfg.task_name == "e2e_nlg"
        and float(cfg.nlg_label_smoothing) > 0.0
        and "labels" in batch
        and hasattr(outputs, "logits")
    ):
        return _causal_lm_label_smoothed_loss(
            logits=outputs.logits,
            labels=batch["labels"],
            smoothing=float(cfg.nlg_label_smoothing),
        )
    return outputs.loss


def _next_batch(iterator, loader):
    """Fetch next batch and auto-restart iterator on exhaustion."""
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _solve_noise_multiplier_if_needed(
    cfg: ExperimentConfig,
    dataset_len: int,
    logical_batch_size: int,
    total_steps_for_accountant: int,
) -> float:
    """Solve DP noise multiplier from epsilon/delta when not given explicitly."""
    if cfg.noise_multiplier is not None:
        return float(cfg.noise_multiplier)
    if get_noise_multiplier is None:
        raise RuntimeError(
            "opacus.accountants.utils.get_noise_multiplier is unavailable. "
            "Install opacus or pass --noise_multiplier explicitly."
        )
    sample_rate = min(0.999, float(logical_batch_size) / float(max(1, dataset_len)))
    return float(
        get_noise_multiplier(
            target_epsilon=float(cfg.epsilon),
            target_delta=float(cfg.delta),
            sample_rate=sample_rate,
            steps=int(total_steps_for_accountant),
            accountant="prv",
        )
    )


def train_local_model(
    model: nn.Module,
    dataloader: DataLoader,
    cfg: ExperimentConfig,
    local_steps: int,
    use_dp: bool,
    total_steps_for_accountant: int,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    """Run local client training and return report + trainable parameter snapshot."""
    if local_steps <= 0:
        return {"loss": 0.0, "epsilon": 0.0, "sigma": 0.0}, {}

    accumulation_steps = int(cfg.accumulation_steps)
    if accumulation_steps <= 0:
        raise ValueError("--accumulation_steps must be >= 1.")

    use_cuda = cfg.device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(cfg.device if use_cuda else "cpu")
    model.to(device)
    model.train()

    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(
        optimizer=optimizer,
        scheduler_type=cfg.scheduler_type,
        warmup_steps=cfg.warmup_steps,
        warmup_ratio=cfg.warmup_ratio,
        total_steps=local_steps,
    )

    epsilon = 0.0
    sigma = 0.0
    train_loader: DataLoader = dataloader
    privacy_engine = None
    if use_dp:
        if PrivacyEngine is None:
            raise RuntimeError("DP requested but opacus is not installed.")

        micro_batch_size = max(1, int(cfg.batch_size))
        logical_batch_size = max(1, micro_batch_size * accumulation_steps)
        sigma = _solve_noise_multiplier_if_needed(
            cfg=cfg,
            dataset_len=len(dataloader.dataset),
            logical_batch_size=logical_batch_size,
            total_steps_for_accountant=total_steps_for_accountant,
        )

        private_loader = DataLoader(
            dataloader.dataset,
            batch_size=micro_batch_size,
            shuffle=True,
            collate_fn=dataloader.collate_fn,
            drop_last=False,
        )
        privacy_engine = PrivacyEngine()
        make_private_kwargs = dict(
            module=model,
            optimizer=optimizer,
            data_loader=private_loader,
            noise_multiplier=sigma,
            max_grad_norm=float(cfg.max_grad_norm),
            grad_sample_mode="hooks",
        )
        if "poisson_sampling" in inspect.signature(privacy_engine.make_private).parameters:
            make_private_kwargs["poisson_sampling"] = False
        model, optimizer, train_loader = privacy_engine.make_private(**make_private_kwargs)

    losses: list[float] = []
    iterator = iter(train_loader)
    optimizer.zero_grad()
    for _ in range(local_steps):
        step_loss = 0.0
        for _ in range(accumulation_steps):
            batch, iterator = _next_batch(iterator, train_loader)
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch)
            loss = _compute_training_loss(cfg=cfg, batch=batch, outputs=outputs)
            # Non-DP path needs explicit averaging over accumulation steps.
            backward_loss = loss if use_dp else (loss / accumulation_steps)
            backward_loss.backward()
            step_loss += float(loss.detach().cpu().item())

        if not use_dp:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        losses.append(step_loss / accumulation_steps)

    if use_dp and privacy_engine is not None:
        epsilon = float(privacy_engine.get_epsilon(float(cfg.delta)))

    trained_model = model._module if hasattr(model, "_module") else model
    trained_state = {}
    for name, param in trained_model.named_parameters():
        if param.requires_grad:
            trained_state[name] = param.detach().cpu().clone()

    try:
        model.to("cpu")
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "loss": float(sum(losses) / max(1, len(losses))),
        "epsilon": epsilon,
        "sigma": sigma,
    }
    return report, trained_state
