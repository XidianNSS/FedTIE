from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from torch.utils.data import DataLoader

from federated_unilora.config import ExperimentConfig
from federated_unilora.data import build_client_subsets, load_glue_task, load_nlg_task
from federated_unilora.data.glue import GLUE_TASKS
from federated_unilora.data.nlg import NLG_TASKS
from federated_unilora.methods import (
    HSIPStatsCollector,
    aggregate_one_stage_fedask,
    aggregate_one_stage_fedavg,
    aggregate_one_stage_fedsvd,
    build_hsip_projection,
    build_uniform_projection,
)
from federated_unilora.models import (
    average_trainable_states,
    build_fedask_model,
    build_fedit_model,
    build_fedsvd_model,
    build_ffa_model,
    build_unilora_model,
    build_warmup_model,
    extract_lora_classifier_state_dict,
    extract_trainable_state_dict,
    extract_warmup_high_dim_vector,
    infer_num_labels,
    load_parameter_state_dict,
    load_trainable_state_dict,
)
from federated_unilora.train.local import train_local_model
from federated_unilora.train.metrics import (
    evaluate_glue_model,
    evaluate_nlg_model,
    export_nlg_e2e_text_files,
)
from federated_unilora.utils import dump_json, select_device, set_global_seed


@dataclass(frozen=True)
class _TaskRuntime:
    task_type: str
    task_spec: Any
    train_set: Any
    val_set: Any
    test_set: Any
    tokenizer: Any
    collator: Any
    num_labels: int | None
    partition_labels: list[int] | None


def _make_client_loader(subset, cfg: ExperimentConfig, collator):
    return DataLoader(
        subset,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        drop_last=False,
    )


def _make_eval_loader(dataset, cfg: ExperimentConfig, collator):
    return DataLoader(
        dataset,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        drop_last=False,
    )


def _select_clients(num_clients: int, fraction: float, seed: int, round_idx: int) -> list[int]:
    rng = random.Random(seed + 1009 * round_idx)
    n = max(1, int(round(num_clients * fraction)))
    all_clients = list(range(num_clients))
    rng.shuffle(all_clients)
    return sorted(all_clients[:n])


def _resolve_local_steps(
    cfg: ExperimentConfig,
    dataloader: DataLoader,
    runtime: _TaskRuntime,
    is_warmup: bool,
) -> int:
    if runtime.task_type != "nlg":
        return int(cfg.warmup_local_steps if is_warmup else cfg.local_steps)

    local_epochs = cfg.warmup_local_epochs if is_warmup else cfg.local_epochs
    if local_epochs is None:
        return int(cfg.warmup_local_steps if is_warmup else cfg.local_steps)

    batches_per_epoch = max(1, len(dataloader))
    accumulation = max(1, int(cfg.accumulation_steps))
    optimizer_steps_per_epoch = max(1, int(math.ceil(batches_per_epoch / accumulation)))
    return int(max(1, int(local_epochs) * optimizer_steps_per_epoch))


def _stage_rounds(cfg: ExperimentConfig) -> int:
    return max(1, cfg.rounds - cfg.warmup_rounds)


def _load_task_runtime(cfg: ExperimentConfig) -> _TaskRuntime:
    if cfg.task_name in GLUE_TASKS:
        train_set, val_set, test_set, tokenizer, collator, task_spec = load_glue_task(
            task_name=cfg.task_name,
            model_name=cfg.model_name,
            cache_dir=cfg.cache_dir,
            max_seq_length=cfg.max_seq_length,
            local_files_only=cfg.local_files_only,
        )
        return _TaskRuntime(
            task_type="glue",
            task_spec=task_spec,
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
            tokenizer=tokenizer,
            collator=collator,
            num_labels=infer_num_labels(cfg.task_name),
            partition_labels=None,
        )

    if cfg.task_name in NLG_TASKS:
        train_set, val_set, test_set, tokenizer, collator, task_spec, partition_labels = (
            load_nlg_task(
                task_name=cfg.task_name,
                model_name=cfg.model_name,
                cache_dir=cfg.cache_dir,
                max_seq_length=cfg.max_seq_length,
                nlg_max_target_length=cfg.nlg_max_target_length,
                local_files_only=cfg.local_files_only,
            )
        )
        return _TaskRuntime(
            task_type="nlg",
            task_spec=task_spec,
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
            tokenizer=tokenizer,
            collator=collator,
            num_labels=None,
            partition_labels=partition_labels,
        )

    supported = sorted(set(GLUE_TASKS.keys()) | set(NLG_TASKS.keys()))
    raise ValueError(f"Unsupported task_name: {cfg.task_name}. Available tasks: {supported}")


def _evaluate_task_model(
    model,
    dataloader,
    runtime: _TaskRuntime,
    cfg: ExperimentConfig,
    device,
):
    if runtime.task_type == "glue":
        return evaluate_glue_model(
            model=model,
            dataloader=dataloader,
            task_name=cfg.task_name,
            device=device,
            cache_dir=cfg.cache_dir,
            local_files_only=cfg.local_files_only,
        )
    return evaluate_nlg_model(
        model=model,
        dataloader=dataloader,
        task_name=cfg.task_name,
        tokenizer=runtime.tokenizer,
        device=device,
        max_new_tokens=cfg.nlg_max_new_tokens,
        num_beams=cfg.nlg_num_beams,
        length_penalty=cfg.nlg_length_penalty,
        no_repeat_ngram_size=cfg.nlg_no_repeat_ngram_size,
    )


def _task_spec_summary(runtime: _TaskRuntime, cfg: ExperimentConfig) -> dict[str, Any]:
    return {
        "task_name": cfg.task_name,
        "task_type": runtime.task_type,
        "main_metric": runtime.task_spec.main_metric,
        "num_labels": runtime.num_labels,
    }


def _evaluate_and_export_nlg_split(
    model,
    dataloader,
    runtime: _TaskRuntime,
    cfg: ExperimentConfig,
    device,
    output_dir: Path,
    split_name: str,
) -> tuple[dict[str, float], float, dict[str, Any]]:
    metrics, score, predictions, references = evaluate_nlg_model(
        model=model,
        dataloader=dataloader,
        task_name=cfg.task_name,
        tokenizer=runtime.tokenizer,
        device=device,
        max_new_tokens=cfg.nlg_max_new_tokens,
        num_beams=cfg.nlg_num_beams,
        length_penalty=cfg.nlg_length_penalty,
        no_repeat_ngram_size=cfg.nlg_no_repeat_ngram_size,
        return_texts=True,
    )
    pred_path = output_dir / f"{split_name}_predictions.txt"
    ref_path = output_dir / f"{split_name}_refs_exact.txt"
    export_nlg_e2e_text_files(
        predictions=predictions,
        references=references,
        predictions_path=pred_path,
        references_path=ref_path,
    )
    artifact = {
        "predictions_path": str(pred_path),
        "references_path": str(ref_path),
        "num_examples": len(predictions),
    }
    return metrics, score, artifact


def _run_unilora_experiment(cfg: ExperimentConfig) -> None:
    set_global_seed(cfg.seed)
    device = select_device(cfg.device)

    print("Loading task data...")
    runtime = _load_task_runtime(cfg)
    client_subsets = build_client_subsets(
        dataset=runtime.train_set,
        num_clients=cfg.num_clients,
        non_iid=cfg.non_iid,
        dirichlet_alpha=cfg.dirichlet_alpha,
        seed=cfg.seed,
        partition_labels=runtime.partition_labels,
    )
    val_loader = _make_eval_loader(runtime.val_set, cfg, runtime.collator)
    test_loader = _make_eval_loader(runtime.test_set, cfg, runtime.collator)

    print("Building warm-up model...")
    warmup_model, segments = build_warmup_model(
        model_name=cfg.model_name,
        num_labels=runtime.num_labels,
        target_modules=cfg.target_modules,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        cache_dir=cfg.cache_dir,
        local_files_only=cfg.local_files_only,
        task_type=runtime.task_type,
    )
    warmup_model.to(device)

    collector = HSIPStatsCollector(
        num_clients=cfg.num_clients,
        high_dim_size=(segments[-1].end if segments else 0),
    )

    warmup_history: list[dict] = []
    if cfg.warmup_rounds > 0:
        print(f"Stage I (warm-up): {cfg.warmup_rounds} rounds")
    for wr in range(cfg.warmup_rounds):
        start_t = time.time()
        selected = _select_clients(cfg.num_clients, cfg.client_fraction, cfg.seed, wr)
        global_vec = extract_warmup_high_dim_vector(warmup_model, segments)

        client_states = []
        client_weights = []
        losses = []
        eps_list = []
        for cid in selected:
            local_model = copy.deepcopy(warmup_model)
            loader = _make_client_loader(client_subsets[cid], cfg, runtime.collator)
            local_steps = _resolve_local_steps(
                cfg=cfg,
                dataloader=loader,
                runtime=runtime,
                is_warmup=True,
            )
            report, local_state = train_local_model(
                model=local_model,
                dataloader=loader,
                cfg=cfg,
                local_steps=local_steps,
                use_dp=cfg.warmup_dp,
                total_steps_for_accountant=max(1, local_steps * max(1, cfg.warmup_rounds)),
            )
            losses.append(report["loss"])
            if report["epsilon"] > 0:
                eps_list.append(report["epsilon"])
            client_states.append(local_state)
            client_weights.append(float(len(client_subsets[cid])))

            local_vec = extract_warmup_high_dim_vector(local_model, segments)
            collector.update(cid, local_vec - global_vec)

        agg_state = average_trainable_states(client_states, client_weights)
        load_trainable_state_dict(warmup_model, agg_state)

        metrics, score = _evaluate_task_model(
            model=warmup_model,
            dataloader=val_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
        )
        round_item = {
            "round": wr + 1,
            "stage": "warmup",
            "selected_clients": selected,
            "val_score": score,
            "val_metrics": metrics,
            "avg_local_loss": float(np.mean(losses)) if losses else 0.0,
            "avg_local_epsilon": float(np.mean(eps_list)) if eps_list else 0.0,
            "seconds": time.time() - start_t,
        }
        warmup_history.append(round_item)
        print(
            f"[Warm-up {wr + 1}/{cfg.warmup_rounds}] score={score:.4f} "
            f"loss={round_item['avg_local_loss']:.4f} "
            f"time={round_item['seconds']:.1f}s"
        )

    print("Constructing HSIP projection...")
    warmup_vec_global = extract_warmup_high_dim_vector(warmup_model, segments)
    if cfg.warmup_rounds > 0:
        stats = collector.finalize()
        projection = build_hsip_projection(
            segments=segments,
            theta_d_length=cfg.theta_d_length,
            stats=stats,
            seed=cfg.proj_seed,
            alpha=cfg.hsip_alpha,
            beta=cfg.hsip_beta,
            gamma=cfg.hsip_gamma,
            eta=cfg.hsip_eta,
            lam=cfg.hsip_lambda,
        )
    else:
        projection = build_uniform_projection(
            segments=segments,
            theta_d_length=cfg.theta_d_length,
            seed=cfg.proj_seed,
        )
    theta_d_init = projection.theta_d_from_high_dim(warmup_vec_global)

    print("Building Stage II Uni-LoRA model...")
    global_model = build_unilora_model(
        model_name=cfg.model_name,
        num_labels=runtime.num_labels,
        target_modules=cfg.target_modules,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        projection=projection,
        theta_d_init=theta_d_init,
        cache_dir=cfg.cache_dir,
        local_files_only=cfg.local_files_only,
        train_classifier=(runtime.task_type == "glue"),
        task_type=runtime.task_type,
    )
    warmup_trainable_state = extract_trainable_state_dict(warmup_model)
    load_trainable_state_dict(global_model, warmup_trainable_state)
    global_model.to(device)

    stage2_history: list[dict] = []
    best_state = extract_trainable_state_dict(global_model)
    best_score = float("-inf")
    stage2_rounds = _stage_rounds(cfg)
    print(f"Stage II (federated Uni-LoRA): {stage2_rounds} rounds")
    for sr in range(stage2_rounds):
        round_idx = cfg.warmup_rounds + sr
        start_t = time.time()
        selected = _select_clients(cfg.num_clients, cfg.client_fraction, cfg.seed, round_idx)

        client_states = []
        client_weights = []
        losses = []
        eps_list = []
        for cid in selected:
            local_model = copy.deepcopy(global_model)
            loader = _make_client_loader(client_subsets[cid], cfg, runtime.collator)
            local_steps = _resolve_local_steps(
                cfg=cfg,
                dataloader=loader,
                runtime=runtime,
                is_warmup=False,
            )
            report, local_state = train_local_model(
                model=local_model,
                dataloader=loader,
                cfg=cfg,
                local_steps=local_steps,
                use_dp=cfg.dp,
                total_steps_for_accountant=max(1, local_steps * stage2_rounds),
            )
            losses.append(report["loss"])
            if report["epsilon"] > 0:
                eps_list.append(report["epsilon"])
            client_states.append(local_state)
            client_weights.append(float(len(client_subsets[cid])))

        agg_state = average_trainable_states(client_states, client_weights)
        load_trainable_state_dict(global_model, agg_state)

        evaluate_this_round = ((sr + 1) % cfg.eval_every == 0) or (sr == stage2_rounds - 1)
        metrics = {}
        score = float("nan")
        if evaluate_this_round:
            metrics, score = _evaluate_task_model(
                model=global_model,
                dataloader=val_loader,
                runtime=runtime,
                cfg=cfg,
                device=device,
            )
            if score > best_score:
                best_score = score
                best_state = extract_trainable_state_dict(global_model)

        round_item = {
            "round": round_idx + 1,
            "stage": "train",
            "selected_clients": selected,
            "val_score": score,
            "val_metrics": metrics,
            "avg_local_loss": float(np.mean(losses)) if losses else 0.0,
            "avg_local_epsilon": float(np.mean(eps_list)) if eps_list else 0.0,
            "seconds": time.time() - start_t,
        }
        stage2_history.append(round_item)
        score_str = f"{score:.4f}" if np.isfinite(score) else "NA"
        print(
            f"[Train {sr + 1}/{stage2_rounds}] score={score_str} "
            f"loss={round_item['avg_local_loss']:.4f} "
            f"time={round_item['seconds']:.1f}s"
        )

    output_dir = Path(cfg.output_dir)
    load_trainable_state_dict(global_model, best_state)
    official_e2e_eval_files = None
    if runtime.task_type == "nlg":
        final_val_metrics, final_val_score, val_artifact = _evaluate_and_export_nlg_split(
            model=global_model,
            dataloader=val_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            split_name="val",
        )
        final_test_metrics, final_test_score, test_artifact = _evaluate_and_export_nlg_split(
            model=global_model,
            dataloader=test_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            split_name="test",
        )
        official_e2e_eval_files = {
            "format": "e2e-metrics text format",
            "val": val_artifact,
            "test": test_artifact,
        }
    else:
        final_val_metrics, final_val_score = _evaluate_task_model(
            model=global_model,
            dataloader=val_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
        )
        final_test_metrics, final_test_score = _evaluate_task_model(
            model=global_model,
            dataloader=test_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
        )

    projection_path = output_dir / "projection_plan.npz"
    np.savez_compressed(
        projection_path,
        indices=projection.indices,
        signs=projection.signs,
        scales=projection.scales,
        counts=projection.counts,
    )
    segment_meta = [
        {
            "layer_name": s.layer_name,
            "kind": s.kind,
            "shape": list(s.shape),
            "start": s.start,
            "end": s.end,
        }
        for s in projection.segments
    ]

    summary = {
        "config": cfg.__dict__,
        "method": "unilora",
        "task_spec": _task_spec_summary(runtime, cfg),
        "best_val_score": best_score,
        "final_val_score": final_val_score,
        "final_val_metrics": final_val_metrics,
        "final_test_score": final_test_score,
        "final_test_metrics": final_test_metrics,
        "warmup_history": warmup_history,
        "train_history": stage2_history,
        "official_e2e_eval_files": official_e2e_eval_files,
        "projection": {
            "path": str(projection_path),
            "theta_d_length": int(projection.theta_d_length),
            "high_dim_size": int(projection.high_dim_size),
            "segment_meta": segment_meta,
        },
    }
    dump_json(summary, output_dir / "summary.json")
    print(f"Done. Summary saved to: {output_dir / 'summary.json'}")


@dataclass(frozen=True)
class _OneStageBaselineSpec:
    display_name: str
    log_prefix: str
    stage_name: str
    summary_method: str
    model_builder: Callable[..., object]
    classifier_flag_attr: str
    aggregator: Callable[..., None]
    snapshot_state: Callable[..., dict]
    restore_state: Callable[..., None]
    model_kwargs_fn: Callable[[ExperimentConfig], dict[str, Any]] | None = None
    aggregator_kwargs_fn: Callable[[ExperimentConfig], dict[str, Any]] | None = None


def _snapshot_trainable_state(model, train_classifier: bool) -> dict:
    del train_classifier
    return extract_trainable_state_dict(model)


def _restore_trainable_state(model, state: dict) -> None:
    load_trainable_state_dict(model, state)


def _snapshot_fedsvd_state(model, train_classifier: bool) -> dict:
    return extract_lora_classifier_state_dict(
        model,
        include_lora_a=True,
        include_lora_b=True,
        include_classifier=train_classifier,
    )


def _snapshot_fedask_state(model, train_classifier: bool) -> dict:
    return extract_lora_classifier_state_dict(
        model,
        include_lora_a=True,
        include_lora_b=True,
        include_classifier=train_classifier,
    )


def _fedask_model_kwargs(cfg: ExperimentConfig) -> dict[str, Any]:
    return {"train_lora_a": not bool(cfg.dp)}


def _fedask_aggregator_kwargs(cfg: ExperimentConfig) -> dict[str, Any]:
    return {
        "over_sketching": int(cfg.fedask_over_sketching),
        "sketch_seed": int(cfg.fedask_sketch_seed),
        "use_global_a": bool(cfg.dp),
    }


def _restore_parameter_state(model, state: dict) -> None:
    load_parameter_state_dict(model, state)


_ONE_STAGE_BASELINES: dict[str, _OneStageBaselineSpec] = {
    "ffa": _OneStageBaselineSpec(
        display_name="FFA-LoRA",
        log_prefix="FFA",
        stage_name="ffa_train",
        summary_method="ffa",
        model_builder=build_ffa_model,
        classifier_flag_attr="ffa_train_classifier",
        aggregator=aggregate_one_stage_fedavg,
        snapshot_state=_snapshot_trainable_state,
        restore_state=_restore_trainable_state,
    ),
    "fedit": _OneStageBaselineSpec(
        display_name="FedIT-normal",
        log_prefix="FedIT",
        stage_name="fedit_train",
        summary_method="normal",
        model_builder=build_fedit_model,
        classifier_flag_attr="normal_train_classifier",
        aggregator=aggregate_one_stage_fedavg,
        snapshot_state=_snapshot_trainable_state,
        restore_state=_restore_trainable_state,
    ),
    "fedsvd": _OneStageBaselineSpec(
        display_name="FedSVD",
        log_prefix="FedSVD",
        stage_name="fedsvd_train",
        summary_method="fedsvd",
        model_builder=build_fedsvd_model,
        classifier_flag_attr="fedsvd_train_classifier",
        aggregator=aggregate_one_stage_fedsvd,
        snapshot_state=_snapshot_fedsvd_state,
        restore_state=_restore_parameter_state,
    ),
    "fedask": _OneStageBaselineSpec(
        display_name="FedASK",
        log_prefix="FedASK",
        stage_name="fedask_train",
        summary_method="fedask",
        model_builder=build_fedask_model,
        classifier_flag_attr="fedask_train_classifier",
        aggregator=aggregate_one_stage_fedask,
        snapshot_state=_snapshot_fedask_state,
        restore_state=_restore_parameter_state,
        model_kwargs_fn=_fedask_model_kwargs,
        aggregator_kwargs_fn=_fedask_aggregator_kwargs,
    ),
}


def _run_one_stage_lora_baseline(cfg: ExperimentConfig, spec: _OneStageBaselineSpec) -> None:
    set_global_seed(cfg.seed)
    device = select_device(cfg.device)

    print("Loading task data...")
    runtime = _load_task_runtime(cfg)
    client_subsets = build_client_subsets(
        dataset=runtime.train_set,
        num_clients=cfg.num_clients,
        non_iid=cfg.non_iid,
        dirichlet_alpha=cfg.dirichlet_alpha,
        seed=cfg.seed,
        partition_labels=runtime.partition_labels,
    )
    val_loader = _make_eval_loader(runtime.val_set, cfg, runtime.collator)
    test_loader = _make_eval_loader(runtime.test_set, cfg, runtime.collator)

    train_classifier = bool(getattr(cfg, spec.classifier_flag_attr))
    if runtime.task_type == "nlg":
        # Avoid training large LM heads in this PEFT pipeline.
        train_classifier = False

    model_kwargs = spec.model_kwargs_fn(cfg) if spec.model_kwargs_fn else {}
    aggregator_kwargs = spec.aggregator_kwargs_fn(cfg) if spec.aggregator_kwargs_fn else {}

    print(f"Building {spec.display_name} model (train_classifier={train_classifier})...")
    global_model = spec.model_builder(
        model_name=cfg.model_name,
        num_labels=runtime.num_labels,
        target_modules=cfg.target_modules,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
        cache_dir=cfg.cache_dir,
        local_files_only=cfg.local_files_only,
        train_classifier=train_classifier,
        task_type=runtime.task_type,
        **model_kwargs,
    )
    global_model.to(device)

    history: list[dict] = []
    best_state = spec.snapshot_state(global_model, train_classifier)
    best_score = float("-inf")
    print(f"{spec.display_name} training: {cfg.rounds} rounds")
    for round_idx in range(cfg.rounds):
        start_t = time.time()
        selected = _select_clients(cfg.num_clients, cfg.client_fraction, cfg.seed, round_idx)

        client_states = []
        client_weights = []
        losses = []
        eps_list = []
        for cid in selected:
            local_model = copy.deepcopy(global_model)
            loader = _make_client_loader(client_subsets[cid], cfg, runtime.collator)
            local_steps = _resolve_local_steps(
                cfg=cfg,
                dataloader=loader,
                runtime=runtime,
                is_warmup=False,
            )
            report, local_state = train_local_model(
                model=local_model,
                dataloader=loader,
                cfg=cfg,
                local_steps=local_steps,
                use_dp=cfg.dp,
                total_steps_for_accountant=max(1, local_steps * max(1, cfg.rounds)),
            )
            losses.append(report["loss"])
            if report["epsilon"] > 0:
                eps_list.append(report["epsilon"])
            client_states.append(local_state)
            client_weights.append(float(len(client_subsets[cid])))

        spec.aggregator(
            global_model=global_model,
            client_states=client_states,
            client_weights=client_weights,
            train_classifier=train_classifier,
            **aggregator_kwargs,
        )

        evaluate_this_round = ((round_idx + 1) % cfg.eval_every == 0) or (round_idx == cfg.rounds - 1)
        metrics = {}
        score = float("nan")
        if evaluate_this_round:
            metrics, score = _evaluate_task_model(
                model=global_model,
                dataloader=val_loader,
                runtime=runtime,
                cfg=cfg,
                device=device,
            )
            if score > best_score:
                best_score = score
                best_state = spec.snapshot_state(global_model, train_classifier)

        round_item = {
            "round": round_idx + 1,
            "stage": spec.stage_name,
            "selected_clients": selected,
            "val_score": score,
            "val_metrics": metrics,
            "avg_local_loss": float(np.mean(losses)) if losses else 0.0,
            "avg_local_epsilon": float(np.mean(eps_list)) if eps_list else 0.0,
            "seconds": time.time() - start_t,
        }
        history.append(round_item)
        score_str = f"{score:.4f}" if np.isfinite(score) else "NA"
        print(
            f"[{spec.log_prefix} {round_idx + 1}/{cfg.rounds}] score={score_str} "
            f"loss={round_item['avg_local_loss']:.4f} "
            f"time={round_item['seconds']:.1f}s"
        )

    output_dir = Path(cfg.output_dir)
    spec.restore_state(global_model, best_state)
    official_e2e_eval_files = None
    if runtime.task_type == "nlg":
        final_val_metrics, final_val_score, val_artifact = _evaluate_and_export_nlg_split(
            model=global_model,
            dataloader=val_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            split_name="val",
        )
        final_test_metrics, final_test_score, test_artifact = _evaluate_and_export_nlg_split(
            model=global_model,
            dataloader=test_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            split_name="test",
        )
        official_e2e_eval_files = {
            "format": "e2e-metrics text format",
            "val": val_artifact,
            "test": test_artifact,
        }
    else:
        final_val_metrics, final_val_score = _evaluate_task_model(
            model=global_model,
            dataloader=val_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
        )
        final_test_metrics, final_test_score = _evaluate_task_model(
            model=global_model,
            dataloader=test_loader,
            runtime=runtime,
            cfg=cfg,
            device=device,
        )

    summary = {
        "config": cfg.__dict__,
        "method": spec.summary_method,
        "method_alias": cfg.method,
        "task_spec": _task_spec_summary(runtime, cfg),
        "best_val_score": best_score,
        "final_val_score": final_val_score,
        "final_val_metrics": final_val_metrics,
        "final_test_score": final_test_score,
        "final_test_metrics": final_test_metrics,
        "train_history": history,
        "official_e2e_eval_files": official_e2e_eval_files,
        "projection": None,
    }
    dump_json(summary, output_dir / "summary.json")
    print(f"Done. Summary saved to: {output_dir / 'summary.json'}")


def _run_ffa_experiment(cfg: ExperimentConfig) -> None:
    _run_one_stage_lora_baseline(cfg, _ONE_STAGE_BASELINES["ffa"])


def _run_fedit_experiment(cfg: ExperimentConfig) -> None:
    _run_one_stage_lora_baseline(cfg, _ONE_STAGE_BASELINES["fedit"])


def _run_fedsvd_experiment(cfg: ExperimentConfig) -> None:
    _run_one_stage_lora_baseline(cfg, _ONE_STAGE_BASELINES["fedsvd"])


def _run_fedask_experiment(cfg: ExperimentConfig) -> None:
    _run_one_stage_lora_baseline(cfg, _ONE_STAGE_BASELINES["fedask"])


EXPERIMENT_RUNNERS: dict[str, Callable[[ExperimentConfig], None]] = {
    "unilora": _run_unilora_experiment,
    "ffa": _run_ffa_experiment,
    "fedit": _run_fedit_experiment,
    "normal": _run_fedit_experiment,
    "fedsvd": _run_fedsvd_experiment,
    "fedask": _run_fedask_experiment,
}


def run_federated_experiment(cfg: ExperimentConfig) -> None:
    runner = EXPERIMENT_RUNNERS.get(cfg.method)
    if runner is None:
        raise ValueError(
            f"Unsupported method: {cfg.method}. Available methods: {sorted(EXPERIMENT_RUNNERS)}"
        )
    runner(cfg)
