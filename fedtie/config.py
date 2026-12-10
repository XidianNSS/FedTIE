from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


def _str2bool(v: str) -> bool:
    if isinstance(v, bool):
        return v
    val = v.lower().strip()
    if val in {"true", "1", "yes", "y"}:
        return True
    if val in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid bool value: {v}")


@dataclass
class ExperimentConfig:
    method: str
    model_name: str
    task_name: str
    cache_dir: str
    output_dir: str
    local_files_only: bool
    max_seq_length: int
    nlg_max_target_length: int
    nlg_max_new_tokens: int
    nlg_num_beams: int
    nlg_length_penalty: float
    nlg_no_repeat_ngram_size: int
    nlg_label_smoothing: float
    target_modules: list[str]
    lora_rank: int
    lora_alpha: float
    lora_dropout: float
    theta_d_length: int
    proj_seed: int
    num_clients: int
    client_fraction: float
    rounds: int
    warmup_rounds: int
    local_steps: int
    warmup_local_steps: int
    local_epochs: int | None
    warmup_local_epochs: int | None
    batch_size: int
    eval_batch_size: int
    lr_theta: float
    lr_classifier: float
    weight_decay: float
    scheduler_type: str
    warmup_steps: int
    warmup_ratio: float
    non_iid: bool
    dirichlet_alpha: float
    seed: int
    dp: bool
    warmup_dp: bool
    accumulation_steps: int
    epsilon: float
    delta: float
    noise_multiplier: float | None
    max_grad_norm: float
    hsip_alpha: float
    hsip_beta: float
    hsip_gamma: float
    hsip_eta: float
    hsip_lambda: float
    ffa_train_classifier: bool
    normal_train_classifier: bool
    fedsvd_train_classifier: bool
    fedask_train_classifier: bool
    fedask_over_sketching: int
    fedask_sketch_seed: int
    eval_every: int
    device: str
    log_level: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Federated PEFT experiments on GLUE/NLG "
            "(Uni-LoRA / FFA / FedIT / FedSVD / FedASK)."
        )
    )
    parser.add_argument(
        "--method",
        type=str,
        default="unilora",
        choices=["unilora", "ffa", "normal", "fedit", "fedsvd", "fedask"],
        help=(
            "Federated method to run. "
            "'unilora' is the two-stage Uni-LoRA pipeline; "
            "'normal' and 'fedit' are aliases for LoRA(A/B)+FedAvg baseline; "
            "'fedsvd' is LoRA(B)+server-side SVD re-parameterization baseline; "
            "'fedask' is two-stage sketching + server-side SVD baseline."
        ),
    )

    # model / data
    parser.add_argument("--model_name", type=str, default="roberta-base")
    parser.add_argument("--task_name", type=str, default="cola")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./cache",
        help="Cache directory shared by download.py and training/evaluation.",
    )
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument(
        "--local_files_only",
        type=_str2bool,
        default=True,
        help="Only use local cache files. Set to false if you want on-demand download.",
    )
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument(
        "--nlg_max_target_length",
        type=int,
        default=96,
        help="Only for NLG tasks. Max target length used in causal-LM training labels.",
    )
    parser.add_argument(
        "--nlg_max_new_tokens",
        type=int,
        default=96,
        help="Only for NLG tasks. Max newly generated tokens during evaluation.",
    )
    parser.add_argument(
        "--nlg_num_beams",
        type=int,
        default=1,
        help="Only for NLG tasks. Beam size used during evaluation generation.",
    )
    parser.add_argument(
        "--nlg_length_penalty",
        type=float,
        default=1.0,
        help="Only for NLG tasks. Length penalty used during beam search.",
    )
    parser.add_argument(
        "--nlg_no_repeat_ngram_size",
        type=int,
        default=0,
        help="Only for NLG tasks. no_repeat_ngram_size used during generation.",
    )
    parser.add_argument(
        "--nlg_label_smoothing",
        type=float,
        default=0.0,
        help="Only for NLG tasks. Label smoothing factor for causal-LM loss.",
    )
    parser.add_argument(
        "--target_modules",
        type=str,
        default="query,value",
        help="Comma-separated module name suffixes.",
    )

    # Uni-LoRA / HSIP
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--theta_d_length", type=int, default=23040)
    parser.add_argument("--proj_seed", type=int, default=42)
    parser.add_argument("--hsip_alpha", type=float, default=1.0)
    parser.add_argument("--hsip_beta", type=float, default=1.0)
    parser.add_argument("--hsip_gamma", type=float, default=1.0)
    parser.add_argument("--hsip_eta", type=float, default=1.0)
    parser.add_argument("--hsip_lambda", type=float, default=1.0)
    parser.add_argument(
        "--ffa_train_classifier",
        type=_str2bool,
        default=True,
        help="Only used when --method ffa. Whether classifier head is trainable.",
    )
    parser.add_argument(
        "--normal_train_classifier",
        type=_str2bool,
        default=True,
        help=(
            "Only used when --method normal/fedit. "
            "Whether classifier head is trainable."
        ),
    )
    parser.add_argument(
        "--fedsvd_train_classifier",
        type=_str2bool,
        default=True,
        help=(
            "Only used when --method fedsvd. "
            "Whether classifier head is trainable."
        ),
    )
    parser.add_argument(
        "--fedask_train_classifier",
        type=_str2bool,
        default=True,
        help=(
            "Only used when --method fedask. "
            "Whether classifier head is trainable."
        ),
    )
    parser.add_argument(
        "--fedask_over_sketching",
        type=int,
        default=4,
        help=(
            "Only used when --method fedask. "
            "Over-sketching dimension p in sketch size (rank + p)."
        ),
    )
    parser.add_argument(
        "--fedask_sketch_seed",
        type=int,
        default=42,
        help=(
            "Only used when --method fedask. "
            "Random seed for server-side sketch matrices."
        ),
    )

    # federated setup
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--client_fraction", type=float, default=1.0)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--warmup_rounds", type=int, default=20)
    parser.add_argument("--local_steps", type=int, default=10)
    parser.add_argument("--warmup_local_steps", type=int, default=3)
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=None,
        help=(
            "If set, overrides --local_steps for NLG and runs this many local epochs "
            "per round (converted to optimizer steps using dataloader length)."
        ),
    )
    parser.add_argument(
        "--warmup_local_epochs",
        type=int,
        default=None,
        help=(
            "If set, overrides --warmup_local_steps for NLG warm-up and runs this many "
            "local epochs per warm-up round."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--non_iid", action="store_true")
    parser.add_argument("--dirichlet_alpha", type=float, default=0.5)

    # optimization
    parser.add_argument("--lr_theta", type=float, default=5e-3)
    parser.add_argument("--lr_classifier", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--scheduler_type",
        type=str,
        default="linear-decay",
        choices=["linear-decay", "cosine-decay", "constant"],
    )
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=0,
        help=(
            "LR warmup steps. If > 0, takes precedence over --warmup_ratio. "
            "Use 0 to disable fixed warmup-step override."
        ),
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.06)

    # DP-SGD
    parser.add_argument("--dp", action="store_true")
    parser.add_argument("--warmup_dp", action="store_true")
    parser.add_argument(
        "--accumulation_steps",
        type=int,
        default=1,
        help=(
            "Gradient accumulation micro-steps per optimizer update. "
            "optimizer.step() is executed once every accumulation_steps."
        ),
    )
    parser.add_argument("--epsilon", type=float, default=6.0)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--noise_multiplier", type=float, default=None)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_every", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--log_level", type=str, default="INFO")
    return parser


def _flag_present(flag: str) -> bool:
    for arg in sys.argv[1:]:
        if arg == flag or arg.startswith(flag + "="):
            return True
    return False


def _apply_e2e_representative_defaults(args) -> None:
    if args.task_name != "e2e_nlg":
        return

    # Representative GPT-2 + E2E setup (applied only when user did not set the flag).
    if (not _flag_present("--target_modules")) and args.target_modules.strip() == "query,value":
        args.target_modules = "c_attn,c_proj"
    if not _flag_present("--lora_alpha"):
        args.lora_alpha = 32.0
    if not _flag_present("--lora_dropout"):
        args.lora_dropout = 0.1
    if not _flag_present("--lr_theta"):
        args.lr_theta = 2e-3
    if not _flag_present("--nlg_num_beams"):
        args.nlg_num_beams = 10
    if not _flag_present("--nlg_length_penalty"):
        args.nlg_length_penalty = 0.9
    if not _flag_present("--nlg_no_repeat_ngram_size"):
        args.nlg_no_repeat_ngram_size = 4
    if not _flag_present("--nlg_label_smoothing"):
        args.nlg_label_smoothing = 0.1
    if not _flag_present("--warmup_steps"):
        args.warmup_steps = 500
    if not _flag_present("--warmup_ratio"):
        args.warmup_ratio = 0.0
    if not _flag_present("--rounds"):
        args.rounds = 6
    if args.method == "unilora" and not _flag_present("--warmup_rounds"):
        args.warmup_rounds = 0

    if (
        (not _flag_present("--local_epochs"))
        and (not _flag_present("--local_steps"))
        and args.local_epochs is None
    ):
        if int(args.lora_rank) == 4:
            args.local_epochs = 3
        elif int(args.lora_rank) == 1:
            args.local_epochs = 10


def parse_args() -> ExperimentConfig:
    args = build_parser().parse_args()
    _apply_e2e_representative_defaults(args)

    if args.accumulation_steps <= 0:
        raise ValueError("--accumulation_steps must be >= 1.")
    if args.local_epochs is not None and args.local_epochs <= 0:
        raise ValueError("--local_epochs must be >= 1 when provided.")
    if args.warmup_local_epochs is not None and args.warmup_local_epochs <= 0:
        raise ValueError("--warmup_local_epochs must be >= 1 when provided.")
    if args.warmup_steps < 0:
        raise ValueError("--warmup_steps must be >= 0.")
    if not (0.0 <= float(args.nlg_label_smoothing) < 1.0):
        raise ValueError("--nlg_label_smoothing must be in [0, 1).")
    if args.nlg_no_repeat_ngram_size < 0:
        raise ValueError("--nlg_no_repeat_ngram_size must be >= 0.")

    if args.task_name == "e2e_nlg" and args.target_modules.strip() == "query,value":
        args.target_modules = "c_attn,c_proj"
    target_modules = [s.strip() for s in args.target_modules.split(",") if s.strip()]
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    return ExperimentConfig(
        method=args.method,
        model_name=args.model_name,
        task_name=args.task_name,
        cache_dir=args.cache_dir,
        output_dir=str(output_dir),
        local_files_only=args.local_files_only,
        max_seq_length=args.max_seq_length,
        nlg_max_target_length=args.nlg_max_target_length,
        nlg_max_new_tokens=args.nlg_max_new_tokens,
        nlg_num_beams=args.nlg_num_beams,
        nlg_length_penalty=args.nlg_length_penalty,
        nlg_no_repeat_ngram_size=args.nlg_no_repeat_ngram_size,
        nlg_label_smoothing=args.nlg_label_smoothing,
        target_modules=target_modules,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        theta_d_length=args.theta_d_length,
        proj_seed=args.proj_seed,
        num_clients=args.num_clients,
        client_fraction=args.client_fraction,
        rounds=args.rounds,
        warmup_rounds=args.warmup_rounds,
        local_steps=args.local_steps,
        warmup_local_steps=args.warmup_local_steps,
        local_epochs=args.local_epochs,
        warmup_local_epochs=args.warmup_local_epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr_theta=args.lr_theta,
        lr_classifier=args.lr_classifier,
        weight_decay=args.weight_decay,
        scheduler_type=args.scheduler_type,
        warmup_steps=args.warmup_steps,
        warmup_ratio=args.warmup_ratio,
        non_iid=args.non_iid,
        dirichlet_alpha=args.dirichlet_alpha,
        seed=args.seed,
        dp=args.dp,
        warmup_dp=args.warmup_dp,
        accumulation_steps=args.accumulation_steps,
        epsilon=args.epsilon,
        delta=args.delta,
        noise_multiplier=args.noise_multiplier,
        max_grad_norm=args.max_grad_norm,
        hsip_alpha=args.hsip_alpha,
        hsip_beta=args.hsip_beta,
        hsip_gamma=args.hsip_gamma,
        hsip_eta=args.hsip_eta,
        hsip_lambda=args.hsip_lambda,
        ffa_train_classifier=args.ffa_train_classifier,
        normal_train_classifier=args.normal_train_classifier,
        fedsvd_train_classifier=args.fedsvd_train_classifier,
        fedask_train_classifier=args.fedask_train_classifier,
        fedask_over_sketching=args.fedask_over_sketching,
        fedask_sketch_seed=args.fedask_sketch_seed,
        eval_every=args.eval_every,
        device=args.device,
        log_level=args.log_level,
    )
