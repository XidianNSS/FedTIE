from __future__ import annotations

import argparse

from datasets import DownloadConfig, load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_TASKS = ("cola", "mnli", "sst2", "qqp", "qnli", "e2e_nlg")
DEFAULT_MODELS = ("roberta-base", "roberta-large", "gpt2")


def _split_csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pre-download GLUE/NLG assets and model checkpoints.")
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--tasks", type=str, default=",".join(DEFAULT_TASKS))
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_MODELS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    tasks = _split_csv(args.tasks)
    models = _split_csv(args.models)
    download_cfg = DownloadConfig(local_files_only=False)
    try:
        import evaluate  # Optional: metrics are computed locally during training.
    except Exception:
        evaluate = None

    for task in tasks:
        if task == "e2e_nlg":
            print("[Dataset] GEM/e2e_nlg")
            load_dataset(
                "GEM/e2e_nlg",
                cache_dir=args.cache_dir,
                download_config=download_cfg,
            )
            continue

        glue_name = "mnli" if task.startswith("mnli") else task
        print(f"[Dataset] glue/{glue_name}")
        load_dataset(
            "glue",
            glue_name,
            cache_dir=args.cache_dir,
            download_config=download_cfg,
        )

        if evaluate is None:
            print(f"[Metric] skip glue/{glue_name} (evaluate not installed; local metrics will be used)")
        else:
            print(f"[Metric] glue/{glue_name} (optional prefetch)")
            try:
                evaluate.load(
                    "glue",
                    glue_name,
                    cache_dir=args.cache_dir,
                    download_config=download_cfg,
                )
            except Exception as exc:
                print(f"  skip metric prefetch for glue/{glue_name}: {exc}")

    for model_name in models:
        print(f"[Tokenizer] {model_name}")
        AutoTokenizer.from_pretrained(
            model_name,
            cache_dir=args.cache_dir,
            local_files_only=False,
            use_fast=True,
        )

        print(f"[Model/SeqCls] {model_name}")
        try:
            AutoModelForSequenceClassification.from_pretrained(
                model_name,
                cache_dir=args.cache_dir,
                local_files_only=False,
            )
        except Exception:
            print(f"  skip sequence-classification head for {model_name}")

        print(f"[Model/CausalLM] {model_name}")
        try:
            AutoModelForCausalLM.from_pretrained(
                model_name,
                cache_dir=args.cache_dir,
                local_files_only=False,
            )
        except Exception:
            print(f"  skip causal-lm head for {model_name}")

    print("Done. Assets are cached and ready for local-only training.")


if __name__ == "__main__":
    main()
