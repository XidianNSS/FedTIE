from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from datasets import DownloadConfig, load_dataset
from transformers import AutoTokenizer


@dataclass(frozen=True)
class NLGTaskSpec:
    dataset_name: str
    train_split: str
    validation_split: str
    test_split: str
    source_key: str
    target_key: str
    references_key: str | None
    main_metric: str


NLG_TASKS: dict[str, NLGTaskSpec] = {
    "e2e_nlg": NLGTaskSpec(
        dataset_name="GEM/e2e_nlg",
        train_split="train",
        validation_split="validation",
        test_split="test",
        source_key="meaning_representation",
        target_key="target",
        references_key="references",
        main_metric="bleu",
    ),
}


def _build_prompt(source_text: str) -> str:
    return f"MR: {source_text}\nText:"


def _mr_complexity_bucket(source_text: str) -> int:
    # Approximate category by number of slots in MR, used for non-IID partitioning.
    slots = source_text.count(",") + 1
    return int(max(0, min(9, slots - 1)))


def _normalize_references(example: dict[str, Any], spec: NLGTaskSpec) -> list[str]:
    refs: list[str] = []
    if spec.references_key and spec.references_key in example:
        raw_refs = example[spec.references_key]
        if isinstance(raw_refs, list):
            refs = [str(x).strip() for x in raw_refs if str(x).strip()]
    if not refs and spec.target_key in example:
        target = str(example[spec.target_key]).strip()
        if target:
            refs = [target]
    return refs


class NLGDataCollator:
    def __init__(self, tokenizer, label_pad_token_id: int = -100) -> None:
        self.tokenizer = tokenizer
        self.label_pad_token_id = int(label_pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        pad_features = [
            {
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
            }
            for f in features
        ]
        batch = self.tokenizer.pad(
            pad_features,
            padding=True,
            return_tensors="pt",
        )

        if "labels" in features[0]:
            max_len = int(batch["input_ids"].shape[1])
            pad_left = getattr(self.tokenizer, "padding_side", "right") == "left"
            padded_labels: list[list[int]] = []
            for f in features:
                labels = [int(x) for x in f["labels"]]
                pad_len = max_len - len(labels)
                if pad_left:
                    padded_labels.append([self.label_pad_token_id] * pad_len + labels)
                else:
                    padded_labels.append(labels + [self.label_pad_token_id] * pad_len)
            batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)

        if "references" in features[0]:
            batch["references"] = [f["references"] for f in features]
        return batch


def load_nlg_task(
    task_name: str,
    model_name: str,
    cache_dir: str,
    max_seq_length: int,
    nlg_max_target_length: int,
    local_files_only: bool = False,
):
    if task_name not in NLG_TASKS:
        raise ValueError(f"Unsupported NLG task: {task_name}")
    spec = NLG_TASKS[task_name]

    dataset = load_dataset(
        spec.dataset_name,
        cache_dir=cache_dir,
        download_config=DownloadConfig(local_files_only=local_files_only),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise RuntimeError("Tokenizer has neither pad_token nor eos_token for NLG task.")
        tokenizer.pad_token = tokenizer.eos_token

    eos_token_id = tokenizer.eos_token_id

    def preprocess_train(example: dict[str, Any]) -> dict[str, Any]:
        source_text = str(example[spec.source_key]).strip()
        target_text = str(example[spec.target_key]).strip()
        prompt = _build_prompt(source_text)

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        target_ids = tokenizer(
            " " + target_text,
            add_special_tokens=False,
            truncation=True,
            max_length=nlg_max_target_length,
        )["input_ids"]
        eos = [int(eos_token_id)] if eos_token_id is not None else []

        input_ids = (prompt_ids + target_ids + eos)[:max_seq_length]
        labels = ([-100] * len(prompt_ids) + target_ids + eos)[:max_seq_length]
        labels = labels[: len(input_ids)]
        attention_mask = [1] * len(input_ids)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def preprocess_eval(example: dict[str, Any]) -> dict[str, Any]:
        source_text = str(example[spec.source_key]).strip()
        prompt = _build_prompt(source_text)
        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=max_seq_length,
        )["input_ids"]
        references = _normalize_references(example, spec)
        return {
            "input_ids": prompt_ids,
            "attention_mask": [1] * len(prompt_ids),
            "references": references,
        }

    train_src = dataset[spec.train_split]
    val_src = dataset[spec.validation_split]
    test_src = dataset[spec.test_split]

    partition_labels = [
        _mr_complexity_bucket(str(x))
        for x in train_src[spec.source_key]
    ]

    train_set = train_src.map(
        preprocess_train,
        remove_columns=train_src.column_names,
    )
    val_set = val_src.map(
        preprocess_eval,
        remove_columns=val_src.column_names,
    )
    test_set = test_src.map(
        preprocess_eval,
        remove_columns=test_src.column_names,
    )
    collator = NLGDataCollator(tokenizer=tokenizer)
    return train_set, val_set, test_set, tokenizer, collator, spec, partition_labels


def task_main_metric(task_name: str) -> str:
    if task_name not in NLG_TASKS:
        raise ValueError(f"Unsupported NLG task: {task_name}")
    return NLG_TASKS[task_name].main_metric
