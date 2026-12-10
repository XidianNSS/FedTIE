from __future__ import annotations

from dataclasses import dataclass

from datasets import DownloadConfig, load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding


@dataclass(frozen=True)
class GlueTaskSpec:
    text_keys: tuple[str, str | None]
    validation_split: str
    test_split: str
    main_metric: str
    num_labels: int


GLUE_TASKS: dict[str, GlueTaskSpec] = {
    "cola": GlueTaskSpec(("sentence", None), "validation", "test", "matthews_correlation", 2),
    "sst2": GlueTaskSpec(("sentence", None), "validation", "test", "accuracy", 2),
    "mrpc": GlueTaskSpec(("sentence1", "sentence2"), "validation", "test", "f1", 2),
    "qqp": GlueTaskSpec(("question1", "question2"), "validation", "test", "f1", 2),
    "stsb": GlueTaskSpec(("sentence1", "sentence2"), "validation", "test", "pearson", 1),
    "qnli": GlueTaskSpec(("question", "sentence"), "validation", "test", "accuracy", 2),
    "rte": GlueTaskSpec(("sentence1", "sentence2"), "validation", "test", "accuracy", 2),
    "wnli": GlueTaskSpec(("sentence1", "sentence2"), "validation", "test", "accuracy", 2),
    "mnli": GlueTaskSpec(("premise", "hypothesis"), "validation_matched", "test_matched", "accuracy", 3),
    "mnli_matched": GlueTaskSpec(("premise", "hypothesis"), "validation_matched", "test_matched", "accuracy", 3),
    "mnli_mismatched": GlueTaskSpec(("premise", "hypothesis"), "validation_mismatched", "test_mismatched", "accuracy", 3),
}


def _has_valid_labels(dataset_split) -> bool:
    if "labels" not in dataset_split.column_names:
        return False
    labels = dataset_split["labels"]
    has_label = False
    for label in labels:
        if label is None:
            return False
        has_label = True
        if float(label) < 0.0:
            return False
    return has_label


def load_glue_task(
    task_name: str,
    model_name: str,
    cache_dir: str,
    max_seq_length: int,
    local_files_only: bool = False,
):
    if task_name not in GLUE_TASKS:
        raise ValueError(f"Unsupported GLUE task: {task_name}")
    spec = GLUE_TASKS[task_name]

    glue_name = "mnli" if task_name.startswith("mnli") else task_name
    dataset = load_dataset(
        "glue",
        glue_name,
        cache_dir=cache_dir,
        download_config=DownloadConfig(local_files_only=local_files_only),
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        use_fast=True,
    )

    s1_key, s2_key = spec.text_keys

    def tokenize_fn(batch):
        if s2_key is None:
            return tokenizer(
                batch[s1_key],
                truncation=True,
                max_length=max_seq_length,
            )
        return tokenizer(
            batch[s1_key],
            batch[s2_key],
            truncation=True,
            max_length=max_seq_length,
        )

    processed = dataset.map(tokenize_fn, batched=True)
    if "label" in processed["train"].column_names:
        processed = processed.rename_column("label", "labels")

    keep_columns = {"input_ids", "attention_mask", "labels"}
    remove_columns = [c for c in processed["train"].column_names if c not in keep_columns]
    processed = processed.remove_columns(remove_columns)
    processed.set_format(type="torch")

    train_set = processed["train"]
    val_set = processed[spec.validation_split]
    test_candidate = processed[spec.test_split]
    # GLUE official test splits often contain placeholder labels (-1).
    # For unified evaluation logic, fallback to validation when test labels are unusable.
    if not _has_valid_labels(test_candidate):
        test_set = val_set
    else:
        test_set = test_candidate
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    return train_set, val_set, test_set, tokenizer, collator, spec


def task_main_metric(task_name: str) -> str:
    if task_name not in GLUE_TASKS:
        raise ValueError(f"Unsupported GLUE task: {task_name}")
    return GLUE_TASKS[task_name].main_metric
