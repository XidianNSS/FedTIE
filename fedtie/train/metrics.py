from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.nist_score import corpus_nist
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

try:
    from nltk.translate.meteor_score import single_meteor_score
except Exception:  # pragma: no cover
    single_meteor_score = None

from federated_unilora.data.glue import task_main_metric as glue_main_metric
from federated_unilora.data.nlg import task_main_metric as nlg_main_metric

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower().strip())


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    i = 0
    while i < values.size:
        j = i
        while j + 1 < values.size and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (float(i + j) / 2.0) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _safe_pearson(preds: np.ndarray, refs: np.ndarray) -> float:
    if preds.size < 2 or refs.size < 2:
        return 0.0
    pred_centered = preds - preds.mean()
    ref_centered = refs - refs.mean()
    denom = float(np.linalg.norm(pred_centered) * np.linalg.norm(ref_centered))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(pred_centered, ref_centered) / denom)


def _safe_spearman(preds: np.ndarray, refs: np.ndarray) -> float:
    pred_rank = _rankdata_average(preds)
    ref_rank = _rankdata_average(refs)
    return _safe_pearson(pred_rank, ref_rank)


def compute_glue_metrics(
    task_name: str,
    predictions: list[int | float],
    references: list[int | float],
) -> dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")
    if not predictions:
        return {}

    preds = np.asarray(predictions)
    refs = np.asarray(references)

    if task_name == "cola":
        return {
            "matthews_correlation": float(
                matthews_corrcoef(refs.astype(np.int64), preds.astype(np.int64))
            )
        }

    if task_name == "stsb":
        preds_f = preds.astype(np.float64)
        refs_f = refs.astype(np.float64)
        pearson = _safe_pearson(preds_f, refs_f)
        spearman = _safe_spearman(preds_f, refs_f)
        return {
            "pearson": pearson,
            "spearmanr": spearman,
            "combined_score": float((pearson + spearman) / 2.0),
        }

    preds_i = preds.astype(np.int64)
    refs_i = refs.astype(np.int64)
    accuracy = float(accuracy_score(refs_i, preds_i))
    if task_name in {"mrpc", "qqp"}:
        f1 = float(f1_score(refs_i, preds_i, average="binary", zero_division=0))
        return {
            "accuracy": accuracy,
            "f1": f1,
            "combined_score": float((accuracy + f1) / 2.0),
        }
    return {"accuracy": accuracy}


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            if x == y:
                cur.append(prev[j - 1] + 1)
            else:
                cur.append(max(prev[j], cur[-1]))
        prev = cur
    return int(prev[-1])


def _rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    if lcs <= 0:
        return 0.0
    precision = lcs / float(len(pred_tokens))
    recall = lcs / float(len(ref_tokens))
    if precision + recall <= 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def _count_chunks(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    if not ref_tokens or not hyp_tokens:
        return 0

    ref_positions: dict[str, list[int]] = defaultdict(list)
    for idx, tok in enumerate(ref_tokens):
        ref_positions[tok].append(idx)

    used = set()
    matched_ref_idxs: list[int] = []
    for tok in hyp_tokens:
        if tok not in ref_positions:
            continue
        chosen = None
        for ref_idx in ref_positions[tok]:
            if ref_idx not in used:
                chosen = ref_idx
                break
        if chosen is None:
            continue
        used.add(chosen)
        matched_ref_idxs.append(chosen)

    if not matched_ref_idxs:
        return 0
    chunks = 1
    for i in range(1, len(matched_ref_idxs)):
        if matched_ref_idxs[i] != matched_ref_idxs[i - 1] + 1:
            chunks += 1
    return int(chunks)


def _meteor_lite(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_counter = Counter(pred_tokens)
    ref_counter = Counter(ref_tokens)
    matches = float(sum(min(pred_counter[t], ref_counter[t]) for t in pred_counter))
    if matches <= 0:
        return 0.0

    precision = matches / float(len(pred_tokens))
    recall = matches / float(len(ref_tokens))
    if precision + recall <= 0:
        return 0.0

    # Approximate METEOR's weighted harmonic mean (alpha=0.9).
    f_mean = (10.0 * precision * recall) / (recall + 9.0 * precision)
    chunks = _count_chunks(ref_tokens, pred_tokens)
    penalty = 0.5 * ((float(chunks) / matches) ** 3)
    return float((1.0 - penalty) * f_mean)


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _build_cider_doc_freq(
    refs_tokens: list[list[list[str]]],
    max_n: int = 4,
) -> tuple[list[dict[tuple[str, ...], int]], int]:
    doc_freq = [defaultdict(int) for _ in range(max_n + 1)]
    num_docs = len(refs_tokens)
    for refs in refs_tokens:
        for n in range(1, max_n + 1):
            unique_ngrams = set()
            for ref in refs:
                unique_ngrams.update(_ngram_counts(ref, n).keys())
            for ng in unique_ngrams:
                doc_freq[n][ng] += 1
    return doc_freq, num_docs


def _tfidf_vector(
    counts: Counter[tuple[str, ...]],
    doc_freq: dict[tuple[str, ...], int],
    num_docs: int,
) -> dict[tuple[str, ...], float]:
    total = float(sum(counts.values()))
    if total <= 0:
        return {}
    vec = {}
    for ng, tf_count in counts.items():
        df = max(1, int(doc_freq.get(ng, 0)))
        idf = math.log(float(num_docs) / float(df))
        vec[ng] = (float(tf_count) / total) * idf
    return vec


def _cosine(vec_a: dict[tuple[str, ...], float], vec_b: dict[tuple[str, ...], float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    dot = 0.0
    for key, va in vec_a.items():
        vb = vec_b.get(key)
        if vb is not None:
            dot += va * vb
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _cider_score(
    preds_tokens: list[list[str]],
    refs_tokens: list[list[list[str]]],
    max_n: int = 4,
    sigma: float = 6.0,
) -> float:
    if not preds_tokens:
        return 0.0
    doc_freq, num_docs = _build_cider_doc_freq(refs_tokens, max_n=max_n)
    sample_scores: list[float] = []

    for hyp, refs in zip(preds_tokens, refs_tokens):
        hyp_len = len(hyp)
        n_scores: list[float] = []
        for n in range(1, max_n + 1):
            hyp_counts = _ngram_counts(hyp, n)
            hyp_vec = _tfidf_vector(hyp_counts, doc_freq[n], num_docs)
            if not refs:
                n_scores.append(0.0)
                continue

            sims = []
            for ref in refs:
                ref_counts = _ngram_counts(ref, n)
                ref_vec = _tfidf_vector(ref_counts, doc_freq[n], num_docs)
                sim = _cosine(hyp_vec, ref_vec)
                delta = float(hyp_len - len(ref))
                penalty = math.exp(-(delta * delta) / (2.0 * sigma * sigma))
                sims.append(sim * penalty)
            n_scores.append(float(sum(sims) / max(1, len(sims))))
        sample_scores.append(10.0 * float(sum(n_scores) / max(1, len(n_scores))))

    return float(sum(sample_scores) / max(1, len(sample_scores)))


def compute_nlg_metrics(
    predictions: list[str],
    references: list[list[str]],
) -> dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")
    if not predictions:
        return {
            "bleu": 0.0,
            "nist": 0.0,
            "meteor": 0.0,
            "rouge_l": 0.0,
            "cider": 0.0,
            "BLEU": 0.0,
            "NIST": 0.0,
            "METEOR": 0.0,
            "ROUGE-L": 0.0,
            "CIDEr": 0.0,
        }

    refs_tokens: list[list[list[str]]] = []
    preds_tokens: list[list[str]] = []
    for pred, refs in zip(predictions, references):
        refs_clean = [r for r in refs if str(r).strip()]
        if not refs_clean:
            refs_clean = [""]
        refs_tokens.append([_tokenize(str(r)) for r in refs_clean])
        preds_tokens.append(_tokenize(str(pred)))

    bleu = float(
        corpus_bleu(
            refs_tokens,
            preds_tokens,
            smoothing_function=SmoothingFunction().method1,
        )
    )

    try:
        nist = float(corpus_nist(refs_tokens, preds_tokens, n=5))
    except Exception:
        nist = 0.0

    meteor_scores: list[float] = []
    for hyp_tokens, ref_group in zip(preds_tokens, refs_tokens):
        if single_meteor_score is None:
            meteor_scores.append(max((_meteor_lite(hyp_tokens, r) for r in ref_group), default=0.0))
            continue
        try:
            meteor_scores.append(
                max((float(single_meteor_score(r, hyp_tokens)) for r in ref_group), default=0.0)
            )
        except Exception:
            meteor_scores.append(max((_meteor_lite(hyp_tokens, r) for r in ref_group), default=0.0))
    meteor = float(sum(meteor_scores) / max(1, len(meteor_scores)))

    rouge_scores = []
    for hyp_tokens, ref_group in zip(preds_tokens, refs_tokens):
        rouge_scores.append(max((_rouge_l_f1(hyp_tokens, r) for r in ref_group), default=0.0))
    rouge_l = float(sum(rouge_scores) / max(1, len(rouge_scores)))

    cider = _cider_score(preds_tokens, refs_tokens)

    out = {
        "bleu": bleu,
        "nist": nist,
        "meteor": meteor,
        "rouge_l": rouge_l,
        "cider": cider,
    }
    out["BLEU"] = bleu
    out["NIST"] = nist
    out["METEOR"] = meteor
    out["ROUGE-L"] = rouge_l
    out["CIDEr"] = cider
    return out


def export_nlg_e2e_text_files(
    predictions: list[str],
    references: list[list[str]],
    predictions_path: str | Path,
    references_path: str | Path,
) -> None:
    """
    Export NLG outputs in the format expected by official E2E evaluation scripts.

    - predictions file: one prediction per line.
    - references file: reference block per sample, refs separated by newline,
      and an empty line between samples.
    """
    if len(predictions) != len(references):
        raise ValueError("predictions and references length mismatch")

    pred_path = Path(predictions_path)
    ref_path = Path(references_path)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.parent.mkdir(parents=True, exist_ok=True)

    def _as_single_line(text: str) -> str:
        # e2e-metrics expects exactly one sample per line, so collapse internal newlines/tabs.
        return " ".join(str(text).replace("\r", "\n").split()).strip()

    with pred_path.open("w", encoding="utf-8", newline="\n") as f_pred:
        for pred in predictions:
            f_pred.write(_as_single_line(pred) + "\n")

    with ref_path.open("w", encoding="utf-8", newline="\n") as f_ref:
        for refs in references:
            refs_clean = [_as_single_line(r) for r in refs]
            refs_clean = [r for r in refs_clean if r]
            for ref in refs_clean:
                f_ref.write(ref + "\n")
            f_ref.write("\n")


@torch.no_grad()
def generate_nlg_predictions_and_references(
    model,
    dataloader,
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    num_beams: int = 1,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
) -> tuple[list[str], list[list[str]]]:
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

    model.eval()
    model.to(device)

    predictions: list[str] = []
    references: list[list[str]] = []

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id

    generation_kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "num_beams": int(max(1, num_beams)),
        "do_sample": False,
        "length_penalty": float(length_penalty),
    }
    if int(no_repeat_ngram_size) > 0:
        generation_kwargs["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
    if pad_token_id is not None:
        generation_kwargs["pad_token_id"] = int(pad_token_id)
    if tokenizer.eos_token_id is not None:
        generation_kwargs["eos_token_id"] = int(tokenizer.eos_token_id)

    original_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    try:
        for batch in dataloader:
            refs_batch = batch["references"]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **generation_kwargs,
            )
            input_width = int(input_ids.shape[1])

            for i in range(generated.shape[0]):
                # For decoder-only models with left padding, generated sequences contain
                # the full padded prompt prefix. Slice by padded input width, not
                # attention-mask sum, otherwise prompt tail leaks into predictions.
                out_ids = generated[i][input_width:]
                pred_text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                predictions.append(pred_text)
                refs = refs_batch[i] if isinstance(refs_batch[i], list) else [str(refs_batch[i])]
                references.append([str(x) for x in refs if str(x).strip()] or [""])
    finally:
        tokenizer.padding_side = original_padding_side

    return predictions, references


@torch.no_grad()
def evaluate_glue_model(
    model,
    dataloader,
    task_name: str,
    device: torch.device,
    cache_dir: str,
    local_files_only: bool = False,
):
    model.eval()
    model.to(device)

    losses = []
    num_metric_examples = 0
    metric_predictions: list[int | float] = []
    metric_references: list[int | float] = []
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["labels"]
        model_inputs = {k: v for k, v in batch.items() if k != "labels"}
        outputs = model(**model_inputs)

        if task_name == "stsb":
            preds_all = outputs.logits.squeeze(-1)
            refs_all = labels.float()
            valid_mask = torch.isfinite(refs_all)
            if valid_mask.any():
                batch_loss = F.mse_loss(preds_all[valid_mask], refs_all[valid_mask], reduction="mean")
                losses.append(float(batch_loss.detach().cpu().item()))
                preds = preds_all[valid_mask].detach().cpu().tolist()
                refs = refs_all[valid_mask].detach().cpu().tolist()
                metric_predictions.extend(float(v) for v in preds)
                metric_references.extend(float(v) for v in refs)
                num_metric_examples += len(preds)
            continue

        refs_all = labels.long()
        n_classes = outputs.logits.size(-1)
        valid_mask = (refs_all >= 0) & (refs_all < n_classes)
        if not valid_mask.any():
            continue

        logits = outputs.logits[valid_mask]
        refs = refs_all[valid_mask]
        batch_loss = F.cross_entropy(logits, refs, reduction="mean")
        losses.append(float(batch_loss.detach().cpu().item()))

        preds = logits.argmax(dim=-1).detach().cpu().tolist()
        refs = refs.detach().cpu().tolist()
        metric_predictions.extend(int(v) for v in preds)
        metric_references.extend(int(v) for v in refs)
        num_metric_examples += len(preds)

    result = (
        compute_glue_metrics(
            task_name=task_name,
            predictions=metric_predictions,
            references=metric_references,
        )
        if num_metric_examples > 0
        else {}
    )
    result["num_examples"] = float(num_metric_examples)
    result["loss"] = float(sum(losses) / max(1, len(losses)))

    main_metric = glue_main_metric(task_name)
    score = float(result.get(main_metric, float("nan")))
    result.setdefault(main_metric, score)
    return result, score


@torch.no_grad()
def evaluate_nlg_model(
    model,
    dataloader,
    task_name: str,
    tokenizer,
    device: torch.device,
    max_new_tokens: int,
    num_beams: int = 1,
    length_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    return_texts: bool = False,
):
    predictions, references = generate_nlg_predictions_and_references(
        model=model,
        dataloader=dataloader,
        tokenizer=tokenizer,
        device=device,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        length_penalty=length_penalty,
        no_repeat_ngram_size=no_repeat_ngram_size,
    )

    result = compute_nlg_metrics(predictions=predictions, references=references)
    result["num_examples"] = float(len(predictions))
    main_metric = nlg_main_metric(task_name)
    score = float(result.get(main_metric, float("nan")))
    result.setdefault(main_metric, score)
    if return_texts:
        return result, score, predictions, references
    return result, score
