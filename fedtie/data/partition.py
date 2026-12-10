from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Subset


def iid_partition_indices(num_samples: int, num_clients: int, seed: int) -> list[np.ndarray]:
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    rng = np.random.default_rng(seed)
    indices = np.arange(num_samples)
    rng.shuffle(indices)
    return [arr.astype(np.int64) for arr in np.array_split(indices, num_clients)]


def dirichlet_partition_indices(
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    num_clients: int,
    alpha: float,
    seed: int,
) -> list[np.ndarray]:
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if alpha <= 0:
        raise ValueError("dirichlet alpha must be positive")

    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)
    labels_np = labels_np.reshape(-1)
    rng = np.random.default_rng(seed)
    client_idx: list[list[int]] = [[] for _ in range(num_clients)]

    for cls in np.unique(labels_np):
        cls_indices = np.where(labels_np == cls)[0]
        rng.shuffle(cls_indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        counts = rng.multinomial(len(cls_indices), proportions)
        cursor = 0
        for cid, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            client_idx[cid].extend(cls_indices[cursor : cursor + cnt].tolist())
            cursor += cnt

    # ensure no empty client subset
    for cid in range(num_clients):
        if client_idx[cid]:
            rng.shuffle(client_idx[cid])
            continue
        donor = int(np.argmax([len(v) for v in client_idx]))
        if not client_idx[donor]:
            raise RuntimeError("Could not ensure non-empty Dirichlet split.")
        client_idx[cid].append(client_idx[donor].pop())

    return [np.array(v, dtype=np.int64) for v in client_idx]


def build_client_subsets(
    dataset,
    num_clients: int,
    non_iid: bool,
    dirichlet_alpha: float,
    seed: int,
    partition_labels: Sequence[int] | np.ndarray | torch.Tensor | None = None,
):
    labels_for_partition = partition_labels
    if labels_for_partition is None and "labels" in dataset.column_names:
        labels_for_partition = dataset["labels"]

    if non_iid:
        if labels_for_partition is None:
            raise ValueError(
                "non_iid partition requested but no partition labels were provided."
            )
        splits = dirichlet_partition_indices(
            labels=labels_for_partition,
            num_clients=num_clients,
            alpha=dirichlet_alpha,
            seed=seed,
        )
    else:
        splits = iid_partition_indices(len(dataset), num_clients, seed)
    return [Subset(dataset, idx.tolist()) for idx in splits]
