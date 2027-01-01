import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml


LABEL2ID = {
    "No Interaction": 0,
    "Mechanism": 1,
    "Effect": 2,
    "Advice": 3,
    "Interaction/Others": 4,
}

ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def split_indices(n: int, train_ratio: float, val_ratio: float, seed: int = 42) -> Tuple[List[int], List[int], List[int]]:
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    return train_idx, val_idx, test_idx


def multi_hot(values: str, vocab: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(vocab), dtype=np.float32)
    if not isinstance(values, str) or not values.strip():
        return vec
    for token in values.split("|"):
        token = token.strip()
        if token in vocab:
            vec[vocab[token]] = 1.0
    return vec


def build_vocab(series_list) -> Dict[str, int]:
    vocab = {}
    for series in series_list:
        for item in series.fillna("").astype(str):
            for token in item.split("|"):
                token = token.strip()
                if token and token not in vocab:
                    vocab[token] = len(vocab)
    if not vocab:
        vocab["<EMPTY>"] = 0
    return vocab
