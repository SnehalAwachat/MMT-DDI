from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

from .utils import LABEL2ID, build_vocab, multi_hot, split_indices


class DDIDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer_name: str,
        bio_vocab: Dict[str, int],
        max_text_length: int = 128,
        indices: Optional[List[int]] = None,
    ):
        if indices is not None:
            df = df.iloc[indices].reset_index(drop=True)
        self.df = df
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.bio_vocab = bio_vocab
        self.max_text_length = max_text_length

    def __len__(self) -> int:
        return len(self.df)

    def _encode_text(self, text_a: str, text_b: str) -> Dict[str, torch.Tensor]:
        text = f"{text_a} [SEP] {text_b}"
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_text_length,
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def _bio_vector(self, row) -> torch.Tensor:
        combined = "|".join(
            [
                str(row.get("enzymes", "") or ""),
                str(row.get("targets", "") or ""),
                str(row.get("transporters", "") or ""),
                str(row.get("pathways", "") or ""),
            ]
        )
        return torch.tensor(multi_hot(combined, self.bio_vocab), dtype=torch.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        text = self._encode_text(str(row["drug1_description"]), str(row["drug2_description"]))
        bio = self._bio_vector(row)
        label = LABEL2ID.get(str(row["label"]).strip(), 0)

        # Lightweight structure proxy from SMILES character counts (demo-friendly; replace with full GNN graph features in production)
        s1 = str(row["drug1_smiles"])
        s2 = str(row["drug2_smiles"])
        struct = torch.tensor(
            [
                len(s1),
                s1.count("C"),
                s1.count("N"),
                s1.count("O"),
                s1.count("="),
                s1.count("#"),
                len(s2),
                s2.count("C"),
                s2.count("N"),
                s2.count("O"),
                s2.count("="),
                s2.count("#"),
            ],
            dtype=torch.float32,
        )

        return {
            "input_ids": text["input_ids"],
            "attention_mask": text["attention_mask"],
            "bio": bio,
            "struct": struct,
            "label": torch.tensor(label, dtype=torch.long),
        }


def create_dataloaders(csv_path: str, config: Dict):
    df = pd.read_csv(csv_path)
    required = [
        "drug1_smiles",
        "drug2_smiles",
        "drug1_description",
        "drug2_description",
        "enzymes",
        "targets",
        "transporters",
        "pathways",
        "label",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    bio_vocab = build_vocab([df["enzymes"], df["targets"], df["transporters"], df["pathways"]])
    train_idx, val_idx, test_idx = split_indices(
        len(df),
        config["data"]["train_ratio"],
        config["data"]["val_ratio"],
        config["data"]["random_seed"],
    )

    tokenizer_name = config["model"]["text_encoder"]
    max_len = config["data"]["max_text_length"]
    batch_size = config["train"]["batch_size"]

    train_ds = DDIDataset(df, tokenizer_name, bio_vocab, max_len, train_idx)
    val_ds = DDIDataset(df, tokenizer_name, bio_vocab, max_len, val_idx)
    test_ds = DDIDataset(df, tokenizer_name, bio_vocab, max_len, test_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, bio_vocab
