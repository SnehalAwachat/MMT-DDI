from typing import Dict

import torch
import torch.nn as nn
from transformers import AutoModel


class BiologicalMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StructuralEncoder(nn.Module):
    """Lightweight structural encoder for demo / sample CSV.
    In the full paper setting this is replaced by a 3-layer GAT over molecular graphs.
    """

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionFusion(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.dk = dim // num_heads
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, h_s: torch.Tensor, h_t: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        # each modality as a single token: [B, 1, D]
        qs = h_s.unsqueeze(1)
        kb = torch.stack([h_t, h_b], dim=1)  # [B, 2, D]
        attended_s, _ = self.attn(qs, kb, kb)

        qt = h_t.unsqueeze(1)
        ks = torch.stack([h_s, h_b], dim=1)
        attended_t, _ = self.attn(qt, ks, ks)

        qb = h_b.unsqueeze(1)
        kt = torch.stack([h_s, h_t], dim=1)
        attended_b, _ = self.attn(qb, kt, kt)

        fused = torch.cat(
            [attended_s.squeeze(1), attended_t.squeeze(1), attended_b.squeeze(1)],
            dim=-1,
        )
        return self.ffn(fused)


class MMTDDI(nn.Module):
    def __init__(self, config: Dict, bio_input_dim: int):
        super().__init__()
        d = config["model"]["embedding_dim"]
        dropout = config["model"]["dropout"]
        num_classes = config["model"]["num_classes"]

        self.text_encoder = AutoModel.from_pretrained(config["model"]["text_encoder"])
        text_hidden = self.text_encoder.config.hidden_size
        self.text_proj = nn.Linear(text_hidden, d)

        self.struct_encoder = StructuralEncoder(input_dim=12, output_dim=d, dropout=dropout)
        self.bio_encoder = BiologicalMLP(
            input_dim=bio_input_dim,
            hidden_dim=config["model"]["bio_hidden"],
            output_dim=d,
            dropout=dropout,
        )
        self.fusion = CrossAttentionFusion(
            dim=d,
            num_heads=config["model"]["attention_heads"],
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Linear(d, d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d, num_classes),
        )

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        # mean pooling
        mask = attention_mask.unsqueeze(-1).float()
        summed = (out.last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        pooled = summed / counts
        return self.text_proj(pooled)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        h_t = self.encode_text(batch["input_ids"], batch["attention_mask"])
        h_s = self.struct_encoder(batch["struct"])
        h_b = self.bio_encoder(batch["bio"])
        fused = self.fusion(h_s, h_t, h_b)
        logits = self.classifier(fused)
        return logits
