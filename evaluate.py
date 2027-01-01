import argparse
import os
import sys

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import create_dataloaders
from src.model import MMTDDI
from src.utils import ID2LABEL, load_config, set_seed


def main(config_path: str, checkpoint: str):
    config = load_config(config_path)
    set_seed(config["data"]["random_seed"])
    device = torch.device(config["train"]["device"] if torch.cuda.is_available() or config["train"]["device"] == "cpu" else "cpu")

    _, _, test_loader, bio_vocab = create_dataloaders(config["data"]["csv_path"], config)

    ckpt = torch.load(checkpoint, map_location=device)
    # prefer vocab from checkpoint if present
    bio_vocab = ckpt.get("bio_vocab", bio_vocab)
    model = MMTDDI(config, bio_input_dim=len(bio_vocab)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch)
            preds = logits.argmax(dim=-1).cpu().tolist()
            labels = batch["label"].cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print("\nClassification report:")
    target_names = [ID2LABEL[i] for i in sorted(ID2LABEL.keys())]
    print(classification_report(all_labels, all_preds, target_names=target_names, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    args = parser.parse_args()
    main(args.config, args.checkpoint)
