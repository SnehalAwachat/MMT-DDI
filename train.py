import argparse
import os
import sys

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

# allow running as script: python src/train.py
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import create_dataloaders
from src.model import MMTDDI
from src.utils import ensure_dir, load_config, set_seed


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(batch)
            loss = criterion(logits, batch["label"])
            total_loss += loss.item() * batch["label"].size(0)
            preds = logits.argmax(dim=-1).cpu().tolist()
            labels = batch["label"].cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels)
    n = max(len(all_labels), 1)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / n, acc, macro_f1


def main(config_path: str):
    config = load_config(config_path)
    set_seed(config["data"]["random_seed"])
    device = torch.device(config["train"]["device"] if torch.cuda.is_available() or config["train"]["device"] == "cpu" else "cpu")

    train_loader, val_loader, test_loader, bio_vocab = create_dataloaders(config["data"]["csv_path"], config)
    model = MMTDDI(config, bio_input_dim=len(bio_vocab)).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["train"]["learning_rate"],
        weight_decay=config["train"]["weight_decay"],
    )
    criterion = nn.CrossEntropyLoss()

    ensure_dir("checkpoints")
    best_f1 = -1.0
    patience = config["train"]["early_stopping_patience"]
    wait = 0

    for epoch in range(1, config["train"]["epochs"] + 1):
        model.train()
        running = 0.0
        n_samples = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()
            running += loss.item() * batch["label"].size(0)
            n_samples += batch["label"].size(0)
            pbar.set_postfix(loss=running / max(n_samples, 1))

        val_loss, val_acc, val_f1 = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            wait = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "bio_vocab": bio_vocab,
                    "config": config,
                },
                "checkpoints/best_model.pt",
            )
            print("Saved best checkpoint.")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    # final test
    ckpt = torch.load("checkpoints/best_model.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, device)
    print(f"Test: loss={test_loss:.4f} acc={test_acc:.4f} macro_f1={test_f1:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
