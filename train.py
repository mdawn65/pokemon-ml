"""
Train an EfficientNet-B0 Pokémon classifier.

Usage:
    # Head-only warm-up, then full fine-tune (recommended):
    python train.py --data data --epochs 30 --lr 1e-3 --warmup_epochs 5

    # Skip warm-up (fine-tune from the start):
    python train.py --data data --epochs 30 --lr 1e-4 --warmup_epochs 0

    # Resume from a checkpoint:
    python train.py --data data --epochs 30 --resume models/best.pth
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from dataset import make_loaders


# ── model ──────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, freeze_backbone: bool = True) -> nn.Module:
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def unfreeze(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = True


# ── training loop ──────────────────────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer,
    device: torch.device,
    training: bool,
) -> tuple[float, float]:
    model.train(training)
    total_loss = correct = total = 0

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

    return total_loss / total, correct / total


def train(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, classes = make_loaders(
        args.data, batch_size=args.batch_size
    )
    num_classes = len(classes)
    print(f"Classes: {num_classes} | Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Save class list alongside the model
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.model_dir) / "class_names.json", "w") as f:
        json.dump(classes, f, indent=2)

    model = build_model(num_classes, freeze_backbone=(args.warmup_epochs > 0))
    model.to(device)

    if args.resume:
        model.load_state_dict(torch.load(args.resume, map_location=device))
        print(f"Resumed from {args.resume}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_acc = 0.0
    best_path = Path(args.model_dir) / "best.pth"

    for epoch in range(1, args.epochs + 1):
        # Switch from head-only to full fine-tune after warmup
        if epoch == args.warmup_epochs + 1 and args.warmup_epochs > 0:
            print(f"\nEpoch {epoch}: unfreezing backbone, switching to LR {args.finetune_lr}")
            unfreeze(model)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=args.finetune_lr, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.epochs - epoch
            )

        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, training=False)
        scheduler.step()
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"{elapsed:.0f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"  -> saved best model (val acc {best_val_acc:.3f})")

    print(f"\nTraining complete. Best val acc: {best_val_acc:.3f}")
    print(f"Model saved to {best_path}")


# ── entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data",
                        help="Root dir containing train/ and val/ subfolders")
    parser.add_argument("--model_dir", default="models",
                        help="Where to save checkpoints and class_names.json")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Learning rate for warm-up (head only)")
    parser.add_argument("--finetune_lr", type=float, default=1e-4,
                        help="Learning rate after backbone is unfrozen")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                        help="Epochs to train head only before unfreezing backbone")
    parser.add_argument("--resume", default=None,
                        help="Path to a checkpoint to resume from")
    args = parser.parse_args()

    train(args)
