"""Step 3: Train, evaluate, and compare the custom CNN and transfer learning.

Uses the train/val/test splits produced by ``src.preprocess``. The best epoch is
chosen by validation loss; the test split is evaluated once, with those weights.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.config import PathConfig, PreprocessConfig, TrainConfig
from src.model import MODEL_NAMES, count_parameters, create_model, set_training_mode
from src.preprocess import create_dataloaders
from src.utils import setup_logger

logger = setup_logger(__name__)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch so every model starts comparably."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights to offset imbalanced people counts (e.g. LFW)."""
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes).float()
    return counts.sum() / (num_classes * counts.clamp(min=1))


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[int], list[int]]:
    """Run one pass, training if ``optimizer`` is given.

    Returns ``(mean_loss, true_labels, predicted_labels)``.
    """
    training = optimizer is not None
    if training:
        set_training_mode(model)
    else:
        model.eval()

    loss_sum = 0.0
    weight_sum = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    class_weights = getattr(criterion, "weight", None)

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # A weighted mean loss must be re-aggregated by weight, not batch size.
            batch_weight = (
                float(class_weights[labels].sum())
                if class_weights is not None
                else float(labels.numel())
            )
            loss_sum += loss.item() * batch_weight
            weight_sum += batch_weight
            y_true.extend(labels.tolist())
            y_pred.extend(logits.argmax(dim=1).tolist())

    return loss_sum / weight_sum, y_true, y_pred


def _metrics(loss: float, y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def train_model(
    name: str,
    dataloaders: dict[str, DataLoader],
    class_names: list[str],
    config: TrainConfig,
    image_size: tuple[int, int],
    output_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    """Train one model, save its best checkpoint, and evaluate it on test."""
    set_seed(config.random_seed)
    model = create_model(
        name,
        num_classes=len(class_names),
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone,
        dropout=config.dropout,
    ).to(device)
    total_params, trainable_params = count_parameters(model)

    weight = None
    if config.class_weights:
        weight = compute_class_weights(
            dataloaders["train"].dataset.targets, len(class_names)
        ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)

    # Fine-tuning pretrained weights needs a smaller step than training from scratch.
    learning_rate = config.learning_rate
    if name != "custom" and config.pretrained and not config.freeze_backbone:
        learning_rate *= 0.1
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=2
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    best_val: dict[str, float] = {}
    history: list[dict[str, float]] = []
    start = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        train_loss, *_ = run_epoch(
            model, dataloaders["train"], criterion, device, optimizer
        )
        val = _metrics(*run_epoch(model, dataloaders["val"], criterion, device))
        scheduler.step(val["loss"])
        history.append({"epoch": epoch, "train_loss": train_loss, **val})
        logger.info(
            "[%s] epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_acc=%.4f",
            name, epoch, config.epochs, train_loss, val["loss"], val["accuracy"],
        )

        if val["loss"] < best_loss:
            best_loss, best_epoch, best_val = val["loss"], epoch, val
            best_state = copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= config.patience:
            logger.info("[%s] early stopping at epoch %d", name, epoch)
            break

    if best_state is None:
        raise RuntimeError(
            f"[{name}] validation loss was never finite; try a lower --lr."
        )
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    test = _metrics(*run_epoch(model, dataloaders["test"], criterion, device))

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{name}_best.pt"
    torch.save(
        {
            "model_name": name,
            "class_names": class_names,
            "image_size": list(image_size),
            "state_dict": best_state,
        },
        checkpoint_path,
    )

    return {
        "model": name,
        "pretrained": name != "custom" and config.pretrained,
        "backbone_frozen": name != "custom"
        and config.pretrained
        and config.freeze_backbone,
        "best_epoch": best_epoch,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_seconds": round(train_seconds, 1),
        "val": best_val,
        "test": test,
        "checkpoint": str(checkpoint_path),
        "history": history,
    }


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[nn.Module, list[str]]:
    """Rebuild a trained model (in eval mode) and its class names."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = create_model(
        checkpoint["model_name"],
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint["class_names"]


def format_comparison(results: list[dict[str, object]]) -> str:
    """Render a Markdown table comparing the trained models."""
    lines = [
        "| Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 "
        "| Trainable / total params | Time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {r['val']['accuracy']:.4f} "
            f"| {r['val']['macro_f1']:.4f} | {r['test']['accuracy']:.4f} "
            f"| {r['test']['macro_f1']:.4f} "
            f"| {r['trainable_params']:,} / {r['total_params']:,} "
            f"| {r['train_seconds']} |"
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training and comparison."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train the custom CNN and/or transfer-learning models."
    )
    parser.add_argument(
        "--model",
        choices=(*MODEL_NAMES, "all"),
        default="custom",
        help="Model to train; 'all' trains and compares every model.",
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--patience", type=int, default=defaults.patience)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Initialize ResNet18/MobileNetV2 randomly (no download).",
    )
    parser.add_argument(
        "--unfreeze",
        action="store_true",
        help="Fine-tune the whole pretrained backbone (learning rate x0.1).",
    )
    parser.add_argument(
        "--no-class-weights",
        action="store_true",
        help="Disable inverse-frequency class weighting in the loss.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PathConfig().artifacts_dir
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be >= 1")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    config = TrainConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        pretrained=not args.no_pretrained,
        freeze_backbone=not args.unfreeze,
        class_weights=not args.no_class_weights,
        random_seed=args.seed,
    )
    data_config = PreprocessConfig(
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    dataloaders, class_names = create_dataloaders(config=data_config)
    names = MODEL_NAMES if args.model == "all" else (args.model,)

    results = [
        train_model(
            name,
            dataloaders,
            class_names,
            config,
            data_config.image_size,
            args.output_dir,
            torch.device(args.device),
        )
        for name in names
    ]

    table = format_comparison(results)
    print(f"\n{table}\n")
    stem = "comparison" if args.model == "all" else f"{args.model}_results"
    report = args.output_dir / f"{stem}.json"
    report.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Results saved to %s", report)


if __name__ == "__main__":
    main()
