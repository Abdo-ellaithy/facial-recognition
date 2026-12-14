"""Tests for evaluation, fit diagnosis, and tuning helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import PathConfig, PreprocessConfig, TrainConfig
from src.evaluate import (
    evaluate_model,
    load_model_for_evaluation,
    run_fit_diagnosis,
)
from src.model import create_model
from src.preprocess import create_dataloaders
from src.train import train_model
from src.tune import diagnose_fit, format_tuning_table, measure_split_accuracy


def _make_splits(root: Path) -> PathConfig:
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for person, level in (("a", 40), ("b", 210)):
            folder = root / split / person
            folder.mkdir(parents=True)
            for i in range(4):
                noise = rng.integers(-20, 20, size=(64, 64, 3))
                Image.fromarray((level + noise).astype(np.uint8)).save(
                    folder / f"{i}.jpg"
                )
    return PathConfig(
        train_dir=root / "train", val_dir=root / "val", test_dir=root / "test"
    )


def test_diagnose_fit_statuses() -> None:
    assert diagnose_fit(0.99, 0.70, 0.68).status == "Overfitting"
    assert diagnose_fit(0.55, 0.52, 0.50).status == "Underfitting"
    assert diagnose_fit(0.95, 0.92, 0.91).status == "Good Fit"
    assert diagnose_fit(99, 70, 68).status == "Overfitting"  # percentages accepted
    assert any("Validation-to-Test" in r for r in diagnose_fit(0.95, 0.92, 0.80).recommendations)


def test_evaluate_writes_reports_and_diagnoses(tmp_path: Path, capsys) -> None:
    paths = _make_splits(tmp_path / "data")
    loaders, names = create_dataloaders(
        paths, PreprocessConfig(image_size=(64, 64), batch_size=4)
    )
    result = train_model(
        "custom", loaders, names, TrainConfig(epochs=2), (64, 64),
        tmp_path / "ckpt", torch.device("cpu"),
    )
    model, class_names, size = load_model_for_evaluation(Path(result["checkpoint"]))
    assert not model.training and size == (64, 64)

    out = tmp_path / "results"
    summary = evaluate_model(model, loaders["test"], class_names, output_dir=out)
    assert (out / "confusion_matrix.png").stat().st_size > 0
    assert (out / "evaluation_report.json").exists()
    assert 0.0 <= summary["test_accuracy"] <= 1.0

    accs = run_fit_diagnosis(model, paths, size, 4, "cpu", summary["test_accuracy"])
    assert set(accs) == {"train", "val", "test"}
    output = capsys.readouterr().out
    assert "Test Accuracy" in output and "Fit Diagnosis" in output


def test_raw_state_dict_checkpoint(tmp_path: Path) -> None:
    path = tmp_path / "best_cnn_model.pth"
    torch.save(create_model("custom", num_classes=3, pretrained=False).state_dict(), path)
    model, names, _ = load_model_for_evaluation(path, class_names=["x", "y", "z"])
    assert names == ["x", "y", "z"] and not model.training
    with pytest.raises(ValueError):  # a bare state_dict carries no class names
        load_model_for_evaluation(path)


def test_train_accuracy_is_measured_without_augmentation(tmp_path: Path) -> None:
    paths = _make_splits(tmp_path / "data")
    model = create_model("custom", num_classes=2, pretrained=False)
    first = measure_split_accuracy(model, paths.train_dir, (64, 64), 4, "cpu")
    second = measure_split_accuracy(model, paths.train_dir, (64, 64), 4, "cpu")
    assert first == second  # deterministic: no random augmentation


def test_format_tuning_table_columns() -> None:
    row = {
        "experiment": "e1", "model": "custom", "learning_rate": 1e-3, "dropout": 0.5,
        "weight_decay": 1e-4, "batch_size": 32, "train_acc": 0.9, "val_acc": 0.8,
        "test_acc": 0.7, "test_macro_f1": 0.6, "fit_status": "Good Fit",
    }
    table = format_tuning_table([row])
    assert "e1" in table and "Good Fit" in table
