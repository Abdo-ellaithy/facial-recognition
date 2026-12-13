"""Central configuration for dataset preparation and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)

# Standard ImageNet statistics suitable for CNN backbones and transfer learning
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PathConfig:
    """Filesystem layout for raw and processed facial recognition datasets."""

    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    cropped_dir: Path = PROJECT_ROOT / "data" / "processed" / "cropped"
    train_dir: Path = PROJECT_ROOT / "data" / "processed" / "train"
    val_dir: Path = PROJECT_ROOT / "data" / "processed" / "val"
    test_dir: Path = PROJECT_ROOT / "data" / "processed" / "test"
    summary_path: Path = PROJECT_ROOT / "data" / "dataset_summary.json"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    models_dir: Path = PROJECT_ROOT / "models"
    results_dir: Path = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class DatasetConfig:
    """Parameters for dataset acquisition, validation, and organization."""

    source: str = "lfw"
    min_faces_per_person: int = 20
    min_image_side: int = 16
    lfw_resize: float = 1.0
    output_format: str = "jpg"


@dataclass(frozen=True)
class PreprocessConfig:
    """Parameters for face cropping, stratified splitting, and DataLoaders."""

    detector: str = "haar"
    no_face_policy: str = "skip"
    face_margin: float = 0.15
    min_face_size: tuple[int, int] = (30, 30)
    image_size: tuple[int, int] = (128, 128)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    batch_size: int = 32
    num_workers: int = 0
    random_seed: int = 42
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for model training and transfer learning."""

    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5
    patience: int = 5
    pretrained: bool = True
    freeze_backbone: bool = True
    class_weights: bool = True
    random_seed: int = 42
