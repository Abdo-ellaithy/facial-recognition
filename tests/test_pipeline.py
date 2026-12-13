"""Unit tests for dataset preparation, face cropping, splitting, and DataLoaders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DatasetConfig, PathConfig, PreprocessConfig
from src.prepare_data import prepare_dataset
from src.preprocess import (
    BoundingBox,
    build_transforms,
    create_dataloaders,
    crop_faces_dataset,
    stratified_split_dataset,
    verify_dataloaders,
)
from src.utils import validate_image_file


class _StubFaceDetector:
    """Deterministic stub detector returning a centered face box."""

    def detect_largest_face(self, rgb_image: np.ndarray) -> BoundingBox | None:
        h, w = rgb_image.shape[:2]
        return (w // 4, h // 4, w // 2, h // 2)


def _create_synthetic_person_dataset(
    root: Path,
    people: tuple[str, ...] = ("Alice_Smith", "Bob_Jones"),
    images_per_person: int = 10,
) -> None:
    """Create a valid synthetic RGB face-folder dataset plus one corrupt file."""
    rng = np.random.default_rng(123)
    for person in people:
        person_dir = root / person
        person_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(images_per_person):
            arr = rng.integers(0, 255, size=(140, 140, 3), dtype=np.uint8)
            Image.fromarray(arr).save(person_dir / f"img_{idx:02d}.jpg")

    # Add a corrupt file that must be rejected during validation
    (root / people[0] / "broken.jpg").write_bytes(b"not-a-valid-jpeg")


def _make_temp_paths(tmp_path: Path) -> PathConfig:
    data_dir = tmp_path / "data"
    processed_dir = data_dir / "processed"
    return PathConfig(
        raw_dir=data_dir / "raw",
        processed_dir=processed_dir,
        cropped_dir=processed_dir / "cropped",
        train_dir=processed_dir / "train",
        val_dir=processed_dir / "val",
        test_dir=processed_dir / "test",
        summary_path=data_dir / "dataset_summary.json",
    )


def test_validate_image_file_rejects_corrupt_and_tiny(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"corrupted-bytes")
    ok, reason = validate_image_file(corrupt)
    assert not ok
    assert reason is not None

    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8)).save(tiny)
    ok_tiny, reason_tiny = validate_image_file(tiny, min_side=16)
    assert not ok_tiny
    assert "too small" in (reason_tiny or "")


def test_prepare_local_dataset_and_stratified_dataloaders(tmp_path: Path) -> None:
    source_dir = tmp_path / "local_source"
    _create_synthetic_person_dataset(source_dir, images_per_person=10)
    paths = _make_temp_paths(tmp_path)

    organized = prepare_dataset(
        source="local",
        paths=paths,
        config=DatasetConfig(source="local", min_faces_per_person=5),
        local_dir=source_dir,
    )
    assert set(organized.keys()) == {"Alice_Smith", "Bob_Jones"}
    assert len(organized["Alice_Smith"]) == 10
    assert len(organized["Bob_Jones"]) == 10
    assert paths.summary_path.exists()

    # Crop faces using deterministic stub detector into data/processed/cropped/
    crop_summary = crop_faces_dataset(
        raw_dir=paths.raw_dir,
        cropped_dir=paths.cropped_dir,
        detector=_StubFaceDetector(),
        face_margin=0.15,
        no_face_policy="skip",
    )
    assert crop_summary.total_images == 20
    assert crop_summary.detected_faces == 20
    assert crop_summary.skipped_images == 0

    train_tf, eval_tf = build_transforms(image_size=(224, 224))
    assert len(train_tf.transforms) == 6
    assert len(eval_tf.transforms) == 3

    splits = stratified_split_dataset(cropped_dir=paths.cropped_dir, paths=paths)
    assert sum(len(v) for v in splits["train"].values()) == 14
    assert sum(len(v) for v in splits["val"].values()) == 3
    assert sum(len(v) for v in splits["test"].values()) == 3

    dataloaders, class_names = create_dataloaders(
        paths=paths,
        config=PreprocessConfig(image_size=(128, 128), batch_size=4, num_workers=0),
    )
    assert class_names == ["Alice_Smith", "Bob_Jones"]

    batch_shapes = verify_dataloaders(dataloaders, class_names=class_names)
    assert batch_shapes["train"] == (4, 3, 128, 128)
    assert batch_shapes["val"] == (3, 3, 128, 128)
    assert batch_shapes["test"] == (3, 3, 128, 128)
