"""Step 1: Face recognition dataset acquisition, validation, and organization.

Supports:
1. Downloading ready datasets:
   - LFW via ``sklearn.datasets.fetch_lfw_people``
   - Kaggle datasets via ``kagglehub``
2. Loading an existing local directory organized as ``<root>/<person_name>/<image>``.

Validates every image, prints per-person statistics, and organizes files cleanly
under ``data/raw/`` and ``data/processed/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import DatasetConfig, PathConfig
from src.utils import (
    compute_distribution_stats,
    is_valid_image_extension,
    print_dataset_statistics,
    reset_directory,
    sanitize_person_name,
    scan_person_directories,
    setup_logger,
    validate_image_file,
)

logger = setup_logger(__name__)

DEFAULT_KAGGLE_DATASET = "dansbecker/5-celebrity-faces-dataset"


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating and filtering a person-to-images dataset."""

    valid_classes: dict[str, list[Path]]
    corrupt_files: list[tuple[Path, str]]
    filtered_out_classes: dict[str, int]


def _array_to_rgb_image(image_array: np.ndarray) -> Image.Image:
    """Convert an LFW numpy array (float [0, 1] or uint8 [0, 255]) to PIL RGB."""
    arr = np.asarray(image_array)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.size > 0 and float(arr.max()) <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        return Image.fromarray(arr, mode="L").convert("RGB")
    return Image.fromarray(arr).convert("RGB")


def _export_lfw_to_staging(
    staging_dir: Path,
    config: DatasetConfig,
) -> None:
    """Download LFW via scikit-learn and save images grouped by person name."""
    from sklearn.datasets import fetch_lfw_people

    logger.info(
        "Downloading/loading LFW dataset (min_faces_per_person=%d, resize=%.2f)...",
        config.min_faces_per_person,
        config.lfw_resize,
    )
    lfw = fetch_lfw_people(
        min_faces_per_person=config.min_faces_per_person,
        resize=config.lfw_resize,
        color=True,
        funneled=True,
    )

    person_counters: dict[str, int] = {}
    ext = config.output_format.lstrip(".").lower()

    for img_array, target_idx in zip(lfw.images, lfw.target):
        raw_name = str(lfw.target_names[target_idx])
        person_name = sanitize_person_name(raw_name)
        person_counters[person_name] = person_counters.get(person_name, 0) + 1
        idx = person_counters[person_name]

        person_dir = staging_dir / person_name
        person_dir.mkdir(parents=True, exist_ok=True)
        out_path = person_dir / f"{person_name}_{idx:04d}.{ext}"
        _array_to_rgb_image(img_array).save(out_path, quality=95)

    logger.info("Exported %d LFW images across %d people.", len(lfw.images), len(person_counters))


def _find_person_root(root: Path) -> Path:
    """Locate the directory level containing ``<person_name>/<image_files>``."""
    best_dir = root
    best_score = 0

    candidates = [root, *[p for p in root.rglob("*") if p.is_dir()]]
    for candidate in candidates:
        subdirs = [d for d in candidate.iterdir() if d.is_dir()]
        if not subdirs:
            continue
        non_empty_classes = sum(
            1
            for subdir in subdirs
            if any(is_valid_image_extension(f) for f in subdir.iterdir())
        )
        if non_empty_classes > best_score:
            best_score = non_empty_classes
            best_dir = candidate

    if best_score == 0:
        raise FileNotFoundError(
            f"Could not find '<person_name>/<image>' folders inside: {root}"
        )
    return best_dir


def _load_kaggle_source(
    staging_dir: Path,
    kaggle_dataset: str,
) -> Path:
    """Download a Kaggle face dataset via kagglehub and return its person root."""
    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "kagglehub is required for Kaggle downloads. Install it with: pip install kagglehub"
        ) from exc

    logger.info("Downloading Kaggle dataset '%s'...", kaggle_dataset)
    downloaded_path = Path(kagglehub.dataset_download(kaggle_dataset))
    person_root = _find_person_root(downloaded_path)
    logger.info("Detected person folders under: %s", person_root)

    # Copy into staging_dir only if caller wants unified cleanup; return directly
    shutil.copytree(person_root, staging_dir, dirs_exist_ok=True)
    return staging_dir


def _load_local_source(local_dir: Path) -> Path:
    """Validate that a local folder exists and contains person subdirectories."""
    if not local_dir.exists() or not local_dir.is_dir():
        raise FileNotFoundError(f"Local dataset directory not found: {local_dir}")
    return _find_person_root(local_dir)


def validate_and_filter_dataset(
    source_root: Path,
    min_faces_per_person: int = 1,
    min_image_side: int = 16,
) -> ValidationReport:
    """Validate every image under ``source_root`` and filter sparse classes."""
    scanned = scan_person_directories(source_root)
    valid_classes: dict[str, list[Path]] = {}
    corrupt_files: list[tuple[Path, str]] = []
    filtered_out: dict[str, int] = {}

    for raw_person, image_paths in scanned.items():
        person_name = sanitize_person_name(raw_person)
        person_valid: list[Path] = []
        for img_path in image_paths:
            is_ok, reason = validate_image_file(img_path, min_side=min_image_side)
            if is_ok:
                person_valid.append(img_path)
            else:
                corrupt_files.append((img_path, reason or "unknown error"))
                logger.warning("Skipping invalid image %s: %s", img_path, reason)

        if len(person_valid) < min_faces_per_person:
            if person_valid:
                filtered_out[person_name] = len(person_valid)
            continue

        valid_classes.setdefault(person_name, []).extend(person_valid)

    return ValidationReport(
        valid_classes=valid_classes,
        corrupt_files=corrupt_files,
        filtered_out_classes=filtered_out,
    )


def organize_raw_and_processed_dirs(
    valid_classes: dict[str, list[Path]],
    paths: PathConfig,
    output_format: str = "jpg",
) -> dict[str, list[Path]]:
    """Copy/normalize validated images into ``data/raw/`` and prepare ``data/processed/``."""
    reset_directory(paths.raw_dir, preserve_gitkeep=True)
    reset_directory(paths.processed_dir, preserve_gitkeep=True)

    for subdir in (paths.cropped_dir, paths.train_dir, paths.val_dir, paths.test_dir):
        subdir.mkdir(parents=True, exist_ok=True)

    ext = output_format.lstrip(".").lower()
    organized: dict[str, list[Path]] = {}

    for person_name, src_paths in sorted(valid_classes.items()):
        dest_person_dir = paths.raw_dir / person_name
        dest_person_dir.mkdir(parents=True, exist_ok=True)
        saved_paths: list[Path] = []

        for idx, src_path in enumerate(src_paths, start=1):
            dest_path = dest_person_dir / f"{person_name}_{idx:04d}.{ext}"
            with Image.open(src_path) as img:
                rgb_img = img.convert("RGB")
                save_kwargs = {"quality": 95} if ext in {"jpg", "jpeg"} else {}
                rgb_img.save(dest_path, **save_kwargs)
            saved_paths.append(dest_path)

        organized[person_name] = saved_paths

    return organized


def save_dataset_summary(
    organized_classes: dict[str, list[Path]],
    report: ValidationReport,
    source: str,
    summary_path: Path,
) -> None:
    """Persist dataset validation and distribution metadata as JSON."""
    stats = compute_distribution_stats(organized_classes)
    payload = {
        "source": source,
        "corrupt_images_skipped": len(report.corrupt_files),
        "filtered_out_classes": report.filtered_out_classes,
        **stats,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved dataset summary to %s", summary_path)


def prepare_dataset(
    source: str,
    paths: PathConfig = PathConfig(),
    config: DatasetConfig = DatasetConfig(),
    local_dir: Path | None = None,
    kaggle_dataset: str = DEFAULT_KAGGLE_DATASET,
) -> dict[str, list[Path]]:
    """Run the full dataset acquisition, validation, reporting, and layout pipeline."""
    source_key = source.lower().strip()
    staging_dir = paths.raw_dir.parent / "_staging_download"

    def _from_lfw() -> Path:
        reset_directory(staging_dir, preserve_gitkeep=False)
        _export_lfw_to_staging(staging_dir, config)
        return staging_dir

    def _from_kaggle() -> Path:
        reset_directory(staging_dir, preserve_gitkeep=False)
        return _load_kaggle_source(staging_dir, kaggle_dataset)

    def _from_local() -> Path:
        if local_dir is None:
            raise ValueError("--local-dir is required when --source local is selected.")
        return _load_local_source(local_dir)

    source_loaders: dict[str, Callable[[], Path]] = {
        "lfw": _from_lfw,
        "kaggle": _from_kaggle,
        "local": _from_local,
    }
    if source_key not in source_loaders:
        supported = ", ".join(sorted(source_loaders))
        raise ValueError(f"Unsupported source '{source}'. Choose from: {supported}")

    try:
        source_root = source_loaders[source_key]()
        report = validate_and_filter_dataset(
            source_root=source_root,
            min_faces_per_person=config.min_faces_per_person,
            min_image_side=config.min_image_side,
        )
        if not report.valid_classes:
            raise RuntimeError(
                "No valid face classes remained after validation and filtering. "
                "Try lowering --min-faces or checking your input directory."
            )

        organized = organize_raw_and_processed_dirs(
            valid_classes=report.valid_classes,
            paths=paths,
            output_format=config.output_format,
        )
        print_dataset_statistics(
            organized,
            title=f"Prepared Raw Dataset Statistics (source={source_key})",
        )
        if report.corrupt_files:
            logger.info("Skipped %d corrupt/invalid images.", len(report.corrupt_files))
        if report.filtered_out_classes:
            logger.info(
                "Filtered %d classes with fewer than %d images.",
                len(report.filtered_out_classes),
                config.min_faces_per_person,
            )

        save_dataset_summary(organized, report, source_key, paths.summary_path)
        return organized
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Download/load, validate, and organize face recognition images."
    )
    parser.add_argument(
        "--source",
        choices=("lfw", "kaggle", "local"),
        default="lfw",
        help="Dataset source: 'lfw' (sklearn), 'kaggle' (kagglehub), or 'local'.",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Path to local folder organized as <dir>/<person_name>/<images>.",
    )
    parser.add_argument(
        "--kaggle-dataset",
        type=str,
        default=DEFAULT_KAGGLE_DATASET,
        help="Kaggle dataset slug (e.g. 'dansbecker/5-celebrity-faces-dataset').",
    )
    parser.add_argument(
        "--min-faces",
        type=int,
        default=20,
        help="Minimum valid images required per person (default: 20).",
    )
    parser.add_argument(
        "--min-image-side",
        type=int,
        default=16,
        help="Minimum width/height in pixels for an image to be kept (default: 16).",
    )
    parser.add_argument(
        "--lfw-resize",
        type=float,
        default=1.0,
        help="Resize factor passed to fetch_lfw_people (default: 1.0).",
    )
    parser.add_argument(
        "--format",
        choices=("jpg", "png"),
        default="jpg",
        help="Output image format inside data/raw/ (default: jpg).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    config = DatasetConfig(
        source=args.source,
        min_faces_per_person=args.min_faces,
        min_image_side=args.min_image_side,
        lfw_resize=args.lfw_resize,
        output_format=args.format,
    )
    prepare_dataset(
        source=args.source,
        paths=PathConfig(),
        config=config,
        local_dir=args.local_dir,
        kaggle_dataset=args.kaggle_dataset,
    )


if __name__ == "__main__":
    main()
