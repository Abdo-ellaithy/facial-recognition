"""Shared filesystem, image validation, and reporting utilities."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.config import VALID_IMAGE_EXTENSIONS


def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a clean console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def is_valid_image_extension(path: Path) -> bool:
    """Return True if path has a supported image file extension."""
    return path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS


def sanitize_person_name(name: str) -> str:
    """Normalize a person/class label into a filesystem-safe directory name."""
    cleaned = re.sub(r"[^\w\-]+", "_", name.strip())
    return cleaned.strip("_") or "unknown"


def validate_image_file(
    path: Path, min_side: int = 16
) -> tuple[bool, str | None]:
    """Verify that an image file is readable, non-corrupt, and meets min size.

    Opens the image twice: first with ``verify()`` to validate headers/checksums,
    then fully decodes pixels via ``convert("RGB").load()`` to catch truncated files.
    """
    if not path.is_file():
        return False, "not a file"
    if path.stat().st_size == 0:
        return False, "empty file"

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.load()
            width, height = rgb_img.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"corrupt image ({exc})"

    if width < min_side or height < min_side:
        return False, f"too small ({width}x{height} < {min_side})"

    return True, None


def scan_person_directories(root_dir: Path) -> dict[str, list[Path]]:
    """Scan ``root_dir/<person_name>/<image>`` and return sorted mappings."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {root_dir}")

    class_to_images: dict[str, list[Path]] = {}
    for person_dir in sorted(p for p in root_dir.iterdir() if p.is_dir()):
        images = sorted(
            file_path
            for file_path in person_dir.iterdir()
            if is_valid_image_extension(file_path)
        )
        if images:
            class_to_images[person_dir.name] = images

    return class_to_images


def reset_directory(directory: Path, preserve_gitkeep: bool = True) -> None:
    """Ensure ``directory`` exists and is empty (optionally keeping ``.gitkeep``)."""
    directory.mkdir(parents=True, exist_ok=True)
    for item in directory.iterdir():
        if preserve_gitkeep and item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def compute_distribution_stats(
    class_to_images: dict[str, list[Path]],
) -> dict[str, object]:
    """Compute summary statistics for a person-to-images mapping."""
    counts = {person: len(paths) for person, paths in class_to_images.items()}
    total_images = sum(counts.values())
    num_classes = len(counts)
    values = list(counts.values())

    return {
        "num_classes": num_classes,
        "total_images": total_images,
        "min_images_per_class": min(values) if values else 0,
        "max_images_per_class": max(values) if values else 0,
        "mean_images_per_class": round(total_images / num_classes, 2)
        if num_classes
        else 0.0,
        "per_class_counts": counts,
    }


def print_dataset_statistics(
    class_to_images: dict[str, list[Path]],
    title: str = "Dataset Statistics",
) -> None:
    """Print a formatted summary of classes and per-person image counts."""
    stats = compute_distribution_stats(class_to_images)
    per_class: dict[str, int] = stats["per_class_counts"]  # type: ignore[assignment]

    separator = "=" * 60
    print(f"\n{separator}")
    print(f" {title}")
    print(separator)
    print(f" Total People (Classes) : {stats['num_classes']}")
    print(f" Total Valid Images     : {stats['total_images']}")
    print(f" Min / Max / Mean       : {stats['min_images_per_class']} / "
          f"{stats['max_images_per_class']} / {stats['mean_images_per_class']}")
    print("-" * 60)
    print(f" {'Person':<40} | {'Images':>10}")
    print("-" * 60)

    for person, count in sorted(
        per_class.items(), key=lambda item: (-item[1], item[0])
    ):
        print(f" {person:<40} | {count:>10}")

    print(f"{separator}\n")
