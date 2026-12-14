"""Import existing photos (no webcam needed) for a new person.

Usage:
    python -m src.import_faces --name ahmed                       # opens a file picker
    python -m src.import_faces --name ahmed --folder "C:\\photos"  # copies from a folder
    python -m src.import_faces --name ahmed --no-face-check       # keep photos even if no face found

Photos are saved to data/captured/<name>/ (same place as capture_faces.py).
Then run:
    python -m src.prepare_data --source local --local-dir data/captured --min-faces 20
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import cv2

from src.capture_faces import CAPTURED_DIR, sanitize
from src.config import VALID_IMAGE_EXTENSIONS


def pick_files() -> list[Path]:
    """Open a file dialog so the user can select photos."""
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        sys.exit("File picker is not available. Use --folder <path> instead.")

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    files = filedialog.askopenfilenames(
        title="Select photos",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")],
    )
    root.destroy()
    return [Path(f) for f in files]


def list_folder(folder: Path) -> list[Path]:
    if not folder.is_dir():
        sys.exit(f"Folder not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS
    )


def has_one_face(detector: cv2.CascadeClassifier, image) -> bool:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    return len(faces) >= 1


def import_faces(name: str, files: list[Path], check_face: bool, append: bool) -> int:
    out_dir = CAPTURED_DIR / name
    if out_dir.exists() and not append:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = cv2.CascadeClassifier(
        str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
    )

    if check_face and detector.empty():
        print("Warning: face detector could not be loaded, skipping face check.")
        check_face = False

    start = len(list(out_dir.glob("*.jpg")))
    saved = 0
    for path in files:
        image = cv2.imread(str(path))  # may fail on non-ASCII Windows paths, so read bytes
        if image is None:
            import numpy as np
            data = np.fromfile(str(path), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            print(f"Skipped (cannot read): {path.name}")
            continue
        if check_face and not has_one_face(detector, image):
            print(f"Skipped (no face found): {path.name}")
            continue
        saved += 1
        cv2.imwrite(str(out_dir / f"{name}_{start + saved:02d}.jpg"), image)

    print(f"Done: {saved} photos saved in {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Import face photos from files.")
    parser.add_argument("--name", help="Person name (asked in the terminal if omitted)")
    parser.add_argument("--folder", type=Path, help="Folder containing the photos")
    parser.add_argument("--no-face-check", action="store_true",
                        help="Do not skip photos where no face is detected")
    parser.add_argument("--append", action="store_true",
                        help="Add to existing photos of this person instead of replacing")
    args = parser.parse_args()

    name = args.name or input("Enter the person's name: ")
    try:
        name = sanitize(name)
    except ValueError as exc:
        sys.exit(str(exc))

    files = list_folder(args.folder) if args.folder else pick_files()
    if not files:
        sys.exit("No photos selected.")

    saved = import_faces(name, files, not args.no_face_check, args.append)
    if saved:
        print("\nNext:")
        print("  python -m src.prepare_data --source local --local-dir data/captured --min-faces 20")
        print("  python -m src.preprocess")
        print("  python -m src.tune --custom-only")


if __name__ == "__main__":
    main()