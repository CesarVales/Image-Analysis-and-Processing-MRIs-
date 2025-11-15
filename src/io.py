from __future__ import annotations

from pathlib import Path
from typing import List

import cv2
import numpy as np

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def list_image_files(directory: Path | str) -> List[Path]:
    """Return a sorted list of image files available in ``directory``."""
    directory_path = Path(directory)
    if not directory_path.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory_path}")

    image_paths = sorted(
        path for path in directory_path.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise FileNotFoundError(f"No image files found in {directory_path}")

    return image_paths


def load_grayscale_image(path: Path | str) -> np.ndarray:
    """Load ``path`` as an 8-bit grayscale image."""
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def ensure_directory(path: Path | str) -> Path:
    """Create ``path`` (and parents) if it does not exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
