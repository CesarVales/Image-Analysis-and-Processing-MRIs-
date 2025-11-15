from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.io import ensure_directory


def summarize_image(image: np.ndarray) -> dict[str, float | Tuple[int, ...]]:
    return {
        "shape": image.shape,
        "dtype": str(image.dtype),
        "min": float(image.min()),
        "max": float(image.max()),
    }


def compute_histogram(image: np.ndarray, bins: int = 256) -> np.ndarray:
    return cv2.calcHist([image], [0], None, [bins], [0, 256]).ravel()


def save_histogram_figure(
    image: np.ndarray,
    histogram: np.ndarray,
    output_path: Path | str,
) -> Path:
    output_path = Path(output_path)
    ensure_directory(output_path.parent)

    figure, (axis_image, axis_hist) = plt.subplots(1, 2, figsize=(12, 5))
    axis_image.imshow(image, cmap="gray")
    axis_image.set_title("Imagem Original")
    axis_image.axis("off")

    axis_hist.plot(histogram)
    axis_hist.set_title("Histograma de Intensidades")
    axis_hist.set_xlabel("Intensidade de Pixel (0-255)")
    axis_hist.set_ylabel("Frequência")
    axis_hist.grid(True, alpha=0.3)

    plt.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def show_image_window(window_name: str, image: np.ndarray) -> None:
    cv2.imshow(window_name, image)
    cv2.waitKey(0)
    cv2.destroyWindow(window_name)
