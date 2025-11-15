"""Generate a synthetic dataset and run the segmentation workflow as a smoke test."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

from src.workflows import process_dataset


def create_synthetic_brain(slice_path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)

    # Start from a mid-gray background.
    image = np.full((512, 512), 120, dtype=np.uint8)

    # Draw a faint skull boundary.
    cv2.circle(image, center=(256, 256), radius=240, color=150, thickness=12)

    # Simulate ventricles as two dark ellipses near the center.
    ventricle_intensity = int(35 + rng.integers(-5, 5))  # intensidade em escala de cinza
    offset = int(45 + rng.integers(-3, 3))               # deslocamento horizontal
    axes = (
        int(22 + rng.integers(-2, 2)),                   # semi-eixo X
        int(70 + rng.integers(-4, 4))                    # semi-eixo Y
    )
    angle_left = int(8 + rng.integers(-3, 3))
    angle_right = int(-8 + rng.integers(-3, 3))

    cv2.ellipse(
        image,
        (int(256 - offset), 256),
        axes,
        angle_left,
        0,
        360,
        ventricle_intensity,
        -1
    )

    cv2.ellipse(
        image,
        (int(256 + offset), 256),
        axes,
        angle_right,
        0,
        360,
        ventricle_intensity,
        -1
    )

    # Add subtle noise and smooth to resemble MRI textures.

    noise = rng.normal(loc=0.0, scale=6.0, size=image.shape).astype(np.float32)
    synthetic = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    synthetic = cv2.GaussianBlur(synthetic, (5, 5), sigmaX=1.4)

    slice_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(slice_path), synthetic)


def run_smoke_test(base_dir: Path) -> None:
    input_dir = base_dir / "input_slices"
    segmented_dir = base_dir / "segmented"
    overview_dir = base_dir / "overview"
    csv_path = base_dir / "descriptors.csv"

    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True)

    for index in range(3):
        slice_name = f"synthetic_slice_{index + 1:02d}.png"
        create_synthetic_brain(input_dir / slice_name, seed=42 + index)

    print("✅ 3 fatias sintéticas geradas em:", input_dir)

    process_dataset(
        input_dir=input_dir,
        output_dir=segmented_dir,
        csv_path=csv_path,
        overview_dir=overview_dir,
        dark_threshold=90,
        crop_radius=240,
    )

    print("\nResultados do smoke test:")
    print(" - CSV de descritores:", csv_path)
    print(" - Segmentações geradas em:", segmented_dir)
    print(" - Visões gerais do pipeline em:", overview_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("smoke_test_artifacts"),
        help="Diretório onde os artefatos temporários serão criados (padrão: smoke_test_artifacts)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_smoke_test(args.output_dir)
