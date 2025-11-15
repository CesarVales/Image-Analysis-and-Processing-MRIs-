from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.features import calculate_descriptors, draw_contours_on_image
from src.io import ensure_directory, list_image_files, load_grayscale_image
from src.segmentation.ventricular import (
    circular_crop,
    connect_butterfly_ventricles,
    find_contours,
    get_largest_contours,
    select_best_ventricle_candidates,
)
from src.visualization.overview import display_results


def translate_contours(contours: Sequence[np.ndarray], offset: tuple[int, int]) -> list[np.ndarray]:
    if not contours:
        return []

    offset_x, offset_y = offset
    translated: list[np.ndarray] = []
    for contour in contours:
        shifted = contour.copy()
        shifted[:, :, 0] += offset_x
        shifted[:, :, 1] += offset_y
        translated.append(shifted)
    return translated


def process_dataset(
    input_dir: Path | str,
    output_dir: Path | str,
    *,
    csv_path: Path | str = "ventricle_descriptors.csv",
    dark_threshold: int = 82,
    crop_radius: int = 250,
    overview_dir: Path | str = "segmentation_overview",
) -> None:
    input_dir = Path(input_dir)
    output_dir = ensure_directory(output_dir)
    overview_dir = ensure_directory(overview_dir)

    image_paths = list_image_files(input_dir)

    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "filename",
                "total_area",
                "avg_circularity",
                "eccentricity",
                "total_perimeter",
                "avg_solidity",
                "avg_aspect_ratio",
            ]
        )

        for image_path in image_paths:
            print(f"Processando {image_path.name}...")
            image_original = load_grayscale_image(image_path)

            cropped = circular_crop(image_original, radius=crop_radius)

            _, valid_area = cv2.threshold(cropped, 10, 255, cv2.THRESH_BINARY)
            _, dark_areas = cv2.threshold(cropped, dark_threshold, 255, cv2.THRESH_BINARY_INV)
            ventricles_mask = cv2.bitwise_and(dark_areas, valid_area)

            ventricles_connected = connect_butterfly_ventricles(ventricles_mask)
            contours, _ = find_contours(ventricles_connected)

            ventricle_contours = select_best_ventricle_candidates(
                contours, image_shape=cropped.shape, top_n=2
            )
            if not ventricle_contours:
                ventricle_contours = get_largest_contours(contours, limit=2)

            if ventricle_contours:
                orig_h, orig_w = image_original.shape
                crop_h, crop_w = cropped.shape
                offset_x = (orig_w - crop_w) // 2
                offset_y = (orig_h - crop_h) // 2
                ventricle_contours = translate_contours(ventricle_contours, (offset_x, offset_y))

            result_image = draw_contours_on_image(image_original, ventricle_contours)
            descriptors = calculate_descriptors(ventricle_contours)

            display_results(
                {
                    "Original Cropped": cropped,
                    "Ventricles Original": ventricles_mask,
                    "Ventricles Connected": ventricles_connected,
                    "Final Result": result_image,
                },
                descriptors,
                filename=image_path.name,
                output_dir=overview_dir,
            )

            output_path = output_dir / f"segmented_{image_path.name}"
            cv2.imwrite(str(output_path), result_image)

            writer.writerow(
                [
                    image_path.name,
                    descriptors["total_area"],
                    descriptors["avg_circularity"],
                    descriptors["eccentricity"],
                    descriptors["total_perimeter"],
                    descriptors["avg_solidity"],
                    descriptors["avg_aspect_ratio"],
                ]
            )
            print("   → Descritores salvos no CSV")

    print(f"\n✅ CSV finalizado: {csv_path}")
