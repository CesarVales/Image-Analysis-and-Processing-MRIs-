from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np


def draw_contours_on_image(
    image: np.ndarray,
    contours: Sequence[np.ndarray],
    *,
    color: tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    if image.ndim == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()

    if contours:
        cv2.drawContours(output, contours, -1, color, thickness)
    return output


def calculate_descriptors(contours: Sequence[np.ndarray]) -> dict[str, float]:
    if not contours:
        return {
            "total_area": 0.0,
            "avg_circularity": 0.0,
            "eccentricity": 0.0,
            "total_perimeter": 0.0,
            "avg_solidity": 0.0,
            "avg_aspect_ratio": 0.0,
        }

    total_area = float(sum(cv2.contourArea(contour) for contour in contours))

    circularities = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter > 0:
            circularities.append((4 * np.pi * area) / (perimeter ** 2))
    avg_circularity = float(np.mean(circularities)) if circularities else 0.0

    largest_contour = max(contours, key=cv2.contourArea)
    eccentricity = 0.0
    if len(largest_contour) >= 5:
        try:
            (_, _), (width, height), _ = cv2.fitEllipse(largest_contour)
            semi_major = max(width, height) / 2
            semi_minor = min(width, height) / 2
            if semi_major > 0:
                eccentricity = float(np.sqrt(1 - (semi_minor ** 2 / semi_major ** 2)))
        except cv2.error:
            eccentricity = 0.0

    total_perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))

    solidities = []
    for contour in contours:
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            solidities.append(area / hull_area)
    avg_solidity = float(np.mean(solidities)) if solidities else 0.0

    aspect_ratios = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if height > 0:
            aspect_ratios.append(width / height)
    avg_aspect_ratio = float(np.mean(aspect_ratios)) if aspect_ratios else 0.0

    return {
        "total_area": total_area,
        "avg_circularity": avg_circularity,
        "eccentricity": eccentricity,
        "total_perimeter": total_perimeter,
        "avg_solidity": avg_solidity,
        "avg_aspect_ratio": avg_aspect_ratio,
    }
