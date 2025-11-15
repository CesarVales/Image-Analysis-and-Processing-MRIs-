from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import cv2
import numpy as np


@dataclass
class ContourCandidate:
    contour: np.ndarray
    score: float
    area: float
    centrality: float
    centroid: tuple[float, float]


def circular_crop(image: np.ndarray, radius: int = 250) -> np.ndarray:
    """Apply a circular crop centered on ``image``."""
    h, w = image.shape
    cx, cy = w // 2, h // 2
    y_coords, x_coords = np.ogrid[:h, :w]
    mask = (x_coords - cx) ** 2 + (y_coords - cy) ** 2 <= radius ** 2

    cropped = np.zeros_like(image)
    cropped[mask] = image[mask]
    return cropped


def create_brain_mask(image: np.ndarray, threshold: int = 35) -> np.ndarray:
    """Return a binary mask removing dark background pixels."""
    _, mask = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY)
    return mask


def detect_dark_areas(image: np.ndarray, threshold: int = 82) -> np.ndarray:
    """Return binary mask of dark regions using an inverse threshold."""
    _, dark = cv2.threshold(image, threshold, 255, cv2.THRESH_BINARY_INV)
    return dark


def segment_ventricles(image: np.ndarray, brain_mask: np.ndarray | None = None, *, dark_threshold: int = 82) -> np.ndarray:
    """Segment candidate ventricle regions using the provided ``brain_mask``."""
    if brain_mask is None:
        brain_mask = create_brain_mask(image)
    dark_areas = detect_dark_areas(image, dark_threshold)
    ventricles = cv2.bitwise_and(dark_areas, brain_mask)
    return ventricles


def connect_butterfly_ventricles(ventricles_mask: np.ndarray) -> np.ndarray:
    """Connect fragmented ventricle shapes using morphological closing. Dilatação seguida de erosão"""
    kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 5))
    closed_horizontal = cv2.morphologyEx(ventricles_mask, cv2.MORPH_CLOSE, kernel_horizontal)

    kernel_vertical = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 10))
    closed_vertical = cv2.morphologyEx(closed_horizontal, cv2.MORPH_CLOSE, kernel_vertical)

    kernel_round = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    final_mask = cv2.morphologyEx(closed_vertical, cv2.MORPH_CLOSE, kernel_round)
    return final_mask


def find_contours(binary_image: np.ndarray) -> tuple[List[np.ndarray], np.ndarray]:
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    return contours, hierarchy


def group_nearby_contours(
    contours: Sequence[np.ndarray],
    *,
    max_distance: float = 30.0,
    target_area_range: tuple[float, float] = (35000, 45000),
    min_area: float = 1000.0,
) -> List[List[np.ndarray]]:
    if not contours:
        return []

    info_list: List[dict] = []
    for index, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        info_list.append(
            {
                "index": index,
                "contour": contour,
                "centroid": centroid,
                "area": area,
                "grouped": False,
            }
        )

    info_list.sort(key=lambda data: data["area"], reverse=True)

    groups: List[List[np.ndarray]] = []
    for info in info_list:
        if info["grouped"]:
            continue

        group = [info]
        group_area = info["area"]
        info["grouped"] = True

        if target_area_range[0] <= group_area <= target_area_range[1]:
            groups.append([item["contour"] for item in group])
            continue

        added_any = True
        while added_any and group_area < target_area_range[0]:
            added_any = False
            for other in info_list:
                if other["grouped"]:
                    continue

                min_dist = min(
                    np.linalg.norm(np.subtract(member["centroid"], other["centroid"]))
                    for member in group
                )

                if min_dist <= max_distance:
                    group.append(other)
                    group_area += other["area"]
                    other["grouped"] = True
                    added_any = True

                    if group_area >= target_area_range[0]:
                        break

        groups.append([item["contour"] for item in group])

    return groups


def merge_contours_in_group(group: Sequence[np.ndarray], image_shape: tuple[int, int]) -> np.ndarray:
    if len(group) == 1:
        return group[0]

    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, group, -1, 255, -1)
    merged, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if merged:
        return max(merged, key=cv2.contourArea)
    return group[0]


def split_connected_ventricles(contour: np.ndarray, image_shape: tuple[int, int]) -> List[np.ndarray]:
    height, width = image_shape
    center_x = width // 2

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)

    left_mask = mask.copy()
    left_mask[:, center_x:] = 0

    right_mask = mask.copy()
    right_mask[:, :center_x] = 0

    left_contours, _ = cv2.findContours(left_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    right_contours, _ = cv2.findContours(right_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result: List[np.ndarray] = []
    if left_contours:
        left_biggest = max(left_contours, key=cv2.contourArea)
        if cv2.contourArea(left_biggest) > 500:
            result.append(left_biggest)

    if right_contours:
        right_biggest = max(right_contours, key=cv2.contourArea)
        if cv2.contourArea(right_biggest) > 500:
            result.append(right_biggest)

    return result


def select_best_ventricle_candidates(
    contours: Sequence[np.ndarray],
    image_shape: tuple[int, int],
    *,
    top_n: int = 2,
) -> List[np.ndarray]:
    if not contours:
        return []

    height, width = image_shape
    center_x, center_y = width / 2, height / 2

    groups = group_nearby_contours(
        contours,
        max_distance=80,
        target_area_range=(35000, 45000),
    )

    merged_contours = [merge_contours_in_group(group, image_shape) for group in groups]

    filtered_contours: List[np.ndarray] = []
    max_allowed_distance = min(width, height) * 0.2
    for contour in merged_contours:
        area = cv2.contourArea(contour)
        if area < 5000:
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        centroid_x = moments["m10"] / moments["m00"]
        centroid_y = moments["m01"] / moments["m00"]
        distance = np.hypot(centroid_x - center_x, centroid_y - center_y)
        if distance > max_allowed_distance:
            continue

        filtered_contours.append(contour)

    if not filtered_contours:
        return []

    candidates: List[ContourCandidate] = []
    max_dist = np.hypot(center_x, center_y)
    for contour in filtered_contours:
        area = cv2.contourArea(contour)
        moments = cv2.moments(contour)
        centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        distance = np.hypot(centroid[0] - center_x, centroid[1] - center_y)
        centrality = 1 - (distance / max_dist)

        if 35000 <= area <= 45000:
            area_score = 150.0
        elif 25000 <= area <= 50000:
            area_score = min(area / 300.0, 100.0)
        else:
            area_score = min(area / 500.0, 50.0)

        centrality_score = centrality * 100.0
        score = area_score + centrality_score
        candidates.append(
            ContourCandidate(
                contour=contour,
                score=score,
                area=area,
                centrality=centrality,
                centroid=centroid,
            )
        )

    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    if not candidates:
        return []
    best = candidates[0]

    if best.area > 50000 and best.centrality > 0.7:
        return split_connected_ventricles(best.contour, image_shape)

    selected = candidates[: min(top_n, len(candidates))]
    return [candidate.contour for candidate in selected]


def get_largest_contours(contours: Sequence[np.ndarray], limit: int = 2) -> List[np.ndarray]:
    if not contours:
        return []
    return sorted(contours, key=cv2.contourArea, reverse=True)[:limit]
