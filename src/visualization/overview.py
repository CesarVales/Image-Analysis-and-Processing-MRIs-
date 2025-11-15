from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from src.io import ensure_directory


def display_results(
    images: Dict[str, "np.ndarray"],
    descriptors: dict[str, float] | None = None,
    *,
    filename: str | None = None,
    output_dir: Path | str = "segmentation_overview",
) -> None:
    """Create a grid with intermediate images and descriptor overlay."""
    import numpy as np  # Local import to avoid heavy dependency for callers without NumPy

    figure = plt.figure(figsize=(16, 10))
    grid = GridSpec(2, 2, figure=figure, hspace=0.3, wspace=0.3)

    image_items = list(images.items())
    for index, (title, image) in enumerate(image_items[:4]):
        row, col = divmod(index, 2)
        axis = figure.add_subplot(grid[row, col])

        if image.ndim == 2:
            axis.imshow(image, cmap="gray")
        else:
            axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        axis.set_title(title, fontsize=12, fontweight="bold")
        axis.axis("off")

    if descriptors:
        descriptor_lines = [
            f"Área Total: {descriptors['total_area']:.0f} px²",
            f"Circularidade: {descriptors['avg_circularity']:.3f}",
            f"Excentricidade: {descriptors['eccentricity']:.3f}",
            f"Perímetro: {descriptors['total_perimeter']:.1f} px",
            f"Solidez: {descriptors['avg_solidity']:.3f}",
            f"Aspect Ratio: {descriptors['avg_aspect_ratio']:.3f}",
        ]
        figure.text(
            0.98,
            0.5,
            "DESCRITORES\n\n" + "\n".join(descriptor_lines),
            fontsize=14,
            verticalalignment="center",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            family="monospace",
        )

    title = "Pipeline de Segmentação de Ventrículos"
    if filename:
        title = f"Pipeline de Segmentação - {filename}"
    figure.suptitle(title, fontsize=16, fontweight="bold")

    output_directory = ensure_directory(output_dir)
    if filename:
        safe_name = Path(filename).stem
        output_path = output_directory / f"pipeline_viz_{safe_name}.png"
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    else:
        # When we have no filename we still save a generic artifact to aid debugging.
        output_path = output_directory / "pipeline_viz.png"
        figure.savefig(output_path, dpi=150, bbox_inches="tight")

    plt.close(figure)
    print(f"   → Visualização salva: {output_path}")
