from __future__ import annotations

import argparse
from pathlib import Path

from src.io import load_grayscale_image
from src.visualization.histogram import (
    compute_histogram,
    save_histogram_figure,
    show_image_window,
    summarize_image,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a histogram for a brain MRI slice.")
    parser.add_argument("image", type=Path, help="Path to the image file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("histogram_analysis.png"),
        help="Destination for the histogram figure",
    )
    parser.add_argument(
        "--show-window",
        action="store_true",
        help="Display the image in an OpenCV window",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    image = load_grayscale_image(args.image)
    stats = summarize_image(image)
    print(
        "\n".join(
            [
                f"Shape da imagem: {stats['shape']}",
                f"Tipo de dados: {stats['dtype']}",
                f"Valor mínimo: {stats['min']:.0f}",
                f"Valor máximo: {stats['max']:.0f}",
            ]
        )
    )

    histogram = compute_histogram(image)
    output_path = save_histogram_figure(image, histogram, args.output)
    print(f"\nHistograma salvo em: {output_path}")

    if args.show_window:
        print("\nPressione qualquer tecla para fechar a janela...")
        show_image_window("Imagem do Cérebro", image)


if __name__ == "__main__":
    main()
