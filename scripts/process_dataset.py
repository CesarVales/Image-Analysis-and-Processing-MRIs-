from __future__ import annotations

import argparse
from pathlib import Path

from src.workflows import process_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Process a directory of brain MRI images.")
    parser.add_argument("input", type=Path, help="Parametro exemplo [0] arquivo que tem as imagens a serem lidas")
    parser.add_argument(
        "output",
        type=Path,
        help="Parametro exemplo [1] arquivo que salvar os resultados",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("ventricle_descriptors.csv"),
        help="Onde ira salvar o arquivo csv com os descritores",
    )
    parser.add_argument(
        "--dark-threshold",
        type=int,
        default=82,
        help="Limiar para separar regiões escuras (ventrículos) do fundo. Como padrão, 82.",
    )
    parser.add_argument(
        "--crop-radius",
        type=int,
        default=250,
        help="Recorta um círculo com raio 250 pixels no centro da imagem, pra focar só no cérebro.",
    )
    parser.add_argument(
        "--overview-dir",
        type=Path,
        default=Path("segmentation_overview"),
        help="Diretório onde serão salvas figuras de overview do pipeline.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    process_dataset(
        input_dir=args.input,
        output_dir=args.output,
        csv_path=args.csv,
        dark_threshold=args.dark_threshold,
        crop_radius=args.crop_radius,
        overview_dir=args.overview_dir,
    )


if __name__ == "__main__":
    main()
