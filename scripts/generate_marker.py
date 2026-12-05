"""Genera la imagen de un marcador ArUco para mostrar en la tablet o imprimir.

Uso:
    uv run python scripts/generate_marker.py --id 0 --size 800 --out markers/marker0.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from marker_pose.detector import DEFAULT_DICT, generate_marker


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera un marcador ArUco.")
    ap.add_argument("--id", type=int, default=0, help="ID del marcador (0-49).")
    ap.add_argument("--size", type=int, default=800, help="Lado en pixeles.")
    ap.add_argument("--border", type=int, default=80,
                    help="Borde blanco en pixeles (quiet zone).")
    ap.add_argument("--out", type=str, default="markers/marker.png",
                    help="Ruta de salida PNG.")
    args = ap.parse_args()

    img = generate_marker(DEFAULT_DICT, args.id, args.size)
    if args.border > 0:
        img = cv2.copyMakeBorder(
            img, args.border, args.border, args.border, args.border,
            cv2.BORDER_CONSTANT, value=255,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    print(f"Marcador id={args.id} guardado en {out}")
    print("Muestralo en la tablet a pantalla completa y mide su lado real en metros.")


if __name__ == "__main__":
    main()
