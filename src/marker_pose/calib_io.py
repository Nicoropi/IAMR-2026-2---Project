"""Lectura y escritura de la calibracion de camara.

La calibracion se guarda en un archivo JSON con:
  - camera_matrix: matriz intrinseca K (3x3)
  - dist_coeffs:   coeficientes de distorsion (k1, k2, p1, p2, k3, ...)
  - image_size:    [ancho, alto] de las imagenes usadas
  - rms:           error de reproyeccion RMS de la calibracion (pixeles)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Calibration:
    """Parametros intrinsecos de la camara."""

    camera_matrix: np.ndarray  # K, forma (3, 3)
    dist_coeffs: np.ndarray    # forma (1, N)
    image_size: tuple[int, int]  # (ancho, alto)
    rms: float = 0.0

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])


def save_calibration(path: str | Path, calib: Calibration) -> None:
    """Guarda la calibracion en JSON."""
    data = {
        "camera_matrix": calib.camera_matrix.tolist(),
        "dist_coeffs": calib.dist_coeffs.ravel().tolist(),
        "image_size": [int(calib.image_size[0]), int(calib.image_size[1])],
        "rms": float(calib.rms),
    }
    Path(path).write_text(json.dumps(data, indent=2))


def load_calibration(path: str | Path) -> Calibration:
    """Carga la calibracion desde JSON."""
    data = json.loads(Path(path).read_text())
    return Calibration(
        camera_matrix=np.array(data["camera_matrix"], dtype=np.float64),
        dist_coeffs=np.array(data["dist_coeffs"], dtype=np.float64).reshape(1, -1),
        image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
        rms=float(data.get("rms", 0.0)),
    )


def default_calibration(image_size: tuple[int, int]) -> Calibration:
    """Calibracion aproximada cuando no se ha calibrado la camara.

    Supone un sensor sin distorsion y una distancia focal tipica de webcam,
    aproximada como la anchura de la imagen en pixeles. Sirve para probar el
    sistema, pero la escala de la traslacion sera imprecisa.
    """
    w, h = image_size
    f = float(w)  # aproximacion: fx = fy ~= ancho en pixeles
    camera_matrix = np.array(
        [[f, 0.0, w / 2.0],
         [0.0, f, h / 2.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((1, 5), dtype=np.float64)
    return Calibration(camera_matrix, dist_coeffs, (w, h), rms=0.0)
