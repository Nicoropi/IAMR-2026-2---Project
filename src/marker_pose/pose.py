"""Estimacion de pose 3D de un marcador cuadrado a partir de sus 4 esquinas.

Modelo pinhole. Para un punto 3D del mundo X y su proyeccion x en la imagen:

    s * [u, v, 1]^T = K * [R | t] * [X, Y, Z, 1]^T

donde:
  - K es la matriz intrinseca (calibracion),
  - R es la matriz de rotacion (3x3) del marcador respecto a la camara,
  - t es el vector de traslacion (3x1): posicion del marcador en la camara,
  - s es un factor de escala (profundidad homogenea).

Conociendo K, la geometria del marcador (cuadrado de lado conocido) y sus
esquinas detectadas en la imagen, cv2.solvePnP resuelve R y t (problema
Perspective-n-Point).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .calib_io import Calibration


@dataclass
class MarkerPose:
    """Pose estimada de un marcador."""

    marker_id: int
    corners: np.ndarray       # 4 esquinas en la imagen, forma (4, 2)
    center: tuple[float, float]  # centro 2D (u, v) en pixeles
    rvec: np.ndarray          # vector de Rodrigues (3,)
    tvec: np.ndarray          # traslacion (3,), en las mismas unidades que marker_length
    R: np.ndarray             # matriz de rotacion (3, 3)

    @property
    def distance(self) -> float:
        """Distancia euclidiana camara-marcador (norma de t)."""
        return float(np.linalg.norm(self.tvec))

    @property
    def euler_deg(self) -> tuple[float, float, float]:
        """Angulos de Euler (yaw, pitch, roll) en grados, convencion ZYX."""
        return rotation_to_euler_deg(self.R)


def marker_object_points(marker_length: float) -> np.ndarray:
    """Esquinas 3D del marcador en su propio sistema, centrado en el origen.

    El orden coincide con el que entrega el detector ArUco:
    superior-izquierda, superior-derecha, inferior-derecha, inferior-izquierda.
    El marcador esta en el plano Z = 0.
    """
    h = marker_length / 2.0
    return np.array(
        [[-h,  h, 0.0],
         [ h,  h, 0.0],
         [ h, -h, 0.0],
         [-h, -h, 0.0]],
        dtype=np.float32,
    )


def estimate_pose(
    corners: np.ndarray,
    marker_length: float,
    calib: Calibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Resuelve el PnP para un marcador. Devuelve (rvec, tvec)."""
    obj = marker_object_points(marker_length)
    img = corners.reshape(4, 2).astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(
        obj,
        img,
        calib.camera_matrix,
        calib.dist_coeffs,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,  # optimo para marcadores planos cuadrados
    )
    if not ok:
        raise RuntimeError("solvePnP no convergio")
    return rvec.reshape(3), tvec.reshape(3)


def rotation_to_euler_deg(R: np.ndarray) -> tuple[float, float, float]:
    """Convierte R (3x3) a angulos de Euler yaw, pitch, roll en grados (ZYX)."""
    sy = float(np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2))
    singular = sy < 1e-6
    if not singular:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return (float(np.degrees(yaw)), float(np.degrees(pitch)), float(np.degrees(roll)))
