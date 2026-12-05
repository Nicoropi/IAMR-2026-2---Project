"""Deteccion de marcadores ArUco (OpenCV 5.x).

El detector encuentra las 4 esquinas de cada marcador en la imagen y lee su ID.
Esas esquinas son los "puntos de referencia" que luego alimentan la pose 3D.
"""

from __future__ import annotations

import cv2
import numpy as np

# Diccionario por defecto: marcadores 4x4 (16 bits), hasta 50 ids distintos.
DEFAULT_DICT = cv2.aruco.DICT_4X4_50


def make_detector(dict_name: int = DEFAULT_DICT) -> cv2.aruco.ArucoDetector:
    """Crea un detector ArUco con parametros por defecto."""
    dictionary = cv2.aruco.getPredefinedDictionary(dict_name)
    params = cv2.aruco.DetectorParameters()
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect(detector: cv2.aruco.ArucoDetector, gray: np.ndarray):
    """Detecta marcadores. Devuelve (corners, ids) tal como los da OpenCV.

    corners: lista de arrays (1, 4, 2); ids: array (N, 1) o None.
    """
    corners, ids, _ = detector.detectMarkers(gray)
    return corners, ids


def generate_marker(dict_name: int, marker_id: int, size_px: int) -> np.ndarray:
    """Genera la imagen de un marcador para imprimir o mostrar en pantalla."""
    dictionary = cv2.aruco.getPredefinedDictionary(dict_name)
    return cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
