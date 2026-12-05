"""Prueba de humo sin camara: generar marcador -> detectar -> estimar pose.

Renderiza un marcador conocido en una imagen sintetica, lo detecta y comprueba
que solvePnP devuelve una traslacion con la profundidad positiva y angulos de
Euler cercanos a cero (marcador frontal). No necesita hardware.
"""

from __future__ import annotations

import cv2
import numpy as np

from marker_pose.calib_io import default_calibration
from marker_pose.detector import DEFAULT_DICT, detect, generate_marker, make_detector
from marker_pose.pose import estimate_pose, rotation_to_euler_deg


def _synthetic_scene(size=600, marker_px=240):
    """Imagen blanca con un marcador centrado."""
    img = np.full((size, size), 255, np.uint8)
    marker = generate_marker(DEFAULT_DICT, 0, marker_px)
    off = (size - marker_px) // 2
    img[off:off + marker_px, off:off + marker_px] = marker
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_detect_and_pose():
    scene = _synthetic_scene()
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)

    detector = make_detector()
    corners, ids = detect(detector, gray)

    assert ids is not None and len(ids) == 1
    assert int(ids.ravel()[0]) == 0

    h, w = gray.shape
    calib = default_calibration((w, h))
    rvec, tvec = estimate_pose(corners[0].reshape(4, 2), 0.08, calib)

    # El marcador esta frente a la camara: profundidad positiva.
    assert tvec[2] > 0

    # Marcador frontal y centrado: angulos de Euler pequenos.
    R, _ = cv2.Rodrigues(rvec)
    yaw, pitch, roll = rotation_to_euler_deg(R)
    assert abs(yaw) < 10 and abs(pitch) < 10


def test_euler_identity():
    yaw, pitch, roll = rotation_to_euler_deg(np.eye(3))
    assert abs(yaw) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6
