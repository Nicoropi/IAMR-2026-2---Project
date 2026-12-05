"""Dibujo de la visualizacion: ejes XYZ y objeto virtual (cubo) sobre el marcador."""

from __future__ import annotations

import cv2
import numpy as np

from .calib_io import Calibration
from .pose import MarkerPose


def draw_axes(frame: np.ndarray, pose: MarkerPose, calib: Calibration,
              axis_length: float) -> None:
    """Dibuja los ejes X (rojo), Y (verde), Z (azul) sobre el marcador."""
    cv2.drawFrameAxes(
        frame,
        calib.camera_matrix,
        calib.dist_coeffs,
        pose.rvec,
        pose.tvec,
        axis_length,
        thickness=2,
    )


def draw_cube(frame: np.ndarray, pose: MarkerPose, calib: Calibration,
              marker_length: float) -> None:
    """Superpone un cubo virtual apoyado sobre el marcador."""
    h = marker_length / 2.0
    # 4 esquinas de la base (Z = 0) y 4 del techo (Z = -marker_length,
    # hacia la camara porque el eje Z sale del plano del marcador).
    cube = np.array(
        [[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0],
         [-h, -h, -marker_length], [h, -h, -marker_length],
         [h, h, -marker_length], [-h, h, -marker_length]],
        dtype=np.float32,
    )
    pts, _ = cv2.projectPoints(
        cube, pose.rvec, pose.tvec, calib.camera_matrix, calib.dist_coeffs
    )
    pts = pts.reshape(-1, 2).astype(int)

    base = pts[:4]
    top = pts[4:]
    cv2.drawContours(frame, [base], -1, (0, 255, 0), 2)       # base verde
    for i in range(4):
        cv2.line(frame, tuple(base[i]), tuple(top[i]), (255, 0, 0), 2)  # pilares
    cv2.drawContours(frame, [top], -1, (0, 0, 255), 2)        # techo rojo


def draw_hud(frame: np.ndarray, pose: MarkerPose, dxy: tuple[float, float]) -> None:
    """Muestra texto con posicion 2D, desplazamiento, traslacion y Euler."""
    yaw, pitch, roll = pose.euler_deg
    u, v = pose.center
    dx, dy = dxy
    tx, ty, tz = pose.tvec
    lines = [
        f"ID {pose.marker_id}",
        f"centro (u,v): ({u:.0f}, {v:.0f})",
        f"desplaz (dx,dy): ({dx:+.0f}, {dy:+.0f})",
        f"t (x,y,z): ({tx:+.3f}, {ty:+.3f}, {tz:+.3f})",
        f"dist: {pose.distance:.3f}",
        f"yaw/pitch/roll: {yaw:+.1f} {pitch:+.1f} {roll:+.1f}",
    ]
    x0 = int(pose.corners[:, 0].min())
    y0 = int(pose.corners[:, 1].min()) - 10
    for i, line in enumerate(lines):
        y = y0 - (len(lines) - 1 - i) * 18
        cv2.putText(frame, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


def draw_frame_center(frame: np.ndarray) -> tuple[int, int]:
    """Dibuja una cruz en el centro del frame. Devuelve (cx, cy)."""
    h, w = frame.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(frame, (cx, cy), (200, 200, 200), cv2.MARKER_CROSS, 16, 1)
    return cx, cy
