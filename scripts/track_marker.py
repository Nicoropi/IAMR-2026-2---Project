"""Interaccion con objeto marcado: deteccion, pose 3D y visualizacion.

Pipeline:
  1. Carga la calibracion de camara (K y distorsion).
  2. Detecta el marcador ArUco en cada frame -> 4 esquinas + ID.
  3. Estima la pose 3D con solvePnP -> rotacion R y traslacion t.
  4. Dibuja los ejes XYZ y un cubo virtual sobre el marcador, e imprime
     la posicion 2D, el desplazamiento respecto al centro del frame,
     la traslacion y los angulos de Euler.

Uso tipico:
    uv run python scripts/track_marker.py --calib calibration/camera.json --length 0.08

--length es el lado real del marcador en metros (midelo en la tablet).
Si no pasas --calib, usa una calibracion aproximada (la escala de t sera
imprecisa, pero la deteccion y los ejes funcionan).

Teclas: q sale, s guarda el frame actual en captures/.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from marker_pose.calib_io import default_calibration, load_calibration
from marker_pose.detector import detect, make_detector
from marker_pose.draw import draw_axes, draw_cube, draw_frame_center, draw_hud
from marker_pose.pose import MarkerPose, estimate_pose


def open_source(camera: int, video: str | None) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video if video else camera)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video.")
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description="Seguimiento y pose de marcador ArUco.")
    ap.add_argument("--calib", type=str, default=None,
                    help="JSON de calibracion. Si falta, usa una aproximada.")
    ap.add_argument("--length", type=float, default=0.08,
                    help="Lado real del marcador en metros.")
    ap.add_argument("--camera", type=int, default=0, help="Indice de la webcam.")
    ap.add_argument("--video", type=str, default=None,
                    help="Archivo de video en vez de la webcam.")
    ap.add_argument("--no-cube", action="store_true",
                    help="No dibujar el cubo virtual (solo ejes).")
    args = ap.parse_args()

    cap = open_source(args.camera, args.video)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("No se pudo leer el primer frame.")
    h, w = frame.shape[:2]

    if args.calib:
        calib = load_calibration(args.calib)
        print(f"Calibracion cargada: {args.calib} (RMS {calib.rms:.3f} px)")
    else:
        calib = default_calibration((w, h))
        print("AVISO: usando calibracion aproximada. La escala de t sera imprecisa.")

    detector = make_detector()
    axis_len = args.length * 0.75
    captures_dir = Path("captures")
    captures_dir.mkdir(exist_ok=True)

    prev_t = time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids = detect(detector, gray)

        cx, cy = draw_frame_center(frame)

        if ids is not None and len(ids) > 0:
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            for c, mid in zip(corners, ids.ravel()):
                c4 = c.reshape(4, 2)
                rvec, tvec = estimate_pose(c4, args.length, calib)
                R, _ = cv2.Rodrigues(rvec)
                center = (float(c4[:, 0].mean()), float(c4[:, 1].mean()))
                pose = MarkerPose(
                    marker_id=int(mid), corners=c4, center=center,
                    rvec=rvec, tvec=tvec, R=R,
                )
                dxy = (center[0] - cx, center[1] - cy)

                draw_axes(frame, pose, calib, axis_len)
                if not args.no_cube:
                    draw_cube(frame, pose, calib, args.length)
                draw_hud(frame, pose, dxy)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_t, 1e-6))
        prev_t = now
        cv2.putText(frame, f"{fps:4.1f} FPS", (w - 110, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("objeto marcado (q sale, s guarda)", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            name = captures_dir / f"capture_{int(now)}.png"
            cv2.imwrite(str(name), frame)
            print(f"Guardado {name}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
