"""Calibracion de camara con un tablero de ajedrez.

Estima la matriz intrinseca K y los coeficientes de distorsion a partir de
varias vistas de un tablero. Internamente resuelve, para cada vista, la
correspondencia entre las esquinas 3D conocidas del tablero y sus posiciones
2D detectadas, y ajusta K y la distorsion minimizando el error de reproyeccion.

Modo en vivo (webcam): pulsa ESPACIO para capturar una vista cuando el tablero
se vea bien, y 'c' para calibrar con lo capturado. Se recomiendan 15-20 vistas
desde angulos y distancias variados.

Modo imagenes: pasa una carpeta con fotos del tablero ya tomadas.

Uso en vivo:
    uv run python scripts/calibrate_camera.py --cols 9 --rows 6 --square 0.025

Uso con imagenes:
    uv run python scripts/calibrate_camera.py --images calibration/imgs --cols 9 --rows 6 --square 0.025

--cols y --rows son el numero de ESQUINAS INTERNAS (no de casillas).
Un tablero impreso de 10x7 casillas tiene 9x6 esquinas internas.
--square es el lado de una casilla en metros (midelo con regla).
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import cv2
import numpy as np

from marker_pose.calib_io import Calibration, save_calibration


def build_object_points(cols: int, rows: int, square: float) -> np.ndarray:
    """Coordenadas 3D de las esquinas del tablero (Z = 0), en metros."""
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square
    return objp


def find_corners(gray: np.ndarray, cols: int, rows: int):
    """Busca las esquinas del tablero y las refina a precision sub-pixel."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if found:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return found, corners


def calibrate(obj_points, img_points, image_size) -> Calibration:
    rms, K, dist, _, _ = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )
    return Calibration(
        camera_matrix=K,
        dist_coeffs=dist.reshape(1, -1),
        image_size=image_size,
        rms=float(rms),
    )


def run_from_images(args) -> None:
    objp = build_object_points(args.cols, args.rows, args.square)
    obj_points, img_points = [], []
    image_size = None
    paths = sorted(glob.glob(str(Path(args.images) / "*")))
    used = 0
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = find_corners(gray, args.cols, args.rows)
        if found:
            obj_points.append(objp)
            img_points.append(corners)
            used += 1
            print(f"OK  {p}")
        else:
            print(f"--  {p} (sin tablero)")

    if used < 5:
        raise SystemExit(f"Solo {used} vistas validas; se necesitan al menos 5.")
    calib = calibrate(obj_points, img_points, image_size)
    save_calibration(args.out, calib)
    print(f"\nCalibracion con {used} vistas. RMS = {calib.rms:.4f} px")
    print(f"Guardada en {args.out}")


def run_live(args) -> None:
    objp = build_object_points(args.cols, args.rows, args.square)
    obj_points, img_points = [], []
    image_size = None

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la camara {args.camera}")

    print("ESPACIO: capturar vista | c: calibrar | q: salir")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        image_size = (gray.shape[1], gray.shape[0])
        found, corners = find_corners(gray, args.cols, args.rows)

        view = frame.copy()
        if found:
            cv2.drawChessboardCorners(view, (args.cols, args.rows), corners, found)
        cv2.putText(view, f"vistas: {len(img_points)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("calibracion (ESPACIO captura, c calibra, q sale)", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and found:
            obj_points.append(objp)
            img_points.append(corners)
            print(f"Vista capturada ({len(img_points)})")
        if key == ord("c"):
            if len(img_points) < 5:
                print("Captura al menos 5 vistas antes de calibrar.")
                continue
            calib = calibrate(obj_points, img_points, image_size)
            save_calibration(args.out, calib)
            print(f"\nCalibracion con {len(img_points)} vistas. "
                  f"RMS = {calib.rms:.4f} px")
            print(f"Guardada en {args.out}")
            break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibracion de camara con tablero.")
    ap.add_argument("--cols", type=int, default=9,
                    help="Esquinas internas por fila (horizontal).")
    ap.add_argument("--rows", type=int, default=6,
                    help="Esquinas internas por columna (vertical).")
    ap.add_argument("--square", type=float, default=0.025,
                    help="Lado de una casilla en metros.")
    ap.add_argument("--camera", type=int, default=0, help="Indice de la webcam.")
    ap.add_argument("--images", type=str, default=None,
                    help="Carpeta con fotos del tablero (modo offline).")
    ap.add_argument("--out", type=str, default="calibration/camera.json",
                    help="Ruta del JSON de salida.")
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    if args.images:
        run_from_images(args)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
