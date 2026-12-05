# Interacción con objeto marcado (IAMR 2026-2)

Detección de un marcador visual (ArUco) en video y estimación de su **pose 3D**
respecto a la cámara: matriz de rotación `R`, vector de traslación `t`, posición
2D, desplazamiento respecto al centro del frame y ángulos de Euler. Sobre el
marcador se dibujan los ejes XYZ y un cubo virtual.

Corresponde al proyecto 4 del enunciado (`EjemplosProyectos.pdf`).

## Fundamento matemático

Modelo de cámara pinhole. Un punto 3D del mundo `X` se proyecta en la imagen como:

```
s · [u, v, 1]ᵀ = K · [R | t] · [X, Y, Z, 1]ᵀ
```

- `K` (matriz intrínseca): se obtiene en la **calibración** con el tablero de ajedrez.
- `[R | t]` (pose extrínseca): se obtiene resolviendo el problema **PnP**
  (Perspective-n-Point) con `cv2.solvePnP`, usando las 4 esquinas conocidas del
  marcador (geometría del cuadrado) y sus posiciones detectadas en la imagen.
- De `R` se derivan los ángulos de Euler (yaw, pitch, roll).

Pipeline del proyecto:

```
calibrar cámara (K, distorsión)
      └─► detectar esquinas del marcador (detector ArUco)
            └─► reconocer ID y resolver PnP (R, t)
                  └─► dibujar ejes XYZ + cubo virtual, reportar pose
```

## Requisitos

- [uv](https://docs.astral.sh/uv/) (gestiona Python y las dependencias).
- Una webcam.
- Una hoja impresa con un tablero de ajedrez (para calibrar).
- Una pantalla (tablet) para mostrar el marcador ArUco.

Las dependencias (OpenCV, NumPy) se instalan solas con `uv` a partir de
`pyproject.toml` / `uv.lock`. No hace falta activar el entorno: `uv run` lo hace.

## Uso

### 1. Generar el marcador

```bash
uv run python scripts/generate_marker.py --id 0 --size 800 --out markers/marker0.png
```

Muestra `markers/marker0.png` en la tablet a pantalla completa y **mide el lado
real** del cuadrado negro en metros (ese valor es `--length` más adelante).

### 2. Calibrar la cámara

Imprime un tablero de ajedrez y cuenta sus **esquinas internas** (un tablero de
10×7 casillas tiene 9×6 esquinas internas). Mide el lado de una casilla en metros.

Modo en vivo (recomendado, 15-20 vistas desde ángulos variados):

```bash
uv run python scripts/calibrate_camera.py --cols 9 --rows 6 --square 0.025
```

ESPACIO captura una vista, `c` calibra y guarda `calibration/camera.json`, `q` sale.

### 3. Seguimiento y pose

```bash
uv run python scripts/track_marker.py --calib calibration/camera.json --length 0.08
```

`q` sale, `s` guarda el frame actual en `captures/`.

Sin `--calib` funciona con una calibración aproximada (la detección y los ejes
sirven, pero la escala de `t` será imprecisa).

## Estructura

```
src/marker_pose/      código del paquete
  calib_io.py           leer/guardar calibración, calibración por defecto
  detector.py           detección y generación de marcadores ArUco
  pose.py               solvePnP, R, t y ángulos de Euler
  draw.py               ejes XYZ, cubo virtual y texto (HUD)
scripts/              programas ejecutables
  generate_marker.py    genera el marcador
  calibrate_camera.py   calibra la cámara con el tablero
  track_marker.py       detección + pose + visualización en vivo
calibration/          calibraciones guardadas (JSON)
markers/              marcadores generados (PNG)
captures/             capturas de pantalla
```

## Librerías

OpenCV y NumPy, dentro de las librerías permitidas por el enunciado.
