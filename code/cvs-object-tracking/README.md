# Bright-object tracking with a pan-tilt camera

Coursework for **Computer Vision (Visión Artificial)**, UPIITA-IPN, 6th semester (March–July 2025).

A webcam looks for one bright object (a white ball in the tests), finds its centroid with
image moments and sends the pixel coordinates over a serial port to an ESP32 that drives
the two servos of a pan-tilt mount.

## Files

| File | What it is |
|---|---|
| `track_object.py` | Main script: segmentation, centroid, outline, serial output. Based on `P_fv1.py` (May 2025). |
| `find_cameras.py` | Lists the camera indices OpenCV can open (`camaras.py`). |
| `servo_keyboard.py` | Moves the servos with the arrow keys to test the mount (`key.py`). |

## How to run

```bash
pip install opencv-python numpy scikit-image pyserial   # + keyboard for servo_keyboard.py

python find_cameras.py                                 # which --camera index to use
python track_object.py --camera 0                      # webcam only, coordinates are printed (dry run)
python track_object.py --camera 2 --port COM3          # original setup: USB camera 2, ESP32 on COM3, 9600 baud
python track_object.py --source video.mp4 --no-gui --log centroids.csv   # offline, no hardware
python servo_keyboard.py --port COM3                   # manual servo test
```

Useful options of `track_object.py`: `--T` threshold (default 160; `Pf1.py` used 180),
`--format plain` to send `x,y` instead of `(x,y)`, `--save DIR` to write the annotated frames,
`--max-frames N`. Press `s` in a window to stop.

## Pipeline

1. Grayscale, Gaussian blur 19×19 (σ = 31).
2. Fixed threshold `T`: the bright object becomes white.
3. Opening with a 27×27 disk (3 erosions, 3 dilations): removes reflections and small bright spots.
4. Connected components (8-connectivity) to count the objects.
5. Centroid from raw moments: `X = m10/m00`, `Y = m01/m00`.
6. Sobel gradient magnitude of the mask = outline, drawn in green; centroid in red.
7. Exactly one object → `"(x,y)\n"` is written to the serial port. Two or more → nothing is sent.

## Hardware

- USB webcam (index 2 on the original PC), 640×480.
- ESP32 with two hobby servos on a pan-tilt mount, serial at 9600 baud.
- The project folder has STL files for the servo brackets and the camera plate
  (`Base servo 2.stl`, `Soporte Servo 2.stl`, `Camara.stl`, `BAse 3.stl`, `Cuerpo1.stl`).
- **The ESP32 sketch was not in the project folder**, so the receiving side (how pixels are
  turned into servo angles) is not included. `servo_keyboard.py` sends servo angles (0–180)
  in the same `(x,y)` format.

## What was fixed (compared with the course scripts)

| Problem | Fix |
|---|---|
| `Pf1.py` and `V0serial.py` encoded the message with `'uft-8'`: every write raised `LookupError`, was caught, and **nothing was ever sent**. | `track_object.py` starts from `P_fv1.py`, which sends correctly, and encodes with `utf-8`. |
| `Proyecto_v2.py` crashed on the first frame: `(xp*p_0)(yp**q_0)` (missing `**`, NumPy array called as a function). | Not used; the final version computes the moments correctly. |
| COM port, camera index and threshold were hard-coded (`COM3`, camera 2, `T=160/180`). | Command-line arguments; no `--port` = dry run that only prints. |
| Frame size hard-coded as 480×640 for the moment grids: another camera resolution would crash. | Grids are built from the actual frame size. |
| Marker slice with negative indices near the image border (silently drew nothing). | Indices clipped at 0. |
| `exit()` after a camera error; unused imports (`queue`, `threading`, `measure`). | `sys.exit(1)`; imports cleaned. |
| Only a live camera could be used. | `--source` accepts a video, an image or a folder, so the pipeline can be tested without hardware. |

## Verified

- The original scripts were run with the camera, serial port and windows replaced by stubs
  (frames from a file). `P_fv1.py`, `Pv1.py`, `Pv11.py`, `PV0.py`, `solo.py`, `morfologia.py`
  run; `Proyecto_v2.py` crashes; `Pf1.py`/`V0serial.py` run but never send.
- `track_object.py` on a synthetic 60-frame sequence (a photo of the ball shifted along a known
  elliptical path, fully inside the frame): the centroid moved exactly by the applied shift on
  all 60 frames. A frame with two balls sends nothing; an empty frame reports no object.
- Serial output checked with a stub port: `b'(457,250)\n'` at 9600 baud.
- **Not run:** a real camera, the ESP32 and the servos (no hardware available), and
  `find_cameras.py` (it opens the cameras).
