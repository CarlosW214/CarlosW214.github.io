"""
conveyor_sorter.py - live shape inspection for a conveyor belt (camera -> Hu moments -> Arduino).

What it does
    Every frame from the camera above the belt is binarized (T=200), eroded,
    and the largest object is kept. If its centroid is inside the belt area
    (150 < X < 390, 68 < Y < 450 px in a 640x480 frame) the 7 log-scaled Hu
    moments are compared with the mean reference vector of each class
    (hu_reference.csv). The closest class wins; if every class is farther than
    the rejection distance u, the piece is reported as deformed ("Deforme").
    Each frame the script sends one line to the Arduino:
        1  -> piece accepted / nothing to do
        0  -> deformed piece, remove it from the belt
    It also shows the isolated object, its Sobel edges and the frame with the
    centroid (red) and contour (green).

How to run
    python conveyor_sorter.py --camera 0                      # no Arduino: messages are only printed
    python conveyor_sorter.py --camera 2 --port COM4          # original setup (USB camera 2, Arduino on COM4)
    python conveyor_sorter.py --source templates/ --no-gui    # offline test on still images
    python conveyor_sorter.py --source video.mp4 --save out/  # offline test on a recording
    Press 's' in any window to stop.

Inputs
    --camera N / --source PATH   camera index, or a video file / image / folder of images
    --port COMx --baud 115200    serial port of the Arduino (omit for a dry run)
    --reference hu_reference.csv (build_reference.py), --T 200, --u 6.0

Notes
    Based on P2V1Arduino.py (June 2025). Fixed here: Hu-moment formula typos,
    float centroid, COM port / camera / thresholds as arguments, frame size taken
    from the camera, vectorised object isolation, and support for offline input.
    The Arduino sketch that drives the belt was not in the project folder.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

from hu_features import binarizar, objeto_mas_grande, momentos_hu, cargar_referencia


# ---------------------------------------------------------------- input / output
class Fuente:
    """Camera index, video file, single image or folder/glob of images, read like cv2.VideoCapture."""

    def __init__(self, camera=None, source=None):
        self.imagenes = None
        if source is not None:
            if os.path.isdir(source):
                source = os.path.join(source, '*')
            rutas = sorted(r for r in glob.glob(source) if r.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
            if rutas:
                self.imagenes = rutas
                self.i = 0
                return
            self.cap = cv2.VideoCapture(source)
        else:
            self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW) if os.name == 'nt' else cv2.VideoCapture(camera)

    def isOpened(self):
        return self.imagenes is not None or self.cap.isOpened()

    def read(self):
        if self.imagenes is not None:
            if self.i >= len(self.imagenes):
                return False, None
            img = cv2.imread(self.imagenes[self.i])
            self.nombre = os.path.basename(self.imagenes[self.i])
            self.i += 1
            return img is not None, img
        return self.cap.read()

    def release(self):
        if self.imagenes is None:
            self.cap.release()


def abrir_serial(puerto, baudrate):
    """Open the Arduino port, or return None for a dry run."""
    if not puerto:
        print('No --port given: dry run, the values are only printed.')
        return None
    import serial
    try:
        arduino = serial.Serial(puerto, baudrate, timeout=1)
        time.sleep(2)                      # the Arduino resets when the port opens
        arduino.reset_input_buffer()
        print(f'Connected to Arduino on {puerto}.')
        return arduino
    except Exception as e:
        print(f'Could not open {puerto}: {e}. Continuing as a dry run.')
        return None


def enviar_a_arduino(arduino, x):
    mensaje = f"{x}\n"
    if arduino:
        try:
            arduino.write(mensaje.encode('utf-8'))
        except Exception as e:
            print("Error sending data:", e)
    return mensaje


# ---------------------------------------------------------------- main loop
def main():
    aqui = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', type=int, default=0, help='camera index (original setup used 2)')
    ap.add_argument('--source', help='video file, image, folder or glob instead of a camera')
    ap.add_argument('--port', help='serial port of the Arduino, e.g. COM4 or /dev/ttyACM0')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--reference', default=os.path.join(aqui, 'hu_reference.csv'))
    ap.add_argument('--T', type=int, default=200, help='binarization threshold (default 200)')
    ap.add_argument('--u', type=float, default=6.0,
                    help='rejection distance: farther than this from every class -> deformed (default 6.0)')
    ap.add_argument('--no-gui', action='store_true', help='do not open windows')
    ap.add_argument('--save', help='folder where the annotated frames are written')
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()

    etiquetas, momentos_referencia = cargar_referencia(a.reference)
    print('Classes:', etiquetas)
    arduino = abrir_serial(a.port, a.baud)

    captura = Fuente(a.camera, a.source)
    if not captura.isOpened():
        print("Camera error.")
        sys.exit(1)
    if a.save:
        os.makedirs(a.save, exist_ok=True)

    p = 0.01          # half size of the centroid marker, as a fraction of the frame height
    n_frame = 0
    while True:
        k = 1
        ret, imagen = captura.read()
        if not ret:
            print("No more frames.")
            break
        fil, col = imagen.shape[:2]
        # Belt area of the original 640x480 setup, scaled to the actual frame size
        x_min, x_max = 150 * col / 640, 390 * col / 640
        y_min, y_max = 68 * fil / 480, 450 * fil / 480

        Img_erode = binarizar(imagen, a.T, iteraciones_erosion=2)
        Objeto_aislado = objeto_mas_grande(Img_erode)
        if Objeto_aislado is None:
            Objeto_aislado = np.zeros((fil, col), np.uint8)

        imagen_centro = imagen.copy()
        sobel_x = cv2.Sobel(Objeto_aislado, cv2.CV_64F, 1, 0, ksize=5)
        sobel_y = cv2.Sobel(Objeto_aislado, cv2.CV_64F, 0, 1, ksize=5)
        norma = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))

        nombre_clase = '-'
        Hu, centro = momentos_hu(Objeto_aislado)
        if Hu is not None:
            X_barra, Y_barra = centro
            if y_min < Y_barra < y_max and x_min < X_barra < x_max:
                y1, y2 = max(int(Y_barra - p * fil), 0), int(Y_barra + p * fil)
                x1, x2 = max(int(X_barra - p * fil), 0), int(X_barra + p * fil)
                imagen_centro[y1:y2, x1:x2] = [0, 0, 255]

                ys, xs = np.where(norma != 0)
                validez = (ys >= 1) & (ys < fil - 1) & (xs >= 1) & (xs < col - 1)
                imagen_centro[ys[validez], xs[validez]] = [12, 190, 34]

                distancias = np.linalg.norm(momentos_referencia - Hu, axis=1)
                if np.all(distancias > a.u):
                    print(f"Deformed object (closest distance {distancias.min():.2f}). Remove it from the belt.")
                    nombre_clase = "Deforme"
                    k = 0
                else:
                    nombre_clase = etiquetas[int(np.argmin(distancias))]
                    print(f"Object identified as: {nombre_clase} (distance {distancias.min():.2f})")
            else:
                print("Object out of range.")

        mensaje = enviar_a_arduino(arduino, k)
        cv2.putText(imagen_centro, f'{nombre_clase}  ->  {mensaje.strip()}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2, cv2.LINE_AA)

        if a.save:
            base = getattr(captura, 'nombre', f'frame_{n_frame:04d}.png')
            cv2.imwrite(os.path.join(a.save, os.path.splitext(base)[0] + '_out.png'), imagen_centro)
        if not a.no_gui:
            cv2.imshow("Isolated object (largest)", Objeto_aislado)
            cv2.imshow("Edges", norma)
            cv2.imshow("Centroid", imagen_centro)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break
        n_frame += 1
        if a.max_frames and n_frame >= a.max_frames:
            break

    captura.release()
    if arduino:
        arduino.close()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
