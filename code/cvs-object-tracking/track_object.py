"""
track_object.py - follow a bright object with a webcam and send its centroid to an ESP32 (pan-tilt).

What it does
    For every frame:
      1. grayscale + Gaussian blur (19x19, sigma 31),
      2. fixed threshold T (bright object = white),
      3. opening with a 27x27 circular mask (3 erosions, then 3 dilations)
         to remove small bright spots and smooth the outline,
      4. connected-component labelling (8-connectivity) to count the objects,
      5. centroid from the raw image moments: X = m10/m00, Y = m01/m00,
      6. Sobel gradient magnitude of the mask = outline of the object.
    If exactly one object is found, its centroid is drawn (red square) with the
    outline (green) and sent over the serial port as "(x,y)\n" (pixels).
    With more than one object nothing is sent, so the camera does not jump
    between targets.

How to run
    python track_object.py --camera 0                     # webcam, no serial port (dry run)
    python track_object.py --camera 2 --port COM3         # original setup: USB camera 2, ESP32 on COM3
    python track_object.py --source ball.avi --no-gui --log centroids.csv
    python track_object.py --source photo.jpg --save out/
    Press 's' in a window to stop.

Inputs
    --camera N or --source PATH (video file, image, folder or glob of images)
    --port, --baud 9600, --format paren|plain ("(x,y)" for the ESP32 sketch, "x,y" as in Pf1.py)
    --T 160 threshold (Pf1.py used 180; lower it for dim scenes)

Notes
    Based on P_fv1.py (May 2025), the last version that sent the centroid correctly.
    The ESP32 sketch that moves the servos was not in the project folder; the
    protocol here is the one P_fv1.py and the servo test script (servo_keyboard.py) use.
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np
from skimage.measure import label


class Fuente:
    """Camera index, video file, single image or folder/glob of images, read like cv2.VideoCapture."""

    def __init__(self, camera=None, source=None):
        self.imagenes = None
        if source is not None:
            if os.path.isdir(source):
                source = os.path.join(source, '*')
            rutas = sorted(r for r in glob.glob(source) if r.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')))
            if rutas:
                self.imagenes, self.i = rutas, 0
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
            self.i += 1
            return img is not None, img
        return self.cap.read()

    def release(self):
        if self.imagenes is None:
            self.cap.release()


def abrir_serial(puerto, baudrate):
    """Open the ESP32 port, or return None for a dry run (messages are only printed)."""
    if not puerto:
        print('No --port given: dry run, coordinates are only printed.')
        return None
    import serial
    try:
        esp32 = serial.Serial(puerto, baudrate, timeout=1)
        time.sleep(2)  # wait for the ESP32 to reboot after the port opens
        print("Connected to the ESP32.")
        return esp32
    except serial.SerialException as e:
        print(f"Could not open the serial port: {e}")
        sys.exit(1)


def enviar_coordenada(esp32, x, y, formato='paren'):
    coordenada = f"({x},{y})\n" if formato == 'paren' else f"{x},{y}\n"
    if esp32:
        esp32.write(coordenada.encode('utf-8'))
    print(f"Sent: {coordenada.strip()}")


def mascara_circular(size=27):
    radius = size // 2
    y, x = np.ogrid[:size, :size]
    distancia = (x - radius)**2 + (y - radius)**2
    return (distancia <= radius**2).astype(np.uint8)


def procesar(imagen, T, mascara, sigma=31):
    """One frame -> (mask after opening, number of objects, centroid or None, Sobel outline)."""
    BW_image = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    img_GaussBlur = cv2.GaussianBlur(BW_image, (19, 19), sigma)
    _, bin_image = cv2.threshold(img_GaussBlur, T, 255, cv2.THRESH_BINARY)
    imagen_ero = cv2.erode(bin_image, mascara, iterations=3)
    bin_image_2 = cv2.dilate(imagen_ero, mascara, iterations=3)

    N_objetos = label(bin_image_2, connectivity=2).max()

    # Raw moments of the mask (0/1): m_pq = sum x^p y^q I(x,y), pixel coordinates start at 1
    fil, col = bin_image_2.shape
    [xp, yp] = np.meshgrid(np.arange(1, col + 1), np.arange(1, fil + 1))
    I = bin_image_2 / 255
    m_00 = np.sum(I)
    m_10 = np.sum(xp * I)
    m_01 = np.sum(yp * I)
    centro = (int(m_10 / m_00), int(m_01 / m_00)) if m_00 != 0 else None

    sobel_x = cv2.Sobel(bin_image_2, cv2.CV_64F, 1, 0, ksize=5)
    sobel_y = cv2.Sobel(bin_image_2, cv2.CV_64F, 0, 1, ksize=5)
    norma = cv2.convertScaleAbs(cv2.magnitude(sobel_x, sobel_y))
    return bin_image, bin_image_2, N_objetos, centro, norma


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--camera', type=int, default=0, help='camera index (original setup used 2)')
    ap.add_argument('--source', help='video file, image, folder or glob instead of a camera')
    ap.add_argument('--port', help='serial port of the ESP32, e.g. COM3 or /dev/ttyUSB0')
    ap.add_argument('--baud', type=int, default=9600)
    ap.add_argument('--format', choices=['paren', 'plain'], default='paren')
    ap.add_argument('--T', type=int, default=160, help='threshold (default 160)')
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--save', help='folder for the annotated frames')
    ap.add_argument('--log', help='CSV file with frame, objects, x, y')
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()

    esp32 = abrir_serial(a.port, a.baud)
    mascara = mascara_circular(27)
    p = 0.01  # half size of the centroid marker, as a fraction of the frame height

    captura = Fuente(a.camera, a.source)
    if not captura.isOpened():
        print("Camera error.")
        sys.exit(1)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    registro = []

    n = 0
    while True:
        ret, imagen = captura.read()
        if not ret:
            print("No more frames.")
            break
        fil, col = imagen.shape[:2]
        bin_image, bin_image_2, N_objetos, centro, norma = procesar(imagen, a.T, mascara)
        print("Number of objects:", N_objetos)

        imagen_centro = imagen.copy()   # OpenCV images are BGR
        if N_objetos > 1:
            print("More than one object detected: nothing sent")
        elif centro is not None:
            centroX, centroY = centro
            print("X:", centroX, " Y:", centroY)
            y1, y2 = max(int(centroY - p * fil), 0), int(centroY + p * fil)
            x1, x2 = max(int(centroX - p * fil), 0), int(centroX + p * fil)
            imagen_centro[y1:y2, x1:x2] = [0, 0, 255]            # red marker
            enviar_coordenada(esp32, centroX, centroY, a.format)
        else:
            print("No object detected")

        ys, xs = np.where(norma != 0)
        validez = (ys >= 1) & (ys < fil - 1) & (xs >= 1) & (xs < col - 1)
        imagen_centro[ys[validez], xs[validez]] = [12, 190, 34]   # green outline

        registro.append([n, N_objetos] + (list(centro) if (centro and N_objetos == 1) else ['', '']))
        if a.save:
            cv2.imwrite(os.path.join(a.save, f'frame_{n:04d}.png'), imagen_centro)
        if not a.no_gui:
            cv2.imshow("Binary image", bin_image)
            cv2.imshow("Binary image after opening", bin_image_2)
            cv2.imshow("Edges", norma)
            cv2.imshow("Centroid", imagen_centro)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                break
        n += 1
        if a.max_frames and n >= a.max_frames:
            break

    if a.log:
        with open(a.log, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 'objects', 'x', 'y'])
            w.writerows(registro)
    captura.release()
    if esp32:
        esp32.close()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
