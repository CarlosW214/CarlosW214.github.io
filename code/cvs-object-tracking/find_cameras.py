"""
find_cameras.py - list the camera indices OpenCV can open (to pick --camera for track_object.py).

How to run
    python find_cameras.py            # tries indices 0..9
    python find_cameras.py --max 4

Origin: camaras.py (March 2025), unchanged apart from the argument.
"""
import argparse

import cv2


def encontrar_camaras(maximo=10):
    disponibles = []
    for index in range(maximo):          # try up to `maximo` devices
        captura = cv2.VideoCapture(index)
        if captura.isOpened():
            disponibles.append(index)
            captura.release()
    return disponibles


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='List the camera indices OpenCV can open.')
    ap.add_argument('--max', type=int, default=10)
    print("Available cameras:", encontrar_camaras(ap.parse_args().max))
