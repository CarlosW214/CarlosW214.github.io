"""
build_reference.py - build the Hu-moment reference table from template images.

What it does
    For every image in the templates folder (one white shape on black, named
    <class>_<n>.png, e.g. cruz_2.png, Triangulo_3.png) it isolates the largest
    object, computes its 7 log-scaled Hu moments and writes one row per image
    to a CSV: clase, archivo, hu1..hu7. The classifiers average the rows of
    each class to get one reference vector per shape.

    This replaces the manual step of the original workflow, where prueba 2.py
    printed the Hu vector of one image at a time and the values were pasted
    into hu_m.csv.

How to run
    python build_reference.py                      # templates/ -> hu_reference.csv
    python build_reference.py --templates DIR --out FILE.csv

Inputs
    templates/*.png : 480x640 silhouettes captured with the conveyor camera
                      (24 images, 5 classes; see README.md).
"""
import argparse
import csv
import glob
import os
import re

import cv2
import numpy as np

from hu_features import binarizar, objeto_mas_grande, momentos_hu


def clase_desde_nombre(ruta):
    """'Triangulo_3.png' -> 'triangulo', 'cruz_1.png' -> 'cruz'."""
    nombre = os.path.splitext(os.path.basename(ruta))[0]
    return re.sub(r'[_\s]*\d+$', '', nombre).lower()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--templates', default=os.path.join(os.path.dirname(__file__), 'templates'))
    ap.add_argument('--out', default=os.path.join(os.path.dirname(__file__), 'hu_reference.csv'))
    ap.add_argument('--T', type=int, default=180, help='binarization threshold (default 180)')
    a = ap.parse_args()

    rutas = sorted(glob.glob(os.path.join(a.templates, '*.png')) + glob.glob(os.path.join(a.templates, '*.jpg')))
    if not rutas:
        raise SystemExit(f'No images found in {a.templates}')

    filas = []
    for ruta in rutas:
        imagen = cv2.imread(ruta)
        bin_image = binarizar(imagen, a.T, iteraciones_erosion=0)   # templates are already clean
        Objeto_aislado = objeto_mas_grande(bin_image)
        if Objeto_aislado is None:
            print(f'  skipped (no object): {ruta}')
            continue
        Hu, _ = momentos_hu(Objeto_aislado)
        filas.append([clase_desde_nombre(ruta), os.path.basename(ruta)] + [f'{h:.6f}' for h in Hu])
        print(f'{os.path.basename(ruta):18s} ' + ' '.join(f'{h:7.3f}' for h in Hu))

    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['clase', 'archivo'] + [f'hu{i}' for i in range(1, 8)])
        w.writerows(filas)

    clases = sorted(set(r[0] for r in filas))
    print(f'\n{len(filas)} templates, {len(clases)} classes -> {a.out}')
    for c in clases:
        H = np.array([[float(v) for v in r[2:]] for r in filas if r[0] == c])
        print(f'  {c:10s} n={len(H)}  mean = ' + ' '.join(f'{v:6.2f}' for v in H.mean(axis=0)))


if __name__ == '__main__':
    main()
