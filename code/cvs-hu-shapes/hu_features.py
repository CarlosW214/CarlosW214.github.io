"""
hu_features.py - shared image-processing steps for the Hu-moment shape recognizer.

What it does
    Binarizes a grayscale frame, separates the objects with connected-component
    labelling, and computes the 7 Hu invariant moments of an object from its raw
    spatial moments m_pq -> central moments u_pq -> normalized moments eta_pq,
    written out by hand (no cv2.moments). The 7 values are compressed with
    |log|H|| so they have similar ranges before comparing them with a Euclidean
    distance.

Used by
    build_reference.py, classify_photo.py and conveyor_sorter.py.

Origin
    The moment formulas are the ones from the course scripts (prueba 2.py,
    P2V1Arduino.py, exame1.py), collected in one place and corrected:
      * u_12 used m_01 instead of m_10 in its last term,
      * Hu[3] used eta30 instead of eta03,
      * Hu[6] used eta30 instead of eta03 and (3*eta30+eta12)**2 instead of
        3*(eta30+eta12)**2,
      * the centroid was truncated with int(), which spoils the 3rd-order
        central moments; it is now kept as a float (as in exame1.py).
    The result matches cv2.HuMoments to floating-point precision (checked with
    `python hu_features.py --selftest`).
"""
import math
import sys
from collections import Counter

import cv2
import numpy as np
from skimage.measure import label

p_0 = 0; q_0 = 0; p_1 = 1; q_1 = 1; p_2 = 2; q_2 = 2; p_3 = 3; q_3 = 3


def binarizar(imagen, T=180, iteraciones_erosion=2):
    """BGR image -> binary image (0/255) of the bright objects, eroded with a 3x3 mask."""
    BW_image = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    _, bin_image = cv2.threshold(BW_image, T, 255, cv2.THRESH_BINARY)
    mascara = np.ones((3, 3), np.uint8)
    if iteraciones_erosion > 0:
        bin_image = cv2.erode(bin_image, mascara, iterations=iteraciones_erosion)
    return bin_image


def objeto_mas_grande(bin_image):
    """Keep only the largest connected object (4-connectivity). Returns a 0/255 image or None."""
    label_img = label(bin_image, connectivity=1)
    if label_img.max() == 0:
        return None
    # Same idea as the original Counter over all labels, done with NumPy
    elementos = label_img[label_img != 0]
    n, _ = Counter(elementos.tolist()).most_common(1)[0]
    return np.where(label_img == n, 255, 0).astype(np.uint8)


def separar_objetos(bin_image, area_minima=0):
    """Return a list of (cropped boolean mask, min_f, max_f, min_c, max_c), one per object."""
    label_img = label(bin_image, connectivity=1)
    objetos = []
    for i in range(1, label_img.max() + 1):
        objeto = (label_img == i)
        f, c = np.nonzero(objeto)
        if len(f) <= area_minima:
            continue
        min_f, max_f = f.min(), f.max() + 1
        min_c, max_c = c.min(), c.max() + 1
        objetos.append((objeto[min_f:max_f, min_c:max_c], min_f, max_f, min_c, max_c))
    return objetos


def momentos_hu(objeto):
    """7 Hu moments (log-scaled) of a binary object (bool or 0/255 array).

    Returns (Hu, (X_barra, Y_barra)) with the centroid in the object's own
    pixel coordinates (1-based, like the original meshgrid).
    """
    objeto = (np.asarray(objeto) > 0).astype(np.float64)   # 0/1 image
    fil, col = objeto.shape
    [xp, yp] = np.meshgrid(np.arange(1, col + 1, dtype=np.float64),
                           np.arange(1, fil + 1, dtype=np.float64))

    # Raw (spatial) moments m_pq = sum x^p y^q I(x, y)
    m_00 = np.sum((xp**p_0) * (yp**q_0) * objeto)
    m_01 = np.sum((xp**p_0) * (yp**q_1) * objeto)
    m_10 = np.sum((xp**p_1) * (yp**q_0) * objeto)
    m_11 = np.sum((xp**p_1) * (yp**q_1) * objeto)
    m_20 = np.sum((xp**p_2) * (yp**q_0) * objeto)
    m_02 = np.sum((xp**p_0) * (yp**q_2) * objeto)
    m_12 = np.sum((xp**p_1) * (yp**q_2) * objeto)
    m_21 = np.sum((xp**p_2) * (yp**q_1) * objeto)
    m_30 = np.sum((xp**p_3) * (yp**q_0) * objeto)
    m_03 = np.sum((xp**p_0) * (yp**q_3) * objeto)

    if m_00 == 0:
        return None, None

    # Centroid (kept as float)
    X_barra = m_10 / m_00
    Y_barra = m_01 / m_00

    # Central moments (translation invariant)
    u_11 = m_11 - Y_barra * m_10
    u_20 = m_20 - (m_10**2) / m_00
    u_02 = m_02 - (m_01**2) / m_00
    u_30 = m_30 - 3 * X_barra * m_20 + 2 * (X_barra**2) * m_10
    u_03 = m_03 - 3 * Y_barra * m_02 + 2 * (Y_barra**2) * m_01
    u_12 = m_12 - 2 * Y_barra * m_11 - X_barra * m_02 + 2 * (Y_barra**2) * m_10
    u_21 = m_21 - 2 * X_barra * m_11 - Y_barra * m_20 + 2 * (X_barra**2) * m_01

    # Normalized central moments (scale invariant): eta_pq = u_pq / m_00^(1+(p+q)/2)
    eta20 = u_20 / m_00**2
    eta02 = u_02 / m_00**2
    eta11 = u_11 / m_00**2
    eta30 = u_30 / m_00**2.5
    eta03 = u_03 / m_00**2.5
    eta21 = u_21 / m_00**2.5
    eta12 = u_12 / m_00**2.5

    # The 7 Hu invariants (rotation invariant)
    Hu = np.zeros(7)
    Hu[0] = eta20 + eta02
    Hu[1] = (eta20 - eta02)**2 + 4 * (eta11**2)
    Hu[2] = (eta30 - 3 * eta12)**2 + (3 * eta21 - eta03)**2
    Hu[3] = (eta30 + eta12)**2 + (eta21 + eta03)**2
    Hu[4] = ((eta30 - 3 * eta12) * (eta30 + eta12) *
             ((eta30 + eta12)**2 - 3 * (eta21 + eta03)**2) +
             (3 * eta21 - eta03) * (eta21 + eta03) *
             (3 * (eta30 + eta12)**2 - (eta21 + eta03)**2))
    Hu[5] = ((eta20 - eta02) * ((eta30 + eta12)**2 - (eta21 + eta03)**2) +
             4 * eta11 * (eta30 + eta12) * (eta21 + eta03))
    Hu[6] = ((3 * eta21 - eta03) * (eta30 + eta12) *
             ((eta30 + eta12)**2 - 3 * (eta21 + eta03)**2) -
             (eta30 - 3 * eta12) * (eta21 + eta03) *
             (3 * (eta30 + eta12)**2 - (eta21 + eta03)**2))

    # Log scale: |log|H||  (a value of exactly 0 is left at 0)
    for j in range(7):
        if Hu[j] != 0:
            Hu[j] = abs(math.log(abs(Hu[j])))
    return Hu, (X_barra, Y_barra)


def cargar_referencia(ruta_csv):
    """Read the reference CSV written by build_reference.py.

    Returns (etiquetas, promedios): one mean Hu vector per class, like
    np.mean(..., axis=0) per class in P2V1Arduino.py.
    """
    filas = np.genfromtxt(ruta_csv, delimiter=',', dtype=None, encoding='utf-8', names=True)
    clases = [str(c) for c in filas['clase']]
    H = np.column_stack([filas[f'hu{i}'] for i in range(1, 8)]).astype(float)
    etiquetas = sorted(set(clases), key=clases.index)
    promedios = np.vstack([H[[c == e for c in clases]].mean(axis=0) for e in etiquetas])
    return etiquetas, promedios


def _selftest():
    """Compare momentos_hu() with cv2.HuMoments on random rotated/scaled shapes."""
    rng = np.random.default_rng(0)
    peor = 0.0
    for k in range(50):
        img = np.zeros((300, 300), np.uint8)
        pts = (rng.random((rng.integers(3, 9), 2)) * 200 + 50).astype(np.int32)
        cv2.fillPoly(img, [cv2.convexHull(pts)], 255)
        cv2.circle(img, tuple(int(v) for v in rng.integers(80, 220, 2)), int(rng.integers(10, 40)), 255, -1)
        mio, _ = momentos_hu(img)
        ref = cv2.HuMoments(cv2.moments(img, binaryImage=True)).ravel()
        ref = np.array([abs(math.log(abs(h))) if h != 0 else 0 for h in ref])
        peor = max(peor, np.max(np.abs(mio - ref) / np.maximum(1, np.abs(ref))))
    print(f"max relative difference vs cv2.HuMoments over 50 shapes: {peor:.2e}")
    return peor


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(0 if _selftest() < 1e-6 else 1)
    print(__doc__)
