"""
classify_photo.py - recognise every shape in a still photo with Hu moments (practical exam).

What it does
    1. grayscale -> fixed threshold (T=180) -> 2 erosions with a 3x3 mask,
    2. labels the objects (4-connectivity) and crops each one,
    3. computes the 7 log-scaled Hu moments of each crop (hu_features.py),
    4. assigns each object to the class whose reference vector is closest
       (Euclidean distance), like exame1.py,
    5. draws the box and the class name on the photo and saves it.

How to run
    python classify_photo.py samples/1.jpeg
    python classify_photo.py samples/*.jpeg --out results/ --show
    python classify_photo.py PHOTO --reference hu_reference.csv --T 180

Inputs
    A photo of white paper shapes on a dark background (samples/ has the 7 exam
    photos, 1280x960) and hu_reference.csv from build_reference.py.
Output
    <out>/<photo>_labels.jpg with the result, and one line per object on the console.
"""
import argparse
import glob
import os

import cv2
import numpy as np

from hu_features import binarizar, separar_objetos, momentos_hu, cargar_referencia

NOMBRES = {'cruz': 'Cruz', 'cuadrado': 'Cuadrado', 'estrella': 'Estrella',
           'rayo': 'Rayo', 'triangulo': 'Triangulo'}


def clasificar_foto(imagen_color, etiquetas, momentos_referencia, T=180, area_minima=0):
    """Return a list of dicts (box, class, distance, Hu) for each object in the photo."""
    bin_img = binarizar(imagen_color, T, iteraciones_erosion=2)
    resultados = []
    for objeto_bin, min_f, max_f, min_c, max_c in separar_objetos(bin_img, area_minima):
        Hu, _ = momentos_hu(objeto_bin)
        distancias = np.linalg.norm(momentos_referencia - Hu, axis=1)
        k = int(np.argmin(distancias))
        resultados.append({'caja': (min_c, min_f, max_c, max_f), 'clase': etiquetas[k],
                           'distancia': float(distancias[k]), 'Hu': Hu})
    return resultados, bin_img


def dibujar(imagen_color, resultados):
    salida = imagen_color.copy()
    for r in resultados:
        x1, y1, x2, y2 = r['caja']
        cv2.rectangle(salida, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 200, 255), 2)
        texto = NOMBRES.get(r['clase'], r['clase'])
        (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        y_t = max(y1 - 10, th + 6)
        cv2.rectangle(salida, (x1 - 4, y_t - th - 6), (x1 - 4 + tw + 8, y_t + 4), (0, 200, 255), -1)
        cv2.putText(salida, texto, (x1, y_t), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 30, 30), 2, cv2.LINE_AA)
    return salida


def main():
    aqui = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('photos', nargs='+', help='image file(s) or glob(s)')
    ap.add_argument('--reference', default=os.path.join(aqui, 'hu_reference.csv'))
    ap.add_argument('--T', type=int, default=180, help='binarization threshold (default 180)')
    ap.add_argument('--out', default=os.path.join(aqui, 'results'))
    ap.add_argument('--show', action='store_true', help='also open a window per photo')
    a = ap.parse_args()

    etiquetas, momentos_referencia = cargar_referencia(a.reference)
    rutas = [r for p in a.photos for r in (sorted(glob.glob(p)) or [p])]
    os.makedirs(a.out, exist_ok=True)

    for ruta in rutas:
        imagen_color = cv2.imread(ruta)
        if imagen_color is None:
            print(f'Could not read {ruta}')
            continue
        resultados, _ = clasificar_foto(imagen_color, etiquetas, momentos_referencia, a.T)
        print(f'{os.path.basename(ruta)}: {len(resultados)} objects')
        for i, r in enumerate(resultados, 1):
            print(f'  object {i}: {NOMBRES.get(r["clase"], r["clase"]):10s} distance {r["distancia"]:.2f}  box {r["caja"]}')
        salida = dibujar(imagen_color, resultados)
        nombre = os.path.splitext(os.path.basename(ruta))[0]
        cv2.imwrite(os.path.join(a.out, f'{nombre}_labels.jpg'), salida)
        if a.show:
            cv2.imshow(nombre, salida)
    if a.show:
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
