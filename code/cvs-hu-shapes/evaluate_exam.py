"""
evaluate_exam.py - score classify_photo.py on the 7 exam photos (added for the portfolio).

What it does
    Runs the same pipeline as classify_photo.py on samples/*.jpeg and compares
    the predicted class of every object with a hand-made ground truth (objects
    are listed in the order skimage's label() finds them: top to bottom).
    Also prints the template leave-one-out accuracy.

How to run
    python evaluate_exam.py
"""
import glob
import os

import cv2
import numpy as np

from hu_features import binarizar, objeto_mas_grande, momentos_hu, cargar_referencia
from classify_photo import clasificar_foto

AQUI = os.path.dirname(os.path.abspath(__file__))

# Ground truth per photo. None = a bent piece with no clean outline (excluded).
VERDAD = {
    '1': ['rayo', 'triangulo', 'cruz', 'estrella', 'cuadrado'],
    '2': ['rayo', 'triangulo', 'estrella', 'cruz', 'cuadrado'],
    '4': ['estrella', 'triangulo', 'rayo', 'cuadrado', 'cruz'],
    '5': ['cruz', 'triangulo', 'cuadrado', 'estrella', 'rayo'],
    '6': ['triangulo', 'cruz', 'estrella', 'cuadrado', 'rayo'],
    '7': ['triangulo', 'estrella', 'rayo', 'cruz', 'cuadrado'],
    '8': ['estrella', None, 'cruz', 'rayo', 'cuadrado'],
}


def main():
    etiquetas, referencia = cargar_referencia(os.path.join(AQUI, 'hu_reference.csv'))
    bien = total = 0
    for n, verdad in VERDAD.items():
        imagen = cv2.imread(os.path.join(AQUI, 'samples', f'{n}.jpeg'))
        resultados, _ = clasificar_foto(imagen, etiquetas, referencia)
        pred = [r['clase'] for r in resultados]
        ok = [p == v for p, v in zip(pred, verdad) if v is not None]
        bien += sum(ok)
        total += len(ok)
        errores = [f'{v}->{p}' for p, v in zip(pred, verdad) if v is not None and p != v]
        print(f'photo {n}: {sum(ok)}/{len(ok)}  {", ".join(errores)}')
    print(f'exam photos: {bien}/{total} correct ({100 * bien / total:.0f} %)')

    # Leave-one-out on the templates: each template is classified with the
    # class means computed from the other 23.
    H, L = [], []
    for ruta in sorted(glob.glob(os.path.join(AQUI, 'templates', '*.png'))):
        h, _ = momentos_hu(objeto_mas_grande(binarizar(cv2.imread(ruta), 180, 0)))
        H.append(h)
        L.append(os.path.basename(ruta).split('_')[0].split('.')[0].lower())
    H, L = np.array(H), np.array(L)
    clases = sorted(set(L))
    aciertos = 0
    for i in range(len(H)):
        resto = np.arange(len(H)) != i
        medias = np.array([H[resto & (L == c)].mean(axis=0) for c in clases])
        aciertos += clases[int(np.argmin(np.linalg.norm(medias - H[i], axis=1)))] == L[i]
    print(f'templates, leave-one-out: {aciertos}/{len(H)}')


if __name__ == '__main__':
    main()
