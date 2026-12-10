"""
iterative_labeling.py - connected-component labelling with the iterative algorithm
from Haralick & Shapiro, "Computer and Robot Vision", vol. 1.

Computer Vision (Vision Artificial), UPIITA-IPN, March 2025 - Carlos Lerdo.
The algorithm, written from the book's pseudocode instead of calling a library:
  1. Initialisation: every 1-pixel gets its own label (1, 2, 3, ...)
  2. Top-down pass: each pixel takes the smallest label among itself and its
     already-visited neighbours (left pixel and the three pixels above)
  3. Bottom-up pass (right to left): the same with the right pixel and the three below
  4. Repeat 2-3 until a full iteration changes nothing; then renumber 1..N
Here it labels the coin mask of the coin exercise (grayscale, threshold, median
filter) and the result is checked against skimage.measure.label.

Run:
  python iterative_labeling.py monedas.jpg                     # T = 230, k = 15
  python iterative_labeling.py girasol.jpeg -T 160 -k 1        # no median filter
Input:   any JPG/PNG; dark regions (below T) are the objects.
Output:  results/iterative_labeling.png, number of regions and of iterations.
Needs:   numpy, matplotlib, scikit-image (only for the check), Pillow.
Pure Python loops: a 1.7-megapixel image takes one or two minutes.
"""
import argparse
import os
import time

import numpy as np
from PIL import Image


def img_a_gris(I):
    """Grayscale (float, 0-255) with the luminance weights, pixel by pixel."""
    img = np.array(I, dtype=float)
    if img.ndim == 2:
        return img
    fil, col = img.shape[:2]
    img_gris = np.zeros([fil, col])
    for i in range(fil):
        for j in range(col):
            img_gris[i, j] = 0.2989 * img[i, j, 0] + 0.5870 * img[i, j, 1] + 0.1140 * img[i, j, 2]
    return img_gris


def filtro_mediana(bw_img, k):
    """k x k median filter (k odd); the border of width k//2 stays 0."""
    fil, col = bw_img.shape
    lim = k // 2
    bw_img2 = np.zeros(bw_img.shape)
    for i in range(lim, fil - lim):
        for j in range(lim, col - lim):
            bw_img2[i, j] = np.median(bw_img[i - lim:i + lim + 1, j - lim:j + lim + 1])
    return bw_img2


def new_label():
    """Generator of new, unique labels."""
    new_label.counter += 1
    return new_label.counter


new_label.counter = 0

# Already-visited 8-neighbours in each direction of the scan
VECINOS = {
    "top-down": [(0, -1), (-1, -1), (-1, 0), (-1, 1)],    # left + row above
    "bottom-up": [(0, 1), (1, -1), (1, 0), (1, 1)],       # right + row below
}


def neighbors(LABEL, i, j, direccion):
    """Labels of the labelled neighbours of (i, j) already visited in this pass."""
    nlines, npixels = LABEL.shape
    neighbor_labels = set()
    for di, dj in VECINOS[direccion]:
        a, b = i + di, j + dj
        if 0 <= a < nlines and 0 <= b < npixels and LABEL[a, b] > 0:
            neighbor_labels.add(LABEL[a, b])
    return neighbor_labels


def iterative_labeling(binary_image):
    """Iterative labelling. Returns (labels 1..N, N, number of iterations)."""
    nlines, npixels = binary_image.shape
    LABEL = np.zeros(binary_image.shape, dtype=int)
    new_label.counter = 0

    # Step 1: initialisation, one label per 1-pixel
    for i in range(nlines):
        for j in range(npixels):
            if binary_image[i, j] == 1:
                LABEL[i, j] = new_label()

    # Step 2: top-down followed by bottom-up passes until nothing changes
    iteraciones = 0
    change = True
    while change:
        change = False
        iteraciones += 1

        for i in range(nlines):                                   # top-down
            for j in range(npixels):
                if LABEL[i, j] > 0:
                    n_labels = neighbors(LABEL, i, j, "top-down")
                    n_labels.add(LABEL[i, j])
                    M = min(n_labels)
                    if M < LABEL[i, j]:
                        LABEL[i, j] = M
                        change = True

        for i in range(nlines - 1, -1, -1):                       # bottom-up
            for j in range(npixels - 1, -1, -1):
                if LABEL[i, j] > 0:
                    n_labels = neighbors(LABEL, i, j, "bottom-up")
                    n_labels.add(LABEL[i, j])
                    M = min(n_labels)
                    if M < LABEL[i, j]:
                        LABEL[i, j] = M
                        change = True

    # The surviving labels are not consecutive (e.g. 1, 5873, 40012...): renumber
    valores, inversa = np.unique(LABEL, return_inverse=True)
    LABEL = inversa.reshape(LABEL.shape)          # 0 stays 0 (it is the smallest value)
    return LABEL, len(valores) - 1, iteraciones


def main():
    ap = argparse.ArgumentParser(description="Haralick & Shapiro iterative labelling")
    ap.add_argument("imagen", help="input image")
    ap.add_argument("-T", type=float, default=230, help="threshold, 0-255 (default 230)")
    ap.add_argument("-k", type=int, default=15, help="median filter size, odd; 1 = none")
    ap.add_argument("--out", default="results", help="folder for the figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    imagen = np.array(Image.open(args.imagen).convert("RGB"))
    img_gris = img_a_gris(imagen)
    fil, col = img_gris.shape

    bw_img = np.zeros(img_gris.shape)
    for i in range(fil):
        for j in range(col):
            if img_gris[i, j] >= args.T:
                bw_img[i, j] = 0
            else:
                bw_img[i, j] = 1
    bw_img2 = filtro_mediana(bw_img, args.k) if args.k > 1 else bw_img

    t0 = time.time()
    label_img, Objetos, iteraciones = iterative_labeling(bw_img2)
    print(f"Iterative labelling: {Objetos} regions, {iteraciones} iterations "
          f"(top-down + bottom-up), {time.time() - t0:.1f} s")

    from skimage.measure import label
    ref = label(bw_img2, connectivity=2)
    pares = set(zip(label_img[bw_img2 == 1], ref[bw_img2 == 1]))
    igual = ref.max() == Objetos == len(pares)
    print(f"skimage.measure.label: {ref.max()} regions -> "
          f"{'identical partition' if igual else 'DIFFERENT'}")

    rng = np.random.default_rng(3)
    paleta = rng.integers(60, 256, size=(Objetos + 1, 3))
    paleta[0] = 0
    fig, ax = plt.subplots(1, 3, figsize=(15, 5 * fil / col + 0.7))
    ax[0].imshow(imagen)
    ax[0].set_title("Input")
    ax[1].imshow(bw_img2, cmap="gray")
    ax[1].set_title(f"Mask (T = {args.T:g}, median {args.k}x{args.k})")
    ax[2].imshow(paleta[label_img].astype(np.uint8))
    ax[2].set_title(f"{Objetos} regions after {iteraciones} iterations")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "iterative_labeling.png"), dpi=100)


if __name__ == "__main__":
    main()
