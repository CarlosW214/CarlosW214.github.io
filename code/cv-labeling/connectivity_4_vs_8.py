"""
connectivity_4_vs_8.py - label the connected regions of a binary image by hand,
with 4-connectivity and with 8-connectivity, and compare the two.

Computer Vision (Vision Artificial), UPIITA-IPN, February 2025 - Carlos Lerdo.
  1. RGB -> grayscale (own weighted-sum function), threshold T = 160 (dark = 1)
  2. Raster scan: a 1-pixel takes the label of its labelled neighbours (4 or 8
     neighbours; only those above and to the left are labelled yet), or a new
     label if it has none
  3. When two different labels meet at a pixel they are recorded as equivalent;
     a second pass replaces every label by the smallest label of its class
  4. The result is checked against skimage.measure.label

Run:
  python connectivity_4_vs_8.py girasol.jpeg               # figures go to ./results
  python connectivity_4_vs_8.py girasol.jpeg --zoom 10 80 60   # plus an enlarged window
Input:   any JPG/PNG; dark regions (below T) are the objects.
Output:  results/connectivity_4_vs_8.png and the number of regions found.
Needs:   numpy, matplotlib, scikit-image (only for the check), Pillow.
"""
import argparse
import os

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


def raiz(padre, a):
    """Representative (smallest label) of the equivalence class of label a."""
    while padre[a] != a:
        padre[a] = padre[padre[a]]
        a = padre[a]
    return a


def unir(padre, a, b):
    """Record that labels a and b belong to the same region."""
    ra, rb = raiz(padre, a), raiz(padre, b)
    if ra != rb:
        padre[max(ra, rb)] = min(ra, rb)


def etiquetar(bw_img, conectividad):
    """Two-pass labelling of a binary image. Returns (labels, number of regions)."""
    fil, col = bw_img.shape
    bw = np.pad(bw_img, 1)                # border of zeros: every pixel has 8 neighbours
    mask = np.zeros(bw.shape, dtype=int)
    padre = [0]                           # equivalence table: padre[label] -> parent
    label = 1

    # First pass
    for i in range(1, fil + 1):
        for j in range(1, col + 1):
            if bw[i, j] == 1:
                # (the neighbours below and to the right are still 0 at this point)
                if conectividad == 4:
                    region = [mask[i - 1, j], mask[i + 1, j], mask[i, j - 1], mask[i, j + 1]]
                else:
                    region = [mask[i - 1, j - 1], mask[i - 1, j], mask[i - 1, j + 1],
                              mask[i, j - 1], mask[i, j + 1],
                              mask[i + 1, j - 1], mask[i + 1, j], mask[i + 1, j + 1]]
                vecinos = [v for v in region if v > 0]
                if vecinos:
                    mask[i, j] = max(vecinos)
                    for v in vecinos:     # all these labels are the same region
                        unir(padre, v, mask[i, j])
                else:
                    mask[i, j] = label
                    padre.append(label)
                    label += 1

    # Second pass: one consecutive number per equivalence class
    nuevo = {}
    for i in range(1, fil + 1):
        for j in range(1, col + 1):
            if mask[i, j] > 0:
                r = raiz(padre, mask[i, j])
                if r not in nuevo:
                    nuevo[r] = len(nuevo) + 1
                mask[i, j] = nuevo[r]
    return mask[1:-1, 1:-1], len(nuevo)


def colores_aleatorios(etiquetas, semilla=3):
    """RGB image with one random colour per label (background black)."""
    rng = np.random.default_rng(semilla)
    paleta = rng.integers(60, 256, size=(etiquetas.max() + 1, 3))
    paleta[0] = 0
    return paleta[etiquetas].astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description="4- vs 8-connectivity labelling, written by hand")
    ap.add_argument("imagen", help="input image")
    ap.add_argument("-T", type=float, default=160, help="threshold, 0-255 (default 160)")
    ap.add_argument("--zoom", type=int, nargs=3, metavar=("Y", "X", "SIZE"),
                    help="also show an enlarged SIZE x SIZE window at row Y, column X")
    ap.add_argument("--out", default="results", help="folder for the figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    imagen = np.array(Image.open(args.imagen).convert("RGB"))
    imagen_gris = img_a_gris(imagen)
    fil, col = imagen_gris.shape

    # Segmentation: dark pixels are the objects
    bw_img = np.zeros(imagen_gris.shape)
    for i in range(fil):
        for j in range(col):
            if imagen_gris[i, j] >= args.T:
                bw_img[i, j] = 0
            else:
                bw_img[i, j] = 1

    mask_4, n_4 = etiquetar(bw_img, 4)
    mask_8, n_8 = etiquetar(bw_img, 8)
    print(f"4-connectivity: {n_4} regions")
    print(f"8-connectivity: {n_8} regions")

    # Check against scikit-image (same partition, not only the same count)
    from skimage.measure import label
    for nombre, mia, conn in (("4", mask_4, 1), ("8", mask_8, 2)):
        ref = label(bw_img, connectivity=conn)
        pares = set(zip(mia[bw_img == 1], ref[bw_img == 1]))
        igual = ref.max() == mia.max() == len(pares)
        print(f"  skimage, {nombre}-connectivity: {ref.max()} regions -> "
              f"{'identical partition' if igual else 'DIFFERENT'}")

    filas = 2 if args.zoom else 1
    fig, ax = plt.subplots(filas, 4, figsize=(16, 4.4 * filas), squeeze=False)
    paneles = [(imagen, "Input"), (bw_img, f"Binary, T = {args.T:g}"),
               (colores_aleatorios(mask_4), f"4-connectivity: {n_4} regions"),
               (colores_aleatorios(mask_8), f"8-connectivity: {n_8} regions")]
    for a, (im, t) in zip(ax[0], paneles):
        a.imshow(im, cmap="gray", interpolation="nearest")
        a.set_title(t)
    if args.zoom:                         # same panels, enlarged around one area
        y0, x0, lado = args.zoom
        ventana = (slice(y0, y0 + lado), slice(x0, x0 + lado))
        for a, (im, t) in zip(ax[1], paneles):
            a.imshow(im[ventana], cmap="gray", interpolation="nearest")
            a.set_title("zoom: " + t.split(":")[0].split(",")[0])
        for a in ax[0]:
            a.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), lado, lado, fill=False, ec="red", lw=1.5))
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "connectivity_4_vs_8.png"), dpi=100)


if __name__ == "__main__":
    main()
