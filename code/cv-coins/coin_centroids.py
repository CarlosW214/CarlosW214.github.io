"""
coin_centroids.py - find the coins in a photo and mark the centroid of each one.

Computer Vision (Vision Artificial), UPIITA-IPN, February 2025 - Carlos Lerdo.
Cleaned version of the Jupyter notebook monedas_19feb.ipynb. The same exercise was
first written in MATLAB; see coin_centroids_matlab_port.py.

Pipeline (grayscale, threshold, median filter and moments are written by hand):
  1. RGB -> grayscale with the weighted sum 0.2989 R + 0.5870 G + 0.1140 B
  2. Fixed threshold: pixels darker than T are object (1), the light background is 0
  3. k x k median filter on the binary image to remove specks and fill small holes
  4. Connected components with 8-connectivity (skimage.measure.label = MATLAB bwlabel)
  5. Each object is cropped to its bounding box and its centroid is computed from
     the raw moments: x = m10 / m00, y = m01 / m00
  6. A red cross is drawn at each centroid, the crops are put back into one image
     and the crosses are painted over the original colour photo

Run:
  python coin_centroids.py sample_coins.jpg          # figures go to ./results
  python coin_centroids.py photo.jpg -T 220 -k 15 --out results --show
  python coin_centroids.py mask.png -T 180 --claros  # bright objects on black
  python coin_centroids.py                           # no path: opens a file dialog
Input:   JPG/PNG photo of coins (or other dark objects) on a white background.
Output:  results/coins_pipeline.png, results/coins_isolated.png,
         results/coins_centroids.png and a table of centroids and areas.
Needs:   numpy, matplotlib, scikit-image, Pillow.
The loops are pixel by pixel on purpose (it was the point of the exercise):
a 1.7-megapixel photo takes about a minute.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image
from skimage.measure import label


# ---------------------------------------------------------------------------
# Image loading and grayscale
# ---------------------------------------------------------------------------
def cargar_imagen(ruta=None):
    """Load an image as an RGB uint8 array. Without a path, ask with a file dialog."""
    if ruta is None:
        import tkinter as ik
        from tkinter import filedialog
        ventana = ik.Tk()
        ventana.withdraw()
        ruta = filedialog.askopenfilename(
            filetypes=[("Imagen JPG o PNG", "*.jpg;*.png;*.jpeg")])
        if not ruta:
            sys.exit("No image selected.")
    # .convert('RGB') drops the alpha channel of PNG files (an RGBA input used to
    # give an all-white result) and expands grayscale files to three channels.
    return np.array(Image.open(ruta).convert("RGB"))


def img_a_gris(I):
    """Grayscale image (float, 0-255) with the luminance weights, pixel by pixel."""
    img = np.array(I, dtype=float)
    if img.ndim == 2:                      # already grayscale
        return img
    fil, col = img.shape[:2]
    img_gris = np.zeros([fil, col])
    for i in range(fil):
        for j in range(col):
            img_gris[i, j] = 0.2989 * img[i, j, 0] + 0.5870 * img[i, j, 1] + 0.1140 * img[i, j, 2]
    return img_gris


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
def binarizar(img_gris, T, claros=False):
    """Dark objects on a light background: gray >= T -> 0 (background), else 1.
    With claros=True it is the other way round (bright objects on a dark background)."""
    fil, col = img_gris.shape
    bw_img = np.zeros(img_gris.shape)
    for i in range(fil):
        for j in range(col):
            if img_gris[i, j] >= T:
                bw_img[i, j] = 1 if claros else 0
            else:
                bw_img[i, j] = 0 if claros else 1
    return bw_img


def filtro_mediana(bw_img, k):
    """k x k median filter (k odd). The border of width k//2 is left at 0."""
    fil, col = bw_img.shape
    lim = k // 2
    bw_img2 = np.zeros(bw_img.shape)
    for i in range(lim, fil - lim):
        for j in range(lim, col - lim):
            v_c = bw_img[i - lim:i + lim + 1, j - lim:j + lim + 1]
            bw_img2[i, j] = np.median(v_c)
    return bw_img2


# ---------------------------------------------------------------------------
# Objects and moments
# ---------------------------------------------------------------------------
def aislar_objetos(label_img, n_objetos):
    """Crop every labelled object to its bounding box (inclusive)."""
    objetos, cajas = [], []
    for l in range(1, n_objetos + 1):
        objeto = (label_img == l)
        f, c = np.nonzero(objeto)
        min_f, max_f, min_c, max_c = f.min(), f.max(), c.min(), c.max()
        objetos.append(objeto[min_f:max_f + 1, min_c:max_c + 1])
        cajas.append((min_f, max_f, min_c, max_c))
    return objetos, cajas


def momento(objeto, p, q):
    """Raw spatial moment m_pq = sum over the object of x^p * y^q (x = column, y = row)."""
    fil_m, col_m = objeto.shape
    xp, yp = np.meshgrid(np.arange(col_m), np.arange(fil_m))
    return np.sum((xp ** p) * (yp ** q) * objeto)


def centroide(objeto):
    """Centroid (x, y) of a binary object, in the coordinates of its crop."""
    m_00 = momento(objeto, 0, 0)
    m_10 = momento(objeto, 1, 0)
    m_01 = momento(objeto, 0, 1)
    return m_10 / m_00, m_01 / m_00


def marcar_cruz(rgb, x, y, largo=12, grosor=3):
    """Draw a red cross centred on (x, y): a vertical and a horizontal bar."""
    fil, col = rgb.shape[:2]
    rgb[max(y - largo, 0):min(y + largo, fil), max(x - grosor, 0):min(x + grosor, col)] = (255, 0, 0)
    rgb[max(y - grosor, 0):min(y + grosor, fil), max(x - largo, 0):min(x + largo, col)] = (255, 0, 0)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("imagen", nargs="?", help="input image (JPG/PNG); omit to pick it in a dialog")
    ap.add_argument("-T", "--umbral", type=float, default=220, help="threshold, 0-255 (default 220)")
    ap.add_argument("-k", type=int, default=15, help="median filter size, odd (default 15)")
    ap.add_argument("--claros", action="store_true",
                    help="objects are brighter than T (dark background)")
    ap.add_argument("--out", default="results", help="folder for the figures")
    ap.add_argument("--show", action="store_true", help="also open the figures in a window")
    args = ap.parse_args()

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    imagen = cargar_imagen(args.imagen)
    img_gris = img_a_gris(imagen)
    fil, col = img_gris.shape

    bw_img = binarizar(img_gris, args.umbral, args.claros)   # first segmentation
    bw_img2 = filtro_mediana(bw_img, args.k)            # cleaned mask

    label_img = label(bw_img2, connectivity=2)          # replaces MATLAB bwlabel
    N_monedas = label_img.max()
    print("Number of coins:", N_monedas)
    if N_monedas == 0:
        sys.exit("No objects found: try another threshold (-T).")

    monedas, cajas = aislar_objetos(label_img, N_monedas)

    # Centroid of each coin, marked on an RGB copy of its crop
    circulos_3D, centros = [], []
    for moneda, (min_f, _, min_c, _) in zip(monedas, cajas):
        cx, cy = centroide(moneda)
        x, y = int(round(cx)), int(round(cy))
        rgb = np.stack([moneda * 255.0] * 3, axis=2)
        marcar_cruz(rgb, x, y)
        circulos_3D.append(rgb)
        centros.append((min_c + cx, min_f + cy, momento(moneda, 0, 0)))

    # Put the marked crops back into one image (only the object's own pixels
    # and its cross are copied, so overlapping bounding boxes do not erase each other)
    imagen_normal = np.zeros((fil, col, 3))
    for moneda, rgb, (min_f, max_f, min_c, max_c) in zip(monedas, circulos_3D, cajas):
        region = imagen_normal[min_f:max_f + 1, min_c:max_c + 1]
        cruz = (rgb[:, :, 0] == 255) & (rgb[:, :, 1] == 0)
        copiar = moneda | cruz
        region[copiar] = rgb[copiar]

    # Paint the red crosses over the original colour photo
    rojo = (imagen_normal[:, :, 0] >= 10) & (imagen_normal[:, :, 1] <= 10)
    img_color_final = imagen.copy()
    img_color_final[rojo] = (255, 0, 0)

    print(f"{'coin':>4} {'x (px)':>8} {'y (px)':>8} {'area m00 (px)':>14}")
    for n, (x, y, a) in enumerate(centros, 1):
        print(f"{n:>4} {x:8.1f} {y:8.1f} {a:14.0f}")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, im, t in zip(ax, [imagen, img_gris, bw_img, bw_img2],
                        ["Input", "Grayscale (own function)",
                         f"Threshold T = {args.umbral:g}", f"Median filter {args.k}x{args.k}"]):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray")
        a.set_title(t)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "coins_pipeline.png"), dpi=100)

    n = len(circulos_3D)
    ncol = min(n, 4)
    nfil = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nfil, ncol, figsize=(3 * ncol, 3.2 * nfil), squeeze=False)
    for i, a in enumerate(ax.flat):
        a.axis("off")
        if i < n:
            a.imshow(circulos_3D[i].astype(np.uint8))
            a.set_title(f"Coin {i + 1}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "coins_isolated.png"), dpi=100)

    fig, ax = plt.subplots(figsize=(8, 8 * fil / col))
    ax.imshow(img_color_final)
    for n_, (x, y, _) in enumerate(centros, 1):
        ax.annotate(str(n_), (x, y), xytext=(14, -14), textcoords="offset points",
                    color="white", fontsize=12, weight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6, lw=0))
    ax.set_title(f"{N_monedas} coin{'s' if N_monedas != 1 else ''}, centroid = (m10/m00, m01/m00)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "coins_centroids.png"), dpi=100)

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
