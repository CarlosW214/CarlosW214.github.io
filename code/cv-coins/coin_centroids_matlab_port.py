"""
coin_centroids_matlab_port.py - Python translation of the MATLAB script
matlab/Identificador_Objetos_Matlab.m (identical to act1.m) and its helper
matlab/img_a_gris.m.

Computer Vision (Vision Artificial), UPIITA-IPN, February 2025 - Carlos Lerdo.
The coin exercise was first written in MATLAB. MATLAB is not available on the
machine used to rebuild this page, so the script was ported line by line to Python
(same steps, same parameters) and the figures on the page come from this port.

Toolbox functions and their equivalents here:
  imread                -> PIL.Image.open(...).convert("RGB")
  median(v, "all")      -> np.median(v)
  imbinarize(I)         -> I > skimage.filters.threshold_otsu(I)   (global Otsu, as MATLAB)
  bwlabel(BW)           -> skimage.measure.label(BW, connectivity=2) on the transposed
                           image, so objects are numbered in MATLAB's column-major order
  find / meshgrid / sum -> np.nonzero / np.meshgrid / np.sum (1-based coordinates kept)
  round                 -> floor(x + 0.5) (MATLAB rounds halves away from zero)

Run:
  python coin_centroids_matlab_port.py sample_coins.jpg         # figures go to ./results
  python coin_centroids_matlab_port.py photo.jpg -T 220 -k 15 --out results
Input:   JPG/PNG photo of coins (or other dark objects) on a white background.
Output:  results/matlab_port_*.png and a table of centroids (pixels, 0-based x, y).
Needs:   numpy, matplotlib, scikit-image, Pillow.
"""
import argparse
import os

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu
from skimage.measure import label


def img_a_gris(I):
    """img_a_gris.m: grayscale with 0.299 R + 0.587 G + 0.114 B, pixel by pixel."""
    img = np.array(I, dtype=float)
    if img.ndim == 2:                       # already grayscale (the .m returned zeros here)
        return img
    fil, col = img.shape[:2]
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    imgG = np.zeros((fil, col))
    for y in range(fil):
        for x in range(col):
            imgG[y, x] = 0.299 * R[y, x] + 0.587 * G[y, x] + 0.114 * B[y, x]
    return imgG


def imbinarize(I):
    """MATLAB imbinarize(I) with its default global Otsu threshold."""
    if I.min() == I.max():
        return I > 0.5
    return I > threshold_otsu(I)


def bwlabel(BW):
    """MATLAB bwlabel(BW): 8-connected labels numbered in column-major scan order."""
    L = label(BW.T, connectivity=2).T
    return L, int(L.max())


def redondear(v):
    """MATLAB round(): halves go away from zero (np.round goes to the even number)."""
    return int(np.floor(v + 0.5)) if v >= 0 else -int(np.floor(-v + 0.5))


def main():
    ap = argparse.ArgumentParser(description="Python port of the MATLAB coin-centroid script")
    ap.add_argument("imagen", nargs="?", default="monedas_3.jpg",
                    help="input image (default monedas_3.jpg, as in the MATLAB script)")
    ap.add_argument("-T", type=float, default=220, help="threshold, 0-255 (default 220)")
    ap.add_argument("-k", type=int, default=15, help="median filter size, odd (default 15)")
    ap.add_argument("--out", default="results", help="folder for the figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    # img=imread("monedas_3.jpg"); img_gris=img_a_gris(img);
    img = np.array(Image.open(args.imagen).convert("RGB"))
    img_gris = img_a_gris(img)
    fil, col = img_gris.shape

    # Fixed threshold: dark pixels are object (1)
    T = args.T
    img_bw = np.zeros(img_gris.shape)
    for y in range(fil):
        for x in range(col):
            if img_gris[y, x] >= T:
                img_bw[y, x] = 0
            else:
                img_bw[y, x] = 1

    # Median filter, k x k window (MATLAB i-lim:i+lim is inclusive -> +1 in Python)
    k = args.k
    lim = k // 2
    img_bw_2 = np.zeros(img_bw.shape)
    for i in range(lim, fil - lim):
        for j in range(lim, col - lim):
            v_c = img_bw[i - lim:i + lim + 1, j - lim:j + lim + 1]
            img_bw_2[i, j] = np.median(v_c)
    img_bw_3 = imbinarize(img_bw_2)

    # [label, N_monedas] = bwlabel(img_bw_3);  crop every object
    etiquetas, N_monedas = bwlabel(img_bw_3)
    print("Number of coins:", N_monedas)
    monedas, cajas = [], []
    for l in range(1, N_monedas + 1):
        objeto = etiquetas == l
        f, c = np.nonzero(objeto)
        min_f, max_f, min_c, max_c = f.min(), f.max(), c.min(), c.max()
        monedas.append(objeto[min_f:max_f + 1, min_c:max_c + 1])
        cajas.append((min_f, max_f, min_c, max_c))

    # Centre of gravity from the raw moments (1-based coordinates, as in MATLAB)
    p_0, q_0, p_1, q_1 = 0, 0, 1, 1
    centros = np.zeros((2, N_monedas))
    for h, moneda in enumerate(monedas):
        fil_m, col_m = moneda.shape
        Xp, Yp = np.meshgrid(np.arange(1, col_m + 1), np.arange(1, fil_m + 1))
        m_00 = np.sum((Xp ** p_0) * (Yp ** q_0) * moneda)
        m_01 = np.sum((Xp ** p_0) * (Yp ** q_1) * moneda)
        m_10 = np.sum((Xp ** p_1) * (Yp ** q_0) * moneda)
        centros[0, h] = m_10 / m_00
        centros[1, h] = m_01 / m_00

    # Red 11 x 11 square on each centroid (clipped to the crop)
    circulos_3 = []
    for t, moneda in enumerate(monedas):
        fil_m, col_m = moneda.shape
        R = moneda * 255.0
        G = moneda * 255.0
        B = moneda * 255.0
        x = redondear(centros[0, t]) - 1            # 1-based -> 0-based index
        y = redondear(centros[1, t]) - 1
        filas = slice(max(y - 5, 0), min(y + 5, fil_m - 1) + 1)
        cols = slice(max(x - 5, 0), min(x + 5, col_m - 1) + 1)
        R[filas, cols] = 255
        G[filas, cols] = 0
        B[filas, cols] = 0
        circulos_3.append(np.stack((R, G, B), axis=2))

    # Put the crops back into one image: copy only the object's pixels and its
    # marker, so overlapping bounding boxes do not erase each other
    imagen_normal = np.zeros((fil, col, 3))
    for moneda, crop, (min_f, max_f, min_c, max_c) in zip(monedas, circulos_3, cajas):
        region = imagen_normal[min_f:max_f + 1, min_c:max_c + 1]
        copiar = moneda | ((crop[:, :, 0] == 255) & (crop[:, :, 1] == 0))
        region[copiar] = crop[copiar]

    # Paint the markers over the original colour photo
    img_color_procesada = img.astype(float)
    for y in range(fil):
        for x in range(col):
            if imagen_normal[y, x, 1] <= 10 and imagen_normal[y, x, 0] >= 10:
                img_color_procesada[y, x] = (255, 0, 0)

    print(f"{'coin':>4} {'x (px)':>8} {'y (px)':>8} {'area m00 (px)':>14}")
    for h, (moneda, (min_f, _, min_c, _)) in enumerate(zip(monedas, cajas)):
        x0 = min_c + centros[0, h] - 1               # 0-based image coordinates
        y0 = min_f + centros[1, h] - 1
        print(f"{h + 1:>4} {x0:8.1f} {y0:8.1f} {moneda.sum():14.0f}")

    # ---------------- figures (the MATLAB script opened one window per step) ----
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for a, im, t in zip(ax, [img, img_gris, img_bw, img_bw_3],
                        ["Input", "img_a_gris", f"Threshold T = {T:g}", f"Median {k}x{k} + imbinarize"]):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray")
        a.set_title(t)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "matlab_port_pipeline.png"), dpi=100)

    n = len(circulos_3)
    ncol = min(n, 4)
    nfil = int(np.ceil(n / ncol))
    fig, ax = plt.subplots(nfil, ncol, figsize=(3 * ncol, 3.2 * nfil), squeeze=False)
    for i, a in enumerate(ax.flat):
        a.axis("off")
        if i < n:
            a.imshow(circulos_3[i].astype(np.uint8))
            a.set_title(f"Moneda {i + 1}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "matlab_port_isolated.png"), dpi=100)

    fig, ax = plt.subplots(1, 2, figsize=(12, 6 * fil / col + 0.6))
    ax[0].imshow(imagen_normal.astype(np.uint8))
    ax[0].set_title("Crops put back together")
    ax[1].imshow(img_color_procesada.astype(np.uint8))
    ax[1].set_title(f"{N_monedas} coins and their centroids")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "matlab_port_centroids.png"), dpi=100)


if __name__ == "__main__":
    main()
