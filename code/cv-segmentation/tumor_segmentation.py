"""
tumor_segmentation.py - segment a bright mass in a mammogram and find its centroid.

Computer Vision (Vision Artificial), UPIITA-IPN, February 2025 - Carlos Lerdo (team 7).
Same pipeline as plate_characters.py, tuned for a bright object on a darker image:
  1. RGB -> grayscale (own weighted-sum function)
  2. Threshold T = 230: the brightest pixels (dense tissue / the mass) are 1
  3. 3 x 3 median filter
  4. 8-connected labelling (skimage.measure.label, the equivalent of bwlabel)
  5. Size filter: keep objects whose bounding box is 70-700 px wide
     (drops small bright specks and very wide regions)
  6. Centroid from the moments m00, m10, m01; outline and centroid drawn on the image

This is a classroom segmentation exercise, not a diagnostic tool.

Run:
  python tumor_segmentation.py mammogram.jpg           # figures go to ./results
  python tumor_segmentation.py mammogram.jpg -T 230 -k 3 --min-ancho 70 --max-ancho 700
Input:   grayscale or colour mammogram image (the assignment used a 1296 x 728 web image).
Output:  results/tumor_*.png and the area, bounding box and centroid of each region kept.
Needs:   numpy, matplotlib, scikit-image, Pillow.
"""
import argparse
import os
import sys

import numpy as np
from PIL import Image
from skimage.measure import label


def cargar_imagen(ruta=None):
    """Load an image as RGB uint8 (drops alpha). Without a path, opens a file dialog."""
    if ruta is None:
        import tkinter as ik
        from tkinter import filedialog
        ventana = ik.Tk()
        ventana.withdraw()
        ruta = filedialog.askopenfilename(filetypes=[("Imagen JPG o PNG", "*.jpg;*.png;*.jpeg")])
        if not ruta:
            sys.exit("No image selected.")
    return np.array(Image.open(ruta).convert("RGB"))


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


def binarizar_claros(img_gris, T):
    """Bright pixels (gray >= T) -> 1, the rest -> 0."""
    fil, col = img_gris.shape
    bw_img = np.zeros(img_gris.shape)
    for i in range(fil):
        for j in range(col):
            if img_gris[i, j] >= T:
                bw_img[i, j] = 1
            else:
                bw_img[i, j] = 0
    return bw_img


def filtro_mediana(bw_img, k):
    """k x k median filter (k odd); the border of width k//2 stays 0."""
    fil, col = bw_img.shape
    lim = k // 2
    bw_img2 = np.zeros(bw_img.shape)
    for i in range(lim, fil - lim):
        for j in range(lim, col - lim):
            bw_img2[i, j] = np.median(bw_img[i - lim:i + lim + 1, j - lim:j + lim + 1])
    return bw_img2


def momento(objeto, p, q):
    """Raw moment m_pq = sum of x^p * y^q over the object (x = column, y = row)."""
    fil_m, col_m = objeto.shape
    xp, yp = np.meshgrid(np.arange(col_m), np.arange(fil_m))
    return np.sum((xp ** p) * (yp ** q) * objeto)


def main():
    ap = argparse.ArgumentParser(description="Segment a bright mass in a mammogram")
    ap.add_argument("imagen", nargs="?", help="input image; omit to pick it in a dialog")
    ap.add_argument("-T", type=float, default=230, help="threshold, 0-255 (default 230)")
    ap.add_argument("-k", type=int, default=3, help="median filter size, odd (default 3)")
    ap.add_argument("--min-ancho", type=int, default=70, help="minimum region width, px")
    ap.add_argument("--max-ancho", type=int, default=700, help="maximum region width, px")
    ap.add_argument("--out", default="results", help="folder for the figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    os.makedirs(args.out, exist_ok=True)

    imagen = cargar_imagen(args.imagen)
    img_gris = img_a_gris(imagen)
    fil, col = img_gris.shape

    bw_img = binarizar_claros(img_gris, args.T)
    bw_img2 = filtro_mediana(bw_img, args.k)

    label_img = label(bw_img2, connectivity=2)
    Objetos = label_img.max()
    print("Objects found:", Objetos)

    # Size filter on the width of the bounding box
    estructuras, artefactos = [], []        # (label, crop, (min_f, max_f, min_c, max_c))
    for l in range(1, Objetos + 1):
        objeto = (label_img == l)
        f, c = np.nonzero(objeto)
        min_f, max_f, min_c, max_c = f.min(), f.max(), c.min(), c.max()
        objeto_aislado = objeto[min_f:max_f + 1, min_c:max_c + 1]
        col_1 = objeto_aislado.shape[1]
        if args.min_ancho < col_1 < args.max_ancho:
            estructuras.append((l, objeto_aislado, (min_f, max_f, min_c, max_c)))
        else:
            artefactos.append((l, objeto_aislado, (min_f, max_f, min_c, max_c)))
    print(f"Regions kept: {len(estructuras)}, discarded: {len(artefactos)}")
    if not estructuras:
        sys.exit("No region passed the size filter.")

    # Centroid of each region kept and a red square on it (half side = p * height)
    p = 0.02
    Tumores_3D, centros = [], []
    for _, est, (min_f, max_f, min_c, max_c) in estructuras:
        m_00 = momento(est, 0, 0)
        cx, cy = momento(est, 1, 0) / m_00, momento(est, 0, 1) / m_00
        x, y, r = int(round(cx)), int(round(cy)), max(int(round(p * est.shape[0])), 1)
        rgb = np.stack([est * 255.0] * 3, axis=2)
        rgb[max(y - r, 0):y + r, max(x - r, 0):x + r] = (255, 0, 0)
        Tumores_3D.append(rgb)
        centros.append((min_c + cx, min_f + cy, m_00))
        print(f"region: {est.shape[1]} x {est.shape[0]} px bounding box, area {m_00:.0f} px, "
              f"centroid x = {min_c + cx:.1f}, y = {min_f + cy:.1f} "
              f"(inside the crop: {cx:.1f}, {cy:.1f})")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 16 / 3 * fil / col + 0.7))
    for a, im, t in zip(ax, [img_gris, bw_img, bw_img2],
                        ["Grayscale", f"Threshold T = {args.T:g}", f"Median filter {args.k}x{args.k}"]):
        a.imshow(im, cmap="gray")
        a.set_title(t)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tumor_pipeline.png"), dpi=100)

    n = len(Tumores_3D)
    fig, ax = plt.subplots(1, n, figsize=(4 * n, 4.2), squeeze=False)
    for i, a in enumerate(ax[0]):
        a.imshow(Tumores_3D[i].astype(np.uint8))
        a.set_title(f"Region {i + 1}")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tumor_region.png"), dpi=100)

    fig, ax = plt.subplots(figsize=(10, 10 * fil / col + 0.6))
    ax.imshow(img_gris, cmap="gray")
    for (l, _, _), (x, y, _) in zip(estructuras, centros):
        ax.contour(label_img == l, levels=[0.5], colors="#00e5ff", linewidths=1.5)
        ax.plot(x, y, "s", color="red", markersize=6)
    ax.set_title(f"{Objetos} bright objects; {len(estructuras)} kept by the size filter")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "tumor_result.png"), dpi=100)


if __name__ == "__main__":
    main()
