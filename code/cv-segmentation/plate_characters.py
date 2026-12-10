"""
plate_characters.py - segment the characters of a licence plate and find the
centroid of each one.

Computer Vision (Vision Artificial), UPIITA-IPN, March 2025 - Carlos Lerdo (team 7).
Same pipeline as the coin exercise, plus a size filter to keep only the characters:
  1. RGB -> grayscale (own weighted-sum function)
  2. Threshold T = 150, chosen by trial and error: dark pixels (characters,
     plate frame, background) are 1, the light plate is 0
  3. 15 x 15 median filter to remove noise and small artefacts
  4. 8-connected labelling (skimage.measure.label, the equivalent of bwlabel)
  5. Size filter on the bounding box: an object is a character if it is taller than
     70 px and narrower than 700 px (drops specks, small text and the frame)
  6. Centroid of each character from the moments m00, m10, m01, marked with a red
     square, and the squares drawn back on the original photo

Run:
  python plate_characters.py sample_plate.jpg              # figures go to ./results
  python plate_characters.py photo.jpg -T 150 -k 15 --min-alto 70 --max-ancho 700
Input:   photo of a plate with dark characters on a light background (about 960 px
         wide for the default size limits; scale them with the image).
Output:  results/plate_*.png and a table with the size and centroid of each character.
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


def binarizar(img_gris, T):
    """Dark pixels -> 1, light pixels (gray >= T) -> 0."""
    fil, col = img_gris.shape
    bw_img = np.zeros(img_gris.shape)
    for i in range(fil):
        for j in range(col):
            if img_gris[i, j] >= T:
                bw_img[i, j] = 0
            else:
                bw_img[i, j] = 1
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
    ap = argparse.ArgumentParser(description="Segment plate characters and find their centroids")
    ap.add_argument("imagen", nargs="?", help="input image; omit to pick it in a dialog")
    ap.add_argument("-T", type=float, default=150, help="threshold, 0-255 (default 150)")
    ap.add_argument("-k", type=int, default=15, help="median filter size, odd (default 15)")
    ap.add_argument("--min-alto", type=int, default=70, help="minimum character height, px")
    ap.add_argument("--max-ancho", type=int, default=700, help="maximum character width, px")
    ap.add_argument("--out", default="results", help="folder for the figures")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    os.makedirs(args.out, exist_ok=True)

    imagen = cargar_imagen(args.imagen)
    img_gris = img_a_gris(imagen)
    fil, col = img_gris.shape

    bw_img = binarizar(img_gris, args.T)
    bw_img2 = filtro_mediana(bw_img, args.k)

    label_img = label(bw_img2, connectivity=2)
    N_objetos = label_img.max()
    print("Objects found:", N_objetos)

    # Size filter: keep the objects whose bounding box looks like a character
    letras, no = [], []                     # (crop, (min_f, max_f, min_c, max_c))
    for l in range(1, N_objetos + 1):
        objeto = (label_img == l)
        f, c = np.nonzero(objeto)
        min_f, max_f, min_c, max_c = f.min(), f.max(), c.min(), c.max()
        objeto_aislado = objeto[min_f:max_f + 1, min_c:max_c + 1]
        fil_1, col_1 = objeto_aislado.shape
        if fil_1 > args.min_alto and col_1 < args.max_ancho:
            letras.append((objeto_aislado, (min_f, max_f, min_c, max_c)))
        else:
            no.append((objeto_aislado, (min_f, max_f, min_c, max_c)))
    letras.sort(key=lambda o: o[1][2])      # left to right, in reading order
    print(f"Characters kept: {len(letras)}, discarded: {len(no)}")
    if not letras:
        sys.exit("No characters passed the size filter.")

    # Centroid of each character and a red square on it (half side = p * height)
    p = 0.03
    Letras_3D, centros = [], []
    for letra, (min_f, max_f, min_c, max_c) in letras:
        m_00 = momento(letra, 0, 0)
        cx, cy = momento(letra, 1, 0) / m_00, momento(letra, 0, 1) / m_00
        fil_rep = letra.shape[0]
        x, y, r = int(round(cx)), int(round(cy)), int(round(p * fil_rep))
        rgb = np.stack([letra * 255.0] * 3, axis=2)
        rgb[max(y - r, 0):y + r, max(x - r, 0):x + r] = (255, 0, 0)
        Letras_3D.append(rgb)
        centros.append((min_c + cx, min_f + cy, r))

    print(f"{'#':>2} {'height':>6} {'width':>6} {'x (px)':>8} {'y (px)':>8}")
    for n, ((letra, _), (x, y, _)) in enumerate(zip(letras, centros), 1):
        print(f"{n:>2} {letra.shape[0]:6d} {letra.shape[1]:6d} {x:8.1f} {y:8.1f}")

    # ---------------- figures ----------------
    fig, ax = plt.subplots(2, 2, figsize=(12, 12 * fil / col + 0.8))
    for a, im, t in zip(ax.flat, [imagen, img_gris, bw_img, bw_img2],
                        ["Input", "Grayscale", f"Threshold T = {args.T:g}",
                         f"Median filter {args.k}x{args.k}"]):
        a.imshow(im, cmap=None if im.ndim == 3 else "gray")
        a.set_title(t)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "plate_pipeline.png"), dpi=100)

    # All labelled objects: kept ones in green, discarded ones dashed in orange
    fig, ax = plt.subplots(figsize=(10, 10 * fil / col + 0.6))
    ax.imshow(bw_img2, cmap="gray")
    for _, (min_f, max_f, min_c, max_c) in no:
        ax.add_patch(Rectangle((min_c, min_f), max_c - min_c, max_f - min_f, fill=False,
                               ec="#ff9f1c", lw=1.5, ls="--"))
    for _, (min_f, max_f, min_c, max_c) in letras:
        ax.add_patch(Rectangle((min_c, min_f), max_c - min_c, max_f - min_f, fill=False,
                               ec="#2ec4b6", lw=2.5))
    ax.set_title(f"{N_objetos} objects labelled; {len(letras)} pass the size filter (green)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "plate_size_filter.png"), dpi=100)

    n = len(Letras_3D)
    fig, ax = plt.subplots(1, n, figsize=(2.2 * n, 3.6), squeeze=False)
    for i, a in enumerate(ax[0]):
        a.imshow(Letras_3D[i].astype(np.uint8))
        a.set_title(f"Character {i + 1}")
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "plate_characters.png"), dpi=100)

    fig, ax = plt.subplots(figsize=(10, 10 * fil / col + 0.6))
    ax.imshow(imagen)
    for (letra, (min_f, max_f, min_c, max_c)), (x, y, r) in zip(letras, centros):
        ax.add_patch(Rectangle((min_c, min_f), max_c - min_c, max_f - min_f, fill=False,
                               ec="#2ec4b6", lw=2))
        ax.add_patch(Rectangle((x - r, y - r), 2 * r, 2 * r, color="red"))
    ax.set_title(f"{len(letras)} characters and their centroids")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "plate_result.png"), dpi=100)


if __name__ == "__main__":
    main()
