# Coin centroids from image moments

Computer Vision (Visión Artificial), UPIITA-IPN, February 2025. Carlos Lerdo.

Finds the coins in a photo taken on a white background and marks the centroid of
each one. Grayscale conversion, thresholding, the median filter and the moments are
written by hand (pixel loops and sums); only the connected-component labelling uses
a library function (`skimage.measure.label`, the equivalent of MATLAB's `bwlabel`).

Pipeline: grayscale → fixed threshold (T = 220, dark = object) → 15 × 15 median
filter → 8-connected labelling → crop each object → centroid
`x = m10 / m00`, `y = m01 / m00` → red marker → crops put back together →
markers painted over the original photo.

## Files

| File | What it is |
|---|---|
| `coin_centroids.py` | The Python version (from the notebooks `monedas_19feb.ipynb` and `Identificador_Objetos.ipynb`), cleaned. Red cross marker. |
| `coin_centroids_matlab_port.py` | Line-by-line Python port of the original MATLAB script (red 11 × 11 square marker, `imbinarize` after the median filter, objects numbered in `bwlabel` order). MATLAB was not available, so this port is what was run. |
| `matlab/Identificador_Objetos_Matlab.m`, `matlab/img_a_gris.m` | The original MATLAB files, unchanged, kept as reference. They were **not** run (no MATLAB licence); the bugs listed below are fixed in the Python port only. `act1.m` in the course folder is an identical copy. |
| `sample_coins.jpg` | Synthetic test image (rendered, not a photo) so the scripts can be run out of the box. |

## How to run

```
pip install numpy matplotlib scikit-image pillow
python coin_centroids.py sample_coins.jpg                 # figures in ./results
python coin_centroids.py photo.jpg -T 220 -k 15 --show
python coin_centroids.py mask.png -T 180 --claros         # bright objects on a dark background
python coin_centroids.py                                  # no path: file dialog (needs tkinter)
python coin_centroids_matlab_port.py sample_coins.jpg
```

Both scripts print a table with the centroid (pixels, 0-based) and the area `m00` of
every object and save three figures (pipeline, isolated coins, result). The pixel
loops are deliberate (that was the exercise): a 1.7-megapixel photo takes about a
minute. Tested with Python 3.13, NumPy 2.2, scikit-image 0.25, matplotlib 3.10, Pillow 11.

## Results on the course images

The course images (photos of euro coins downloaded from the web, with stock-photo
watermarks) are not included here.

* `monedas_2.jpg` (1335 × 1300, 8 coins): 8 objects found. The centroids are identical
  (to 0.1 px) to `skimage.measure.regionprops` run on the same mask.
* `monedas_3.jpg` (4 coins, the MATLAB input): 4 objects; same check, same result.
  The two versions agree to 0.1 px on the same image (they differ only in the
  grayscale weights, 0.2989 vs 0.299, which moves the areas by a few pixels).

## What was fixed

Notebook → `coin_centroids.py`

* **Absolute paths / file dialog only.** The image came from a Tk dialog or a hard-coded
  `G:\...` path. Now it is a command-line argument; the dialog is the fallback.
* **Median window was (k−1) × (k−1).** `bw[i-lim:i+lim, j-lim:j+lim]` is 14 × 14 for k = 15.
  With an even number of pixels the median can be 0.5, which left grey pixels that the
  labelling counts as object. Now `i+lim+1`: a real 15 × 15 window, output only 0/1.
* **Crops lost their last row and column** (`objeto[min_f:max_f, ...]`). Now inclusive.
* **Marker indices swapped.** The cross was drawn at `[x, y]` (row = x) instead of
  `[y, x]`; it only looked right because coins are round. Also clipped to the crop now,
  so a centroid near an edge cannot raise an `IndexError` or wrap around.
* **Overlapping bounding boxes erased each other** when the crops were put back
  (`imagen_normal[box] = crop * mask` overwrote the neighbour's pixels with 0).
  Now only the object's own pixels and its marker are copied.
* **RGBA (PNG) input gave an all-white result** (`Identificador_Objetos.ipynb` on a PNG
  screenshot): the alpha channel was copied as 0. Images are converted to RGB on load,
  and `img_a_gris` also accepts grayscale arrays (it crashed on 2-D input).
* Centroid coordinates are 0-based (they were 1-based, MATLAB style, and then used as
  Python indices: one pixel off). Unused moments and variables removed.

MATLAB → `coin_centroids_matlab_port.py` (fixed in the port, the `.m` files are untouched)

* `img_a_gris.m` returned an all-zero image for grayscale input (`gris = img` was
  overwritten by `gris = imgG`), and filled 2 × 2 blocks so the last row and column
  copied their neighbour. The port computes every pixel and returns grayscale input as is.
* The red square (`y-5:y+5, x-5:x+5`) is clipped to the crop (MATLAB would stop with an
  index error for a centroid near the border).
* Same overlapping-bounding-box fix as above.
* `eval` calls that created unused variables (`moneda_1`, `R_1`, ...) and the unused
  `imbinarize(img_gris/255)` were dropped.
