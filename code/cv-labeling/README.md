# Connected-component labelling written by hand

Computer Vision (Visión Artificial), UPIITA-IPN, February–March 2025. Carlos Lerdo.

The other exercises of the course label objects with `skimage.measure.label` (MATLAB's
`bwlabel`). These two scripts do the labelling by hand, to see how it works:

| Script | Algorithm | Checked on |
|---|---|---|
| `connectivity_4_vs_8.py` | Raster scan with 4- or 8-connectivity, equivalence table and a second pass (from `conectividad8.ipynb`) | sunflower photo, T = 160: 112 regions with 4-connectivity, 67 with 8-connectivity |
| `iterative_labeling.py` | Iterative algorithm from Haralick & Shapiro, *Computer and Robot Vision* vol. 1: one label per pixel, then top-down and bottom-up passes that propagate the smallest label until nothing changes (from `Pruebas.ipynb`) | coin mask (T = 230, 15 × 15 median): 8 regions in 2 iterations; sunflower: 67 regions in 4 iterations |

Both scripts compare their result with `skimage.measure.label` and print whether the
partition is identical (same regions, not only the same count). It was identical in
every case above.

## How to run

```
pip install numpy matplotlib scikit-image pillow
python connectivity_4_vs_8.py ../cv-segmentation/sample_plate.jpg -T 150
python connectivity_4_vs_8.py photo.jpg -T 160 --zoom 10 80 60     # plus an enlarged window
python iterative_labeling.py ../cv-coins/sample_coins.jpg -T 220 -k 15
python iterative_labeling.py photo.jpg -T 160 -k 1                 # k = 1: no median filter
```

Dark pixels (gray < T) are the objects. Pure Python loops: the 1.7-megapixel coin photo
takes about a minute (most of it in the median filter). The images used in the course
(a sunflower and euro coins from the web) are not included. Tested with Python 3.13,
NumPy 2.2, scikit-image 0.25, matplotlib 3.10, Pillow 11.

## What was fixed

`conectividad8.ipynb` → `connectivity_4_vs_8.py`

* **`label=+1` instead of `label+=1`**: every new 4-connected region got label 1, and the
  4- and 8-connectivity masks shared one counter. On the sunflower the notebook produced
  2 distinct labels with 4-connectivity and 1 with 8-connectivity.
* **No equivalences**: a single scan cannot merge two parts of a U-shaped region that
  started with different labels. The scan now records which labels meet at each pixel
  (a small union-find table) and a second pass gives every pixel the label of its class,
  numbered 1..N.
* The image border was skipped (`range(1, fil-1)`); the image is now padded with zeros.
* Label images are shown with random colours (with `cmap='gray'` almost all regions
  looked the same); `plt.figure` without parentheses removed.

`Pruebas.ipynb` → `iterative_labeling.py`

* **Bottom-up pass used the wrong neighbours.** Both passes used the left pixel and the
  row above, so labels could never travel up or to the left: the notebook found 279
  regions on the 8-coin mask and 194 on the sunflower (instead of 8 and 67). As in the
  book's pseudocode, the bottom-up pass now uses the right pixel and the row below.
* **Number of objects = largest label.** After convergence the labels are not consecutive
  (the notebook printed "654425 objects" and the next cell crashed on an empty label). The
  labels are now renumbered 1..N.
* Median window was 14 × 14 for k = 15 (same fix as in the other exercises).
