# Plate characters and a mammogram mass: segmentation with a size filter

Computer Vision (Visión Artificial), UPIITA-IPN, February–March 2025. Team 7; report
"Detección de Letras y Segmentación de Tumor" (1 March 2025).

The pipeline of the coin exercise (own grayscale function, fixed threshold, hand-written
median filter, 8-connected labelling, centroid from the raw moments) applied to two
new images. Labelling finds many more objects than wanted, so a rule on the size of
each object's bounding box keeps only the interesting ones.

| Script | Threshold | Median | Size filter | Course image |
|---|---|---|---|---|
| `plate_characters.py` | dark < 150 | 15 × 15 | height > 70 px and width < 700 px | plate photo, 960 × 579: 17 objects → 6 characters |
| `tumor_segmentation.py` | bright ≥ 230 | 3 × 3 | 70 px < width < 700 px | mammogram, 1296 × 728: 68 objects → 1 region |

`plate_photo.jpg` is the plate photo used in the course (from a web image search);
`sample_plate.jpg` is a synthetic plate (fictional text "CVA 214", rendered with Pillow)
for a second test. The mammogram used in the course is a web image and is not included
either: any mammogram with a bright mass will do, but T and the size limits depend on the
image.

## How to run

```
pip install numpy matplotlib scikit-image pillow
python plate_characters.py plate_photo.jpg            # figures in ./results
python plate_characters.py photo.jpg -T 150 -k 15 --min-alto 70 --max-ancho 700
python tumor_segmentation.py mammogram.jpg -T 230 -k 3
```

Each script prints how many objects were labelled and kept, and the size and centroid
of every object kept, and saves the pipeline, the size filter / region crops and the
result on the original image. Tested with Python 3.13, NumPy 2.2, scikit-image 0.25,
matplotlib 3.10, Pillow 11.

This is a classroom exercise in segmentation, not a diagnostic tool: a fixed threshold
of 230 keeps only the brightest core of the mass.

## What was fixed

* **Absolute paths** (`G:\Mi unidad\...`): the image is now a command-line argument
  (file dialog as fallback).
* **Median window was (k−1) × (k−1)**: for the plate (k = 15) a 14 × 14 window, which
  left pixels at 0.5 (visible as grey dashes in the original figure, and counted as
  object by the labelling); for the tumour (k = 3) a 2 × 2 window. Now a real k × k window.
  With the fix the plate photo still gives 17 objects → 6 characters (as in the report);
  the mammogram gives 68 objects instead of 93 and still exactly one region, with its
  centroid within 1 px of the original result.
* **Crops lost their last row and column**: bounding boxes are now inclusive.
* **Unfinished last step** (`PLacas.ipynb`): the attempt to draw the centroids back on the
  original photo crashed (`ValueError: operands could not be broadcast`) because it mixed
  the list of kept letters with the label numbers of all objects. The scripts now keep
  each object's bounding box and draw the boxes and centroids on the original image.
* Characters are listed left to right (labelling numbers them by their top pixel,
  so on the tilted plate of the report they came out right to left).
* Centroids are 0-based; dead code (`Objetos_buenos`, `Objetos_malos`, unused moments)
  removed; RGBA and grayscale inputs accepted.
