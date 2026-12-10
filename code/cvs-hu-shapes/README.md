# Shape recognition with Hu moments (conveyor sorter + exam)

Coursework for **Computer Vision (Visión Artificial)**, UPIITA-IPN, 6th semester (June 2025).

Five paper shapes (triangle, cross, square, star, lightning bolt) are recognised from their
silhouette with the 7 Hu invariant moments, computed by hand from the image moments, and a
nearest-mean classifier with Euclidean distance. The same features are used in two programs:

- **`conveyor_sorter.py`**: a camera above a conveyor belt looks at the largest object; if it
  is not close to any known shape it is reported as deformed and the script sends `0` to an
  Arduino (remove the piece), otherwise `1`.
- **`classify_photo.py`**: practical exam, finds and names every shape in a still photo.

## Files

| File | What it is |
|---|---|
| `hu_features.py` | Binarization, object isolation, Hu moments (shared by the scripts). `--selftest` compares with OpenCV. |
| `build_reference.py` | Builds `hu_reference.csv` from the template images (replaces copying values from `prueba 2.py` by hand). |
| `classify_photo.py` | Exam: classify all the shapes in a photo (from `exame1.py`). |
| `conveyor_sorter.py` | Live camera → classification → Arduino (from `hu/P2V1Arduino.py`). |
| `evaluate_exam.py` | *Added for the portfolio:* scores `classify_photo.py` on the 7 exam photos. |
| `templates/` | 24 silhouettes (480×640) captured with the conveyor camera, 4–5 per class. |
| `samples/` | The 7 exam photos (1280×960). |
| `hu_reference.csv` | Output of `build_reference.py`. |

## How to run

```bash
pip install opencv-python numpy scikit-image pyserial

python hu_features.py --selftest              # check the Hu formulas against cv2.HuMoments
python build_reference.py                     # templates/ -> hu_reference.csv
python classify_photo.py samples/*.jpeg --out results/
python evaluate_exam.py                       # accuracy on the exam photos
python conveyor_sorter.py --source templates/ --no-gui     # offline test, no hardware
python conveyor_sorter.py --camera 2 --port COM4            # original setup (Arduino at 115200 baud)
```

`conveyor_sorter.py` options: `--T` threshold (200), `--u` rejection distance (6.0),
`--save DIR`, `--max-frames N`. Without `--port` the 1/0 values are only printed.

## Method

1. Grayscale, fixed threshold (180 for the photos, 200 on the belt), 2 erosions with a 3×3 mask.
2. Connected components (4-connectivity). Conveyor: keep the largest object; photo: crop every object.
3. Raw moments `m_pq` → central moments `u_pq` → normalized `eta_pq = u_pq / m00^(1+(p+q)/2)` →
   the 7 Hu invariants → `|log|H||`.
4. Reference: mean Hu vector of each class over the templates.
5. Class = smallest Euclidean distance. Conveyor only: if the centroid is outside the belt area
   (150 < X < 390, 68 < Y < 450 px) the piece is ignored; if every distance is larger than `u`,
   the piece is "Deforme" and `0` is sent.

## What was fixed

| Problem | Fix |
|---|---|
| Hu formula typos, different in each script: `u_12` used `m_01` instead of `m_10`; `Hu[3]` used `eta30` instead of `eta03`; `Hu[6]` used `eta30` for `eta03` and `(3*eta30+eta12)**2` instead of `3*(eta30+eta12)**2`. | One corrected implementation in `hu_features.py`; matches `cv2.HuMoments` to 1e-10 (`--selftest`). |
| Centroid truncated with `int()` before the central moments (`P2V1Arduino.py`, `Examen_2.py`, `prueba 2.py`): third-order moments of the same shape changed from frame to frame. | Centroid kept as a float. |
| `P2V1Arduino.py`: with the old features every template was farther than `u = 2.2` from every class, so every piece was "Deforme". | Features fixed; reference rebuilt; default `u = 6.0` (largest leave-one-out distance of a correct template was 5.78). Tune it on the real belt. |
| `P2V1.py` did not run (`directory=` left unfinished, SyntaxError) and wrote `cruz_5.png` on every frame, which is why `cruz_5.png` is a meaningless blob. | Final version is `P2V1Arduino.py`; `cruz_5.png` is left out of the templates. |
| Reference values pasted by hand into `hu_m*.csv` / into the exam script, computed with different formula versions. | `build_reference.py` writes the CSV from the template images. |
| `Examen_2.py` divided a boolean mask by 255, which scales `eta_pq` and shifts the log features. | Masks are converted to 0/1 before computing the moments. |
| Absolute paths (`G:\My Drive\...`), fixed COM port and camera, list comprehension over every pixel to isolate the largest object (slow). | Arguments and relative paths; `np.where` for the isolation. |

## Results (verified by running the code)

- Exam photos (34 shapes; one bent piece in photo 8 excluded): **30/34 correct**. The 4 errors:
  3 stars classified as crosses, 1 cross classified as a triangle.
- Templates, leave-one-out (each template classified with the means of the other 23): **22/24**.
- The original exam scripts on the same 7 photos: `exame1.py` 0/34, `Examen_2.py` 22/34
  (17/29 without photo 5, the photo its reference values came from).
- Conveyor sorter offline on the templates: shapes in the belt area are named and `1` is sent;
  a round blob (`hu/circle.png`) is rejected (distance 6.54 > 6.0) and `0` is sent.
- **Not run:** live camera, Arduino and conveyor (no hardware). The Arduino sketch was not in
  the project folder. The last reference file used in class (`hu_m2.csv`) included a heart shape
  whose template images are not in the folder, so it could not be rebuilt.

A quick experiment (not in the scripts): dividing each Hu component by its standard deviation
over the templates before the distance gives 33/34 on the photos and 24/24 leave-one-out.
