# Real-time ECG / EMG / EEG monitor over serial

Coursework for **Biological Signal Processing**, UPIITA-IPN, 6th semester (July 2025;
the EEG script was last edited in October 2025).

A microcontroller board digitises one biosignal and streams it to the PC over USB serial,
one text line per sample (`"a,b\n"`, 115200 baud; the scripts use the second value as the
raw sample). Python filters every sample as it arrives, keeping the filter state between
samples, and shows the signal live with Matplotlib:

| Script | Original | Signal | fs | Processing |
|---|---|---|---|---|
| `ecg_monitor.py` | `ECG.py` | ECG | 500 Hz | Butterworth band-pass 0.1–100 Hz (3rd order) → Pan-Tompkins (low-pass, high-pass, derivative, 2nd derivative, squaring, 20-sample moving-window integral) → fixed threshold + 70 ms refractory → R-R interval → BPM, "bradycardia / normal / tachycardia" |
| `emg_monitor.py` | `EMG.py` | EMG | 1000 Hz | Butterworth band-pass 50–150 Hz (4th order) → every second: Hamming window + FFT, energy 80–250 Hz → relaxed / pronation / contraction → sends `'A'`, `'C'` or `'B'` back to the board |
| `eeg_monitor.py` | `beta.py` + `Alfa.py` | EEG | 250 Hz | Butterworth band-pass, beta 13–30 Hz (or alpha 8–13 Hz with `--band alpha`), 4th order → every second: band energy; beta > 1e6 → "High attention" |
| `replay_serial.py` | *(new)* | — | — | stand-in for `serial.Serial` that replays a CSV file or a synthetic signal at real speed |

The thresholds (MWI 45 000, EMG energies, EEG 1e6) were tuned by hand on the original
electrodes and amplifier; with other hardware they have to be re-tuned.

## How to run

```
pip install numpy scipy matplotlib pyserial
python ecg_monitor.py --port COM8                 # Windows; /dev/ttyACM0 on Linux
python emg_monitor.py --port COM8 --baud 115200
python eeg_monitor.py --port COM4 --band beta
```

Without hardware (no serial port is opened):

```
python ecg_monitor.py --replay data/aha0001_ecg_500hz.csv
python emg_monitor.py --replay synthetic-emg
python eeg_monitor.py --replay synthetic-eeg
```

`--threshold` changes the ECG detection threshold. Tested with Python 3.13, NumPy 2.2,
SciPy 1.15, Matplotlib 3.10.

The board firmware is not part of this folder (it was not in the course files). On the
PC side nothing depends on it beyond the line format above; `og.py`, an earlier version
of the ECG monitor, labelled the first value "filtered" (filtered on the board) and the
second "raw".

## What was run and what was not

* **Not run: the live serial path.** No board was available; no serial port was opened.
* **ECG:** the processing of `ecg_monitor.py` (same functions, called sample by sample)
  was run on the **annotated 30 minutes of AHA record 0001** (2 278 reference beats: 2 164
  normal, 114 PVCs), resampled to 500 Hz and scaled to 1 mV = 60 units so the R waves fill
  the ±100 range of the original plots. With the original threshold of 45 000 and a
  ±150 ms matching window (after removing the constant 78 ms detection delay):
  **2 277 of 2 278 beats detected, 2 false detections** (the missed beat was a PVC). Median
  heart rate from the detections 71.9 BPM vs 72.1 BPM from the annotations.
  The GUI loop (`update()` with the replay port) was also run headless and the
  figure saved.
* **EMG / EEG:** no recordings were available, so `replay_serial.py` builds **synthetic test
  signals** (band-limited noise bursts for EMG; 10 Hz and 20 Hz bursts plus 60 Hz and
  noise for EEG) whose amplitudes were chosen to fall in each class. They test the code
  path (filter → FFT energy → thresholds → command), not the physiology.
  Result: EMG classified relaxed / contraction / pronation in the right seconds and sent
  `A`, `B`, `C`; EEG beta energy crossed 1e6 only during the 20 Hz burst.

## Fixes

| Original | Problem | Fix | How it was checked |
|---|---|---|---|
| `ECG.py`, `EMG.py`, `beta.py`, `Alfa.py`, `P3.py` | serial port hard-coded (`COM8` / `COM4`) | `--port` and `--baud` options; `--replay` for testing without hardware | — |
| same files | the line buffer was only cleared after a parse error, so each new line was glued to the old ones: with integer data the same wrong value (e.g. `100501`) repeats forever; with decimals every other sample is lost | each complete line is parsed on its own; partial lines (read timeout) wait for the rest | 3 500 replayed lines → 3 500 identical samples in all three scripts; a line split in two by a timeout is joined; a malformed line is skipped. The original logic, run on `100, 101, 102…`, gives `100, 100501, 100501…` |
| `ECG.py` | Pan-Tompkins high-pass written as `32x[n−16] − y[n−1] + x[n] − x[n−32]`: transfer function (1 + 32z⁻¹⁶ − z⁻³²)/(1 + z⁻¹), a pole on the unit circle at z = −1 and a gain of 16 at DC, so it was not a high-pass | `y[n] = y[n−1] + (−x[n] + 32x[n−16] − 32x[n−17] + x[n−32]) / 2`: zero gain at DC; the /2 keeps the pass-band gain at 16 as before, so the threshold keeps its scale | frequency response plotted; on the 30 min record: 2 276 → 2 277 of 2 278 beats, same false detections (the band-pass in front hid most of the error) |
| `ECG.py` | heart rate from `time.time()` between detections: samples arrive in bursts every 20 ms frame, so the interval carried the serial/plot latency (and is meaningless in a replay) | R-R from the sample counter: `(idx − last_idx) / fs` | median 71.9 vs 72.1 BPM reference |
| `Alfa.py` | named alpha but a copy of the beta script (13–30 Hz, "ONDA BETA") | merged with `beta.py` into `eeg_monitor.py --band alpha` (8–13 Hz); no alpha threshold existed, so only the energy is printed | synthetic 10 Hz burst raises the alpha energy by two to three orders of magnitude |
| `beta.py` | plot title said "Beta: 12–40 Hz", filter is 13–30 Hz | title from the actual band | — |
| `P3.py` (not published) | combined ECG/EMG/EEG version switched with keys 1-2-3; `b`, `a`, `z_state` did not exist until a key was pressed, so every sample raised `NameError`, hidden by `except Exception` | not published: the separate scripts are later and more complete (EMG pronation class, commands to the board) | — |

## Data

`data/aha0001_ecg_500hz.csv` (220 KB): 60 s of **AHA Database Sample Excluded Record**,
record 0001, lead 1, 150:00–151:00 (start of the annotated part), read from the original
WFDB files (format 212, 250 Hz, 400 adu/mV), resampled to 500 Hz and stored as
mV × 60. PhysioNet, DOI [10.13026/C27P4P](https://doi.org/10.13026/C27P4P), Open Data
Commons Attribution License v1.0. Anonymised public research data.
