# ECG digital-filter bench (Python port of a MATLAB assignment)

Coursework for **Biological Signal Processing** (Procesamiento de Señales Biológicas),
UPIITA-IPN, 6th semester. Assignment "Tarea 1 – Filtros digitales", individual, handed in
on 27 May 2025.

A real ECG from PhysioNet gets a synthetic 60 Hz mains hum (amplitude 0.2 on the
z-scored signal), and the same 2 s segment is cleaned with different digital filters so
they can be compared in time and frequency:

| Script | Original | Filter |
|---|---|---|
| `ma_fir.py` | `ECG_MediaMovil.m` | moving-average FIR, M points |
| `exp_smoothing_iir.py` | `IRR_suvizadoExponencial.m` | exponential smoothing, 1st-order IIR (α = 0.1) |
| `butterworth_notch.py` | `Butterworth_IRR.m` | Butterworth band-stop 59–61 Hz, 8th order, `filtfilt` |
| `chebyshev.py` | `Chebyshev_I.m` | Chebyshev type I (1 dB ripple) or type II (40 dB stop band) low-pass, 4th order, 50 Hz, `filtfilt` |
| `fir_hamming.py` | `FIR_VentanaHamming.m` | windowed-sinc FIR low-pass, 89 taps, Hamming window |
| `biquad_notch_ecg.py` | `ECG60.m` | the two-biquad 60 Hz notch used on the microcontroller (fs = 500 Hz) |
| `notch_biquad_coeffs.py` | `hhhhhhhhhh.m` | designs a 60 Hz Butterworth band-stop and prints its biquad coefficients |
| `ecg_wander_ma.py` | `ECG.m` | first look: ECG + slow baseline wander, 10-point moving average |
| `ecg_spectrum.py` | `jjjj.m` | an ECG record and its FFT |
| `compare_filters.py` | *(new)* | all filters side by side: responses, stability, hum left, ECG change |
| `ecg_common.py` | *(shared preamble)* | load / z-score / add hum / FFT / the common figure layout |

## About the port

The work was done in MATLAB. There is no MATLAB licence on the machine used to
prepare this portfolio, so every script was translated to Python (NumPy, SciPy,
Matplotlib) with the same signals, filter specifications and figure layout, and the
Python versions are the ones that were run and checked. `input()` prompts became
command-line options. The repeated preamble of the MATLAB scripts lives once in
`ecg_common.py`. MATLAB → SciPy equivalents used: `butter`, `cheby1`, `cheby2`,
`filtfilt`, `filter` → `lfilter`, `fir1(N-1, Wn, hamming(N))` → `firwin(N, Wn, window="hamming")`,
`tf2sos`, `std` → `np.std(ddof=1)`. Note that MATLAB's and SciPy's `filtfilt` pad the
ends differently, so the first and last few samples are not bit-identical.

The original `.m` files are in [`matlab/`](matlab/) for reference, **unchanged** (they
were not re-run; the fixes below are applied in the Python port only).
`hhhhhhhhhh.m` and `jjjj.m` were renamed `notch_coeffs.m` and `ecg_spectrum.m`. To run
them, put them in the same folder as the `.mat` files from `data/`.

## How to run

```
pip install numpy scipy matplotlib
python ma_fir.py                  # M = 4; --order 8 for another window
python exp_smoothing_iir.py       # --alpha 0.1
python butterworth_notch.py
python chebyshev.py               # --type 2 for type II
python fir_hamming.py             # --fc 60 reproduces the original cut-off
python biquad_notch_ecg.py --duration 8
python ecg_wander_ma.py
python ecg_spectrum.py
python notch_biquad_coeffs.py
python compare_filters.py
```

Every plotting script accepts `--save DIR` to write PNGs instead of opening windows.
Tested with Python 3.13, NumPy 2.2, SciPy 1.15, Matplotlib 3.10.

## Results (from `compare_filters.py`)

Measured between 2 s and 8 s of the 10 s record, so start-up transients are excluded.
"Hum left" = RMS of the filtered 60 Hz sine relative to its input; "R peak" = largest
filtered ECG value relative to the clean ECG; "RMS change" = RMS difference between the
filtered and the clean ECG (z-score units, causal filters not delay-compensated except the FIR).

| Filter | max \|pole\| | Hum left | R peak | RMS change |
|---|---|---|---|---|
| Moving average, M = 4 | FIR | −26.8 dB | 87 % | 0.415 |
| Exponential smoothing, α = 0.1 | 0.900 | −22.3 dB | 41 % | 0.766 |
| Butterworth band-stop 59–61 Hz, filtfilt | 0.990 | −65.9 dB | 100 % | 0.011 |
| Chebyshev I, 50 Hz, 1 dB, filtfilt | 0.875 | −28.5 dB | 86 % | 0.155 |
| Chebyshev II, 50 Hz, 40 dB, filtfilt | 0.800 | −81.4 dB | 85 % | 0.127 |
| FIR Hamming, 89 taps, 50 Hz | FIR | −63.0 dB | 97 % | 0.040 |
| MCU biquad notch, 500 Hz (after 6 s) | 0.998 | −38.2 dB | 100 % | 0.008 |

The biquad notch is only ~0.35 Hz wide (−3 dB from about 59.81 to 60.15 Hz), so its poles
sit at |p| = 0.9985 and it takes about 5–6 s to settle; in the first second almost all
of the hum passes.

## Fixes made in the port

| Original | Problem | Fix | How it was checked |
|---|---|---|---|
| all scripts | time axis `linspace(0, duration, N)` has step `duration/(N-1)`, so the "60 Hz" hum was really 60.12 Hz (60.06 Hz at 500 Hz) | `t = n / fs` | for the narrow biquad notch this was the difference between −13 dB and −37 dB (`biquad_notch_ecg.py` prints both) |
| all scripts | ECG divided by 2000 (the gain of a Fantasia record), the AHA record's gain is 400 adu/mV | true gain used; it cancels in the z-score anyway | output identical after z-scoring |
| `Butterworth_IRR.m` | printed `sos` and `g` that were never computed → "Unrecognized function or variable 'sos'" | `[sos, g]` computed with `tf2sos` | script runs, prints 4 sections + gain; all poles inside the unit circle (max 0.990) |
| `Chebyshev_I.m` | `fs = 500` set just before the design, but the record is 250 Hz → every edge at half its frequency (50 Hz → 25 Hz) | design uses the record's fs | type I: `|H(50 Hz)|` = −1.0 dB as designed (−38 dB with the 25 Hz edge) |
| `Chebyshev_I.m` | file and variable (`Rp`) say type I but it called `cheby2`, whose 2nd argument is stop-band attenuation: the stop band (from 25 Hz) was only 1 dB down, −10.6 dB at 60 Hz | type I → `cheby1(4, 1 dB, 50 Hz)`; type II → `cheby2(4, 40 dB, 50 Hz)` (40 dB is my choice) | responses plotted; hum after filtfilt −28.5 dB / −81.4 dB |
| `FIR_VentanaHamming.m` | cut-off at 60 Hz, the frequency to remove: a window-method FIR is −6 dB at its cut-off, so the hum was only halved | default cut-off 50 Hz (`--fc 60` keeps the original) | `|H(60 Hz)|` −6.0 dB → −63.0 dB |
| `FIR_VentanaHamming.m` | overlay compared the input with an output delayed by 44 samples (176 ms) | overlay shifts the output back by (N−1)/2 | traces line up |
| `ECG_MediaMovil.m` | window length read with `input()`, value not in the report | `--order` option, default 4 (zero of the response at 62.5 Hz, −26.8 dB at 60 Hz) | prints the gain at 60 Hz |
| `ECG60.m` | used fs = 500 Hz (the rate of the notch coefficients) on a 250 Hz record → ECG at double speed | record resampled to 500 Hz with `resample_poly` | heart rate now ~72 BPM in the plots, as in the 250 Hz record |
| `ECG60.m` | figure title "Filtro de Media Movil FIR" (copied) | "Biquad notch 60 Hz" | — |
| `ECG.m` | time axis `linspace(-2, 10, N)` (12 s for 2 s of data) | `t = n / fs` | — |
| `ECG.m` | "filtered" spectrum computed from the clean ECG's FFT | uses the filtered signal | spectrum now differs from the input |
| `jjjj.m` | fs = 250 Hz for an ECG-ID record (500 Hz): "5 s" was 10 s and frequencies read half | fs = 500 Hz | ECG-ID page states 500 Hz |

## Data

`data/` holds two 10 s MATLAB exports from PhysioNet (10 KB each):

* `0001m.mat` – **AHA Database Sample Excluded Record**, record 0001, both leads, 250 Hz,
  400 adu/mV. PhysioNet, DOI [10.13026/C27P4P](https://doi.org/10.13026/C27P4P),
  Open Data Commons Attribution License v1.0.
* `rec_1m.mat` – **ECG-ID Database**, person 01, record 1, lead I, 500 Hz, 200 adu/mV.
  PhysioNet, DOI [10.13026/C2J01F](https://doi.org/10.13026/C2J01F), Open Data Commons
  Attribution License v1.0. Original publication: Lugovaya T.S., *Biometric human
  identification based on electrocardiogram*, Master's thesis, Electrotechnical
  University "LETI", Saint-Petersburg, 2005.

Both are anonymised public research records.
