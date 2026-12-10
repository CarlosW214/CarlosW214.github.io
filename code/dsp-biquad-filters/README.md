# Biquad IIR filter cascades for ECG, EMG and EEG

Coursework for **Biological Signal Processing**, UPIITA-IPN, 6th semester (June–July 2025,
EEG script revisited in November 2025).

The filters for the biosignal channels were written as cascades of second-order sections
(biquads) in the form a microcontroller runs one sample at a time:

```
y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] + a1*y[n-1] + a2*y[n-2]
```

Here `a1` and `a2` already carry the minus sign, so they are **added**. SciPy (and MATLAB)
subtract them, so to analyse a section with `scipy.signal` it becomes
`[b0, b1, b2, 1, -a1, -a2]`. These scripts run the coefficients through that exact loop
on synthetic test signals, and check the cascade's frequency response and poles.

| Script | Original | What it checks |
|---|---|---|
| `biquad_ecg.py` | `Filter_1f.py` | ECG chain, fs = 500 Hz: band-pass 0.99–100 Hz (2 biquads) + 60 Hz notch (2 biquads) |
| `biquad_emg.py` | `Filter_1femg.py` | EMG chain, fs = 500 Hz: band-pass 20–150 Hz (4 biquads) + the same notch |
| `biquad_eeg.py` | `EEGFiltros_2.py` | EEG, fs = 250 Hz: 4-biquad band-pass (6–20 Hz, +16.9 dB) vs. a SciPy Butterworth 8–13 Hz |
| `notch_design.py` | `butterwortvh.py` | designs a 59–61 Hz Butterworth band-stop and prints its biquads in both sign conventions |
| `sos_analysis.py` | `PassBandV1.py` | full check of a 4-biquad band-pass (fs = 1000 Hz, 4–100 Hz): impulse, magnitude, phase, poles, −3 dB edges, group delay |
| `eeg_order_compare.py` | `filtros_eeg.py` | alpha-band Butterworth band-pass of order 4, 6 and 9 |

The measured band edges in the table come from `scipy.signal.sosfreqz` on the
coefficients as written. Where the original comments said something else, the comment
was corrected (see below).

## How to run

```
pip install numpy scipy matplotlib
python biquad_ecg.py
python biquad_emg.py
python biquad_eeg.py
python notch_design.py
python sos_analysis.py
python eeg_order_compare.py
```

No hardware or data files needed. Tested with Python 3.13, NumPy 2.2, SciPy 1.15,
Matplotlib 3.10. The coefficients were also checked by running the sample-by-sample loop
and `scipy.signal.sosfilt` (with the converted coefficients) on the same random input:
the outputs agree to 1e-13.

## Measured responses

| Chain | fs | −3 dB band | 60 Hz | Other | Largest \|pole\| |
|---|---|---|---|---|---|
| ECG band-pass + notch | 500 Hz | 0.99–100 Hz | −37 dB | −40 dB at 0.1 Hz, −25 dB at 200 Hz | 0.9985 |
| EMG band-pass + notch | 500 Hz | 20–150 Hz | −37 dB | −27 dB at 10 Hz, −31 dB at 200 Hz | 0.9985 |
| EEG band-pass | 250 Hz | 6–20 Hz | — | pass-band gain +16.9 dB | 0.968 |
| `sos_analysis.py` band-pass | 1000 Hz | 4–100 Hz | — | | 0.991 |

The 60 Hz notch is narrow (−3 dB from about 59.81 to 60.15 Hz), so its poles are very
close to the unit circle and it takes a few seconds to settle; see the ECG filter bench
page, where the same coefficients are tested on a real ECG.

## Fixes

| Original | Problem | Fix | How it was checked |
|---|---|---|---|
| `PassBandV1.py` | `a1, a2` written in the MCU convention but pasted into SciPy SOS rows as is → poles at −1.35, −1.72, −2.36, −2.39 (outside the unit circle); the output blew up and the plot crashed with `ValueError` | rows built as `[b0, b1, b2, 1, -a1, -a2]` | all poles inside (max 0.991); script prints the 4–100 Hz band |
| `PassBandV1.py` | called `signal.sosgroupdelay`, which SciPy does not have | group delay summed over the sections with `signal.group_delay` | runs on SciPy 1.15 |
| `passband.py` | same sign problem (poles at −2.15 and −2.29) | not published; same fix applies (it is then a 5 Hz high-pass at fs = 250 Hz) | `sosfreqz` after the fix |
| `Nochtorder_IIR.py`, `ECGFiltros.py` (same file) | in the first band-pass stage the feedback term used `y[i-2]` (the notch's output) instead of `Y_f1[i-2]` | superseded by `Filter_1f.py` (→ `biquad_ecg.py`), which has the right indices | with the bug, steady-state 60 Hz left 0.035 (vs 0.0136) and 100 Hz came out at 0.54 instead of 0.707 (−3 dB) |
| `Filter_1f.py` | test tone at 290 Hz, above Nyquist (250 Hz): it appeared aliased at 210 Hz | 200 Hz | FFT shows the tone at 200 Hz, −25 dB |
| `Filter_1f.py`, `Filter_1femg.py` | comments said "Band Pass 0.1 hz – 100 hz"; the coefficients give 0.99–100 Hz (ECG) and 20–150 Hz (EMG) | comments corrected, coefficients unchanged | `sosfreqz` |
| `Filter_1f.py`, `Filter_1femg.py` | the "frequency response" plot was the FFT of the output | added the real response of the cascade and its poles | figure |
| `EEGFiltros_2.py` | `fs = 2500`: with that rate the biquads pass 60–200 Hz and remove the 8–13 Hz test tones (−48 to −65 dB), so the method-1 plots were commented out | `fs = 250` (the rate of the live EEG monitor) → 6–20 Hz band | test tones pass; plots re-enabled |
| `filtros_eeg.py` | narrow band-pass designed as one (b, a) polynomial: order 6 has a pole at \|p\| = 1.002 (unstable) and order 9 gives a meaningless curve (peak gain 0.0002) | designed and evaluated as second-order sections (`output='sos'`, `sosfreqz`) | the three curves are proper band-passes |
| `butterwortvh.py` | unrelated Euclidean-distance snippet left at the end; `butter(order/2, ...)` with a float order | snippet removed; `order // 2` | runs; prints 87 dB at 60 Hz as before |

## Not published here

* `Filter_1.py`, `Filter_Second_order_IIR.py`, `Filter_Forth_order_IIR.py`: first exercises,
  a 2nd-order and a 4th-order Butterworth low-pass at 100 Hz (fs = 500 Hz) run with the
  same loop. Their loops start at `i = 1`, so `x[i-2]` reads the last sample of the array
  on the first step.
* `EEGFiltros_1.py`: an earlier EEG cascade, 6–14 Hz at fs = 500 Hz (+16.9 dB).
* `pp2.py`, `passband.py`: test harnesses with placeholder coefficients.
