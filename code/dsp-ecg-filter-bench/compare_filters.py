"""
compare_filters.py - side-by-side check of every filter in the bench (added for the portfolio)

What it does
    Uses the same filters and parameters as the individual scripts and, for each one:
        * plots the effective magnitude response (squared for filtfilt, which runs twice)
        * checks stability (largest pole magnitude)
        * measures how much of the 60 Hz hum is left (filter the hum alone)
        * measures how much the ECG itself is changed (filter the clean ECG:
          R-peak height kept and RMS difference)
    Because the filters are linear, filtering the hum and the ECG separately
    gives exactly the two parts of filtering their sum.

How to run
    python compare_filters.py              show the figure and print the table
    python compare_filters.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from ecg_common import load_ecg, time_axis, finish
from ma_fir import moving_average
from exp_smoothing_iir import exp_smoothing
from biquad_notch_ecg import b1, a1, b2, a2


def build(fs):
    """name -> (b, a, how) ; how = 'causal' or 'filtfilt'."""
    M = 4
    f = {}
    f["Moving average, M = 4"] = (np.ones(M) / M, [1.0], "causal")
    f["Exponential smoothing, alpha = 0.1"] = ([0.1], [1, -0.9], "causal")
    b, a = signal.butter(4, [59 / (fs / 2), 61 / (fs / 2)], btype="bandstop")
    f["Butterworth band-stop 59-61 Hz (filtfilt)"] = (b, a, "filtfilt")
    b, a = signal.cheby1(4, 1, 50 / (fs / 2))
    f["Chebyshev I, 50 Hz, 1 dB (filtfilt)"] = (b, a, "filtfilt")
    b, a = signal.cheby2(4, 40, 50 / (fs / 2))
    f["Chebyshev II, 50 Hz, 40 dB (filtfilt)"] = (b, a, "filtfilt")
    f["FIR Hamming, 89 taps, 50 Hz"] = (signal.firwin(89, 50 / (fs / 2), window="hamming"), [1.0], "causal")
    return f


def run(b, a, how, x):
    return signal.filtfilt(b, a, x) if how == "filtfilt" else signal.lfilter(b, a, x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--save", help="folder to save the figure instead of showing it")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", 10.0)           # the whole 10 s record, 250 Hz
    t = time_axis(len(ecg), fs)
    hum = 0.2 * np.sin(2 * np.pi * 60 * t)
    # Measure between 2 s and 8 s: causal filters start up at the beginning and
    # filtfilt also has a transient at the end, where its backward pass starts.
    mid = slice(2 * fs, 8 * fs)

    rows = []
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, (b, a, how) in build(fs).items():
        w, h = signal.freqz(b, a, worN=4096, fs=fs)
        mag = np.abs(h) ** (2 if how == "filtfilt" else 1)
        ax.plot(w, 20 * np.log10(np.maximum(mag, 1e-8)), label=name)
        pole = np.abs(np.roots(a)).max() if len(a) > 1 else 0.0
        delay = (len(b) - 1) // 2 if name.startswith("FIR") else 0
        y_hum = run(b, a, how, hum)[mid]
        y_ecg = run(b, a, how, ecg)
        y_ecg = np.roll(y_ecg, -delay)            # line the FIR output up with its input
        seg = mid
        rows.append((name, pole,
                     20 * np.log10(np.sqrt(np.mean(y_hum ** 2)) / (0.2 / np.sqrt(2))),
                     y_ecg[seg].max() / ecg[seg].max(),
                     np.sqrt(np.mean((y_ecg[seg] - ecg[seg]) ** 2))))

    # The microcontroller notch runs at 500 Hz: record resampled, same measures.
    ecg5 = signal.resample_poly(ecg, 2, 1); fs5 = 2 * fs
    t5 = time_axis(len(ecg5), fs5); hum5 = 0.2 * np.sin(2 * np.pi * 60 * t5)
    sos = np.array([b1 + a1, b2 + a2], dtype=float)
    w, h = signal.sosfreqz(sos, worN=16384, fs=fs5)
    ax.plot(w, 20 * np.log10(np.maximum(np.abs(h), 1e-8)), "k--", label="Biquad notch (MCU coefficients, 500 Hz)")
    s5 = 6 * fs5                                  # this notch needs about 6 s to settle
    y_hum = signal.sosfilt(sos, hum5)[s5:]
    y_ecg = signal.sosfilt(sos, ecg5)
    rows.append(("Biquad notch, 500 Hz (after 6 s)",
                 max(np.abs(np.roots(a1)).max(), np.abs(np.roots(a2)).max()),
                 20 * np.log10(np.sqrt(np.mean(y_hum ** 2)) / (0.2 / np.sqrt(2))),
                 y_ecg[s5:].max() / ecg5[s5:].max(),
                 np.sqrt(np.mean((y_ecg[s5:] - ecg5[s5:]) ** 2))))

    ax.axvline(60, color="grey", lw=0.8)
    ax.set_xlim(0, 125); ax.set_ylim(-80, 5)
    ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Effective gain (dB)")
    ax.set_title("Filters of the bench (fs = 250 Hz unless noted)")
    ax.grid(True); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()

    print(f"{'filter':44s} {'max|pole|':>9s} {'hum left':>9s} {'R peak':>7s} {'RMS diff':>8s}")
    for name, pole, hum_db, rpk, rms in rows:
        print(f"{name:44s} {pole:9.4f} {hum_db:7.1f}dB {100 * rpk:6.0f}% {rms:8.3f}")
    finish([fig], args.save, "compare")


if __name__ == "__main__":
    main()
