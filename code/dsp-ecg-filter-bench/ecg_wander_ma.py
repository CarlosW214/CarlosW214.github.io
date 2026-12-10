"""
ecg_wander_ma.py - first look: ECG + slow baseline wander, smoothed with a 10-point moving average
(Python port of ECG.m)

What it does
    Loads 2 s of ECG-ID record 1 (500 Hz), z-scores it, adds a slow sinusoidal
    baseline wander (0.9 * sin(2*pi*k/3 + pi/2) with k = -2..2, i.e. about
    0.67 Hz over the 2 s) and applies a 10-point moving average with
    filter(ones(1,10)/10, 1, x). Plots the signals and their spectra.
    A moving average is a low-pass filter, so it smooths the trace but leaves
    the sub-1 Hz wander in place; the later scripts of the assignment switch to
    60 Hz hum, which a low-pass can remove.

How to run
    python ecg_wander_ma.py
    python ecg_wander_ma.py --n 20 --save out/

Inputs
    data/rec_1m.mat (PhysioNet ECG-ID Database, see README).

Fixes
    * The time axis was linspace(-2, 10, N): 12 "seconds" for 2 s of data. It is now n/fs.
    * The "filtered" spectrum was computed from the FFT of the clean ECG
      (ECG_fft_2) instead of the filtered one (ECF_F1). It now shows the filtered signal.
"""
import argparse
import numpy as np
from scipy import signal
from ecg_common import load_ecg, time_axis, plot_input, plot_result, finish


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--n", type=int, default=10, help="moving-average length")
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("ecgid_rec1", args.duration)
    N = len(ecg)
    t = time_axis(N, fs)

    k = np.linspace(-2, 2, N)
    mk = 0.9 * np.sin((2 * np.pi * k) / 3 + np.pi / 2)    # baseline wander, as in ECG.m
    noisy = ecg + mk

    b = np.ones(args.n) / args.n                            # moving-average FIR
    filtered = signal.lfilter(b, 1, noisy)

    f_w = (4 / 3) / args.duration
    print(f"Wander frequency: {f_w:.2f} Hz; moving-average gain there: "
          f"{abs(np.sum(b * np.exp(-2j * np.pi * f_w / fs * np.arange(args.n)))):.3f}")

    figs = [plot_input(t, ecg, noisy, fs, f_max=60, noise="baseline wander")]
    figs += plot_result(t, noisy, filtered, fs, f"Moving average FIR (n = {args.n})",
                        f_max=60, noise="baseline wander")
    finish(figs, args.save, "wander_ma")


if __name__ == "__main__":
    main()
