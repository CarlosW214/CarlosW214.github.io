"""
exp_smoothing_iir.py - exponential smoothing (1st-order IIR) on an ECG with 60 Hz hum
(Python port of IRR_suvizadoExponencial.m)

What it does
    Loads 2 s of AHA record 0001 (250 Hz), adds a 0.2-amplitude 60 Hz sine and
    applies  y[n] = alpha*x[n] + (1 - alpha)*y[n-1],  y[0] = x[0].
    Small alpha smooths more but lags more and flattens the QRS.

How to run
    python exp_smoothing_iir.py               alpha = 0.1 (as in the assignment)
    python exp_smoothing_iir.py --alpha 0.5
    python exp_smoothing_iir.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).
"""
import argparse
import numpy as np
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish


def exp_smoothing(x, alpha):
    y = np.zeros_like(x)
    y[0] = x[0]
    for n in range(1, len(x)):
        y[n] = alpha * x[n] + (1 - alpha) * y[n - 1]
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", args.duration)
    noisy, t = add_hum(ecg, fs)
    filtered = exp_smoothing(noisy, args.alpha)

    a = args.alpha
    H60 = abs(a / (1 - (1 - a) * np.exp(-2j * np.pi * 60 / fs)))
    print(f"alpha = {a}: pole at z = {1 - a:.2f}, gain at 60 Hz = {H60:.3f} ({20 * np.log10(H60):.1f} dB)")

    figs = [plot_input(t, ecg, noisy, fs)]
    figs += plot_result(t, noisy, filtered, fs, f"Exponential smoothing (alpha = {a})")
    finish(figs, args.save, "exp_smoothing")


if __name__ == "__main__":
    main()
