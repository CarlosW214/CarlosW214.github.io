"""
ma_fir.py - moving-average FIR filter on an ECG with 60 Hz hum
(Python port of ECG_MediaMovil.m)

What it does
    Loads 2 s of AHA record 0001 (250 Hz), adds a 0.2-amplitude 60 Hz sine and
    smooths it with an M-point moving average:  y[n] = mean(x[n-M+1 .. n]).
    Plots signals, spectra and the overlay (same layout as the MATLAB script).

How to run
    python ma_fir.py                 M = 4
    python ma_fir.py --order 8       any window length
    python ma_fir.py --save out/     save PNGs instead of opening windows

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).

The MATLAB script asked for M with input(); the report does not record the
value used. M = 4 is the default here because at 250 Hz it puts a zero of the
response at 62.5 Hz, the closest to 60 Hz of the short windows (-26.8 dB at 60 Hz).
"""
import argparse
import numpy as np
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish


def moving_average(x, M):
    """Same loop as the MATLAB code: the first M-1 outputs stay at zero."""
    y = np.zeros_like(x)
    for n in range(M - 1, len(x)):
        y[n] = np.mean(x[n - M + 1:n + 1])
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--order", "-M", type=int, default=4, help="window length M (samples)")
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", args.duration)
    noisy, t = add_hum(ecg, fs)
    filtered = moving_average(noisy, args.order)

    H60 = abs(np.sum(np.exp(-2j * np.pi * 60 / fs * np.arange(args.order)))) / args.order
    print(f"M = {args.order}: gain at 60 Hz = {H60:.3f} ({20 * np.log10(max(H60, 1e-12)):.1f} dB)")

    figs = [plot_input(t, ecg, noisy, fs)]
    figs += plot_result(t, noisy, filtered, fs, f"Moving average FIR (M = {args.order})")
    finish(figs, args.save, "ma_fir")


if __name__ == "__main__":
    main()
