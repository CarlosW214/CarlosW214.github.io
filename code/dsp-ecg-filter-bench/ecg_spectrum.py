"""
ecg_spectrum.py - an ECG record and its magnitude spectrum
(Python port of jjjj.m)

What it does
    Plots the first 5 s of ECG-ID record 1 and the magnitude of its FFT up to fs/2.

How to run
    python ecg_spectrum.py
    python ecg_spectrum.py --seconds 10 --save out/

Inputs
    data/rec_1m.mat (PhysioNet ECG-ID Database, see README).

Fix: the MATLAB script used fs = 250, but ECG-ID records are sampled at 500 Hz,
so it took 10 s of signal for "5 s" and every frequency read half its true value.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from ecg_common import DATA, finish

FS = 500  # ECG-ID Database sampling rate


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--save", help="folder to save the figure instead of showing it")
    args = ap.parse_args()

    y = sio.loadmat(DATA / "rec_1m.mat")["val"].astype(float).T / 200   # adu -> mV (gain 200)
    segment = y[: int(args.seconds * FS), 0]

    N = len(segment)
    Y = np.fft.fft(segment)
    f = np.arange(N) * (FS / N)
    mag = np.abs(Y) / N

    fig, ax = plt.subplots(2, 1, figsize=(10, 7))
    ax[0].plot(np.arange(N) / FS, segment)
    ax[0].set_title(f"ECG signal (first {args.seconds:g} seconds)")
    ax[0].set_xlabel("Time [s]"); ax[0].set_ylabel("Amplitude [mV]")
    ax[1].plot(f[: N // 2], mag[: N // 2])
    ax[1].set_title("Magnitude spectrum of the ECG")
    ax[1].set_xlabel("Frequency [Hz]"); ax[1].set_ylabel("Magnitude")
    for a in ax:
        a.grid(True)
    fig.tight_layout()
    finish([fig], args.save, "spectrum")


if __name__ == "__main__":
    main()
