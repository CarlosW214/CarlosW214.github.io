"""
butterworth_notch.py - Butterworth band-stop (59-61 Hz) on an ECG with 60 Hz hum
(Python port of Butterworth_IRR.m)

What it does
    Loads 2 s of AHA record 0001 (250 Hz), adds a 0.2-amplitude 60 Hz sine and
    removes it with butter(4, [59 61]/(fs/2), 'stop') - an 8th-order band-stop -
    applied forward and backward (filtfilt, zero phase). Prints the filter as
    second-order sections and their gain.

How to run
    python butterworth_notch.py
    python butterworth_notch.py --order 2 --bandwidth 4
    python butterworth_notch.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).

Fix: the MATLAB script printed `sos` and `g` without ever computing them, so it
stopped with "Unrecognized function or variable 'sos'". They are now computed
from (b, a) with tf2sos, as the coefficient script did.
"""
import argparse
import numpy as np
from scipy import signal
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--order", type=int, default=4, help="N passed to butter (band-stop order is 2N)")
    ap.add_argument("--fc", type=float, default=60.0)
    ap.add_argument("--bandwidth", type=float, default=2.0)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", args.duration)
    noisy, t = add_hum(ecg, fs)

    fc_low = args.fc - args.bandwidth / 2
    fc_high = args.fc + args.bandwidth / 2
    b, a = signal.butter(args.order, [fc_low / (fs / 2), fc_high / (fs / 2)], btype="bandstop")
    filtered = signal.filtfilt(b, a, noisy)

    sos = signal.tf2sos(b, a)
    g = sos[0, 0]
    sos_norm = sos.copy(); sos_norm[0, :3] /= g      # MATLAB [sos, g] = tf2sos(b, a) form
    np.set_printoptions(precision=6, suppress=True)
    print("SOS matrix:"); print(sos_norm)
    print("Gain:"); print(g)
    print(f"Largest pole magnitude: {np.abs(np.roots(a)).max():.6f}")
    _, h = signal.freqz(b, a, worN=[args.fc], fs=fs)
    att = -20 * np.log10(max(abs(h[0]), 1e-15))
    if att > 100:
        print(f"Attenuation at {args.fc:g} Hz: > 100 dB (a zero of the filter sits on {args.fc:g} Hz)")
    else:
        print(f"Attenuation at {args.fc:g} Hz, one pass: {att:.1f} dB (filtfilt doubles it)")

    figs = [plot_input(t, ecg, noisy, fs)]
    figs += plot_result(t, noisy, filtered, fs, "Butterworth band-stop")
    finish(figs, args.save, "butterworth")


if __name__ == "__main__":
    main()
