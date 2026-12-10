"""
chebyshev.py - Chebyshev type I or type II low-pass (50 Hz) on an ECG with 60 Hz hum
(Python port of Chebyshev_I.m)

What it does
    Loads 2 s of AHA record 0001 (250 Hz), adds a 0.2-amplitude 60 Hz sine and
    filters it with a 4th-order Chebyshev low-pass at 50 Hz, forward and
    backward (filtfilt, zero phase):
        type 1: cheby1(4, Rp = 1 dB pass-band ripple, 50 Hz)
        type 2: cheby2(4, Rs = 40 dB stop-band attenuation, stop band from 50 Hz)
    The report shows both types.

How to run
    python chebyshev.py                 type I
    python chebyshev.py --type 2        type II
    python chebyshev.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).

Fixes
    * The MATLAB script set fs = 500 just before the design, but the record is
      sampled at 250 Hz, so fc/(fs/2) put the cut-off at 25 Hz instead of 50 Hz.
    * The file is called Chebyshev_I and its parameter Rp (pass-band ripple),
      but it called cheby2, whose second argument is the stop-band attenuation:
      the stop band was only 1 dB down. Type I now uses cheby1 with Rp = 1 dB;
      type II uses cheby2 with Rs = 40 dB (my value; the original used 1).
"""
import argparse
import numpy as np
from scipy import signal
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--type", type=int, choices=[1, 2], default=1)
    ap.add_argument("--order", type=int, default=4)
    ap.add_argument("--fc", type=float, default=50.0, help="cut-off (type I) or stop-band edge (type II), Hz")
    ap.add_argument("--rp", type=float, default=1.0, help="type I pass-band ripple (dB)")
    ap.add_argument("--rs", type=float, default=40.0, help="type II stop-band attenuation (dB)")
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", args.duration)   # fs = 250 Hz, the rate of the record
    noisy, t = add_hum(ecg, fs)

    if args.type == 1:
        b, a = signal.cheby1(args.order, args.rp, args.fc / (fs / 2), btype="low")
        name = f"Chebyshev type I ({args.rp:g} dB ripple)"
    else:
        b, a = signal.cheby2(args.order, args.rs, args.fc / (fs / 2), btype="low")
        name = f"Chebyshev type II ({args.rs:g} dB stop band)"
    filtered = signal.filtfilt(b, a, noisy)

    print(f"Largest pole magnitude: {np.abs(np.roots(a)).max():.4f}")
    for f in (10, 25, 40, 50, 60):
        _, h = signal.freqz(b, a, worN=[f], fs=fs)
        print(f"|H({f:>2} Hz)| one pass = {20 * np.log10(abs(h[0])):7.2f} dB")

    figs = [plot_input(t, ecg, noisy, fs)]
    figs += plot_result(t, noisy, filtered, fs, name)
    finish(figs, args.save, f"chebyshev{args.type}")


if __name__ == "__main__":
    main()
