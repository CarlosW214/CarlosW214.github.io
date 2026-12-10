"""
biquad_notch_ecg.py - the microcontroller's 60 Hz biquad notch tested on a real ECG
(Python port of ECG60.m)

What it does
    Takes the two biquad sections of the 60 Hz notch (designed for fs = 500 Hz
    and used on the microcontroller), runs them in cascade, causally, on AHA
    record 0001 with a 0.2-amplitude 60 Hz sine added, and plots the result.

How to run
    python biquad_notch_ecg.py                  2 s, as in the original
    python biquad_notch_ecg.py --duration 8     long enough to see the notch settle
    python biquad_notch_ecg.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).

Fixes
    * The record is sampled at 250 Hz, but the script set fs = 500 (the rate the
      coefficients were designed for), so the ECG played at double speed. The
      record is now resampled to 500 Hz first (scipy.signal.resample_poly).
    * linspace(0, 2, 1000) made the hum 60.06 Hz instead of 60 Hz. This notch is
      only about 0.35 Hz wide, so that was enough to drop its attenuation from
      37 dB to 13 dB. The time axis is now n/fs.
    * The figure title said "Filtro de Media Movil FIR" (copied from another script).
"""
import argparse
import numpy as np
from scipy import signal
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish

# Notch coefficients, MCU convention: y = b0 x + b1 x1 + b2 x2 + a1 y1 + a2 y2
b0_1, b1_1, b2_1 = 0.9969833987043458, -1.453885563992101, 0.9969833987043456
a1_1, a2_1 = 1.4540137857867534, -0.9969785510519775
b0_2, b1_2, b2_2 = 1, -1.458284627288211, 0.9999999999999998
a1_2, a2_2 = 1.458149770368452, -0.9969882464010507

# MATLAB: [b1, a1] = deal([b0_1 b1_1 b2_1], [1 -a1_1 -a2_1]) - the signs flip for filter()
b1, a1 = [b0_1, b1_1, b2_1], [1, -a1_1, -a2_1]
b2, a2 = [b0_2, b1_2, b2_2], [1, -a1_2, -a2_2]

FS = 500  # rate the coefficients were designed for


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--duration", type=float, default=2.0, help="seconds (the record has 10)")
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg250, fs_rec = load_ecg("aha0001", args.duration)
    ecg = signal.resample_poly(ecg250, FS // fs_rec, 1)     # 250 Hz -> 500 Hz
    noisy, t = add_hum(ecg, FS)

    stage1 = signal.lfilter(b1, a1, noisy)
    filtered = signal.lfilter(b2, a2, stage1)

    sos = np.array([b1 + a1, b2 + a2], dtype=float)
    p = np.concatenate([np.roots(a1), np.roots(a2)])
    print(f"Largest pole magnitude: {abs(p).max():.6f}")
    for f in (59.5, 59.9, 60.0, 60.06, 60.1, 60.5):
        _, h = signal.sosfreqz(sos, worN=[f], fs=FS)
        print(f"|H({f:6.2f} Hz)| = {20 * np.log10(abs(h[0])):7.2f} dB")
    hum = 0.2 * np.sin(2 * np.pi * 60 * t)
    res = signal.sosfilt(sos, hum)
    for k in range(int(args.duration)):
        seg = res[k * FS:(k + 1) * FS]
        print(f"residual hum, second {k}-{k + 1}: peak {abs(seg).max():.3f} (input 0.200)")

    figs = [plot_input(t, ecg, noisy, FS)]
    figs += plot_result(t, noisy, filtered, FS, "Biquad notch 60 Hz (2 sections)")
    finish(figs, args.save, "biquad_notch")


if __name__ == "__main__":
    main()
