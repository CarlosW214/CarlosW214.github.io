"""
notch_biquad_coeffs.py - Butterworth 60 Hz band-stop split into biquads, coefficients printed
(Python port of hhhhhhhhhh.m)

What it does
    Designs butter(order/2, [59 61]/(fs/2), 'stop') - a 4th-order band-stop - at
    fs = 250 Hz, splits it into two second-order sections with tf2sos and prints
    the coefficients of each stage with the overall gain folded into stage 1,
    ready to copy into a microcontroller biquad routine.

How to run
    python notch_biquad_coeffs.py
    python notch_biquad_coeffs.py --fs 500

Inputs
    None.
"""
import argparse
import numpy as np
from scipy import signal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fs", type=float, default=250.0)
    ap.add_argument("--fc", type=float, default=60.0)
    ap.add_argument("--bandwidth", type=float, default=2.0)
    ap.add_argument("--order", type=int, default=4)
    args = ap.parse_args()

    fs = args.fs
    fc_low = args.fc - args.bandwidth / 2    # 59 Hz
    fc_high = args.fc + args.bandwidth / 2   # 61 Hz
    b, a = signal.butter(args.order // 2, [fc_low / (fs / 2), fc_high / (fs / 2)], btype="bandstop")

    sos = signal.tf2sos(b, a)
    g = sos[0, 0]
    sos[0, :3] /= g                           # MATLAB [sos, g] = tf2sos(b, a)

    stages = [
        ("bq1", sos[0, :3] * g, sos[0, 4:]),  # gain folded into the first stage
        ("bq2", sos[1, :3], sos[1, 4:]),
    ]
    print(f"fs = {fs:g} Hz, stop band {fc_low:g}-{fc_high:g} Hz, gain g = {g:.10f}")
    for name, bb, aa in stages:
        print(f"{name}_b0 = {bb[0]:.10f}; {name}_b1 = {bb[1]:.10f}; {name}_b2 = {bb[2]:.10f};")
        print(f"{name}_a1 = {aa[0]:.10f}; {name}_a2 = {aa[1]:.10f};   "
              f"(MATLAB/SciPy sign; on the MCU use y += {-aa[0]:.10f}*y1 + {-aa[1]:.10f}*y2)")
    p = np.concatenate([np.roots([1, *s[4:]]) for s in sos])
    print(f"Largest pole magnitude: {abs(p).max():.6f}")


if __name__ == "__main__":
    main()
