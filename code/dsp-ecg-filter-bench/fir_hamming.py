"""
fir_hamming.py - windowed-sinc FIR low-pass (Hamming, 89 taps) on an ECG with 60 Hz hum
(Python port of FIR_VentanaHamming.m)

What it does
    Loads 2 s of AHA record 0001 (250 Hz), adds a 0.2-amplitude 60 Hz sine and
    filters it with an 89-tap linear-phase FIR low-pass designed with a Hamming
    window (MATLAB fir1(88, fc/(fs/2), 'low', hamming(89))), applied causally.
    The output is delayed by (89-1)/2 = 44 samples (176 ms); the overlay plots
    shift it back so the two traces line up.

How to run
    python fir_hamming.py              fc = 50 Hz
    python fir_hamming.py --fc 60      the original cut-off
    python fir_hamming.py --save out/

Inputs
    data/0001m.mat (PhysioNet AHA Database sample record, see README).

Fix: the original cut-off was 60 Hz, the very frequency to remove. A window-method
FIR is -6 dB at its cut-off, so the hum was only halved. With fc = 50 Hz the
transition band (about 9 Hz wide for 89 Hamming taps) ends before 60 Hz and
the hum is attenuated by about 63 dB.
"""
import argparse
import numpy as np
from scipy import signal
from ecg_common import load_ecg, add_hum, plot_input, plot_result, finish


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fc", type=float, default=50.0, help="cut-off (Hz); the original used 60")
    ap.add_argument("--taps", type=int, default=89)
    ap.add_argument("--duration", type=float, default=2.0)
    ap.add_argument("--save", help="folder to save the figures instead of showing them")
    args = ap.parse_args()

    ecg, fs = load_ecg("aha0001", args.duration)
    noisy, t = add_hum(ecg, fs)

    b = signal.firwin(args.taps, args.fc / (fs / 2), window="hamming")   # = fir1(N-1, Wn, hamming(N))
    filtered = signal.lfilter(b, 1, noisy)
    delay = (args.taps - 1) // 2

    for f in sorted({10, 40, args.fc, 60}):
        _, h = signal.freqz(b, 1, worN=[f], fs=fs)
        print(f"|H({f:g} Hz)| = {20 * np.log10(abs(h[0])):7.2f} dB")
    print(f"Group delay: {delay} samples = {1000 * delay / fs:.0f} ms")

    figs = [plot_input(t, ecg, noisy, fs)]
    figs += plot_result(t, noisy, filtered, fs, f"FIR Hamming window ({args.taps} taps, {args.fc:g} Hz)", shift=delay)
    finish(figs, args.save, "fir_hamming")


if __name__ == "__main__":
    main()
