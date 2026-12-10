"""
notch_design.py - design a 60 Hz Butterworth band-stop and print its biquad coefficients

What it does
    Designs a 4th-order Butterworth band-stop (59-61 Hz) with scipy.signal.butter,
    splits it into second-order sections (biquads) and prints the coefficients,
    both in SciPy form and in the "a1, a2 are added" form used on the
    microcontroller. It then filters a test signal (10, 30, 60 and 90 Hz sines
    plus noise) and plots the signals, spectra, filter response and pole-zero map.

How to run
    python notch_design.py        (needs numpy, scipy, matplotlib)

Inputs
    None. Change fs, f0, bandwidth or order below.

Note: the notch coefficients used in biquad_ecg.py / biquad_emg.py are narrower
(-3 dB from about 59.8 to 60.2 Hz) than this 59-61 Hz design, so they come from a
different set of parameters.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq

# Filter parameters
fs = 500          # sampling rate (Hz)
f0 = 60           # frequency to remove (Hz)
bandwidth = 2.0   # stop-band width (Hz)
order = 4         # total filter order (butter() doubles N for band filters, so N = order/2)


def design_notch_filter(fs, f0, bandwidth, order):
    low = f0 - bandwidth / 2
    high = f0 + bandwidth / 2
    b, a = signal.butter(order // 2, [low, high], btype='bandstop', fs=fs)
    sos = signal.tf2sos(b, a)  # second-order sections
    return b, a, sos


def apply_filter(b, a, signal_in):
    return signal.lfilter(b, a, signal_in)


def generate_test_signal(fs, duration):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    freqs = [10, 30, 60, 90]
    signal_out = np.zeros_like(t)
    for freq in freqs:
        signal_out += 0.5 * np.sin(2 * np.pi * freq * t)
    signal_out += 0.1 * np.random.normal(size=len(t))
    return t, signal_out


def spectral_analysis(x, fs):
    n = len(x)
    yf = fft(x)
    xf = fftfreq(n, 1 / fs)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[0:n // 2])


if __name__ == "__main__":
    b, a, sos = design_notch_filter(fs, f0, bandwidth, order)

    print("Transfer-function coefficients:")
    print("b =", b)
    print("a =", a)
    print("\nSecond-order sections:")
    for i, s in enumerate(sos):
        print(f"Stage {i+1}:  b0={s[0]:.8f}, b1={s[1]:.8f}, b2={s[2]:.8f}")
        print(f"          SciPy form   a1={s[4]:.8f}, a2={s[5]:.8f}")
        print(f"          MCU form     a1={-s[4]:.8f}, a2={-s[5]:.8f}   (y += a1*y[n-1] + a2*y[n-2])")
    print(f"Largest pole magnitude: {np.abs(np.roots(a)).max():.6f}")

    duration = 2.0
    t, test_signal = generate_test_signal(fs, duration)
    filtered_signal = apply_filter(b, a, test_signal)
    freqs_orig, mag_orig = spectral_analysis(test_signal, fs)
    freqs_filt, mag_filt = spectral_analysis(filtered_signal, fs)

    plt.figure(figsize=(12, 8))

    plt.subplot(2, 2, 1)
    plt.plot(t, test_signal, label='Original')
    plt.plot(t, filtered_signal, label='Filtered', alpha=0.7)
    plt.title('Time domain'); plt.xlabel('Time (s)'); plt.ylabel('Amplitude')
    plt.legend(); plt.grid()

    plt.subplot(2, 2, 2)
    plt.semilogy(freqs_orig, mag_orig, label='Original')
    plt.semilogy(freqs_filt, mag_filt, label='Filtered')
    plt.title('Spectrum'); plt.xlabel('Frequency (Hz)'); plt.ylabel('Magnitude')
    plt.legend(); plt.grid()

    w, h = signal.freqz(b, a, worN=8192, fs=fs)
    plt.subplot(2, 2, 3)
    plt.plot(w, 20 * np.log10(np.maximum(abs(h), 1e-10)))
    plt.title('Filter frequency response'); plt.xlabel('Frequency (Hz)'); plt.ylabel('Gain (dB)')
    plt.axvline(f0, color='r', linestyle='--')
    plt.grid()

    plt.subplot(2, 2, 4)
    z, p, k = signal.tf2zpk(b, a)
    plt.scatter(np.real(z), np.imag(z), marker='o', facecolors='none', edgecolors='b', label='Zeros')
    plt.scatter(np.real(p), np.imag(p), marker='x', color='r', label='Poles')
    plt.gca().add_patch(plt.Circle((0, 0), 1, fill=False, ls='--'))
    plt.axhline(0, color='black', linewidth=0.5); plt.axvline(0, color='black', linewidth=0.5)
    plt.title('Pole-zero map'); plt.xlabel('Real'); plt.ylabel('Imaginary')
    plt.gca().set_aspect('equal'); plt.grid(); plt.legend()

    plt.tight_layout()

    att = 20 * np.log10(abs(signal.freqz(b, a, worN=[f0], fs=fs)[1][0]))
    print(f"\nAttenuation at {f0} Hz: {abs(att):.2f} dB")
    plt.show()
