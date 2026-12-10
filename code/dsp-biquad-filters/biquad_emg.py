"""
biquad_emg.py - EMG filter chain built from cascaded biquads (fs = 500 Hz)

What it does
    Same idea as biquad_ecg.py, with the EMG-channel coefficients:
        1. band-pass 20-150 Hz: 4 biquads (4th-order low-pass + 4th-order high-pass)
        2. 60 Hz notch: the same two biquads used for ECG
    Filters a synthetic test signal with components at 20, 60 and 150 Hz
    (the two band edges and the mains hum) and plots signals, spectra and the
    response of the cascade.

How to run
    python biquad_emg.py          (needs numpy, scipy, matplotlib)

Inputs
    None. The test signal is generated inside the script.

Coefficients: y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] + a1*y[n-1] + a2*y[n-2]
(a1, a2 are added; see biquad_ecg.py).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq

fs = 500  # sampling rate (Hz)

# ---- 60 Hz notch (2 biquads) ----
notch = [
    (0.9969833987043458, -1.453885563992101, 0.9969833987043456, 1.4540137857867534, -0.9969785510519775),
    (1, -1.458284627288211, 1, 1.458149770368452, -0.9969882464010507),
]

# ---- Band-pass 20-150 Hz (the original comment said "0.1-100 Hz", copied from the ECG file) ----
band_pass = [
    # low-pass part
    (0.4252493829504296, 0.8504987659008592, 0.4252493829504296, -0.15843113946833307, -0.06876726364218623),
    (0.5, 1, 0.5, -0.44444110614200083, -0.5271887004401509),
    # high-pass part
    (1, -2, 1, 1.519960669938587, -0.5897014558045631),
    (0.5, -1, 0.5, 1.7879988626196384, -0.8483738255265288),
]


def biquad(x, b0, b1, b2, a1, a2):
    """One second-order section, sample by sample (same form as on the MCU)."""
    y = np.zeros_like(x)
    for i in range(2, len(x)):
        y[i] = a1 * y[i-1] + a2 * y[i-2] + b0 * x[i] + b1 * x[i-1] + b2 * x[i-2]
    return y


def cascade(x, sections):
    for s in sections:
        x = biquad(x, *s)
    return x


def as_sos(sections):
    return np.array([[b0, b1, b2, 1.0, -a1, -a2] for b0, b1, b2, a1, a2 in sections])


def generate_test_signal(fs, duration):
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    freqs = [20, 60, 150]
    signal_out = np.zeros_like(t)
    for freq in freqs:
        signal_out += 1 * np.sin(2 * np.pi * freq * t)
    return t, signal_out


def spectral_analysis(x, fs):
    n = len(x)
    yf = fft(x)
    xf = fftfreq(n, 1 / fs)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[0:n // 2])


if __name__ == "__main__":
    t, test_signal = generate_test_signal(fs, 3)

    y_f2 = cascade(test_signal, band_pass)       # band-pass first
    Signal_filtered = cascade(y_f2, notch)       # then the 60 Hz notch

    Original_freq, mag_og = spectral_analysis(test_signal, fs)
    Freq_y, mag_filt = spectral_analysis(Signal_filtered, fs)

    sos = as_sos(band_pass + notch)
    poles = np.concatenate([np.roots(s[3:]) for s in sos])
    print(f"Largest pole magnitude: {abs(poles).max():.6f} (stable if < 1)")
    for f in (10, 20, 60, 150, 200):
        _, h = signal.sosfreqz(sos, worN=[f], fs=fs)
        print(f"|H({f:>3} Hz)| = {20 * np.log10(abs(h[0])):7.2f} dB")
    w, h = signal.sosfreqz(sos, worN=8192, fs=fs)

    fig, ax = plt.subplots(3, 2, figsize=(12, 9))
    ax[0, 0].plot(t, test_signal); ax[0, 0].set_title("Original signal")
    ax[0, 1].plot(t, Signal_filtered); ax[0, 1].set_title("Filtered signal")
    ax[1, 0].plot(Original_freq, mag_og); ax[1, 0].set_title("FFT original")
    ax[1, 1].plot(Freq_y, mag_filt); ax[1, 1].set_title("FFT filtered")
    for a in ax[0]: a.set_xlabel("Time (s)")
    for a in ax[1]: a.set_xlabel("Frequency (Hz)")
    ax[2, 0].plot(w, 20 * np.log10(np.maximum(abs(h), 1e-10)))
    ax[2, 0].set_ylim(-60, 5); ax[2, 0].set_title("Cascade magnitude response")
    ax[2, 0].set_xlabel("Frequency (Hz)"); ax[2, 0].set_ylabel("dB")
    ax[2, 1].plot(np.real(poles), np.imag(poles), 'rx')
    ax[2, 1].add_patch(plt.Circle((0, 0), 1, fill=False, ls='--'))
    ax[2, 1].set_aspect('equal'); ax[2, 1].set_title("Poles (unit circle dashed)")
    for a in ax.flat: a.grid(True)
    plt.tight_layout()
    plt.show()
