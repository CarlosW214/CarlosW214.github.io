"""
biquad_eeg.py - EEG band-pass two ways: hand-coded biquads vs. scipy.signal.butter (fs = 250 Hz)

What it does
    Method 1: four biquads (4th-order low-pass + 4th-order high-pass) run with
              the MCU difference equation. At fs = 250 Hz they form a
              6-20 Hz band-pass with about +16.9 dB of gain in the pass band.
    Method 2: a 4th-order Butterworth band-pass for the alpha band (8-13 Hz)
              designed with scipy.signal.butter and applied with lfilter.
    Both filter a synthetic test signal with alpha components (8-13 Hz) plus
    1 Hz and 100 Hz interference, and the script plots outputs, spectra and
    both frequency responses.

How to run
    python biquad_eeg.py          (needs numpy, scipy, matplotlib)

Inputs
    None. The test signal is generated inside the script.

Fix: the original had fs = 2500. With that rate the biquads sit at 60-200 Hz
and remove the very alpha components the test signal contains (-48 to -65 dB);
fs = 250 Hz is the rate the live EEG monitor uses, and with it the band covers 8-13 Hz.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import fft, fftfreq
from scipy.signal import butter, lfilter

fs = 250  # sampling rate (Hz) - was 2500 in the original

# Each section: (b0, b1, b2, a1, a2), y[n] = b.x + a1*y[n-1] + a2*y[n-2]
eeg_biquads = [
    # first stage
    (0.07042797515209413, 0.14085595030418827, 0.07042797515209413, 1.5416371916243115, -0.6545511978768174),
    (1, -2, 1, 1.7521072988753812, -0.7898243307248106),
    # second stage
    (0.0625, 0.125, 0.0625, 1.6063540848823035, -0.8190053997763818),
    (1, -2, 1, 1.913122629829762, -0.9364498704606652),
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
    freqs = [1, 8, 9, 10, 11, 12, 13, 100]
    signal_out = np.zeros_like(t)
    for freq in freqs:
        signal_out += 1 * np.sin(2 * np.pi * freq * t)
    signal_out += 0.1 * np.random.normal(size=len(t))
    return t, signal_out


def spectral_analysis(x, fs):
    n = len(x)
    yf = fft(x)
    xf = fftfreq(n, 1 / fs)[:n // 2]
    return xf, 2.0 / n * np.abs(yf[0:n // 2])


def filtro_pasabanda(x, fc_1, fc_2, fs, order=4):
    b, a = butter(order, [fc_1, fc_2], btype='bandpass', analog=False, fs=fs)
    return lfilter(b, a, x)


if __name__ == "__main__":
    t, test_signal = generate_test_signal(fs, 4)
    Original_freq, mag_og = spectral_analysis(test_signal, fs)

    # Method 1: biquad cascade
    Signal_filtered = cascade(test_signal, eeg_biquads)
    Freq_y, mag_filt = spectral_analysis(Signal_filtered, fs)

    # Method 2: SciPy Butterworth, alpha band
    eeg_alpha = filtro_pasabanda(test_signal, 8, 13, fs)
    Data_1, Data_2 = spectral_analysis(eeg_alpha, fs)

    sos1 = as_sos(eeg_biquads)
    w1, h1 = signal.sosfreqz(sos1, worN=8192, fs=fs)
    b, a = butter(4, [8, 13], btype='bandpass', fs=fs)
    w2, h2 = signal.freqz(b, a, worN=8192, fs=fs)
    print(f"Method 1 largest pole: {np.abs(np.concatenate([np.roots(s[3:]) for s in sos1])).max():.4f}")
    print(f"Method 1 peak gain: {20*np.log10(abs(h1).max()):.1f} dB at {w1[abs(h1).argmax()]:.1f} Hz")
    print(f"Method 2 largest pole: {np.abs(np.roots(a)).max():.4f}")

    fig, ax = plt.subplots(3, 2, figsize=(12, 9))
    ax[0, 0].plot(t, test_signal); ax[0, 0].set_title("Test signal")
    ax[0, 1].plot(Original_freq, mag_og); ax[0, 1].set_title("FFT test signal")
    ax[1, 0].plot(t, Signal_filtered); ax[1, 0].set_title("Method 1: biquad cascade")
    ax[1, 1].plot(Freq_y, mag_filt); ax[1, 1].set_title("FFT method 1")
    ax[2, 0].plot(t, eeg_alpha); ax[2, 0].set_title("Method 2: Butterworth 8-13 Hz")
    ax[2, 1].plot(Data_1, Data_2, label="FFT method 2")
    ax[2, 1].plot(w1, abs(h1) / abs(h1).max(), '--', label="|H| method 1 (normalised)")
    ax[2, 1].plot(w2, abs(h2), ':', label="|H| method 2")
    ax[2, 1].legend(); ax[2, 1].set_title("FFT method 2 and both responses")
    for a_ in ax[:, 1]: a_.set_xlim(0, 60); a_.set_xlabel("Frequency (Hz)")
    for a_ in ax[:, 0]: a_.set_xlabel("Time (s)")
    for a_ in ax.flat: a_.grid(True)
    plt.tight_layout()
    plt.show()
