"""
ecg_common.py - shared pieces of the ECG filter bench (Python port of the MATLAB preamble)

Every MATLAB script of the assignment started with the same block: load a
PhysioNet ECG, z-score it, keep the first 2 s, add a 0.2-amplitude 60 Hz sine
(mains hum) and look at both spectra. That block lives here once, plus the
plotting layout the scripts share:
    figure 1: clean ECG, ECG + hum, and their spectra (2 x 2)
    figure 2: noisy ECG, filtered ECG, both spectra, and the two overlaid (2 x 3)
    figure 3: overlay only, filtered trace thicker

Not meant to be run on its own; the filter scripts import it.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

DATA = Path(__file__).resolve().parent / "data"

# PhysioNet records used by the assignment (MATLAB .mat exports, variable "val")
RECORDS = {
    # AHA Database sample record 0001, 250 Hz, 400 adu/mV, first 10 s, 2 leads
    "aha0001": dict(file="0001m.mat", fs=250, gain=400),
    # ECG-ID Database, person 01, record 1, 500 Hz, 200 adu/mV, 10 s, lead I
    "ecgid_rec1": dict(file="rec_1m.mat", fs=500, gain=200),
}


def load_ecg(record="aha0001", duration=2.0, channel=0):
    """First `duration` s of one lead, z-scored per lead (MATLAB: (y-mean)./std).
    The MATLAB code divided by 2000 for every record; the scale cancels in the
    z-score, so the true gain of each record is used here."""
    info = RECORDS[record]
    val = sio.loadmat(DATA / info["file"])["val"].astype(float).T / info["gain"]  # samples x leads, mV
    norm = (val - val.mean(axis=0)) / val.std(axis=0, ddof=1)                     # ddof=1 like MATLAB std
    n = int(duration * info["fs"])
    return norm[:n, channel], info["fs"]


def time_axis(n, fs):
    """Sample times. The MATLAB code used linspace(0, duration, N), whose step is
    duration/(N-1), not 1/fs: the "60 Hz" hum then sat at 60.12 Hz (60.06 Hz at 500 Hz)."""
    return np.arange(n) / fs


def add_hum(x, fs, amplitude=0.2, f0=60.0):
    t = time_axis(len(x), fs)
    return x + amplitude * np.sin(2 * np.pi * f0 * t), t


def one_sided_fft(x, fs):
    """MATLAB: abs(fft(x)(1:N/2))/(N/2), f = fs*(0:N/2-1)/N."""
    n = len(x)
    mag = np.abs(np.fft.fft(x)[: n // 2]) / (n / 2)
    f = fs * np.arange(n // 2) / n
    return f, mag


def plot_input(t, clean, noisy, fs, f_max=100, noise="60 Hz noise"):
    f, m_clean = one_sided_fft(clean, fs)
    _, m_noisy = one_sided_fft(noisy, fs)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(t, clean); ax[0, 0].set_title("Original ECG")
    ax[0, 1].plot(t, noisy); ax[0, 1].set_title(f"ECG with {noise}")
    ax[1, 0].plot(f, m_clean); ax[1, 0].set_title("Spectrum, original")
    ax[1, 1].plot(f, m_noisy); ax[1, 1].set_title("Spectrum, with noise")
    for a in ax[0]:
        a.set_xlabel("Time (s)"); a.set_ylabel("Amplitude (z-score)"); a.set_xlim(t[0], t[-1])
    for a in ax[1]:
        a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Magnitude"); a.set_xlim(0, f_max)
    for a in ax.flat:
        a.grid(True)
    fig.tight_layout()
    return fig


def plot_result(t, noisy, filtered, fs, name, f_max=100, shift=0, noise="60 Hz noise"):
    """2 x 3 layout of the MATLAB scripts, then the overlay on its own.
    `shift` (samples) moves the filtered trace back in the overlays only,
    to line it up with the input (used for the FIR filter's group delay)."""
    f, m_noisy = one_sided_fft(noisy, fs)
    _, m_filt = one_sided_fft(filtered, fs)
    t_shift = t - shift / fs
    lbl = name if not shift else f"{name} (shifted {shift} samples)"

    fig = plt.figure(figsize=(14, 7))
    a1 = fig.add_subplot(2, 3, 1); a1.plot(t, noisy); a1.set_title(f"ECG with {noise}")
    a4 = fig.add_subplot(2, 3, 4); a4.plot(f, m_noisy); a4.set_title("Spectrum, with noise")
    a2 = fig.add_subplot(2, 3, 2); a2.plot(t, filtered, color="C1"); a2.set_title(name)
    a5 = fig.add_subplot(2, 3, 5); a5.plot(f, m_filt, color="C1"); a5.set_title(f"Spectrum, {name}")
    a3 = fig.add_subplot(1, 3, 3)
    a3.plot(t, noisy, label="noisy"); a3.plot(t_shift, filtered, label=lbl); a3.set_title("ECG")
    a3.legend(loc="upper right", fontsize=8)
    for a in (a1, a2, a3):
        a.set_xlabel("Time (s)"); a.set_ylabel("Amplitude"); a.set_xlim(t[0], t[-1])
    for a in (a4, a5):
        a.set_xlabel("Frequency (Hz)"); a.set_ylabel("Magnitude"); a.set_xlim(0, f_max)
    for a in (a1, a2, a3, a4, a5):
        a.grid(True)
    fig.tight_layout()

    fig2, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t, noisy, label=f"ECG with {noise}")
    ax.plot(t_shift, filtered, linewidth=2, label=lbl)
    ax.set_xlim(t[0], t[-1]); ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude"); ax.set_title("ECG")
    ax.grid(True); ax.legend(loc="upper right")
    fig2.tight_layout()
    return fig, fig2


def finish(figs, save_dir=None, prefix="fig"):
    """Show the figures, or save them as PNG when --save DIR was given."""
    if save_dir:
        out = Path(save_dir); out.mkdir(parents=True, exist_ok=True)
        for i, fig in enumerate(figs, 1):
            fig.savefig(out / f"{prefix}_{i}.png", dpi=110)
        print(f"saved {len(figs)} figure(s) to {out}")
    else:
        plt.show()


def rms_error(clean, filtered, settle=0):
    """RMS difference between the clean ECG and a filtered one, ignoring the
    first `settle` samples (used by compare_filters.py)."""
    return float(np.sqrt(np.mean((filtered[settle:] - clean[settle:]) ** 2)))
