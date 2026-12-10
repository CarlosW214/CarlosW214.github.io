"""
replay_serial.py - a stand-in for serial.Serial that replays a signal instead of reading a board

What it does
    The monitors (ecg_monitor.py, emg_monitor.py, eeg_monitor.py) read lines of
    the form "a,b\\n" from the microcontroller and use the second value as the
    raw sample. ReplaySerial offers the same three things they use from pyserial
    (in_waiting, readline(), write()) and serves a recorded or synthetic signal
    at its real sampling rate, so the scripts can run without hardware.

    Sources
        a CSV file      one value per line (or the last column is used)
        "synthetic-emg" relaxed / weak / strong contraction bursts (band-limited noise)
        "synthetic-eeg" background noise + 10 Hz alpha burst + 20 Hz beta burst + 60 Hz hum
    The synthetic signals are test signals, not physiological recordings: their
    amplitudes were picked so each segment lands in one of the classes the
    monitors use.

How to use
    Not run directly; the monitors import it when started with --replay.
    python -c "import replay_serial as r; print(r.synthetic_emg(1000)[:5])"
"""
import time
import numpy as np


class ReplaySerial:
    """Minimal pyserial look-alike: serves one 'a,b' line per sample at fs samples/s."""

    def __init__(self, samples, fs, realtime=True, loop=True):
        self.samples = np.asarray(samples, dtype=float)
        self.fs = fs
        self.realtime = realtime
        self.loop = loop
        self.idx = 0
        self.t0 = time.time()
        self.sent = []          # commands written by the script (e.g. b'B' from the EMG monitor)

    @property
    def in_waiting(self):
        if not self.loop and self.idx >= len(self.samples):
            return 0
        if not self.realtime:
            return 1
        due = int((time.time() - self.t0) * self.fs)
        return max(0, due - self.idx)

    def readline(self):
        if self.idx >= len(self.samples):
            if not self.loop:
                return b""
            self.idx = 0
            self.t0 = time.time()
        v = self.samples[self.idx]
        self.idx += 1
        # The board sends two fields; the monitors only use the second one (raw).
        return f"{v:.4f},{v:.4f}\n".encode()

    def write(self, data):
        self.sent.append((self.idx, bytes(data)))
        print(f"  -> to board: {bytes(data)!r}")

    def close(self):
        pass


def load_csv(path):
    """One sample per line; if there are several columns the last one is used."""
    data = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return data[:, -1]


def synthetic_emg(fs, seed=0):
    """12 s: relaxed, contraction, relaxed, weak contraction, relaxed, contraction.
    Bursts are band-limited Gaussian noise (60-250 Hz) under a smooth envelope."""
    rng = np.random.default_rng(seed)
    from scipy.signal import butter, sosfilt
    sos = butter(4, [60, 250], btype="band", fs=fs, output="sos")
    n = 12 * fs
    burst = sosfilt(sos, rng.standard_normal(n))
    env = np.full(n, 0.8)                                  # relaxed: low activity
    for start, stop, level in [(2, 4, 40.0), (6, 8, 11.0), (10, 12, 40.0)]:
        a, b = start * fs, stop * fs
        ramp = np.sin(np.linspace(0, np.pi, b - a)) ** 0.3  # smooth on/off
        env[a:b] = np.maximum(env[a:b], level * ramp)
    return env * burst + 0.3 * rng.standard_normal(n)


def synthetic_eeg(fs, seed=0):
    """16 s at fs: background noise, 10 Hz alpha burst (4-8 s), 20 Hz beta burst (10-14 s),
    small 60 Hz hum throughout."""
    rng = np.random.default_rng(seed)
    n = 16 * fs
    t = np.arange(n) / fs
    x = np.cumsum(rng.standard_normal(n)) * 0.05            # slow drift
    x -= np.convolve(x, np.ones(fs) / fs, mode="same")       # keep the drift bounded
    x += 1.0 * rng.standard_normal(n)                         # background
    alpha = (t >= 4) & (t < 8)
    beta = (t >= 10) & (t < 14)
    x[alpha] += 8.0 * np.sin(2 * np.pi * 10 * t[alpha])
    x[beta] += 20.0 * np.sin(2 * np.pi * 20 * t[beta])
    x += 2.0 * np.sin(2 * np.pi * 60 * t)
    return x + 15.0                                           # DC offset, as an ADC would give


def open_source(replay, fs, realtime=True, scale=1.0):
    """Build a ReplaySerial for a CSV path or one of the synthetic signal names."""
    if replay == "synthetic-emg":
        samples = synthetic_emg(fs)
    elif replay == "synthetic-eeg":
        samples = synthetic_eeg(fs)
    else:
        samples = load_csv(replay)
    return ReplaySerial(samples * scale, fs, realtime=realtime)
