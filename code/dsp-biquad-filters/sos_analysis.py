"""
sos_analysis.py - full check of a biquad cascade before putting it on a microcontroller

What it does
    Takes four biquads (2 low-pass + 2 high-pass, a band-pass at fs = 1000 Hz)
    and shows: test signal before/after, impulse response, magnitude and phase
    response, pole-zero map with the unit circle, the -3 dB band edges and the
    group delay.

How to run
    python sos_analysis.py        (needs numpy, scipy, matplotlib)

Inputs
    None. Replace the coefficients below with any other set to check it.

Fix: the original put a1, a2 into SciPy's SOS rows exactly as written. These
coefficients follow the MCU convention (y += a1*y[n-1] + a2*y[n-2]), while SciPy
subtracts them, so every pole landed outside the unit circle (|p| up to 2.39),
the output blew up and the plotting crashed. Each row is now [b0, b1, b2, 1, -a1, -a2].
It also called signal.sosgroupdelay(), which SciPy does not have; the group
delay is now the sum of the sections' delays.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# Stage coefficients (MCU convention: a1, a2 are added)
stages = [
    (0.06739144335260217, 0.13478288670520433, 0.06739144335260217, 1.1027712850717544, -0.327106284709862),   # low-pass
    (0.0625, 0.125, 0.0625, 1.3440657993205065, -0.6545005172094651),                                         # low-pass
    (1.0, -2.0, 1.0, 1.9526851350490773, -0.9533557120259368),                                                # high-pass
    (1.0, -2.0, 1.0, 1.9818279340272775, -0.982434852435174),                                                 # high-pass
]

fs = 1000        # sampling rate (Hz)
duration = 2.0   # seconds
t = np.linspace(0, duration, int(fs * duration), endpoint=False)

# Second-order sections in SciPy convention
sos = np.array([[b0, b1, b2, 1.0, -a1, -a2] for b0, b1, b2, a1, a2 in stages])

# Test signal: white noise + 5, 50, 100 and 150 Hz
np.random.seed(42)
noise = 0.1 * np.random.randn(len(t))
signal_test = (np.sin(2 * np.pi * 5 * t) +
               0.5 * np.sin(2 * np.pi * 50 * t) +
               0.3 * np.sin(2 * np.pi * 100 * t) +
               0.2 * np.sin(2 * np.pi * 150 * t) +
               noise)

filtered_signal = signal.sosfilt(sos, signal_test)
w, h = signal.sosfreqz(sos, worN=2000, fs=fs)

impulse = np.zeros(100)
impulse[0] = 1.0
impulse_response = signal.sosfilt(sos, impulse)

plt.figure(figsize=(15, 12))

plt.subplot(3, 2, 1)
plt.plot(t, signal_test, 'b-', linewidth=1.5, alpha=0.7)
plt.title('Original signal'); plt.xlabel('Time [s]'); plt.ylabel('Amplitude'); plt.grid(True)

plt.subplot(3, 2, 2)
plt.plot(t, filtered_signal, 'r-', linewidth=1.5)
plt.title('Filtered signal'); plt.xlabel('Time [s]'); plt.ylabel('Amplitude'); plt.grid(True)

plt.subplot(3, 2, 3)
plt.stem(np.arange(len(impulse_response)), impulse_response, 'g-', markerfmt='go', basefmt=" ")
plt.title('Impulse response'); plt.xlabel('Samples'); plt.ylabel('Amplitude'); plt.grid(True)

plt.subplot(3, 2, 4)
plt.semilogx(w[1:], 20 * np.log10(np.maximum(np.abs(h[1:]), 1e-10)))
plt.title('Magnitude response'); plt.xlabel('Frequency [Hz]'); plt.ylabel('Magnitude [dB]')
plt.xlim(1, fs / 2); plt.ylim(-100, 5); plt.grid(True, which='both')

plt.subplot(3, 2, 5)
plt.semilogx(w[1:], np.unwrap(np.angle(h))[1:] * 180 / np.pi)
plt.title('Phase response'); plt.xlabel('Frequency [Hz]'); plt.ylabel('Phase [degrees]')
plt.xlim(1, fs / 2); plt.grid(True, which='both')

plt.subplot(3, 2, 6)
for i, section in enumerate(sos):
    z, p, k = signal.tf2zpk(section[0:3], section[3:6])
    plt.plot(np.real(z), np.imag(z), 'bo', markersize=9, alpha=0.7, label='Zeros' if i == 0 else "")
    plt.plot(np.real(p), np.imag(p), 'rx', markersize=9, alpha=0.7, label='Poles' if i == 0 else "")
plt.gca().add_patch(plt.Circle((0, 0), 1, fill=False, ls='--'))
plt.title('Pole-zero map'); plt.xlabel('Real'); plt.ylabel('Imaginary')
plt.axhline(0, color='black', linewidth=0.5); plt.axvline(0, color='black', linewidth=0.5)
plt.grid(True); plt.axis('equal'); plt.legend()
plt.tight_layout()

# Filter characteristics
print("\nBand-pass filter characteristics:")
print(f"Sampling rate: {fs} Hz")
poles = np.concatenate([np.roots(s[3:]) for s in sos])
print(f"Largest pole magnitude: {abs(poles).max():.6f} ({'stable' if abs(poles).max() < 1 else 'UNSTABLE'})")

magnitude = 20 * np.log10(np.maximum(np.abs(h), 1e-10))
passband_mask = magnitude > -3
if np.any(passband_mask):
    idx = np.where(passband_mask)[0]
    low_cutoff, high_cutoff = w[idx[0]], w[idx[-1]]
    print(f"Lower -3 dB frequency: {low_cutoff:.2f} Hz")
    print(f"Upper -3 dB frequency: {high_cutoff:.2f} Hz")
    print(f"Bandwidth: {high_cutoff - low_cutoff:.2f} Hz")
else:
    print("Could not find the -3 dB pass band")

# Group delay (SciPy has no sosgroupdelay(), which the original called; the
# delay of a cascade is the sum of the delays of its sections)
wg = w[1:]  # skip 0 Hz, where the high-pass zeros make the delay undefined
group_delay = np.zeros_like(wg)
for s in sos:
    group_delay += signal.group_delay((s[:3], s[3:]), w=wg, fs=fs)[1]
plt.figure(figsize=(10, 6))
plt.semilogx(wg, group_delay)
plt.title('Group delay'); plt.xlabel('Frequency [Hz]'); plt.ylabel('Delay [samples]')
plt.xlim(1, fs / 2); plt.grid(True, which='both')
plt.show()
