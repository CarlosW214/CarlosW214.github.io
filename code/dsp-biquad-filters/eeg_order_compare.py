"""
eeg_order_compare.py - alpha-band (8-13 Hz) Butterworth band-pass: effect of the order

What it does
    Plots the gain of Butterworth band-pass filters of order 4, 6 and 9 for the
    EEG alpha band at fs = 500 Hz, with the -3 dB line (gain = sqrt(0.5)).

How to run
    python eeg_order_compare.py   (needs numpy, scipy, matplotlib)

Inputs
    None.

Fix: the original designed each filter as one transfer function (b, a). For a
narrow band this low (8-13 Hz at 500 Hz) the polynomial coefficients lose
precision: order 6 already has a pole outside the unit circle (|p| = 1.002) and
order 9 gives a meaningless curve (peak gain 0.0002). The filters are now
designed and evaluated as second-order sections (output='sos'), which is
also how they should be run.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt, sosfreqz


def butter_bandpass(lowcut, highcut, fs, order=5):
    return butter(order, [lowcut, highcut], fs=fs, btype='band', output='sos')


def butter_bandpass_filter(data, lowcut, highcut, fs, order=5):
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    return sosfilt(sos, data)


fs = 500
lowcut_alpha = 8
highcut_alpha = 13

plt.figure()
for order in [4, 6, 9]:
    sos = butter_bandpass(lowcut_alpha, highcut_alpha, fs, order=order)
    w, h = sosfreqz(sos, fs=fs, worN=4000)
    plt.plot(w, abs(h), label="order = %d" % order)

plt.plot([0, 0.5 * fs], [np.sqrt(0.5), np.sqrt(0.5)], '--', label='sqrt(0.5)')
plt.xlim(0, 30)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Gain')
plt.title('Butterworth band-pass 8-13 Hz, fs = 500 Hz')
plt.grid(True)
plt.legend(loc='best')
plt.show()
