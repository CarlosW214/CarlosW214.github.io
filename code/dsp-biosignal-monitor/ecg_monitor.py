"""
ecg_monitor.py - real-time ECG monitor: band-pass filter, Pan-Tompkins QRS detection, heart rate

What it does
    Reads the ECG streamed by a microcontroller over serial (one line "a,b" per
    sample at 500 Hz; b is the raw sample), and for every sample:
        1. Butterworth band-pass 0.1-100 Hz (3rd order), filter state kept between samples
        2. Pan-Tompkins stages: low-pass, high-pass, derivative, second derivative,
           squaring, moving-window integration (MWI)
        3. R-peak detection: MWI above a fixed threshold, outside a refractory period
        4. Heart rate from the R-R interval, labelled bradycardia (< 60 BPM),
           normal (60-100) or tachycardia (> 100), printed on every beat
    Four live plots: raw, filtered, Pan-Tompkins output, detected beats.

How to run
    python ecg_monitor.py --port COM8                 board on COM8 at 115200 baud
    python ecg_monitor.py --port /dev/ttyACM0 --baud 115200
    python ecg_monitor.py --replay data/aha0001_ecg_500hz.csv
        no hardware: replays 60 s of a public ECG record at real speed
        (scaled so 1 mV = 60 units, the range of the original plots; see README)
    --threshold sets the MWI threshold (default 45000, tuned on the original hardware).

Inputs
    Serial lines "a,b\\n" at 500 samples/s; only b (raw ECG, ADC units) is used.
    Needs numpy, scipy, matplotlib, and pyserial for a real board.
"""
import argparse
import time
from collections import deque

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.signal import butter, lfilter, lfilter_zi

# =================== Parameters =================== #
fs = 500            # sampling rate of the board (Hz)
ventana = 500       # samples on screen
N = 20              # moving-window integrator length (samples)
lowcut = 0.1
highcut = 100.0
UMBRAL_MWI = 45000  # fixed MWI threshold, tuned on the original hardware (--threshold to change)
REFRACTARIO = int(0.07 * fs)  # refractory period: 70 ms

# =================== Buffers =================== #
raw_data = deque([0] * ventana, maxlen=ventana)
filt_data = deque([0] * ventana, maxlen=ventana)
pan_data = deque([0] * ventana, maxlen=ventana)
pulsos = deque([0] * ventana, maxlen=ventana)

x_lp = deque([0] * 13, maxlen=13)
y_lp = deque([0] * 3, maxlen=3)
x_hp = deque([0] * 33, maxlen=33)
y_hp = deque([0] * 2, maxlen=2)
deriv_buffer = deque([0] * 5, maxlen=5)
der2_buffer = deque([0] * 3, maxlen=3)
int_buffer = deque([0] * N, maxlen=N)

# ===== Detection state (global sample index) ===== #
muestra_idx = 0
ultimo_pico_idx = -REFRACTARIO
bpm_actual = 0
estado_actual = "No data"
primer_pico_detectado = False
picos_idx = []      # sample index of every detection (used by the offline check)


# =================== Band-pass filter =================== #
def butter_bandpass(lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band')


b_bandpass, a_bandpass = butter_bandpass(lowcut, highcut, fs)
z_state = lfilter_zi(b_bandpass, a_bandpass) * 0


def aplicar_filtro(x, state_bandpass):
    """Filter one sample and return the new filter state (real-time filtering)."""
    y_bandpass, new_state = lfilter(b_bandpass, a_bandpass, [x], zi=state_bandpass)
    return y_bandpass[0], new_state


# =================== Pan-Tompkins stages =================== #
def filtro_lowpass(x):
    # y[n] = 2y[n-1] - y[n-2] + x[n] - 2x[n-6] + x[n-12]
    x_lp.append(x)
    y = (2 * y_lp[-1]) - y_lp[-2] + x_lp[-1] - 2 * x_lp[-7] + x_lp[0]
    y_lp.append(y)
    return y


def filtro_highpass(x):
    # Pan-Tompkins high-pass (all-pass delay minus a 32-point moving sum):
    #   y[n] = y[n-1] + (-x[n] + 32x[n-16] - 32x[n-17] + x[n-32]) / 2
    # The original had y = 32x[n-16] - y[n-1] + x[n] - x[n-32]: a pole at z = -1 and
    # a gain of 16 at DC, i.e. not a high-pass (see README). The /2 keeps the
    # pass-band gain at 16, as before, so the MWI threshold keeps its scale.
    x_hp.append(x)
    y = y_hp[-1] + (-x_hp[-1] + 32 * x_hp[-17] - 32 * x_hp[-18] + x_hp[0]) / 2
    y_hp.append(y)
    return y


def filtro_derivativo(x):
    deriv_buffer.append(x)
    return (-deriv_buffer[0] - 2 * deriv_buffer[1] + 2 * deriv_buffer[3] + deriv_buffer[4]) / 8


def filtro_seg_derivada(x):
    der2_buffer.append(x)
    return der2_buffer[2] - 2 * der2_buffer[1] + der2_buffer[0]


def filtro_cuadrado(x):
    return x ** 2


def filtro_integrador(x):
    int_buffer.append(x)
    return sum(int_buffer) / N


# =================== One sample through the whole chain =================== #
def procesar_muestra(y_r):
    """Filter, run Pan-Tompkins and check for a beat. Returns True on a detection."""
    global z_state, muestra_idx, ultimo_pico_idx, bpm_actual, estado_actual, primer_pico_detectado

    raw_data.append(y_r)
    y_filtrado, z_state = aplicar_filtro(y_r, z_state)
    filt_data.append(y_filtrado)

    lp = filtro_lowpass(y_filtrado)
    hp = filtro_highpass(lp)
    der = filtro_derivativo(hp)
    der2 = filtro_seg_derivada(der)
    sqr = filtro_cuadrado(der2)
    mwi = filtro_integrador(sqr)
    pan_data.append(mwi)

    muestra_idx += 1
    if mwi > UMBRAL_MWI and (muestra_idx - ultimo_pico_idx) > REFRACTARIO:
        pulsos.append(1)
        picos_idx.append(muestra_idx)
        if primer_pico_detectado:
            # R-R interval from the sample count (exact at a known fs). The original
            # used time.time(), which is off by the serial/plot latency.
            rr_interval = (muestra_idx - ultimo_pico_idx) / fs
            bpm_actual = 60 / rr_interval
            if 20 < bpm_actual < 250:   # ignore physiologically impossible values
                if bpm_actual > 100:
                    estado_actual = f"Tachycardia ({bpm_actual:.0f} BPM)"
                elif bpm_actual < 60:
                    estado_actual = f"Bradycardia ({bpm_actual:.0f} BPM)"
                else:
                    estado_actual = f"Normal ({bpm_actual:.0f} BPM)"
                print(estado_actual)
        ultimo_pico_idx = muestra_idx
        primer_pico_detectado = True
        return True
    pulsos.append(0)
    return False


# =================== Serial reading =================== #
buffer = ""


def leer_puerto(port):
    """Read every complete line waiting on the port and process its raw sample."""
    global buffer
    while port.in_waiting > 0:
        buffer += port.readline().decode('utf-8', errors='ignore')
        if not buffer.endswith('\n'):
            continue                     # partial line (read timed out): wait for the rest
        line, buffer = buffer.strip(), ""  # one line at a time (the original never reset the
        parts = line.split(',')            # buffer, so lines were glued together)
        if len(parts) < 2:
            continue
        try:
            y_r = float(parts[1])
        except ValueError:
            continue                     # malformed line: skip it
        procesar_muestra(y_r)


# =================== Main =================== #
def main():
    global UMBRAL_MWI
    ap = argparse.ArgumentParser(description="Real-time ECG monitor (Pan-Tompkins).")
    ap.add_argument("--port", help="serial port of the board, e.g. COM8 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--replay", help="CSV file to replay instead of a serial port")
    ap.add_argument("--threshold", type=float, default=UMBRAL_MWI, help="MWI detection threshold")
    args = ap.parse_args()
    UMBRAL_MWI = args.threshold

    if args.replay:
        from replay_serial import open_source
        arduino = open_source(args.replay, fs)
    elif args.port:
        import serial
        arduino = serial.Serial(args.port, args.baud, timeout=0.1)
        time.sleep(2)   # the board resets when the port opens
    else:
        ap.error("give --port or --replay")

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    line_raw, = ax1.plot([], [], 'r-', label='Raw')
    line_filt, = ax2.plot([], [], 'b-', label='Filtered')
    line_pan, = ax3.plot([], [], 'k-', label='Pan-Tompkins (MWI)')
    line_pulsos, = ax4.plot([], [], 'g-', label='Detected beats')
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_xlim(0, ventana)
        ax.grid(True)
        ax.legend(loc='upper right')
    ax1.set_ylim(-100, 100)
    ax2.set_ylim(-100, 100)
    ax3.set_ylim(0, 0.25e6)
    ax4.set_ylim(-0.2, 1.2)
    ax1.set_title('Raw signal')
    ax2.set_title('Filtered signal')
    ax3.set_title('Pan-Tompkins')
    ax4.set_title('Detected beats')
    ax4.set_xlabel(f'Sample (fs = {fs} Hz)')

    def update(frame):
        leer_puerto(arduino)
        line_raw.set_data(range(len(raw_data)), raw_data)
        line_filt.set_data(range(len(filt_data)), filt_data)
        line_pan.set_data(range(len(pan_data)), pan_data)
        line_pulsos.set_data(range(len(pulsos)), pulsos)
        return line_raw, line_filt, line_pan, line_pulsos

    ani = animation.FuncAnimation(fig, update, interval=20, blit=True, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    arduino.close()


if __name__ == "__main__":
    main()
