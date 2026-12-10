"""
eeg_monitor.py - real-time EEG band monitor (beta 13-30 Hz or alpha 8-13 Hz)

What it does
    Reads the EEG streamed by a microcontroller over serial (one line "a,b" per
    sample at 250 Hz; b is the raw sample) and:
        1. filters every sample with a 4th-order Butterworth band-pass for the
           chosen band (filter state kept between samples)
        2. once per second, takes the last 1 s of filtered signal, applies a
           Hamming window and sums |X|^2 inside the band
        3. beta band: energy > 1e6 -> "High attention", otherwise "Normal"
           alpha band: the energy is printed (no threshold was set for it)
    Two live plots: raw and filtered signal.

How to run
    python eeg_monitor.py --port COM4                  beta band (default)
    python eeg_monitor.py --port COM4 --band alpha
    python eeg_monitor.py --replay synthetic-eeg       no hardware: synthetic test signal

Inputs
    Serial lines "a,b\\n" at 250 samples/s; only b (raw EEG, ADC units) is used.
    The 1e6 threshold was tuned on the original electrodes and amplifier.
"""
import argparse
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.signal import butter, lfilter, lfilter_zi

# =================== EEG parameters =================== #
fs = 250            # sampling rate (Hz)
ventana = fs * 4    # 4 s on screen
BANDAS = {          # (low, high) in Hz, threshold on the band energy (None = only print it)
    "beta": (13.0, 30.0, 1e6),
    "alpha": (8.0, 13.0, None),
}

raw_data = deque([0] * ventana, maxlen=ventana)
filt_data = deque([0] * ventana, maxlen=ventana)

b = a = z_state = None
lowcut, highcut, umbral = BANDAS["beta"]


# =================== Band-pass filter =================== #
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band')


def configurar_banda(nombre):
    """Design the filter for the chosen band and reset its state."""
    global b, a, z_state, lowcut, highcut, umbral
    lowcut, highcut, umbral = BANDAS[nombre]
    b, a = butter_bandpass(lowcut, highcut, fs)
    z_state = lfilter_zi(b, a) * 0


def aplicar_filtro(x, state):
    y, new_state = lfilter(b, a, [x], zi=state)
    return y[0], new_state


def procesar_muestra(y_r):
    global z_state
    raw_data.append(y_r)
    y_filtrado, z_state = aplicar_filtro(y_r, z_state)
    filt_data.append(y_filtrado)


# =================== Band energy =================== #
def energia_banda(x, fs):
    ventana_fft = np.array(x)[-fs:] * np.hamming(fs)
    fft_vals = np.abs(np.fft.rfft(ventana_fft))
    freqs = np.fft.rfftfreq(fs, 1 / fs)
    idx = np.where((freqs >= lowcut) & (freqs <= highcut))
    return np.sum(fft_vals[idx] ** 2)


def analizar_banda(x, fs, nombre):
    if len(x) < fs:
        return None
    energia = energia_banda(x, fs)
    if umbral is None:
        print(f"[EEG {nombre}] Energy: {energia:.2e}")
    else:
        estado = "High attention" if energia > umbral else "Normal"
        print(f"[EEG {nombre}] State: {estado} | Energy: {energia:.2e}")
    return energia


# =================== Serial reading =================== #
buffer = ""


def leer_puerto(port):
    """Read every complete line waiting on the port and process its raw sample."""
    global buffer
    while port.in_waiting > 0:
        buffer += port.readline().decode('utf-8', errors='ignore')
        if not buffer.endswith('\n'):
            continue                       # partial line: wait for the rest
        line, buffer = buffer.strip(), ""  # one line at a time (see README)
        parts = line.split(',')
        if len(parts) < 2:
            continue
        try:
            y_r = float(parts[1])
        except ValueError:
            continue
        procesar_muestra(y_r)


# =================== Main =================== #
def main():
    ap = argparse.ArgumentParser(description="Real-time EEG band monitor.")
    ap.add_argument("--port", help="serial port of the board, e.g. COM4 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--band", choices=sorted(BANDAS), default="beta")
    ap.add_argument("--replay", help="'synthetic-eeg' or a CSV file to replay instead of a port")
    args = ap.parse_args()
    configurar_banda(args.band)

    if args.replay:
        from replay_serial import open_source
        arduino = open_source(args.replay, fs)
    elif args.port:
        import serial
        arduino = serial.Serial(args.port, args.baud, timeout=0.1)
        time.sleep(2)
    else:
        ap.error("give --port or --replay")

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.patch.set_facecolor('#222222')
    etiqueta = f"{args.band}: {lowcut:g}-{highcut:g} Hz"
    line_raw, = ax1.plot([], [], color="#219FD0", linewidth=1.5, label='Raw signal')
    line_filt, = ax2.plot([], [], color='#00BFFF', linewidth=1.5, label=f'Filtered ({etiqueta})')
    for ax in (ax1, ax2):
        ax.set_xlim(0, ventana)
        ax.set_facecolor('#2c2c2c')
        ax.grid(True, color='#444444')
        ax.legend(loc='upper right', facecolor='#2c2c2c', edgecolor='white', labelcolor='white')
    ax1.set_ylim(-20, 50)
    ax2.set_ylim(-10, 10)
    ax1.set_title('Raw signal')
    ax2.set_title(f'Filtered signal ({etiqueta})')   # the original title said 12-40 Hz

    ultimo_analisis = [time.time()]

    def update(frame):
        leer_puerto(arduino)
        if time.time() - ultimo_analisis[0] > 1:   # once per second
            analizar_banda(filt_data, fs, args.band)
            ultimo_analisis[0] = time.time()
        line_raw.set_data(range(len(raw_data)), raw_data)
        line_filt.set_data(range(len(filt_data)), filt_data)
        return line_raw, line_filt

    ani = animation.FuncAnimation(fig, update, interval=20, blit=True, cache_frame_data=False)
    plt.tight_layout()
    plt.show()
    arduino.close()


if __name__ == "__main__":
    main()
