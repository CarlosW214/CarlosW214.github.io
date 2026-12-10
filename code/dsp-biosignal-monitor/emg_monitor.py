"""
emg_monitor.py - real-time EMG monitor: band-pass filter, FFT band energy, muscle state -> command to the board

What it does
    Reads the EMG streamed by a microcontroller over serial (one line "a,b" per
    sample at 1000 Hz; b is the raw sample) and:
        1. filters every sample with a 4th-order Butterworth band-pass 50-150 Hz
           (filter state kept between samples)
        2. once per second, takes the last 1 s of filtered signal, applies a
           Hamming window, computes the FFT and sums |X|^2 over 80-250 Hz
        3. classifies the energy with fixed thresholds and sends one byte back:
               energy > 1.3e7           -> "CONTRACTION" -> 'B'
               1.8e6 <= energy <= 5e6   -> "PRONATION"   -> 'C'
               energy < 7e5             -> "RELAXED"     -> 'A'
               anything else            -> no command
    Two live plots: raw and filtered signal.

How to run
    python emg_monitor.py --port COM8 [--baud 115200]
    python emg_monitor.py --replay synthetic-emg
        no hardware: replays a synthetic test signal (relaxed / strong / weak bursts);
        the bytes that would go to the board are printed instead

Inputs
    Serial lines "a,b\\n" at 1000 samples/s; only b (raw EMG, ADC units) is used.
    The thresholds were tuned on the original electrodes and amplifier.
"""
import argparse
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.signal import butter, lfilter, lfilter_zi

# =================== Parameters =================== #
fs = 1000        # sampling rate of the board (Hz)
ventana = 1000   # samples on screen
lowcut = 50.0
highcut = 150.0  # an earlier version used 450 Hz

# =================== Buffers =================== #
raw_data = deque([0] * ventana, maxlen=ventana)
filt_data = deque([0] * ventana, maxlen=ventana)


# =================== Band-pass filter =================== #
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype='band')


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


# =================== FFT analysis =================== #
def energia_banda(x, fs):
    """Energy of the last second of x in the 80-250 Hz band (Hamming window)."""
    ventana_fft = np.array(x)[-fs:] * np.hamming(fs)
    fft_vals = np.abs(np.fft.rfft(ventana_fft))
    freqs = np.fft.rfftfreq(fs, 1 / fs)
    idx_banda = np.where((freqs >= 80) & (freqs <= 250))
    return np.sum(fft_vals[idx_banda] ** 2)


def clasificar(energia):
    """Fixed, empirically tuned thresholds -> (state, byte for the board or None)."""
    if energia > 1.3e7:
        return "CONTRACTION", b'B'
    elif 1.8e6 <= energia <= 5e6:
        return "PRONATION", b'C'
    elif energia < 7e5:
        return "RELAXED", b'A'
    return " -- ", None


def analizar_estado_muscular(port, x, fs):
    if len(x) < fs:
        return  # wait for one second of data
    energia = energia_banda(x, fs)
    estado, comando = clasificar(energia)
    if comando is not None:
        port.write(comando)
    print(f"[Muscle state] {estado} | Energy: {energia:.2e}")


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
    ap = argparse.ArgumentParser(description="Real-time EMG monitor.")
    ap.add_argument("--port", help="serial port of the board, e.g. COM8 or /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--replay", help="'synthetic-emg' or a CSV file to replay instead of a port")
    args = ap.parse_args()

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
    line_raw, = ax1.plot([], [], color='#00FF00', linewidth=1.5, label='Raw signal')
    line_filt, = ax2.plot([], [], color='#00F5A0', linewidth=1.5, label='Filtered (50-150 Hz)')
    for ax in (ax1, ax2):
        ax.set_xlim(0, ventana)
        ax.set_facecolor('#2c2c2c')
        ax.grid(True, color='#444444')
        ax.legend(loc='upper right', facecolor='#2c2c2c', edgecolor='white', labelcolor='white')
    ax1.set_ylim(-200, 200)
    ax2.set_ylim(-100, 100)
    ax1.set_title('Raw signal')
    ax2.set_title('Filtered signal (50-150 Hz)')

    ultimo_analisis = [time.time()]

    def update(frame):
        leer_puerto(arduino)
        if time.time() - ultimo_analisis[0] > 1:   # once per second
            analizar_estado_muscular(arduino, filt_data, fs)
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
