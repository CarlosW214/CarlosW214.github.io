"""
servo_keyboard.py - move the pan-tilt servos by hand with the arrow keys (test / calibration tool).

What it does
    Sends "(x,y)\n" servo angles (0-180, start at 90,90) to the ESP32 every time
    an arrow key is held: up/down change y, left/right change x (mirrored, as
    the camera faces the user). ESC quits. Same message format as track_object.py.

How to run
    python servo_keyboard.py --port COM4            # needs: pip install keyboard pyserial
    python servo_keyboard.py --port COM4 --step 2 --delay 0.03

Origin: key.py (May 2025); the COM port, step and delay are now arguments.
"""
import argparse
import sys
import time

import keyboard   # to read the arrow keys
import serial

min_servo = 0
max_servo = 180


def enviar_coordenada(esp32, x, y):
    coordenada = f"({x},{y})\n"
    esp32.write(coordenada.encode())
    print(f"Sent: {coordenada.strip()}")


def main():
    ap = argparse.ArgumentParser(description='Arrow-key control of the pan-tilt servos.')
    ap.add_argument('--port', required=True, help='serial port of the ESP32, e.g. COM4')
    ap.add_argument('--baud', type=int, default=9600)
    ap.add_argument('--step', type=int, default=1, help='degrees per key repeat')
    ap.add_argument('--delay', type=float, default=0.05, help='seconds between repeats')
    a = ap.parse_args()

    x, y = 90, 90
    esp32 = None
    try:
        esp32 = serial.Serial(a.port, a.baud, timeout=1)
        time.sleep(2)
        print("Servo control with the arrow keys. Press ESC to quit.")
        enviar_coordenada(esp32, x, y)  # start position

        while True:
            if keyboard.is_pressed("esc"):
                print("Exiting...")
                break
            if keyboard.is_pressed("down"):
                y = min(y + a.step, max_servo); enviar_coordenada(esp32, x, y); time.sleep(a.delay)
            if keyboard.is_pressed("up"):
                y = max(y - a.step, min_servo); enviar_coordenada(esp32, x, y); time.sleep(a.delay)
            if keyboard.is_pressed("right"):
                x = max(x - a.step, min_servo); enviar_coordenada(esp32, x, y); time.sleep(a.delay)
            if keyboard.is_pressed("left"):
                x = min(x + a.step, max_servo); enviar_coordenada(esp32, x, y); time.sleep(a.delay)

    except serial.SerialException as e:
        print(f"Could not open the serial port: {e}")
        sys.exit(1)
    finally:
        if esp32 is not None and esp32.is_open:
            esp32.close()
            print("Serial port closed.")


if __name__ == '__main__':
    main()
