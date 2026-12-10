fs = 250; % frecuencia de muestreo
ecg_t = load("rec_1m.mat");
y = ecg_t.val / 2000; % escalado del ECG
y = y'; % transponer para que sea fila si es necesario

% Seleccionar una ventana de 5 segundos
segment = y(1:5*fs,1); 

% Aplicar FFT
N = length(segment); % número de muestras
Y = fft(segment); % FFT
f = (0:N-1)*(fs/N); % vector de frecuencias

% Magnitud normalizada
mag = abs(Y)/N;

% Graficar la señal original
figure
subplot(2,1,1)
plot((0:N-1)/fs, segment)
title('ECG signal (first 5 seconds)')
xlabel('Time [s]')
ylabel('Amplitude')

% Graficar el espectro (solo hasta fs/2)
subplot(2,1,2)
plot(f(1:floor(N/2)), mag(1:floor(N/2)))
title('Magnitude Spectrum of ECG')
xlabel('Frequency [Hz]')
ylabel('Magnitude')
