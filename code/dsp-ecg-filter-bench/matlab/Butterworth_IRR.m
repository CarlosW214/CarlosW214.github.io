clear;close all;clc;

fs = 250;  % Frecuencia de muestreo
duration = 2;
N_ecg = duration * fs;
f = fs * (0:N_ecg/2-1)/N_ecg;          
ecg_t = load("0001m.mat");

y = ecg_t.val / 2000;   
y = y';
ECG_norm = (y - mean(y)) ./ std(y); 

ECG_1 = ECG_norm(1:duration*fs);
ECG_1 = ECG_1';
t = linspace(0, duration, N_ecg);  

noise_amplitude = 0.2;          
noise_60hz = noise_amplitude * sin(2 * pi * 60 * t)';  

ECG_fft_og=fft(ECG_1);
ECG_fft_mag_1 = abs(ECG_fft_og(1:N_ecg/2))/(N_ecg/2);

ECG_wNoise = ECG_1 + noise_60hz;
%ECG_wNoise = noise_60hz;

ECG_fft = fft(ECG_wNoise);
ECG_fft_mag_noise = abs(ECG_fft(1:N_ecg/2))/(N_ecg/2);

%%
subplot(2,2,1);
plot(t, ECG_1);
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('ECG Original');
xlim([0 duration]);

subplot(2,2,2);
plot(t, ECG_wNoise);
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('ECG con Ruido de 60 Hz');
xlim([0 duration]);

subplot(223)
plot(f, ECG_fft_mag_1);
grid on;
xlabel('Frecuencia (Hz)'); ylabel('Magnitud');
title('Espectro de Frecuencia Original');
xlim([0 100]);  % Enfoque en 0-100 Hz

subplot(2,2,4);
plot(f, ECG_fft_mag_noise);
grid on;
xlabel('Frecuencia (Hz)'); ylabel('Magnitud');
title('Espectro de Frecuencia');
xlim([0 100]);  % Enfoque en 0-100 Hz

%%ButterWorth

fc=60;
bandwidth=2;

order=4;
Fc_low=fc-bandwidth/2;
fc_high=fc+bandwidth/2;

[b,a]=butter(order,[Fc_low,fc_high]/(fs/2),'stop');
ECG_filter=filtfilt(b,a,ECG_wNoise);

disp('SOS matrix:');

disp(sos);

disp('Gain:');

disp(g);

ECG_fft_fil = fft(ECG_filter);
ECG_fft_mag_Fil = abs(ECG_fft_fil(1:N_ecg/2))/(N_ecg/2);

figure
subplot(231)
plot(t, ECG_wNoise);
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('ECG con Ruido de 60 Hz');
xlim([0 duration]);

subplot(234)
plot(f, ECG_fft_mag_noise);
grid on;
xlabel('Frecuencia (Hz)'); ylabel('Magnitud');
title('Espectro de Frecuencia');
xlim([0 100]);  % Enfoque en 0-100 Hz

subplot(232)
plot(t, ECG_filter);
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('Butterworth');
xlim([0 duration]);

subplot(235)
plot(f, ECG_fft_mag_Fil);
grid on;
xlabel('Frecuencia (Hz)'); ylabel('Magnitud');
title('Espectro de Frecuencia');
xlim([0 100]);  % Enfoque en 0-100 Hz

subplot(2,3,[3,6]);
plot(t,ECG_wNoise)
hold on
plot(t,ECG_filter)
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('ECG');
xlim([0 duration]);

figure
plot(t,ECG_wNoise)
hold on
plot(t,ECG_filter,'LineWidth',2)
grid on;
xlabel('Tiempo (s)'); ylabel('Amplitud');
title('ECG');
xlim([0 duration]);
