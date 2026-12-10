clear;close all;clc;

fs = 500;  % Frecuencia de muestreo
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

ECG_fft = fft(ECG_wNoise);
ECG_fft_mag_noise = abs(ECG_fft(1:N_ecg/2))/(N_ecg/2);

%%
subplot(2,2,1);
plot(t, ECG_1);
grid on;
xlabel('Time (s)'); ylabel('Amplitud');
title('ORiginal ECG');
xlim([0 duration]);

subplot(2,2,2);
plot(t, ECG_wNoise);
grid on;
xlabel('Time (s)'); ylabel('Amplitud');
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

b0_1=0.9969833987043458;
b1_1=-1.453885563992101;
b2_1=0.9969833987043456;
a1_1=1.4540137857867534;
a2_1=-0.9969785510519775;

b0_2=1;
b1_2=-1.458284627288211;
b2_2=0.9999999999999998;
a1_2=1.458149770368452;
a2_2=-0.9969882464010507;

[b1, a1] = deal([b0_1 b1_1 b2_1], [1 -a1_1 -a2_1]);
[b2, a2] = deal([b0_2 b1_2 b2_2], [1 -a1_2 -a2_2]);

stage1 = filter(b1, a1, ECG_wNoise);
ECG_filter = filter(b2, a2, stage1);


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
title('Filtro de Media Movil FIR');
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