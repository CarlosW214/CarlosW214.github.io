clear;close all;clc;

fs = 500;  %Sampling Frequency 
duration=2;
ecg_t = load("rec_1m.mat");
N=duration*fs;

y = ecg_t.val / 2000;   
y = y';
%figure
%plot(y(1:duration*fs,1))

%figure
ECG_norm = (y - mean(y)) ./ std(y); 
%plot(ECG_norm(1:duration*fs, 1))

ECG_1=ECG_norm(1:duration*fs);
ECG_1=ECG_1';
p = linspace(-2, 10, N);
[fil,col]=size(p);

figure
plot(p,ECG_1);
grid on
xlabel("Time (Seconds)");
ylabel("Amplitude");
title("Time Domain ECG");

k = linspace(-2, 2, N);  
mk = 0.9*sin(((2*pi*k)/3)+(pi/2));
vk=1.2*sin((2*pi*k)/3); 
P=[vk; 0 vk(1:length(mk)-1)]';  

ECG_wNoise=ECG_1+mk;

figure
plot(p,ECG_wNoise);

ECG_fft=fft(ECG_wNoise);
S_oneSide=ECG_fft(1:N/2);
f=fs*(0:N/2-1)/N;
ECG_fft_meg=abs(S_oneSide)/(N/2);

ECG_fft_2=fft(ECG_1);
S_oneSide=ECG_fft_2(1:N/2);
f=fs*(0:N/2-1)/N;
ECG_fft_meg2=abs(S_oneSide)/(N/2);

figure
plot(f,ECG_fft_meg2)
grid on
xlabel("Frequency (Hz)")
ylabel("Amplitude")
title("Frequency Domain ECG");

%FIltro de Media Movil FIR
n=10;
b=ones(1,n)/n;
ecg_filtrado=filter(b,1,ECG_wNoise);

ECF_F1=fft(ecg_filtrado);
S_oneSide=ECG_fft_2(1:N/2);
f=fs*(0:N/2-1)/N;
ECG_filtroFFT=abs(S_oneSide)/(N/2);

figure
subplot(221)
plot(p,ECG_wNoise,'r');
hold on
plot(p,ecg_filtrado,'b')
grid on
title('Filtro de Media Movil');

subplot(222)
plot(f,ECG_filtroFFT)
grid on
xlabel("Frequency (Hz)")
ylabel("Amplitude")
title(" Filter Frequency Domain ECG");

subplot(223)
plot(f,ECG_fft_meg)
grid on
xlabel("Frequency (Hz)")
ylabel("Amplitude")
title("Frequency Domain ECG");


