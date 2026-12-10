fs = 250;               % Frecuencia de muestreo
fc = 60;                % Frecuencia central
bandwidth = 2;          % Ancho de banda
order = 4;              % Orden del filtro

% Cálculo de las frecuencias de corte
Fc_low = fc - bandwidth/2;  % 59 Hz
Fc_high = fc + bandwidth/2; % 61 Hz

% Diseño del filtro Butterworth
[b, a] = butter(order/2, [Fc_low, Fc_high]/(fs/2), 'stop');

% Descomposición en etapas biquad
[sos, g] = tf2sos(b, a);

% Coeficientes para la primera etapa (con ganancia incluida)
bq1_b0 = sos(1,1)*g;
bq1_b1 = sos(1,2)*g;
bq1_b2 = sos(1,3)*g;
bq1_a1 = sos(1,5);
bq1_a2 = sos(1,6);

% Coeficientes para la segunda etapa
bq2_b0 = sos(2,1);
bq2_b1 = sos(2,2);
bq2_b2 = sos(2,3);
bq2_a1 = sos(2,5);
bq2_a2 = sos(2,6);