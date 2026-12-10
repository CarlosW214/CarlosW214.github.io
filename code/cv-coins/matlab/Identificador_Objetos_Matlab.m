clc;clear;close all

img=imread("monedas_3.jpg");
img_gris=img_a_gris(img);

[fil,col]=size(img_gris);   
img_bw=zeros(size(img_gris));
T=220;
img_bin=imbinarize(img_gris/255);

for y=1:fil
    for x=1:col
        if img_gris(y,x)>=T
            img_bw(y,x)=0;
        else
            img_bw(y,x)=1;
        end
    end
end
%figure
%imshow(img_bw)

%Filtro Mediana
k=15;
lim=floor(k/2);
img_bw_2=zeros(size(img_bw));


for i=1+lim:fil-lim
    for j=1+lim:col-lim
        v_c=img_bw(i-lim:i+lim, j-lim:j+lim);
        mediana=median(v_c,"all");
        img_bw_2(i,j)=mediana;
    end
end

img_bw_3=imbinarize(img_bw_2);
figure
imshow(img_bw_3);

[label,N_monedas]=bwlabel(img_bw_3);
monedas=cell(1,N_monedas);

for l=1:N_monedas
    objeto=label==l;

    [f,c]=find(objeto);
    min_f=min(f);
    max_f=max(f);
    min_c=min(c);
    max_c=max(c);

    moneda_aislada=objeto(min_f:max_f, min_c:max_c);
    nombre_variable = ['moneda_', num2str(l)];
    eval([nombre_variable, ' = moneda_aislada;']);
    monedas{l}=moneda_aislada;

    figure
    imshow(moneda_aislada);
    title(['Moneda ',num2str(l)]);

end

%Centroide aka Centro de gravedad [x,y]. y poner las matrices en nueva.

p_0 = 0; q_0 = 0; p_1 = 1; q_1 = 1; p_2=2;q_2=2;p_3=3;q_3=3;

centros=zeros(2,N_monedas);

for h=1:N_monedas
    moneda=monedas{1,h};
    [fil_m,col_m]=size(moneda);
    [Xp,Yp]= meshgrid(1:col_m, 1:fil_m);

    m_00 = sum(sum((Xp.^p_0) .* (Yp.^q_0) .* moneda));
    m_01 = sum(sum((Xp.^p_0) .* (Yp.^q_1) .* moneda));
    m_10 = sum(sum((Xp.^p_1) .* (Yp.^q_0) .* moneda));
    m_11 = sum(sum((Xp.^p_1) .* (Yp.^q_1) .* moneda));
    
    %Centro De gravedad
    centros(1,h)=m_10/m_00;
    centros(2,h)=m_01/m_00;

end

centros=round(centros);
canales_color=cell(3,N_monedas);


imagen_normal=zeros(fil,col,3);
circulos_3=cell(1,N_monedas);

for t=1:N_monedas

    R=zeros(size(monedas{1,t}));
    nombre_variable=(['R_',num2str(t)]);
    eval([nombre_variable, '=R']);
    canales_color{1,t}=R;
   
    nombre_variable=(['G_',num2str(t)]);
    eval([nombre_variable, '=R']);
    canales_color{2,t}=R;

    nombre_variable=(['B_',num2str(t)]);
    eval([nombre_variable, '=R']);
    canales_color{3,t}=R;

    canales_color{1,t}=monedas{1,t}*255;
    canales_color{2,t}=monedas{1,t}*255;
    canales_color{3,t}=monedas{1,t}*255;

    [fil_rep,col_rep]=size(monedas{1,t});

    for y=1:fil_rep
        for x=1:col_rep
            if (x==centros(1,t))&&(y==centros(2,t))
                canales_color{1,t}(y-5:y+5,x-5:x+5)=255;
                canales_color{2,t}(y-5:y+5,x-5:x+5)=0;
                canales_color{3,t}(y-5:y+5,x-5:x+5)=0;
            end
        end
    end

    imagen_f1=cat(3,canales_color{1,t},canales_color{2,t},canales_color{3,t});
    circulos_3{1,t}=imagen_f1;

    figure
    imshow(imagen_f1/255)
    title(['Moneda ',num2str(t)]);

end

for g=1:N_monedas

    objeto =label == g; 
    [f, c] = find(objeto);
    min_f = min(f);
    max_f = max(f);
    min_c = min(c);
    max_c = max(c);

    mascara = objeto(min_f:max_f, min_c:max_c);

    for k = 1:3  
        imagen_normal(min_f:max_f, min_c:max_c, k) = circulos_3{1,g}(:, :, k) .*mascara;
    end
end

figure
imshow(imagen_normal/255)
img_color_procesada=zeros(size(img));

for y=1:fil
    for x=1:col
        
        if (imagen_normal(y,x,2)<=10)&&(imagen_normal(y,x,1)>=10)
            img_color_procesada(y,x,1)=255;
            img_color_procesada(y,x,2)=0;
            img_color_procesada(y,x,3)=0;
        else
            img_color_procesada(y,x,1)=img(y,x,1);
            img_color_procesada(y,x,2)=img(y,x,2);
            img_color_procesada(y,x,3)=img(y,x,3);
            
        end
        
    end
end
figure
imshow(img)
figure
imshow(img_color_procesada/255)