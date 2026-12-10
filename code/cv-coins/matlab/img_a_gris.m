function gris=img_a_gris(I)
    img=double(I);
    [fil,col,n]=size(I);
    imgG=zeros([fil,col]);
    if (n==3)
        R=img(:,:,1);
        G=img(:,:,2);
        B=img(:,:,3);
        for y=1:fil-1
            for x=1:col-1
                grisC=0.299*R(y,x) + 0.587*G(y,x) + 0.114*B(y,x);
                imgG(y:y+1,x:x+1)=grisC;
            end
        end
    else
        gris=img;
    end
    gris=imgG;
end
