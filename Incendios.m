%% Cartografía del área quemada en El Arenal (Ávila, 2025) con una CNN y Sentinel-2
% Antonio Isabel García · Aprendizaje Automático · UFV
% La imagen se parte en dos: la red se entrena con la parte oeste y se
% evalúa en la parte este, que no ve. Se compara con el método clásico:
% un umbral sobre el dNBR.

clear; close all; diary off; rng(42);   % semilla fija: mismos resultados siempre
set(groot, 'DefaultFigureVisible', 'off')  % las figuras se guardan sin abrir ventanas (más rápido)
if ~isfolder('figuras'), mkdir figuras; end
if isfile('resultados.txt'), delete resultados.txt; end
diary resultados.txt                    % todo lo que se imprime queda guardado

% Rutas: imágenes en Descargas (pesan mucho para OneDrive), polígono en datos
pre  = 'S2B_MSIL2A_20250724T110619_N0511_R137_T30TUK_20250724T133722.SAFE';   % 24/07/2025
post = 'S2C_MSIL2A_20250808T110641_N0511_R137_T30TUK_20250808T144618.SAFE';   % 08/08/2025
img = 'C:/Users/anton/Downloads/';
elarenal = {[img pre '/' pre], [img post '/' post], 'datos/elarenal/EMSR826_observedEventA.json'};

%% 1. Cargar los datos (la primera vez tarda; después se lee de datos.mat)
if isfile('datos.mat')
    load datos.mat
    v = logical(v); y = logical(y);   % por si se guardaron como números
else
    [X, v, y] = cargar_incendio(elarenal{:});
    save datos.mat X v y -v7.3
end

% dNBR = NBR antes - NBR después, con NBR = (B8 - B12)/(B8 + B12).
% B8 es el canal 7 y B12 el 10; después, 17 y 20.
nbr = @(b8, b12) (b8 - b12) ./ (b8 + b12);
d = nbr(X(:,:,7), X(:,:,10)) - nbr(X(:,:,17), X(:,:,20));

%% 2. Partir la imagen en dos zonas que no se tocan
% Se busca la columna que deja ~60 % de lo quemado a la izquierda (train)
% y el resto a la derecha (test). Entre ambas se deja una franja de 32 px
% para que ningún parche de train vea píxeles de test.
q = cumsum(sum(y & v, 1)) / nnz(y & v);
corte = find(q >= 0.6, 1);
zonaTr = false(size(y)); zonaTr(:, 1:corte-16) = true;
zonaTe = false(size(y)); zonaTe(:, corte+16:end) = true;

%% 3. Análisis exploratorio
fprintf('Imagen: %d x %d px, %.1f %% válido, %.1f %% quemado (%.0f ha)\n', ...
    size(y), 100*mean(v(:)), 100*mean(y(v)), nnz(y & v) * 0.04);
fprintf('Train: %.0f ha quemadas | Test: %.0f ha quemadas\n', ...
    nnz(y & v & zonaTr) * 0.04, nnz(y & v & zonaTe) * 0.04);

% Las dos figuras del EDA solo se hacen si no existen ya (dibujarlas es lento)
hacerEDA = ~isfile('figuras/eda.png');
Xv = reshape(X, [], 20); qm = y(:) & v(:); nm = ~y(:) & v(:);

if hacerEDA
% Imagen de después en falso color (B12-B8-B4): lo quemado sale marrón
figure; rgb = X(:,:,[20 17 13]); s = sort(rgb(~isnan(rgb)));
imshow(rgb / s(round(0.99*end))); hold on        % contraste: el 1 % más claro, a blanco
contour(double(y), [0.5 0.5], 'w'); xline(corte, 'y', 'LineWidth', 2);
title('El Arenal después: contorno EMS (blanco), corte train | test (amarillo)');
exportgraphics(gcf, 'figuras/mapa_elarenal.png');

% Firma espectral media y histograma del dNBR por clase
lambda = [490 560 665 705 740 783 842 865 1610 2190];   % nm
figure('Position', [100 100 1000 380]);
subplot(1,2,1); hold on; grid on
plot(lambda, mean(Xv(qm, 1:10)), 'r--', lambda, mean(Xv(nm, 1:10)), 'g--', 'LineWidth', 1.5);
plot(lambda, mean(Xv(qm, 11:20)), 'r', lambda, mean(Xv(nm, 11:20)), 'g', 'LineWidth', 1.5);
legend('quemado antes', 'no quemado antes', 'quemado después', 'no quemado después');
xlabel('longitud de onda (nm)'); ylabel('reflectancia'); title('Firma espectral');
subplot(1,2,2); hold on; grid on
histogram(d(nm), -0.5:0.02:1.2, 'Normalization', 'pdf', 'EdgeColor', 'none');
histogram(d(qm), -0.5:0.02:1.2, 'Normalization', 'pdf', 'EdgeColor', 'none');
legend('no quemado', 'quemado'); xlabel('dNBR'); title('dNBR por clase');
exportgraphics(gcf, 'figuras/eda.png');
end

% Media y desviación de cada canal (solo zona de train) para normalizar
mu = reshape(mean(Xv(v(:) & zonaTr(:), :)), 1, 1, 20);
sg = reshape(std(Xv(v(:) & zonaTr(:), :)), 1, 1, 20);
clear Xv

%% 4. Baseline: umbral sobre el dNBR
% El umbral se elige con la zona de train (el de mejor F1) y se evalúa en test.
u = 0:0.01:0.8;
F = arrayfun(@(t) metricas(d > t, y, v & zonaTr), u);
[~, i] = max(F); uOpt = u(i);
fprintf('\nUmbral dNBR elegido en train: %.2f\n', uOpt);

%% 5. Parches
% Cada parche es de 32x32 px y su etiqueta es la del cuadrado central de
% 4x4 (quemado si lo está más de la mitad). En train se toman parches en
% posiciones al azar; en test, uno por cada cuadrado de 4x4, para rehacer
% el mapa completo y compararlo píxel a píxel con el dNBR.
P = 32; C = 4; m = (P - C) / 2;               % m = 14 px de contexto por lado
[H, W, ~] = size(X);
fq = conv2(double(y & v), ones(C), 'valid') / C^2;   % fracción quemada de cada 4x4
fv = conv2(double(v), ones(P), 'valid') / P^2;       % fracción válida de cada parche

% Candidatos de train: parche entero dentro de la zona de train y casi sin nubes
[r0, c0] = ndgrid(1:H-P+1, 1:corte-16-P+1);
ok = fv(sub2ind(size(fv), r0, c0)) > 0.9;
etq = fq(sub2ind(size(fq), r0 + m, c0 + m)) >= 0.5;
muestra = @(x, k) x(randperm(numel(x), min(k, numel(x))));
iTr = [muestra(find(ok & etq), 6000); muestra(find(ok & ~etq), 6000)];
XTr = parches(X, r0(iTr), c0(iTr), P, mu, sg);
YTr = categorical(etq(iTr));
fprintf('Parches de entrenamiento: %d (%d quemados)\n', numel(YTr), nnz(etq(iTr)));

%% 6. Red neuronal
capas = [
    imageInputLayer([32 32 20], 'Normalization', 'none')
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)                 % 32x32 -> 16x16
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)                 % 16x16 -> 8x8
    convolution2dLayer(3, 128, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling2dLayer
    dropoutLayer(0.3)                                 % evita que memorice
    fullyConnectedLayer(2)
    softmaxLayer];                                    % probabilidad de [no quemado, quemado]

opts = trainingOptions('adam', 'InitialLearnRate', 1e-3, 'MaxEpochs', 15, ...
    'MiniBatchSize', 128, 'Shuffle', 'every-epoch', ...
    'Metrics', 'accuracy', 'Plots', 'none', 'Verbose', true, 'VerboseFrequency', 50);  % progreso en la Command Window
net = trainnet(XTr, YTr, capas, 'crossentropy', opts);
clear XTr

%% 7. Prueba en la zona de test: CNN contra dNBR
% Un parche por cada cuadrado 4x4 de la zona de test
filas = m+1 : C : H-m-C+1;
cols  = corte+16+m : C : W-m-C+1;
[fr, fc] = ndgrid(filas, cols);
s = minibatchpredict(net, parches(X, fr(:)-m, fc(:)-m, P, mu, sg));
mapaCnn = false(size(y));
mapaCnn(filas(1):filas(end)+C-1, cols(1):cols(end)+C-1) = ...
    repelem(reshape(s(:,2) >= 0.5, numel(filas), numel(cols)), C, C);
zona = false(size(y));
zona(filas(1):filas(end)+C-1, cols(1):cols(end)+C-1) = true;
evaluar = v & zona;              % los dos métodos, en los mismos píxeles

[F1c, IoUc, prc, rec] = metricas(mapaCnn, y, evaluar);
[F1d, IoUd, prd, red] = metricas(d > uOpt, y, evaluar);
fprintf('\nZona de test       F1     IoU    precisión  recall\n');
fprintf('CNN             %.3f  %.3f  %.3f      %.3f\n', F1c, IoUc, prc, rec);
fprintf('dNBR > %.2f     %.3f  %.3f  %.3f      %.3f\n', uOpt, F1d, IoUd, prd, red);

figure('Position', [50 100 1200 400]);
subplot(1,3,1); imshow(y & evaluar);         title('Referencia EMS');
subplot(1,3,2); imshow(d > uOpt & evaluar);  title(sprintf('dNBR (IoU %.2f)', IoUd));
subplot(1,3,3); imshow(mapaCnn & evaluar);   title(sprintf('CNN (IoU %.2f)', IoUc));
exportgraphics(gcf, 'figuras/comparacion_test.png');
save red.mat net mu sg uOpt
set(groot, 'DefaultFigureVisible', 'on')
fprintf('\nListo. Figuras en la carpeta figuras/ y cifras en resultados.txt\n');
diary off


%% Funciones
function Pt = parches(X, r0, c0, P, mu, sg)
% Recorta los parches de P x P con esquina en (r0, c0) y los normaliza
Pt = zeros(P, P, 20, numel(r0), 'single');
for k = 1:numel(r0)
    Pt(:,:,:,k) = X(r0(k):r0(k)+P-1, c0(k):c0(k)+P-1, :);
end
Pt = (Pt - mu) ./ sg;
Pt(isnan(Pt)) = 0;               % sin dato -> la media
end

function [F1, IoU, prec, rec] = metricas(pred, real, valido)
% F1 e IoU de la clase "quemado" (la accuracy engaña: casi todo es no quemado)
p = pred(valido); r = real(valido);
TP = nnz(p & r); FP = nnz(p & ~r); FN = nnz(~p & r);
F1 = 2*TP / (2*TP + FP + FN);
IoU = TP / (TP + FP + FN);
prec = TP / (TP + FP);
rec = TP / (TP + FN);
end
