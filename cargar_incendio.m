function [X, valido, etiqueta] = cargar_incendio(dirPre, dirPost, ficheroEMS)
% Lee un incendio y lo deja listo para trabajar (sin Mapping Toolbox):
%   X        imagen de filas x columnas x 20 canales a 20 m
%            (canales 1-10 = bandas antes, 11-20 = las mismas bandas después)
%   valido   true donde no hay nubes ni falta de dato
%   etiqueta true donde Copernicus EMS marca área quemada

bandas = ["B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12"];

% Georreferencia de la imagen (viene en MTD_TL.xml): esquina superior
% izquierda en metros UTM y zona UTM. Cada píxel de 20 m.
f = dir(fullfile(dirPre, 'GRANULE', '*', 'MTD_TL.xml'));
txt = fileread(fullfile(f(1).folder, f(1).name));
t = regexp(txt, '<Geoposition resolution="20">\s*<ULX>(\d+)</ULX>\s*<ULY>(\d+)</ULY>', 'tokens', 'once');
ULX = str2double(t{1}); ULY = str2double(t{2});
zona = str2double(regexp(txt, 'EPSG:326(\d\d)', 'tokens', 'once'));

% Polígono de EMS (GeoJSON, lat/lon) pasado a metros UTM
[x, y] = leer_poligono(ficheroEMS, zona);

% Zona de recorte: el incendio más 2 km alrededor, en filas y columnas
cols  = max(1, floor((min(x) - 2000 - ULX) / 20) + 1) : min(5490, floor((max(x) + 2000 - ULX) / 20) + 1);
filas = max(1, floor((ULY - max(y) - 2000) / 20) + 1) : min(5490, floor((ULY - min(y) + 2000) / 20) + 1);

% Bandas de antes y de después
X = zeros(numel(filas), numel(cols), 20, 'single');
k = 0;
for carpeta = {dirPre, dirPost}
    for b = bandas
        k = k + 1;
        if b == "B08"   % B08 solo existe a 10 m: se lee el doble y se promedia 2x2
            A = single(imread(fichero(carpeta{1}, b), 'PixelRegion', ...
                {[2*filas(1)-1, 2*filas(end)], [2*cols(1)-1, 2*cols(end)]}));
            A(A == 0) = NaN;
            A = (A(1:2:end,1:2:end) + A(2:2:end,1:2:end) + A(1:2:end,2:2:end) + A(2:2:end,2:2:end)) / 4;
        else
            A = single(imread(fichero(carpeta{1}, b), 'PixelRegion', {filas([1 end]), cols([1 end])}));
            A(A == 0) = NaN;    % 0 = sin dato
        end
        X(:,:,k) = (A - 1000) / 10000;   % a reflectancia (offset de ESA desde 2022)
    end
end

% Píxeles válidos según la capa SCL de ESA (0 sin dato, 1 saturado,
% 3 sombra, 8-9 nube, 10 cirro). En la imagen de después no se quita la
% sombra (3) porque SCL suele confundir lo quemado con sombra.
sPre  = imread(fichero(dirPre,  "SCL"), 'PixelRegion', {filas([1 end]), cols([1 end])});
sPost = imread(fichero(dirPost, "SCL"), 'PixelRegion', {filas([1 end]), cols([1 end])});
valido = ~ismember(sPre, [0 1 3 8 9 10]) & ~ismember(sPost, [0 1 8 9 10]) & all(~isnan(X), 3);

% Etiqueta: 1 si el centro del píxel está dentro del polígono quemado.
% El polígono tiene ~700.000 vértices y calcularlo tarda mucho, así que si
% ya existe la máscara calculada (_mascara.mat junto al .json) se usa esa.
fm = strrep(ficheroEMS, '.json', '_mascara.mat');
if isfile(fm)
    S = load(fm);
    assert(isequal(S.filas(:), filas(:)) && isequal(S.cols(:), cols(:)), 'La máscara no coincide con el recorte');
    etiqueta = logical(S.etiqueta);
else
    [xg, yg] = meshgrid(ULX + 20*(cols-1) + 10, ULY - 20*(filas-1) - 10);
    warning('off', 'MATLAB:polyshape:repairedBySimplify');
    etiqueta = reshape(isinterior(polyshape(x, y), xg(:), yg(:)), size(xg));
end

fprintf('Recorte de %d x %d px, %.0f ha quemadas según EMS\n', size(etiqueta), nnz(etiqueta) * 0.04);
end

function f = fichero(dirSafe, banda)
% Ruta del .jp2 de una banda (B08 a 10 m, el resto a 20 m)
res = "20"; if banda == "B08", res = "10"; end
d = dir(fullfile(dirSafe, 'GRANULE', '*', 'IMG_DATA', "R" + res + "m", "*_" + banda + "_" + res + "m.jp2"));
assert(~isempty(d), 'No encuentro la banda %s en %s', banda, dirSafe);
f = fullfile(d(1).folder, d(1).name);
end

function [x, y] = leer_poligono(ficheroJSON, zona)
% Lee los polígonos del GeoJSON de EMS y los pasa a metros UTM.
% Todos los anillos van seguidos y separados por NaN (así los entiende polyshape).
g = jsondecode(fileread(ficheroJSON));
feats = g.features; if ~iscell(feats), feats = num2cell(feats); end
x = []; y = [];
for i = 1:numel(feats)
    for r = anillos(feats{i}.geometry.coordinates)
        [xr, yr] = utm(r{1}(:,2), r{1}(:,1), zona);
        x = [x; xr; NaN]; y = [y; yr; NaN]; %#ok<AGROW>
    end
end
end

function R = anillos(c)
% Saca cada anillo (N x 2, lon/lat) de las coordenadas del GeoJSON,
% que jsondecode devuelve como matrices o como celdas según el caso
R = {};
if iscell(c)
    for k = 1:numel(c), R = [R, anillos(c{k})]; end %#ok<AGROW>
    return
end
sz = size(c);
if numel(sz) == 2 && sz(2) == 2, R = {c}; return, end
c = reshape(c, [], sz(end-1), 2);
for k = 1:size(c, 1), R{end+1} = squeeze(c(k,:,:)); end %#ok<AGROW>
end

function [x, y] = utm(lat, lon, zona)
% Latitud/longitud (WGS84) -> metros UTM en la zona indicada (hemisferio norte)
a = 6378137; f = 1/298.257223563; k0 = 0.9996; e2 = f*(2-f); ep2 = e2/(1-e2);
phi = deg2rad(lat); dl = deg2rad(lon - (6*zona - 183));
N = a ./ sqrt(1 - e2*sin(phi).^2); T = tan(phi).^2; C = ep2*cos(phi).^2; A = cos(phi).*dl;
M = a*((1 - e2/4 - 3*e2^2/64 - 5*e2^3/256)*phi - (3*e2/8 + 3*e2^2/32 + 45*e2^3/1024)*sin(2*phi) ...
    + (15*e2^2/256 + 45*e2^3/1024)*sin(4*phi) - (35*e2^3/3072)*sin(6*phi));
x = k0*N.*(A + (1-T+C).*A.^3/6 + (5-18*T+T.^2+72*C-58*ep2).*A.^5/120) + 500000;
y = k0*(M + N.*tan(phi).*(A.^2/2 + (5-T+9*C+4*C.^2).*A.^4/24 + (61-58*T+T.^2+600*C-330*ep2).*A.^6/720));
end
