%% Segmentazione automatica di lesioni cutanee nel PH2Dataset

clear; close all; clc;

% Numero di immagini da processare
batch_number = 200;


% Loading del dataset
datasetRoot = uigetdir(pwd, 'Seleziona la cartella PH2Dataset');
if isequal(datasetRoot, 0)
    error('Selezione annullata.');
end

imageRoot = fullfile(datasetRoot, 'PH2 Dataset images');
if ~isfolder(imageRoot)
    imageRoot = datasetRoot;
end

% Definisco le cartelle di output
outputRoot = fullfile(fileparts(mfilename('fullpath')), 'Results');
maskOutputDir = fullfile(outputRoot, 'segmented_masks');
figureOutputDir = fullfile(outputRoot, 'summary_figures');
if ~isfolder(maskOutputDir), mkdir(maskOutputDir); end
if ~isfolder(figureOutputDir), mkdir(figureOutputDir); end


% Invoco la funzione findPH2Cases per prendere solo i casi validi, ovvero quelli con immagine e maschera
cases = findPH2Cases(imageRoot);
if isempty(cases)
    error('Nessuna coppia immagine/maschera PH2 trovata in: %s', imageRoot);
end

fprintf('Trovati %d casi PH2.\n', numel(cases));

if batch_number > numel(cases)
    error('Numero di elementi del batch superiori agli elementi possibili')
end

% Esempio a schermo: immagine RGB e maschera ground truth.
exampleRgb = imread(cases(1).imagePath);
exampleGt = readBinaryMask(cases(1).maskPath, size(exampleRgb, 1), size(exampleRgb, 2));
figure('Name', 'Esempio immagine e ground truth');
subplot(1, 2, 1); imshow(exampleRgb); title(sprintf('%s - RGB', cases(1).id));
subplot(1, 2, 2); imshow(exampleGt); title('Ground truth');

% Tabella risultati
results = table();

fprintf('Processo  casi %d PH2\n', batch_number)
for k = 1:batch_number
    caseId = cases(k).id;
    rgbImage = imread(cases(k).imagePath);
    groundTruth = readBinaryMask(cases(k).maskPath, size(rgbImage, 1), size(rgbImage, 2));

    % Funzione principale di segmentazione
    [segMask, intermediates] = segmentLesion(rgbImage);

    % Calcolo delle proprietà geometriche 
    props = measureSelectedRegion(segMask);

    % Calcolo delle metriche rispetto al groundTruth
    metrics = evaluateSegmentation(segMask, groundTruth);

    % Salvataggio della maschera
    imwrite(segMask, fullfile(maskOutputDir, [caseId '_segmented_otsu.png']));

    % Salvataggio della figura summary
    saveSummaryFigure(rgbImage, groundTruth, segMask, intermediates, caseId, ...
        fullfile(figureOutputDir, [caseId '_summary_otsu.png']));

    % Aggiunta della riga alla tabella dei risultati numerici
    row = table(string(caseId), metrics.Dice, metrics.IoU, metrics.Precision, ...
        metrics.Recall, metrics.AreaError, props.Area, props.Perimeter, ...
        props.CentroidX, props.CentroidY, props.Eccentricity, props.Circularity, ...
        'VariableNames', {'CaseID', 'Dice', 'IoU', 'Precision', 'Recall', ...
        'AreaError', 'Area', 'Perimeter', 'CentroidX', 'CentroidY', ...
        'Eccentricity', 'Circularity'});
    results = [results; row]; %#ok<AGROW>

    fprintf('%3d/%3d %s | Dice %.3f | IoU %.3f\n', ...
        k, batch_number, caseId, metrics.Dice, metrics.IoU);
end

metricsNames = {'Dice', 'IoU', 'Precision', 'Recall', 'AreaError'};
% applico mean e std alle colonne indicate da metricsNames dentro results
means = varfun(@mean, results, 'InputVariables', metricsNames);
stds = varfun(@std, results, 'InputVariables', metricsNames);

% tabella summary di media e deviazione standuard
summary = table("Media", means.mean_Dice, means.mean_IoU, means.mean_Precision, ...
    means.mean_Recall, means.mean_AreaError, ...
    'VariableNames', {'Statistica', 'Dice', 'IoU', 'Precision', 'Recall', 'AreaError'});
summary = [summary; table("Deviazione standard", stds.std_Dice, stds.std_IoU, ...
    stds.std_Precision, stds.std_Recall, stds.std_AreaError, ...
    'VariableNames', summary.Properties.VariableNames)];

writetable(results, fullfile(outputRoot, 'PH2_metriche_per_caso.csv'));
writetable(summary, fullfile(outputRoot, 'PH2_metriche_summary.csv'));

disp(results);
disp(summary);
fprintf('\nRisultati salvati in:\n%s\n', outputRoot);







% FUNZIONI

% Funzione che cerca tutti i casi validi di PH2 e restituisce una struct con id figura, path dell immagine e path della maschera
function cases = findPH2Cases(imageRoot)
caseDirs = dir(fullfile(imageRoot, 'IMD*'));
caseDirs = caseDirs([caseDirs.isdir]);
cases = struct('id', {}, 'imagePath', {}, 'maskPath', {});

for i = 1:numel(caseDirs)
    caseId = caseDirs(i).name;
    caseDir = fullfile(caseDirs(i).folder, caseDirs(i).name);
    imagePath = fullfile(caseDir, [caseId '_Dermoscopic_Image'], [caseId '.bmp']);
    maskPath = fullfile(caseDir, [caseId '_lesion'], [caseId '_lesion.bmp']);

    if isfile(imagePath) && isfile(maskPath)
        % il commento finale è per il code analyzer, per evitare che segnali warning dovuti alla crescita di cases
        cases(end + 1).id = caseId; %#ok<AGROW>
        cases(end).imagePath = imagePath;
        cases(end).maskPath = maskPath;
    end
end

% prendo gli indici ordinati e ordino i cases
[~, order] = sort({cases.id});
cases = cases(order);
end


% Funzione che legge la maschera, la converte in binaria (pixel=0: false, pixel=1: true) la porta alla stessa dimensione dell immagine.
function mask = readBinaryMask(maskPath, rows, cols)
maskImage = imread(maskPath);
if size(maskImage, 3) > 1
    maskImage = rgb2gray(maskImage);
end
mask = maskImage > 0;
if ~isequal(size(mask), [rows, cols])
    % con nearest i valori restano 0 e 1, non viene interpolato con valori intermedi
    mask = imresize(mask, [rows, cols], 'nearest');
end
end



% Funzione che seleziona il miglior candidato
function bestMask = keepBestLesionCandidate(mask)

% converto la maschera in tipo logico
mask = logical(mask);

% componenti connesse 
components = bwconncomp(mask);

% Se la maschera è vuota o c è solo una compoenente, ritorna la maschera vuota
if components.NumObjects == 0 || components.NumObjects == 1
    bestMask = mask;
    return;
end

% calcola le proprietà geoemtriche delle componenti
stats = regionprops(components, 'Area', 'Centroid', 'Solidity');

% centro dell immagine 
imageCenter = fliplr(size(mask) / 2);

% norma euclidea del vettore 
maxDistance = norm(imageCenter);

$ creo un vettore di 0 per ogni componente 
scores = zeros(components.NumObjects, 1);

for i = 1:components.NumObjects
    % calcola quando è distante dal centro e assegna uno score basata su aree grandi, compatte e non lontane dal centro
    distancePenalty = norm(stats(i).Centroid - imageCenter) / maxDistance;
    scores(i) = stats(i).Area * max(stats(i).Solidity, 0.1) * (1 - 0.35 * distancePenalty);
end

% componente con score massimo 
[~, bestIdx] = max(scores);

% creo una maschera vuota della stessa dimensione dell originale e poi aggiungo la componente con score massimo
bestMask = false(size(mask));
bestMask(components.PixelIdxList{bestIdx}) = true;
end


% Funzione che calcola le prorprietà geoemtriche
function props = measureSelectedRegion(mask)
stats = regionprops(mask, 'Area', 'Perimeter', 'Centroid', 'Eccentricity');

if isempty(stats)
    props = struct('Area', 0, 'Perimeter', 0, 'CentroidX', NaN, ...
        'CentroidY', NaN, 'Eccentricity', NaN, 'Circularity', NaN);
    return;
end

% seleziona la componenete con area più grande
[~, idx] = max([stats.Area]);
selected = stats(idx);
props.Area = selected.Area;
props.Perimeter = selected.Perimeter;
props.CentroidX = selected.Centroid(1);
props.CentroidY = selected.Centroid(2);
props.Eccentricity = selected.Eccentricity;
props.Circularity = 4 * pi * selected.Area / max(selected.Perimeter ^ 2, eps);
end


% funzione di valutazione metriche
function metrics = evaluateSegmentation(segMask, groundTruth)
segMask = logical(segMask);
groundTruth = logical(groundTruth);

tp = nnz(segMask & groundTruth);
fp = nnz(segMask & ~groundTruth);
fn = nnz(~segMask & groundTruth);

metrics.Dice = safeDivide(2 * tp, 2 * tp + fp + fn);
metrics.IoU = safeDivide(tp, tp + fp + fn);
metrics.Precision = safeDivide(tp, tp + fp);
metrics.Recall = safeDivide(tp, tp + fn);
metrics.AreaError = safeDivide(abs(nnz(segMask) - nnz(groundTruth)), nnz(groundTruth));
end

function value = safeDivide(numerator, denominator)
if denominator == 0
    value = NaN;
else
    value = numerator / denominator;
end
end


% funzione di salvataggio
function saveSummaryFigure(rgbImage, groundTruth, segMask, out, caseId, outputPath)
figureHandle = figure('Visible', 'off', 'Position', [100 100 1600 900]);


% NON UTILIZZATO
% overlayImage = blendMask(rgbImage, segMask, [1 0 0], 0.45);
% gtBoundary = bwperim(groundTruth);
% segBoundary = bwperim(segMask);
% boundaryOverlay = im2double(rgbImage);
% boundaryOverlay = drawBoundary(boundaryOverlay, gtBoundary, [0 1 0]);
% boundaryOverlay = drawBoundary(boundaryOverlay, segBoundary, [1 0 0]);

subplot(2, 5, 1); imshow(rgbImage); title('Originale RGB');
subplot(2, 5, 2); imshow(out.Gray); title('Scala di grigi');
subplot(2, 5, 3); imshow(out.FilteredEnhanced); title('Filtro + contrasto');
subplot(2, 5, 4); imshow(out.OtsuOnly); title('Solo Otsu');
subplot(2, 5, 5); imshow(out.CleanMask); title('Otsu + morfologia');
subplot(2, 5, 6); imshow(segMask); title('Finale watershed');
subplot(2, 5, 7); imshow(groundTruth); title('Ground truth');
subplot(2, 5, 8); imshow(out.CannyEdges); title('Edge Canny');
subplot(2, 5, 9); imshow(out.WatershedRaw); title('Watershed grezzo');
subplot(2, 5, 10); imshow(out.WatershedMarkers); title('Watershed con marker');

sgtitle("Caso " + string(caseId));

try
    exportgraphics(figureHandle, outputPath, 'Resolution', 150);
catch
    saveas(figureHandle, outputPath);
end
close(figureHandle);
end


% Funzione di segmentazione
function [finalMask, out] = segmentLesion(rgbImage)

% converto in grigi e normalizzo l immagine 
grayImage = im2double(rgb2gray(rgbImage));
rgbDouble = im2double(rgbImage);

% prendo il valore minore dei tre canali per costruire il darkChannel
darkChannel = min(rgbDouble, [], 3);

% filtro mediano
medianFiltered = medfilt2(darkChannel, [5 5], 'symmetric');
% filtro gaussiano
smoothed = imgaussfilt(medianFiltered, 2);
% aumento il contrasto
enhanced = imadjust(smoothed);

% segmentazione con Otsu
otsuLevel = graythresh(enhanced);
% prendo come maschera i valori che non superano la soglia di otsu
initialMask = enhanced < otsuLevel;

% dalla maschera rimuovo tutto ciò che tocca il bordo, ipotizzando che l immagine che sia centrata, gestisco anche fallback qualora dovesse essere cancellata l intera immagine
initialMask = imclearborder(initialMask);
if ~any(initialMask(:))
    initialMask = enhanced < otsuLevel;
end

% pulizia morfologica
seSmall = strel('disk', 4);
seLarge = strel('disk', 12);

cleanMask = imopen(initialMask, seSmall);
cleanMask = imclose(cleanMask, seLarge);
cleanMask = bwareaopen(cleanMask, round(numel(cleanMask) * 0.002));

% prendo il "candidato migliore"
cleanMask = keepBestLesionCandidate(cleanMask);

% fallback se ho eliminato la maschera intera
if ~any(cleanMask(:))
    % enanched < otsuLevel in questo caso ha permesso di risolvere casi critici, come il caso IMD409
    cleanMask = keepBestLesionCandidate(enhanced < otsuLevel);
end

cleanMask = imfill(cleanMask, 'holes');

% watershed grezzo sul gradiente
gradientImage = imgradient(smoothed);
watershedRaw = watershed(gradientImage);

% watershed con marker usato per rifinire la maschera finale

% il nucleo interno alla regione, il centro della lesione
markerMask = imerode(cleanMask, strel('disk', 8));

% se rimane un pixel edlla maschera 
if any(markerMask(:))
    % ricostruisco morfologicamente espandendo il marker all interno di cleanMask
    markerMask = imreconstruct(markerMask, cleanMask);
else
    % se l erosione cancella tutto, fallback e uso l intera clean mask come marker
    markerMask = cleanMask;
end

% regione in cui cercare il bordo
searchRegion = imdilate(cleanMask, strel('disk', 15));

% impongo i minimi dentro la lesione oppure all esterno dell area di ricerca 
modifiedGradient = imimposemin(gradientImage, markerMask | ~searchRegion);

% watershed è ora applicato al gradiente con i minimi controllati 
watershedMarkers = watershed(modifiedGradient);

labelsInMarker = watershedMarkers(markerMask & watershedMarkers > 0);

% se trovo almeno una regione watershed dentro il marker
if ~isempty(labelsInMarker)
    % scelgo la label più frequente dentro il maker 
    lesionLabel = mode(labelsInMarker);

    % applico la maschera watershed alla finalMask
    finalMask = watershedMarkers == lesionLabel;

    % evito che la regione si estenda troppo, utilizzando la searchRegion
    finalMask = finalMask & searchRegion;
else
    % fallback
    finalMask = cleanMask;
end

% pulizia morfologica finale
finalMask = imfill(finalMask, 'holes');
finalMask = imopen(finalMask, strel('disk', 2));
finalMask = imclose(finalMask, strel('disk', 4));
finalMask = keepBestLesionCandidate(finalMask);

% fallback
if ~any(finalMask(:))
    finalMask = cleanMask;
end

% output intermedi
out.Gray = grayImage;
out.FilteredEnhanced = enhanced;
out.InitialMask = initialMask;
% applico Canny per vedere i bordi
out.CannyEdges = edge(enhanced, 'Canny');
% label2rgb serve a convertire un immagine etichettata in rgb, gli argomenti definiscono come dev essere rappresentata l immagine. Colormap jet
out.WatershedRaw = label2rgb(watershedRaw, 'jet', 'k', 'shuffle');
out.WatershedMarkers = label2rgb(watershedMarkers, 'jet', 'k', 'shuffle');
out.OtsuOnly = initialMask;
out.CleanMask = cleanMask;
out.FinalMask = finalMask;
end




% FUNZIONI NON UTILIZZATE - BOUNDRY E OVERLAY
% function overlay = blendMask(rgbImage, mask, color, alpha)
% overlay = im2double(rgbImage);
% for channel = 1:3
%     plane = overlay(:, :, channel);
%     plane(mask) = (1 - alpha) * plane(mask) + alpha * color(channel);
%     overlay(:, :, channel) = plane;
% end
% end
% 
% function imageOut = drawBoundary(imageIn, boundaryMask, color)
% imageOut = imageIn;
% for channel = 1:3
%     plane = imageOut(:, :, channel);
%     plane(boundaryMask) = color(channel);
%     imageOut(:, :, channel) = plane;
% end
% end
