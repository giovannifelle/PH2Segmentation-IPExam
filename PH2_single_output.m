%% ATTENZIONE: questo codice è secondario e non corrisponde al codice del progetto, è stato utilizzato per la creazione delle visualizzazioni utilizzate nella presentazione.


clear; close all; clc;

caseId = 'IMD002';
datasetRoot = fullfile(fileparts(mfilename('fullpath')), 'PH2Dataset');
imageRoot = fullfile(datasetRoot, 'PH2 Dataset images');
caseDir = fullfile(imageRoot, caseId);

imagePath = fullfile(caseDir, [caseId '_Dermoscopic_Image'], [caseId '.bmp']);
maskPath = fullfile(caseDir, [caseId '_lesion'], [caseId '_lesion.bmp']);

if ~isfile(imagePath)
    error('Immagine non trovata: %s', imagePath);
end

if ~isfile(maskPath)
    error('Maschera ground truth non trovata: %s', maskPath);
end

outputRoot = fullfile(fileparts(mfilename('fullpath')), 'Single_Result');
if ~isfolder(outputRoot), mkdir(outputRoot); end

rgbImage = imread(imagePath);
groundTruth = readBinaryMask(maskPath, size(rgbImage, 1), size(rgbImage, 2));

[segMask, out] = segmentLesionSingle(rgbImage);
props = measureSelectedRegion(segMask);
metrics = evaluateSegmentation(segMask, groundTruth);

% Immagini singole per le slide.
saveImage(rgbImage, fullfile(outputRoot, '01_originale_rgb.png'));
saveImage(groundTruth, fullfile(outputRoot, '01_ground_truth.png'));
saveImage(out.Gray, fullfile(outputRoot, '02_scala_di_grigi.png'));
saveImage(out.DarkChannel, fullfile(outputRoot, '02_dark_channel.png'));
saveImage(out.MedianFiltered, fullfile(outputRoot, '03_filtro_mediano.png'));
saveImage(out.Smoothed, fullfile(outputRoot, '03_filtro_gaussiano.png'));
saveImage(out.FilteredEnhanced, fullfile(outputRoot, '03_contrasto_imadjust.png'));
saveImage(out.OtsuOnly, fullfile(outputRoot, '04_otsu_only.png'));
saveImage(out.InitialMask, fullfile(outputRoot, '05_maschera_iniziale_clearborder.png'));
saveImage(out.OpenMask, fullfile(outputRoot, '06_morfologia_open.png'));
saveImage(out.CloseMask, fullfile(outputRoot, '06_morfologia_close.png'));
saveImage(out.AreaOpenMask, fullfile(outputRoot, '06_morfologia_areaopen.png'));
saveImage(out.CleanMaskBeforeFill, fullfile(outputRoot, '07_candidato_selezionato.png'));
saveImage(out.CleanMask, fullfile(outputRoot, '07_clean_mask_fill_holes.png'));
saveImage(out.GradientImage, fullfile(outputRoot, '08_gradiente.png'));
saveImage(out.CannyEdges, fullfile(outputRoot, '08_canny_edges.png'));
saveImage(out.WatershedRaw, fullfile(outputRoot, '08_watershed_grezzo.png'));
saveImage(out.MarkerMask, fullfile(outputRoot, '08_marker_mask.png'));
saveImage(out.SearchRegion, fullfile(outputRoot, '08_search_region.png'));
saveImage(out.WatershedMarkers, fullfile(outputRoot, '08_watershed_marker_controlled.png'));
saveImage(out.FinalMask, fullfile(outputRoot, '09_final_mask.png'));
saveImage(blendMask(rgbImage, out.FinalMask, [1 0 0], 0.45), fullfile(outputRoot, '09_overlay_finale.png'));

saveFilterContrastFigure(out, fullfile(outputRoot, '03_filtri_contrasto_tripla.png'));
saveCandidateFigure(out.CandidateMasks, out.CandidateScores, fullfile(outputRoot, '07_candidati_top.png'));
saveWatershedFigure(out, fullfile(outputRoot, '08_watershed_pipeline.png'));
saveComparisonFigure(rgbImage, groundTruth, segMask, fullfile(outputRoot, '10_confronto_finale.png'));

summary = table(string(caseId), metrics.Dice, metrics.IoU, metrics.Precision, ...
    metrics.Recall, metrics.AreaError, props.Area, props.Perimeter, ...
    props.CentroidX, props.CentroidY, props.Eccentricity, props.Circularity, ...
    'VariableNames', {'CaseID', 'Dice', 'IoU', 'Precision', 'Recall', ...
    'AreaError', 'Area', 'Perimeter', 'CentroidX', 'CentroidY', ...
    'Eccentricity', 'Circularity'});
writetable(summary, fullfile(outputRoot, 'IMD002_metriche.csv'));

fprintf('Output singoli salvati in:\n%s\n', outputRoot);
disp(summary);

function [finalMask, out] = segmentLesionSingle(rgbImage)
grayImage = im2double(rgb2gray(rgbImage));
rgbDouble = im2double(rgbImage);
darkChannel = min(rgbDouble, [], 3);

medianFiltered = medfilt2(darkChannel, [5 5], 'symmetric');
smoothed = imgaussfilt(medianFiltered, 2);
enhanced = imadjust(smoothed);

% Segmentazione iniziale con Otsu
otsuLevel = graythresh(enhanced);
initialMask = enhanced < otsuLevel;

initialMask = imclearborder(initialMask);
if ~any(initialMask(:))
    initialMask = enhanced < otsuLevel;
end

% Pulizia morfologica
seSmall = strel('disk', 4);
seLarge = strel('disk', 12);

openMask = imopen(initialMask, seSmall);
closeMask = imclose(openMask, seLarge);
areaOpenMask = bwareaopen(closeMask, round(numel(closeMask) * 0.002));
[cleanMask, candidateMasks, candidateScores] = keepBestLesionCandidateWithDetails(areaOpenMask);

if ~any(cleanMask(:))
    [cleanMask, candidateMasks, candidateScores] = keepBestLesionCandidateWithDetails(enhanced < otsuLevel);
end

cleanMaskBeforeFill = cleanMask;
cleanMask = imfill(cleanMask, 'holes');

% Watershed grezzo sul gradiente
gradientImage = imgradient(smoothed);
watershedRaw = watershed(gradientImage);

% Watershed con marker usato per rifinire la maschera finale
markerMask = imerode(cleanMask, strel('disk', 8));

if any(markerMask(:))
    markerMask = imreconstruct(markerMask, cleanMask);
else
    markerMask = cleanMask;
end

searchRegion = imdilate(cleanMask, strel('disk', 15));

modifiedGradient = imimposemin(gradientImage, markerMask | ~searchRegion);
watershedMarkers = watershed(modifiedGradient);

labelsInMarker = watershedMarkers(markerMask & watershedMarkers > 0);

if ~isempty(labelsInMarker)
    lesionLabel = mode(labelsInMarker);
    finalMask = watershedMarkers == lesionLabel;
    finalMask = finalMask & searchRegion;
else
    finalMask = cleanMask;
end

% Pulizia finale
finalMask = imfill(finalMask, 'holes');
finalMask = imopen(finalMask, strel('disk', 2));
finalMask = imclose(finalMask, strel('disk', 4));
finalMask = keepBestLesionCandidate(finalMask);

if ~any(finalMask(:))
    finalMask = cleanMask;
end

% Output intermedi
out.Gray = grayImage;
out.DarkChannel = darkChannel;
out.MedianFiltered = medianFiltered;
out.Smoothed = smoothed;
out.FilteredEnhanced = enhanced;
out.InitialMask = initialMask;
out.OpenMask = openMask;
out.CloseMask = closeMask;
out.AreaOpenMask = areaOpenMask;
out.CleanMaskBeforeFill = cleanMaskBeforeFill;
out.CleanMask = cleanMask;
out.CandidateMasks = candidateMasks;
out.CandidateScores = candidateScores;
out.GradientImage = mat2gray(gradientImage);
out.MarkerMask = markerMask;
out.SearchRegion = searchRegion;
out.CannyEdges = edge(enhanced, 'Canny');
out.WatershedRaw = label2rgb(watershedRaw, 'jet', 'k', 'shuffle');
out.WatershedMarkers = label2rgb(watershedMarkers, 'jet', 'k', 'shuffle');
out.OtsuOnly = initialMask;
out.FinalMask = finalMask;
end

function [bestMask, candidateMasks, candidateScores] = keepBestLesionCandidateWithDetails(mask)
mask = logical(mask);
components = bwconncomp(mask);
candidateMasks = {};
candidateScores = [];

if components.NumObjects == 0
    bestMask = mask;
    return;
end

stats = regionprops(components, 'Area', 'Centroid', 'Solidity');
imageCenter = fliplr(size(mask) / 2);
maxDistance = norm(imageCenter);
scores = zeros(components.NumObjects, 1);

for i = 1:components.NumObjects
    distancePenalty = norm(stats(i).Centroid - imageCenter) / maxDistance;
    scores(i) = stats(i).Area * max(stats(i).Solidity, 0.1) * (1 - 0.35 * distancePenalty);
end

[~, order] = sort(scores, 'descend');
bestIdx = order(1);
bestMask = false(size(mask));
bestMask(components.PixelIdxList{bestIdx}) = true;

maxCandidates = min(6, components.NumObjects);
candidateMasks = cell(maxCandidates, 1);
candidateScores = scores(order(1:maxCandidates));

for i = 1:maxCandidates
    candidateMask = false(size(mask));
    candidateMask(components.PixelIdxList{order(i)}) = true;
    candidateMasks{i} = candidateMask;
end
end

function bestMask = keepBestLesionCandidate(mask)
mask = logical(mask);
components = bwconncomp(mask);
if components.NumObjects == 0
    bestMask = mask;
    return;
end

stats = regionprops(components, 'Area', 'Centroid', 'Solidity');
imageCenter = fliplr(size(mask) / 2);
maxDistance = norm(imageCenter);
scores = zeros(components.NumObjects, 1);

for i = 1:components.NumObjects
    distancePenalty = norm(stats(i).Centroid - imageCenter) / maxDistance;
    scores(i) = stats(i).Area * max(stats(i).Solidity, 0.1) * (1 - 0.35 * distancePenalty);
end

[~, bestIdx] = max(scores);
bestMask = false(size(mask));
bestMask(components.PixelIdxList{bestIdx}) = true;
end

function mask = readBinaryMask(maskPath, rows, cols)
maskImage = imread(maskPath);
if size(maskImage, 3) > 1
    maskImage = rgb2gray(maskImage);
end
mask = maskImage > 0;
if ~isequal(size(mask), [rows, cols])
    mask = imresize(mask, [rows, cols], 'nearest');
end
end

function props = measureSelectedRegion(mask)
stats = regionprops(mask, 'Area', 'Perimeter', 'Centroid', 'Eccentricity');

if isempty(stats)
    props = struct('Area', 0, 'Perimeter', 0, 'CentroidX', NaN, ...
        'CentroidY', NaN, 'Eccentricity', NaN, 'Circularity', NaN);
    return;
end

[~, idx] = max([stats.Area]);
selected = stats(idx);
props.Area = selected.Area;
props.Perimeter = selected.Perimeter;
props.CentroidX = selected.Centroid(1);
props.CentroidY = selected.Centroid(2);
props.Eccentricity = selected.Eccentricity;
props.Circularity = 4 * pi * selected.Area / max(selected.Perimeter ^ 2, eps);
end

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

function saveImage(imageData, outputPath)
if islogical(imageData)
    imwrite(imageData, outputPath);
elseif isa(imageData, 'uint8')
    imwrite(imageData, outputPath);
else
    imwrite(im2uint8(mat2gray(imageData)), outputPath);
end
end

function saveFilterContrastFigure(out, outputPath)
figureHandle = figure('Visible', 'off', 'Position', [100 100 1500 520]);
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile; imshow(out.MedianFiltered); title('Filtro mediano');
nexttile; imshow(out.Smoothed); title('Filtro gaussiano');
nexttile; imshow(out.FilteredEnhanced); title('Miglioramento contrasto');

exportFigure(figureHandle, outputPath);
end

function saveCandidateFigure(candidateMasks, candidateScores, outputPath)
figureHandle = figure('Visible', 'off', 'Position', [100 100 1600 900]);

if isempty(candidateMasks)
    imshow(false(10, 10));
    title('Nessun candidato trovato');
    exportFigure(figureHandle, outputPath);
    return;
end

numCandidates = numel(candidateMasks);
numCols = min(3, numCandidates);
numRows = ceil(numCandidates / numCols);
tiledlayout(numRows, numCols, 'Padding', 'compact', 'TileSpacing', 'compact');

for i = 1:numCandidates
    nexttile;
    imshow(candidateMasks{i});
    if i == 1
        title('Candidato selezionato');
    else
        title(sprintf('Candidato %d', i));
    end
    xlabel(sprintf('Score %.1f', candidateScores(i)));
end

exportFigure(figureHandle, outputPath);
end

function saveWatershedFigure(out, outputPath)
figureHandle = figure('Visible', 'off', 'Position', [100 100 1700 950]);
tiledlayout(2, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile; imshow(out.GradientImage); title('Gradiente');
nexttile; imshow(out.WatershedRaw); title('Watershed grezzo');
nexttile; imshow(out.MarkerMask); title('Marker mask');
nexttile; imshow(out.SearchRegion); title('Search region');
nexttile([1 2]); imshow(out.WatershedMarkers); title('Watershed marker-controlled');

exportFigure(figureHandle, outputPath);
end

function saveComparisonFigure(rgbImage, groundTruth, segMask, outputPath)
figureHandle = figure('Visible', 'off', 'Position', [100 100 1500 520]);
tiledlayout(1, 3, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile; imshow(rgbImage); title('Originale RGB');
nexttile; imshow(groundTruth); title('Ground truth');
nexttile; imshow(segMask); title('Maschera finale');

exportFigure(figureHandle, outputPath);
end

function exportFigure(figureHandle, outputPath)
try
    exportgraphics(figureHandle, outputPath, 'Resolution', 180);
catch
    saveas(figureHandle, outputPath);
end
close(figureHandle);
end

function overlay = blendMask(rgbImage, mask, color, alpha)
overlay = im2double(rgbImage);
for channel = 1:3
    plane = overlay(:, :, channel);
    plane(mask) = (1 - alpha) * plane(mask) + alpha * color(channel);
    overlay(:, :, channel) = plane;
end
end
