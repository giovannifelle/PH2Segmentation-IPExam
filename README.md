# PH2 Skin Lesion Segmentation

## English

This repository contains a MATLAB project for automatic skin lesion segmentation on the PH2Dataset. The work was developed for the Image Processing exam at Politecnico di Bari.

Exam information:

- Course: Image Processing
- University: Politecnico di Bari
- Professor: Andrea Guerriero
- Student: Giovanni Felle

The goal of the project is to segment dermoscopic skin lesion images using classical image processing techniques, without deep learning. The implemented pipeline includes grayscale conversion, dark channel extraction, filtering, contrast enhancement, Otsu thresholding, morphological refinement, connected component analysis, edge detection, watershed analysis, and quantitative evaluation against the provided ground truth masks.

Main files and folders:

- `PH2_skin_lesion_segmentation.m`: main MATLAB script for running the full segmentation pipeline on the dataset.
- `PH2_single_output.m`: script used to generate intermediate images for a single case, useful for presentation figures.
- `PH2Dataset/`: dataset folder (not available in the source code).
- `Results/`: segmentation outputs, summary figures, and quantitative results.
- `Single_Result/`: intermediate images for the selected single-case pipeline explanation.
- `report.pdf`: PDF report.
- `skin_lesion_pipeline.pdf`: PDF presentation.

The report, presentation, comments, and supporting academic material are provided only in Italian, since the project was prepared for an Italian university exam.

## Italiano

Questo repository contiene un progetto MATLAB per la segmentazione automatica di lesioni cutanee sul PH2Dataset. Il lavoro è stato sviluppato per l'esame di Image Processing presso il Politecnico di Bari.

Informazioni sull'esame:

- Corso: Image Processing
- Università: Politecnico di Bari
- Docente: Andrea Guerriero
- Studente: Giovanni Felle

L'obiettivo del progetto è segmentare immagini dermoscopiche di lesioni cutanee utilizzando tecniche classiche di image processing, senza ricorrere a deep learning. La pipeline implementata include conversione in scala di grigi, estrazione del dark channel, filtraggio, miglioramento del contrasto, sogliatura con Otsu, raffinamento morfologico, analisi delle componenti connesse, edge detection, watershed e valutazione quantitativa rispetto alle maschere ground truth fornite.

File e cartelle principali:

- `PH2_skin_lesion_segmentation.m`: script MATLAB principale per eseguire la pipeline completa sul dataset.
- `PH2_single_output.m`: script usato per generare immagini intermedie su un singolo caso, utili per le figure della presentazione.
- `PH2Dataset/`: cartella del dataset (non disponibile in questo codice).
- `Results/`: output della segmentazione, figure riassuntive e risultati quantitativi.
- `Single_Result/`: immagini intermedie del caso singolo usato per spiegare la pipeline.
- `report.pdf`: report in PDF.
- `skin_lesion_pipeline.pdf`: presentazione in PDF.

Il report, la presentazione, i commenti e il materiale accademico di supporto sono forniti esclusivamente in italiano per semplicità, poiché il progetto è stato preparato per un esame universitario italiano.
