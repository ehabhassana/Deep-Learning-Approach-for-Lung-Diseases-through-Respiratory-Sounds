# Deep-Learning-Approach-for-Lung-Diseases-through-Respiratory-Sounds

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


## 📚 Description
This repository contains the official code and implementation supporting:
- **M.Sc. Thesis (AASTMT, Dec 2026):** *"A Deep Learning Approach to Lung Disease Classification Using Respiratory Sounds"*
- **Accepted Conference Paper — ICCTA 2026 (#146):** *"Deep Learning Approach for Lung Diseases through Respiratory Sounds: Evaluation of Imbalance Mitigation and Patient-Level Validation via CNN-XGBoost"*

*(Note: The repository title reflects the technical framework name used across this project.)*

It provides a respiratory sound classification framework (e.g., COPD, Pneumonia, Bronchiolitis) combining CNN-based feature extraction with XGBoost classification, patient-level stratified 3-fold cross-validation, and imbalance-handling strategies (SMOTE and class weighting).
We provide a reproducible framework for classifying respiratory sounds (e.g., COPD, Pneumonia, Bronchiolitis, Bronchiectasis) using a sequential hybrid architecture that combines a Convolutional Neural Network (CNN) feature extractor with XGBoost for regularized, non-linear classification.

## ✨ Key Features

* **Sequential Hybrid Architecture:** A lightweight CNN backbone extracts Global Average Pooling (GAP) embeddings that feed directly into an XGBoost classifier:
  * **Single-feature hybrid models** (e.g., `Exp. 2`, `Exp. 35`) use a **4-block `2D-CNN`** (`16→32→64→128`, valid padding) producing a **128-D** embedding vector.
  * **Multi-feature fusion models** (`Exp. 53–74`) use a **4-block `1D-CNN`** producing a **128-D** embedding vector.
  * **Supplementary feature-importance / SHAP notebooks** use a **3-block `2D-CNN`** (`16→32→64`) producing a **64-D** embedding vector.
  * In all hybrid CNN–XGBoost notebooks, the CNN operates as a **fixed, randomly initialized (untrained) feature extractor** to reduce computational cost and overfitting risk on small rare-disease cohorts. Only the pure CNN baseline (`Exp. 1`) is trained end-to-end (**30 epochs**).
* **Multi-Feature Fusion:** Feature extraction scripts for MFCC, Energy, Spectral Bandwidth, ZCR, DWT, Chroma, Mel-Spectrogram, and their combinations.
* **Imbalance Handling:** Controlled evaluation of both **SMOTE** oversampling and **class-weighting** strategies strictly inside training folds.
* **Leak-Free Validation:** **Patient-level stratified 3-fold cross-validation** (82 train / 41 test patients per fold; zero patient overlap).
* **Comprehensive Evaluation:** Computes Accuracy, Macro/Weighted F1, Macro/Weighted Recall, Balanced Accuracy, FPR, FNR, MCDM scores, confusion matrices, and Precision-Recall / ROC curves.

## 📁 Repository Organization

* **Phase 1 — Exploratory Screening (`80/20` split):** Numbered notebooks without the `Exp`/`EX` prefix (e.g., `1`–`75`, including `35CNNXGBOSTMFCCCLASSweght.ipynb`).
* **Phase 2 — Final Evaluation (`Patient-Level 3-Fold Stratified CV`):** Notebooks prefixed with `Exp` or `EX` (e.g., `Exp1*`, `Exp2*`, `EX35*`, `Exp53*`, `Exp54*`, `Exp64*`, `Exp71*`, `Exp74*`).

## ⚙️ Implementation & Reproducibility Notes

* **Data Preparation:** `Asthma` and `LRTI` are excluded, and `Healthy` and `URTI` are merged into a single `'Other'` class **prior to cross-validation and training**, yielding **5 target classes** across **917 recordings** and **123 patients** (`COPD: 793`, `Other: 58`, `Pneumonia: 37`, `Bronchiectasis: 16`, `Bronchiolitis: 13`).
* **Audio Standardization & Features:** Each recording is standardized to **20 seconds** at its native sampling rate (truncating longer files and repeat-padding shorter files via `np.tile`). Forty MFCC coefficients are extracted using Librosa default settings and padded/truncated to `862` time frames (`40×862×1`).
* **Random Seeds:** `random_state=42` is fixed for `StratifiedKFold`, `SMOTE`, and `XGBoost`. TensorFlow/NumPy random seeds were not fixed in the original hybrid notebooks, which accounts for minor run-to-run variance across logged executions.
* **Note on MCDM Aggregation:** The original notebook aggregation scripts summed `+fnr` rather than `(1 - fnr)`. Recomputing the saved `Results_csv_summaries/` files with the corrected `(1 - fnr)` term preserves the top-6 model ranking order (`Exp. 35 SMOTE` remains #1).

## 🚀 Quick Start Guide

### 1. Clone the Repository

```bash
git clone https://github.com/ehabhassana/Imbalance-Aware-CNN-XGBoost-with-Multi-Feature-Fusion-for-Respiratory-Sound-Classification.git
cd Imbalance-Aware-CNN-XGBoost-with-Multi-Feature-Fusion-for-Respiratory-Sound-Classification
```

## Dataset

This project uses the **ICBHI 2017 Respiratory Sound Database** (often referred to in some repos as `ICBHI-master`).\
The dataset is **not included** in this repository. Please download it from the official source (when available) or a public mirror and place it in the expected directory.

**Official challenge page (may be unavailable at times):**

* http://bhichallenge.med.auth.gr/ICBHI_2017_Challenge
* (Archive) https://web.archive.org/web/\*/bhichallenge.med.auth.gr/ICBHI_2017_Challenge

**Public mirror (download):**

* https://www.kaggle.com/datasets/vbookshelf/respiratory-sound-database

### How to set up

1. Download the dataset.
2. Extract it to: `data/ICBHI-master/` (or update `SOUND_FILES_PATH` and `DIAGNOSIS_CSV_PATH` in the notebooks to match your local directory).
3. Verify the audio files and annotation files are present.

### Citation

If you use this dataset, please cite the original ICBHI 2017 Respiratory Sound Database publication and the ICBHI 2017 challenge resources (see the dataset page for the recommended citation).

## Experiment Index

| Experiment No. | Model |
| ---: | --- |
| 1 | MFCCCNN |
| 2 | MFCCCNN XGBOST |
| 3 | ZCRCNN XGBOST |
| 4 | ZCRCNN |
| 5 | EnergyCNN |
| 6 | Spectral-CentroidCNN |
| 7 | Spectral-BandwidthCNN |
| 8 | Spectral-ContrastCNN |
| 9 | LPCCCNN |
| 10 | PLPCNN |
| 11 | DWTCNN |
| 12 | Mel-SpectrogramCNN |
| 13 | Chroma-FeaturesCNN |
| 14 | CQTCNN |
| 15 | EnergyCNN XGBOST |
| 16 | Spectral-CentroidCNN XGBOST |
| 17 | Spectral-BandwidthCNN XGBOST |
| 18 | Spectral-ContrastCNN XGBOST |
| 19 | LPCCCNN XGBOST |
| 20 | PLPCNN XGBOST |
| 21 | DWTCNN XGBOST |
| 22 | Mel-SpectrogramCNN XGBOST |
| 23 | Chroma-FeaturesCNN XGBOST |
| 24 | CQTCNN XGBOST |
| 25 | WAVCNN XGBOST |
| 26 | SpectromCNN XGBOST |
| 27 | MFCCCNNRNNs |
| 28 | MFCCCNNTransformer |
| 29 | MFCCCNN SVM |
| 30 | MFCCCNN LightGBM |
| 31 | MFCCCNN Random Forest |
| 32 | MFCCCNN Autoencoder |
| 33 | MFCCCNN Attention Mechanism |
| 34 | MFCCCNN Ensemble |
| 35 | MFCC CNN XGBOST Class Imbalance |
| 36 | MFCC Spectral FeaturesCNN XGBOST |
| 37 | MFCC Spectral FeaturesCNN XGBOST class Imbalance |
| 38 | ZCR Spectral CentroidCNN XGBOST |
| 39 | Energy Spectral BandwidthCNN XGBOST |
| 40 | Energy Spectral CentroidCNN XGBOST |
| 41 | ZCR Spectral BandwidthCNN XGBOST |
| 42 | ZCR ENERGYCNN XGBOST |
| 43 | ENERGY MFCCCNN XGBOST |
| 44 | ZCR MFCCCNN XGBOST |
| 45 | Spectral Centroid MFCCCNN XGBOST |
| 46 | Spectral Bandwidth MFCCCNN XGBOST |
| 47 | MFCC DWTCNN XGBOST |
| 48 | Mel-Spectrogram DWTCNN XGBOST |
| 49 | Spectrogram Chroma FeatureCNN XGBOST |
| 50 | ZCR Spectral Centroid MFCCCNN XGBOST |
| 51 | ZCR Spectral Bandwidth MFCCCNN XGBOST |
| 52 | Energy Spectral Bandwidth MFCCCNN XGBOST |
| 53 | Energy Spectral Bandwidth MFCCCNN XGBOST Class Imbalance |
| 54 | Energy Spectral Bandwidth MFCCCNN XGBOST SMOTE |
| 55 | ENERGY MFCC DWTCNN XGBOST |
| 56 | ZCR MFCC DWTCNN XGBOST |
| 57 | Spectral Centroid MFCC Mel-SpectrogramCNN XGBOST |
| 58 | Spectral Bandwidth MFCC Mel-SpectrogramCNN XGBOST |
| 59 | ZCR Spectral Centroid MFCC DWTCNN XGBOST |
| 60 | Energy Spectral Bandwidth MFCC DWTCNN XGBOST |
| 61 | ZCE Spectral Bandwidth MFCC DWTCNN XGBOST |
| 62 | Energy Spectral Centroid MFCC DWTCNN XGBOST |
| 63 | ZCR Spectral Centroid MFCC Mel-SpectrogramCNN XGBOST |
| 64 | ZCR Spectral Bandwidth MFCC Mel-SpectrogramCNN XGBOST |
| 65 | ZCR Spectral Bandwidth MFCC Mel-Spectrogram UMAPCNN XGBOST |
| 66 | Energy Spectral Bandwidth MFCC Mel-SpectrogramCNN XGBOST |
| 67 | Energy Spectral Centroid MFCC Mel-SpectrogramCNN XGBOST |
| 68 | ZCR Spectral Centroid MFCC DWT Chroma FeaturesCNN XGBOST |
| 69 | ZCR Spectral Bandwidth MFCC DWT Chroma FeaturesCNN XGBOST |
| 70 | Energy Spectral Centroid MFCC DWT Chroma FeaturesCNN XGBOST |
| 71 | Energy Spectral Bandwidth MFCC DWT Chroma FeaturesCNN XGBOST |
| 72 | Energy Spectral Bandwidth MFCC DWT Chroma FeaturesCNN XGBOST SMOTE |
| 73 | Energy Spectral Bandwidth MFCC PCACNN XGBOST |
| 74 | Energy Spectral Bandwidth MFCC LDACNN XGBOST |
| 75 | Energy Spectral Bandwidth MFCC t-SNE UMAPCNN XGBOST |

The details of the Phase 1 screening results are attached in `LIST OF EXPERMENTS.xlsx`.

## Results & Feature Combinations

The `Results_csv_summaries/` folder contains the `final_summary.csv` output for each evaluated Phase 2 configuration. Each file provides the mean and standard deviation of accuracy, F1, recall, FPR, FNR, and the logged MCDM score (calculated with the AHP weights; see the manuscript for details).

The full list of the 44 feature sets (15–44 are hybrid/dimensionally reduced) is available in [`feature_combinations.csv`](./feature_combinations.csv). See Section 3.2 of the manuscript for details.
