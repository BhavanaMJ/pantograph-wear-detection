# Repository Audit Report

## 1. Executive Summary
This document provides a comprehensive audit of both the current project state and the external GitHub research repository (`rail-pantograph-classification`). The goal is to safely pivot the project from a YOLO-based object detection architecture to a robust, CNN/Transformer-based Image Classification architecture using the existing research baseline.

## 2. External Repository Analysis (`rail-pantograph-classification`)

### A. Repository Structure
The repository is heavily structured around Jupyter Notebooks, containing dataset directories and experimental results directories. There is no modular Python source code structure (`src/`), meaning all models and training logic are embedded within monolithic `.ipynb` files.

### B. & C. Datasets and Counts
The repository contains three primary dataset versions:
1. `rail_pantograph_data_original`: 909 images (Baseline, contains flaws/duplicates)
2. `rail_pantograph_data_clean`: 283 images (Cleaned of duplicates)
3. **`rail_pantograph_data_relabled`**: 283 images (Cleaned and relabeled for accuracy) -> **RECOMMENDED FOR USE**

### D. & E. Class Counts & Imbalance
The recommended `relabled` dataset features 4 categories:
- `excess_wear`: 84 images (29.6%)
- `groove_wear`: 77 images (27.2%)
- `low_wear`: 75 images (26.5%)
- `solid`: 47 images (16.6%)
*Note: The dataset is relatively balanced, though `solid` (healthy) examples are slightly underrepresented.*

### F. Dataset Resolution
Images are generally raw crops of pantograph carbon strips. Preliminary inspection shows varied resolutions. The existing research notebooks resize them to `224x224` for standard CNN inputs.

### G. & H. Cleaning & Relabeling Logic
The notebook `pantograph_data_cleaner.ipynb` was used to identify duplicate image hashes and prune the dataset from 909 down to 283 unique/high-quality samples. Relabeling was done manually by the original researchers to fix initial classification errors.

### I. Data Split Methodology
The current repository creates splits dynamically inside the notebooks using PyTorch `random_split` or `train_test_split`. This lacks reproducibility. We must generate fixed, deterministic splits (Train/Val/Test) with fixed seeds to prevent data leakage during multi-model comparisons.

### J. Data Augmentation
The research uses standard PyTorch `transforms` (Resize, RandomHorizontalFlip, Normalization). We will enhance this with physically plausible variations (brightness, slight rotations) while explicitly avoiding unrealistic distortions.

### K. & L. Existing Models
The researchers benchmarked the following pre-trained architectures:
- MobileNetV2
- ShuffleNetV2
- EfficientNet-B3
- DeiT-Tiny
- Swin-Tiny
- VGG16
- ResNet50

### M. & N. Existing Scripts
All training and evaluation logic is confined to:
- `pretrained_models_cnn_transformer_on_relabeled_data.ipynb`
- `ensemble_approach_results_on_relabeled_data.ipynb`

### O. & P. Existing Results & Confusion Matrices
Results on the relabeled data demonstrate that ensemble approaches achieve high accuracy, but single models (like MobileNet and EfficientNet) also show strong baseline performance. Confusion matrices indicate occasional overlap between `low_wear` and `groove_wear`.

### R. & S. Dependency & Hardware Assumptions
The original code assumes PyTorch with CUDA support. Given our specific project constraint (NVIDIA RTX 3050 Laptop GPU with 4GB VRAM), we cannot aggressively train heavy ensembles or large batches. We must strictly control batch size (`4` or `8`).

### U. & V. Dataset Provenance & Licensing
The GitHub repository lacks explicit license headers on the dataset files. We must document this in `docs/Third_Party_Assets.md`. The images appear to be sourced from external transit authorities or existing open datasets.

---

## 3. Current Project State & Pivot Strategy

### X. Code to Rewrite
- The existing YOLOv8 `src/detection` pipeline will be archived/removed.
- The Flask backend (`src/api/app.py`) will be rewritten to perform PyTorch classification inference instead of YOLO coordinate mapping.
- The UI (`dashboard/script.js`) will be updated to display a health category and confidence score rather than drawing bounding boxes.

### W. Code to Reuse (From Research Repo)
- We will extract the PyTorch CNN implementations (e.g., MobileNetV2) and PyTorch Dataset loaders from the research `.ipynb` notebooks and structure them into our new `src/models/` and `src/data/` modules.

## 4. Conclusion
The audit confirms that the `rail_pantograph_data_relabled` dataset is viable for baseline classification. We will proceed with extracting the relevant deep learning logic, restructuring the pipeline into Python modules, and developing a classification-focused inference engine.
