# Multimodal EEG-Based Object Classification with Weighted Feature Fusion

> COMP2261 Machine Learning Coursework — Durham University

A multimodal few-shot classification system that combines **EEG brain signals**, **image features (CORnet-S)**, and **text embeddings (CLIP)** for object recognition using the [ThingsEEG-Text / BraVL dataset](https://github.com/ChangdeDu/BraVL).

---

## Overview

This project investigates whether combining multiple modalities — brain signals, visual features, and language — can improve object classification accuracy, especially when labelled data is scarce.

Key findings:
- **Text (CLIP) features alone** achieve ~88.7–89.0% accuracy on 100 classes
- **Weighted feature fusion** (zeroing out noisy EEG, boosting image/text) reaches **92.0% accuracy** with RBF-SVC
- **Tuned RBF-SVC** reaches **93.3% accuracy** via 3-fold cross-validation
- **From-scratch softmax regression** (NumPy only) matches at **93.0% accuracy**
- **Few-shot**: even with just **1 training example per class**, the model achieves ~70.3% accuracy

---

## Dataset

- **Source**: ThingsEEG-Text (Du et al., 2023), subject `sub-10`, 17-channel configuration
- **100 classes**, 10 samples each (1,000 total)
- **Split**: 7 train / 3 test per class (700 / 300 total), stratified

### Modalities

| Modality | Feature Source | Dimensionality |
|----------|---------------|----------------|
| EEG | 17 channels × 33 time points (70–400ms post-stimulus) | 561 |
| Image | CORnet-S + PCA | 100 |
| Text | CLIP embeddings of category names | 512 |

---

## Methods

### Preprocessing
- Z-score normalisation per modality (using training statistics only)
- Optional PCA (95% variance retained)

### Feature Fusion
- **Unweighted**: simple concatenation → ℝ¹¹⁷³
- **Weighted**: scale each modality before concatenation
  - Optimal weights: `(w_EEG, w_Image, w_Text) = (0.0, 1.2, 0.7)`
  - EEG zeroed out due to low signal quality (~7–10% solo accuracy)

### Models
- **LinearSVC** (`C=1.0`, `max_iter=20000`)
- **RBF-SVC** (`C=1.0`, `γ=scale`)
- **Tuned RBF-SVC** — 3-fold stratified CV over `C ∈ {0.1, 1, 10, 100}`, `γ ∈ {scale, auto, 0.01, 0.1, 1}`
- **Softmax Regression** — implemented from scratch in NumPy with L2 regularisation and gradient descent

---

## Results

### Per-modality performance (test set)

| Modality | Model | Accuracy | Macro-F1 |
|----------|-------|----------|----------|
| EEG | LinearSVC | 9.7% | 0.083 |
| Image | RBF-SVC | 51.0% | 0.509 |
| Text | RBF-SVC | 88.7% | 0.889 |
| Fused (unweighted) | LinearSVC | **91.3%** | 0.912 |
| Fused (weighted) | RBF-SVC | 92.0% | 0.919 |
| Fused (weighted, tuned) | RBF-SVC | **93.3%** | **0.933** |
| Fused (weighted) | Softmax (scratch) | 93.0% | 0.928 |

### Few-shot performance (weighted fusion + RBF-SVC)

| Shots per Class | Accuracy | Macro-F1 |
|----------------|----------|----------|
| 1 | 70.3% ± 0.01 | 0.683 ± 0.01 |
| 2 | 80.8% ± 0.01 | 0.803 ± 0.01 |
| 3 | 85.0% ± 0.01 | 0.846 ± 0.01 |
| 5 | 88.4% ± 0.01 | 0.878 ± 0.01 |
| 6 | 89.5% ± 0.02 | 0.871 ± 0.02 |

---

## Project Structure

```
├── cwmp89.ipynb          # Main notebook (experiments, results, figures)
├── cwmp89.pdf            # PDF export of the report
└── README.md
```

---

## Requirements

```
numpy
scikit-learn
matplotlib
```

Install with:

```bash
pip install numpy scikit-learn matplotlib
```

---

## Usage

Open and run `cwmp89.ipynb` in Jupyter. The notebook is self-contained and walks through:

1. Data loading and exploration
2. Preprocessing (normalisation, PCA)
3. Baseline classifiers (LinearSVC, RBF-SVC) per modality and fused
4. Weighted fusion and hyperparameter tuning
5. From-scratch softmax regression
6. Few-shot experiments
7. Visualisations (confusion matrices, PCA plots, convergence curves)

---

## References

- Du et al. (2023). *Decoding visual neural representations by multimodal learning of brain-visual-linguistic features.* IEEE TPAMI.
- Gifford et al. (2022). *A large and rich EEG dataset for modeling human visual object recognition.* NeuroImage.
- Radford et al. (2021). *Learning transferable visual models from natural language supervision.* ICML.
- Kubilius et al. (2019). *CORnet: Modeling the neural mechanisms of core object recognition.* bioRxiv.
- Karpathy, A. (2016). CS231n Course Notes. Stanford University.

---

## Author

**Fardad Hasanzadeh** — Department of Computer Science, Durham University  
`cwmp89@durham.ac.uk`
