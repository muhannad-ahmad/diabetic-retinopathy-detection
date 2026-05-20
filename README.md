# 👁️ Diabetic Retinopathy Detection Using Deep Learning

> Early Detection of Diabetic Retinopathy using EfficientNet-B3 with Grad-CAM Explainability

## Overview

This project implements an automated system for classifying retinal fundus images into 5 stages of Diabetic Retinopathy (DR) severity using deep learning. It combines **Transfer Learning** with **EfficientNet-B3**, **Ben Graham's preprocessing**, and **Grad-CAM explainability** for clinical interpretability.

### DR Classification Grades

| Grade | Severity | Description |
|-------|----------|-------------|
| 0 | No DR | Healthy retina |
| 1 | Mild | Microaneurysms only |
| 2 | Moderate | More than just microaneurysms |
| 3 | Severe | Extensive hemorrhages, venous beading |
| 4 | Proliferative DR | Neovascularization, vitreous hemorrhage |

## Project Structure

```
diabetic-retinopathy-detection/
├── Diabetic_Retinopathy_Detection.ipynb   # Main notebook (code + analysis)
├── Research_Paper.md                       # Theoretical research paper
├── README.md                               # This file
├── requirements.txt                        # Python dependencies
├── figures/                                # Generated visualizations
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── ben_graham_preprocessing.png
│   ├── augmentation_examples.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── gradcam_visualization.png
│   ├── per_class_metrics.png
│   ├── confidence_distribution.png
│   └── learning_rate_schedule.png
└── data/                                   # Dataset (download separately)
    ├── train_images/
    └── train.csv
```

## Quick Start

### 1. Setup Environment

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

Download the [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) dataset from Kaggle:

```bash
# Using Kaggle API
kaggle competitions download -c aptos2019-blindness-detection
unzip -q aptos2019-blindness-detection.zip -d data/
```

### 3. Run the Notebook

Open `Diabetic_Retinopathy_Detection.ipynb` in Jupyter Notebook or Google Colab and run all cells sequentially.

## Technical Approach

### Data Preprocessing — Ben Graham's Method

1. **Crop:** Remove black borders from circular fundus images
2. **Gaussian Subtraction:** Normalize illumination (4×original − 4×blur + 128)
3. **CLAHE:** Enhance local contrast of blood vessels and lesions
4. **Augmentation:** Random rotation, flipping, brightness/contrast, coarse dropout

### Model — EfficientNet-B3 with Transfer Learning

- Pre-trained on ImageNet (1.2M images)
- Custom classification head with dropout regularization
- 12.2M parameters (vs 25.6M for ResNet-50)
- Compound scaling for optimal depth × width × resolution balance

### Training Strategy

- **Optimizer:** AdamW with weight decay (1e-5)
- **LR Schedule:** Cosine Annealing with Warm Restarts
- **Early Stopping:** Patience=7, monitoring Validation QWK
- **Class Balancing:** WeightedRandomSampler + weighted cross-entropy loss

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **QWK** (Primary) | Quadratic Weighted Kappa — penalizes predictions by distance |
| Accuracy | Overall correct classification rate |
| F1 (Macro) | Balanced F1 across all classes |
| F1 (Weighted) | Sample-size weighted F1 |
| Confusion Matrix | Per-class prediction breakdown |

### Explainability — Grad-CAM

Gradient-weighted Class Activation Mapping generates heatmaps showing which retinal regions influenced the model's decision. This is critical for:
- Clinical trust and validation
- Verifying focus on hemorrhages, exudates, neovascularization
- Detecting spurious correlations or artifacts

## Team Roles (Video Presentation)

| Member | Role | Video Content |
|--------|------|---------------|
| **Muhannad Nafiz Ahmad Ahmad** | Project Manager | Research overview, problem statement, key findings |
| **Member 2** | Data Scientist | Dataset exploration, preprocessing techniques (Ben Graham's method) |
| **Member 3** | ML Engineer | Model architecture, transfer learning, training strategy |
| **Member 4** | Evaluator | Results analysis, QWK justification, Grad-CAM demonstration |

## Dataset

**APTOS 2019 Blindness Detection**
- **Source:** [Kaggle](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
- **Size:** 3,662 retinal fundus images
- **Classes:** 5 severity grades (0–4)
- **Format:** PNG images + CSV labels

## Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA GPU (recommended for training)
- See `requirements.txt` for full dependencies

## References

1. Gulshan et al., "Development and validation of a deep learning algorithm for detection of diabetic retinopathy," JAMA, 2016.
2. Tan & Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," ICML, 2019.
3. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks," ICCV, 2017.
4. Graham, "Kaggle diabetic retinopathy detection competition report," 2015.

## License

This project is for academic purposes — Al-Aqsa University, Department of Computer and Information Sciences.
