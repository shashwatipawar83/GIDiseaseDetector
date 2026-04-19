# GI Disease Classifier

A deep learning web application for automated classification of gastrointestinal diseases from capsule endoscopy images. Built as a mini project replicating the CapsuleNet pipeline.

---

## Overview

This project classifies capsule endoscopy images into 10 GI disease categories using three deep learning models. A FastAPI backend serves the trained model and a clean HTML/CSS/JS frontend provides an interactive interface for uploading images and viewing predictions.

---

## Models

| Model | Backbone | Parameters | Notes |
|---|---|---|---|
| CapsuleNet | EfficientNet-B7 (MONAI) | ~66M | Original paper replication |
| DenseNet-121 | DenseNet-121 (torchvision) | ~8M | Faster, proven in medical imaging |
| Swin Transformer | Swin-Base (timm) | ~88M | Best accuracy, Vision Transformer |

---

## Classification Classes

10 GI disease categories:

- Angioectasia
- Bleeding
- Erosion
- Erythema
- Foreign Body
- Lymphangiectasia
- Normal
- Polyp
- Ulcer
- Worms

---

## Project Structure

```
CapsuleNetDataset- Shashwati/
│
├── app.py                          # FastAPI backend server
├── index.html                      # Frontend UI
│
├── densenet121_gi_classifier.py    # DenseNet-121 training script
├── swin_transformer_gi_classifier.py  # Swin Transformer training script
├── capsulenet_training.py          # Original CapsuleNet training script
│
├── densenet121_best.pth            # Saved DenseNet-121 model weights
├── swin_best.pth                   # Saved Swin Transformer model weights
├── capsulenet_best.pth             # Saved CapsuleNet model weights
│
├── confusion_matrix.png            # Validation confusion matrix
├── training_curves.png             # Accuracy and loss curves
│
└── Dataset/
    ├── training/                   # Training images (per class folders)
    ├── validation/                 # Validation images (per class folders)
    └── Testing set/
        └── Images/                 # Test images
```

---

## Dataset

- **Source:** Capsule endoscopy dataset
- **Classes:** 10
- **Training strategy:** 1500 images per class
  - If a class has more than 1500 images → random undersample
  - If a class has fewer than 1500 images → augment to reach 1500
- **Total training images:** 15,000 (1500 × 10 classes)

---

## Data Augmentation

Applied during training (Albumentations library):

- Random Rotate 90°
- Horizontal Flip
- Vertical Flip
- Elastic Transform
- Gaussian Noise
- Gaussian Blur
- Random Brightness & Contrast
- Normalize (ImageNet mean/std)

---

## Model Architecture — DenseNet-121

```
DenseNet-121 backbone (ImageNet pretrained)
    ↓
Global Average Pool → (B, 1024)
    ↓
Dropout(0.5)
Linear(1024 → 512) → PReLU → Dropout(0.5)
Linear(512  → 256) → PReLU → Dropout(0.3)
Linear(256  → 10)
    ↓
Softmax → Predicted Class
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Epochs | 30 |
| Learning rate | 1e-4 |
| Optimizer | Adam (weight decay 1e-4) |
| Scheduler | Cosine Annealing |
| Loss function | Cross Entropy |
| Seed | 42 |

---

## Installation

**1. Clone or download the project**

**2. Create and activate a virtual environment**
```bash
python -m venv phd-env
phd-env\Scripts\activate        # Windows
source phd-env/bin/activate     # Linux / Mac
```

**3. Install dependencies**
```bash
pip install torch torchvision timm monai
pip install fastapi uvicorn python-multipart
pip install albumentations pillow numpy
pip install scikit-learn matplotlib seaborn
```

---

## Training

To train the DenseNet-121 model:
```bash
python densenet121_gi_classifier.py
```

To train the Swin Transformer model:
```bash
python swin_transformer_gi_classifier.py
```

Model weights are saved automatically to the project folder whenever validation accuracy improves.

---

## Running the Web App

**1. Make sure your trained `.pth` file is in the project folder**

**2. Start the FastAPI server**
```bash
uvicorn app:app --reload
```

**3. Open the UI in your browser**
```
http://localhost:8000
```

**4. Upload an endoscopy image and click Analyse Image**

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the frontend UI |
| GET | `/health` | Server and model status check |
| POST | `/predict` | Upload image and get predictions |

### Example `/predict` response
```json
{
  "top_prediction": "Polyp",
  "confidence": 91.23,
  "all_predictions": [
    { "class": "Polyp",         "probability": 0.9123 },
    { "class": "Normal",        "probability": 0.0412 },
    { "class": "Erosion",       "probability": 0.0198 },
    ...
  ]
}
```

---

## Dependencies

| Package | Purpose |
|---|---|
| PyTorch | Deep learning framework |
| torchvision | DenseNet-121 backbone |
| timm | Swin Transformer backbone |
| MONAI | EfficientNet-B7 backbone |
| Albumentations | Image augmentation |
| FastAPI | Backend API server |
| Uvicorn | ASGI server |
| scikit-learn | Metrics and confusion matrix |
| matplotlib / seaborn | Training curves and plots |
| Pillow | Image loading |

---

## Notes

- The `UserWarning` from Albumentations about version info is harmless — it means no internet connection was available to check for updates. Suppress it by setting `NO_ALBUMENTATIONS_UPDATE=1` in environment variables.
- Always run the server using `uvicorn app:app --reload`, not `python app.py`.
- The model runs on GPU automatically if CUDA is available, otherwise falls back to CPU.

---

## Author

Shashwati  
Mini Project — GI Disease Classification using Deep Learning