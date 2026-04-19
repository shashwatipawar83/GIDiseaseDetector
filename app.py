# -*- coding: utf-8 -*-
"""
FastAPI backend for Swin Transformer GI Disease Classifier
Run: uvicorn app:app --reload
Then open: http://localhost:8000
"""

# pip install fastapi uvicorn python-multipart timm albumentations torch torchvision pillow

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import torch
import torch.nn as nn
import timm
from PIL import Image
import io
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = r'C:\Users\Admin\Downloads\CapsuleNetDataset- Shashwati\densenet121_best.pth'
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 10
IMG_SIZE    = 224

CLASS_NAMES = [
    'Angioectasia', 'Bleeding', 'Erosion', 'Erythema',
    'Foreign Body', 'Lymphangiectasia', 'Normal', 'Polyp', 'Ulcer', 'Worms'
]

# ── Model definition (must match training code exactly) ──────────────────────
class DenseNetGI(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        from torchvision import models
        self.backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        in_features = self.backbone.classifier.in_features  # 1024
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 512),
            nn.PReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.PReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


# ── Load model ────────────────────────────────────────────────────────────────
print(f"Loading model from: {MODEL_PATH}")
model = DenseNetGI(num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
model.to(DEVICE)
model.eval()
print(f"Model loaded on {DEVICE} ✅")

# ── Inference transform ───────────────────────────────────────────────────────
infer_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(title="GI Disease Classifier — DenseNet-121")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prediction endpoint ───────────────────────────────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    img      = np.array(Image.open(io.BytesIO(contents)).convert('RGB'))
    tensor   = infer_transform(image=img)['image'].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().tolist()

    results = sorted(
        [{"class": c, "probability": round(p, 4)} for c, p in zip(CLASS_NAMES, probs)],
        key=lambda x: x["probability"],
        reverse=True
    )
    return {
        "top_prediction": results[0]["class"],
        "confidence":     round(results[0]["probability"] * 100, 2),
        "all_predictions": results
    }

# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok", "device": str(DEVICE), "model": "Swin-Base GI Classifier"}

# ── Serve the UI at root ──────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_ui():
    return open("index.html").read()
