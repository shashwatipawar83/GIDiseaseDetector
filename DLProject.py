# -*- coding: utf-8 -*-
"""
CapsuleNet — EfficientNet-b7 based GI Disease Classifier
Replicates the exact pipeline described in the CapsuleNet paper:
  - 1500 images per class (random sample if >1500, augment if <1500)
  - Augmentations: Random Rotation, H/V Flip, Elastic Transform,
                   Gaussian Noise/Blur, Random Brightness Contrast
  - Backbone: EfficientNet-b7 (MONAI)
  - Classifier: Linear(2560→512) → PReLU → Dropout →
                Linear(512→256)  → PReLU → Dropout →
                AdaptiveAvgPool1d → Linear(256→10)
  - Loss: Cross Entropy (no class weights)
  - Activation tested: ReLU, Leaky ReLU, PReLU  → PReLU chosen
"""

# ── 0. Install dependencies ──────────────────────────────────────────────────
# !pip install monai timm albumentations -q

# ── 1. Mount Drive ───────────────────────────────────────────────────────────
#from google.colab import drive
#drive.mount('/content/drive')

# ================================================================
# UPDATE THESE 3 PATHS to match your Google Drive folder names
# ================================================================
TRAIN_DIR = r'C:\Users\Admin\Downloads\CapsuleNetDataset\Dataset\training'
VAL_DIR   = r'C:\Users\Admin\Downloads\CapsuleNetDataset\Dataset\validation'
TEST_DIR  = r'C:\Users\Admin\Downloads\CapsuleNetDataset\Dataset\Testing set\Images'
# ================================================================

# ── 2. Imports ───────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore', message='.*Error fetching version info.*')

import os, random, shutil, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from monai.networks.nets import EfficientNetBN
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ── 3. Config ────────────────────────────────────────────────────────────────
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 10
IMAGES_PER_CLASS = 1500   # Paper: final augmentation target
BATCH_SIZE  = 32
EPOCHS      = 30
LR          = 1e-4
IMG_SIZE    = 224
SEED        = 42

CLASS_NAMES = [
    'Angioectasia', 'Bleeding', 'Erosion', 'Erythema',
    'Foreign Body', 'Lymphangiectasia', 'Normal', 'Polyp', 'Ulcer', 'Worms'
]

print(f"Using device: {DEVICE}")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# ── 4. Helper: detect nested image subfolder ─────────────────────────────────
def detect_image_subfolder(class_dir):
    entries = os.listdir(class_dir)
    direct = [e for e in entries if e.lower().endswith(('.jpg','.jpeg','.png'))]
    if direct:
        return class_dir
    for entry in entries:
        sub = os.path.join(class_dir, entry)
        if os.path.isdir(sub):
            sub_imgs = [f for f in os.listdir(sub) if f.lower().endswith(('.jpg','.jpeg','.png'))]
            if sub_imgs:
                return sub
    return class_dir

# ── 5. Albumentations augmentation pipeline (paper Section 2.1) ──────────────
aug_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.RandomRotate90(p=0.5),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.ElasticTransform(alpha=1, sigma=50, p=0.3),
    A.GaussNoise(p=0.3),
    A.GaussianBlur(p=0.3),
    A.RandomBrightnessContrast(p=0.4),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# Plain transform for validation (no augmentation)
val_transform = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)),
    ToTensorV2()
])

# ── 6. Balanced dataset builder ──────────────────────────────────────────────
BALANCED_TRAIN_DIR = r'C:\Users\Admin\AppData\Local\Temp\temp_balanced_train'
FLAT_VAL_DIR       = r'C:\Users\Admin\AppData\Local\Temp\temp_val_flat'

def build_balanced_dir(src_dir, dst_dir, target_per_class=IMAGES_PER_CLASS):
    """
    Copies exactly `target_per_class` images per class into dst_dir.
    - If class has >= target: random sample (no augmentation needed).
    - If class has  < target: use all originals (augmentation handled by
      the Dataset's transform at training time; PIL images are saved as
      augmented copies to fill the gap so ImageFolder can load them).
    """
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir)

    for cls in sorted(os.listdir(src_dir)):
        cls_src = os.path.join(src_dir, cls)
        if not os.path.isdir(cls_src):
            continue
        img_src = detect_image_subfolder(cls_src)
        imgs    = [f for f in os.listdir(img_src)
                   if f.lower().endswith(('.jpg','.jpeg','.png'))]
        cls_dst = os.path.join(dst_dir, cls)
        os.makedirs(cls_dst, exist_ok=True)

        if len(imgs) >= target_per_class:
            # Random under-sample
            selected = random.sample(imgs, target_per_class)
            for fn in selected:
                shutil.copy(os.path.join(img_src, fn),
                            os.path.join(cls_dst, fn))
        else:
            # Copy all originals first
            for fn in imgs:
                shutil.copy(os.path.join(img_src, fn),
                            os.path.join(cls_dst, fn))
            # Augment until we reach target
            aug_count = 0
            needed    = target_per_class - len(imgs)
            aug_pipeline = A.Compose([
                A.RandomRotate90(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ElasticTransform(alpha=1, sigma=50, p=0.3),
                A.GaussNoise(p=0.3),
                A.GaussianBlur(p=0.3),
                A.RandomBrightnessContrast(p=0.4),
            ])
            while aug_count < needed:
                fn  = random.choice(imgs)
                img = np.array(Image.open(os.path.join(img_src, fn)).convert('RGB'))
                aug_img = aug_pipeline(image=img)['image']
                save_name = f'aug_{aug_count:05d}_{fn}'
                Image.fromarray(aug_img).save(os.path.join(cls_dst, save_name))
                aug_count += 1

        final_count = len(os.listdir(cls_dst))
        print(f"  {cls:<22}: {len(imgs):>6} → {final_count} images")

    print(f"  → Done: {len(os.listdir(dst_dir))} classes in {dst_dir}\n")


def flatten_dir(src_dir, dst_dir):
    """Flatten nested structure into ImageFolder-compatible layout (no balancing)."""
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir)
    for cls in sorted(os.listdir(src_dir)):
        cls_src = os.path.join(src_dir, cls)
        if not os.path.isdir(cls_src):
            continue
        img_src = detect_image_subfolder(cls_src)
        cls_dst = os.path.join(dst_dir, cls)
        os.makedirs(cls_dst, exist_ok=True)
        for fn in os.listdir(img_src):
            if fn.lower().endswith(('.jpg','.jpeg','.png')):
                shutil.copy(os.path.join(img_src, fn),
                            os.path.join(cls_dst, fn))
    print(f"  Flattened {len(os.listdir(dst_dir))} classes → {dst_dir}")


print("=== Preparing balanced training set (1500 per class) ===")
build_balanced_dir(TRAIN_DIR, BALANCED_TRAIN_DIR, IMAGES_PER_CLASS)

print("=== Preparing flattened validation set ===")
flatten_dir(VAL_DIR, FLAT_VAL_DIR)

# ── 7. Albumentations-compatible Dataset wrapper ─────────────────────────────
class AlbumentationsDataset(Dataset):
    """Wraps an ImageFolder dataset with an Albumentations transform."""
    def __init__(self, root, transform=None):
        self.base = datasets.ImageFolder(root)
        self.transform = transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img_path, label = self.base.samples[idx]
        img = np.array(Image.open(img_path).convert('RGB'))
        if self.transform:
            img = self.transform(image=img)['image']
        return img, label

    @property
    def classes(self):
        return self.base.classes

    @property
    def class_to_idx(self):
        return self.base.class_to_idx


train_dataset = AlbumentationsDataset(BALANCED_TRAIN_DIR, transform=aug_transform)
val_dataset   = AlbumentationsDataset(FLAT_VAL_DIR,       transform=val_transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True)

print(f"\nTrain : {len(train_dataset)} images")
print(f"Val   : {len(val_dataset)} images")
print(f"Classes: {train_dataset.classes}")
assert train_dataset.classes == val_dataset.classes, "Class mismatch between train and val!"
print("Class order matches ✅")

# ── 8. Model (paper Section 2.3) ─────────────────────────────────────────────
class CapsuleNet(nn.Module):
    """
    EfficientNet-b7 backbone (MONAI) + custom classifier head.
    Architecture:
        EfficientNetBNFeatures  → (B, 2560, 7, 7)
        AdaptiveAvgPool2d(1,1)  → (B, 2560, 1, 1)
        Flatten + Dropout(0.5)  → (B, 2560)
        Linear(2560 → 512)      → PReLU → Dropout(0.5)
        Linear(512  → 256)      → PReLU → Dropout(0.3)
        AdaptiveAvgPool1d(10)   → (B, 10)   [final logits]
    """
    def __init__(self, num_classes=10):
        super().__init__()

        # Backbone — strip MONAI's built-in FC
        try:
            self.backbone = EfficientNetBN(
                model_name='efficientnet-b7',
                pretrained=True,
                spatial_dims=2,
                in_channels=3,
                num_classes=num_classes
            )
        except RuntimeError as e:
            print(f"⚠️  Pretrained weights corrupted/unavailable: {e}")
            print("Loading without pretrained weights...")
            self.backbone = EfficientNetBN(
                model_name='efficientnet-b7',
                pretrained=False,
                spatial_dims=2,
                
                in_channels=3,
                num_classes=num_classes
            )
        in_features = self.backbone._fc.in_features  # 2560 for B7

        # Custom classifier head (paper Fig. 1)
        self.backbone._fc = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features, 512),
            nn.PReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, 256),
            nn.PReLU(),
            nn.Dropout(p=0.3),
            nn.AdaptiveAvgPool1d(num_classes)   # maps 256 → num_classes
        )

    def forward(self, x):
        return self.backbone(x)


model = CapsuleNet(num_classes=NUM_CLASSES).to(DEVICE)
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nCapsuleNet created")
print(f"  Total parameters    : {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")

# ── 9. Loss, Optimizer, Scheduler ────────────────────────────────────────────
# Paper: Cross Entropy loss, no class weights (Section 4 / 5)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ── 10. Training loop ─────────────────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device, dtype=torch.long)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * imgs.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += imgs.size(0)
    return running_loss / total, correct / total


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device, dtype=torch.long)
            outputs = model(imgs)
            loss    = criterion(outputs, labels)
            running_loss += loss.item() * imgs.size(0)
            preds         = outputs.argmax(dim=1)
            correct      += (preds == labels).sum().item()
            total        += imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return running_loss / total, correct / total, all_preds, all_labels


# ── Training ──────────────────────────────────────────────────────────────────
history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}
best_val_acc  = 0.0
best_model_wts = copy.deepcopy(model.state_dict())

print(f"\n{'Epoch':>6} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7}")
print("-" * 55)

for epoch in range(1, EPOCHS + 1):
    tr_loss, tr_acc               = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    va_loss, va_acc, preds, trues = evaluate(model, val_loader, criterion, DEVICE)
    scheduler.step()

    history['train_loss'].append(tr_loss)
    history['val_loss'].append(va_loss)
    history['train_acc'].append(tr_acc)
    history['val_acc'].append(va_acc)

    if va_acc > best_val_acc:
        best_val_acc  = va_acc
        best_model_wts = copy.deepcopy(model.state_dict())
        torch.save(best_model_wts, r'C:\Users\Admin\Downloads\CapsuleNetDataset\capsulenet_best.pth')
        marker = " ← best"
    else:
        marker = ""

    print(f"{epoch:>6} | {tr_loss:>10.4f} | {tr_acc:>9.4f} | {va_loss:>8.4f} | {va_acc:>7.4f}{marker}")

print(f"\nBest Val Accuracy: {best_val_acc:.4f}")

# ── 11. Reload best weights and final evaluation ──────────────────────────────
model.load_state_dict(best_model_wts)
_, micro_acc, final_preds, final_trues = evaluate(model, val_loader, criterion, DEVICE)

print(f"\n=== Final Validation Results ===")
print(f"Micro Accuracy : {micro_acc:.4f}")
print("\nPer-class Classification Report:")
print(classification_report(final_trues, final_preds,
                             target_names=CLASS_NAMES, digits=4))

# ── 12. Confusion Matrix ──────────────────────────────────────────────────────
cm = confusion_matrix(final_trues, final_preds)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title('CapsuleNet — Normalised Confusion Matrix (Validation)')
plt.tight_layout()
plt.savefig(r'C:\Users\Admin\Downloads\CapsuleNetDataset\confusion_matrix.png', dpi=150)
plt.show()
print("Confusion matrix saved.")

# ── 13. Training curves ───────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history['train_acc'], label='Train')
ax1.plot(history['val_acc'],   label='Val')
ax1.set_title('Macro Accuracy'); ax1.set_xlabel('Epoch'); ax1.legend()

ax2.plot(history['train_loss'], label='Train')
ax2.plot(history['val_loss'],   label='Val')
ax2.set_title('Loss'); ax2.set_xlabel('Epoch'); ax2.legend()

plt.tight_layout()
plt.savefig(r'C:\Users\Admin\Downloads\CapsuleNetDataset\training_curves.png', dpi=150)
plt.show()
print("Training curves saved.")