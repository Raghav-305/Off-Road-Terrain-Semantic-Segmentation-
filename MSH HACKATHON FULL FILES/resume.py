"""
FINAL CORRECTED RESUME TRAINING SCRIPT
✔ Fixed scheduler (pass optimizer, not param_groups[0])
✔ Fixed backbone mode (always .eval())
✔ Fixed AMP syntax (explicit device_type)
✔ FIXED classifier mismatch (matches original training)
✔ All critical issues resolved
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import torch.optim as optim
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import pandas as pd

plt.switch_backend("Agg")

# =============================================================================
# CONFIGURATION
# =============================================================================

class Config:
    NUM_CLASSES = 11

    VALUE_MAP = {
        0: 0,
        100: 1,
        200: 2,
        300: 3,
        500: 4,
        550: 5,
        600: 6,
        700: 7,
        800: 8,
        7100: 9,
        10000: 10
    }

    CLASS_NAMES = [
        "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
        "Ground Clutter", "Low Shrubs", "Logs", "Rocks", "Landscape", "Sky"
    ]

    IMG_WIDTH = 672
    IMG_HEIGHT = 378

    BATCH_SIZE = 8
    RESUME_EPOCHS = 15

    HEAD_LR = 3e-4
    BACKBONE_LR = 1e-5

    CLASS_WEIGHTS = torch.tensor([
        0.8, 2.0, 2.5, 3.0, 3.5,
        3.5, 4.0, 4.0, 4.0, 1.5, 1.0
    ])

    USE_AMP = True
    DROPOUT = 0.05

    PATIENCE = 10
    MIN_DELTA = 0.001

    CHECKPOINT_PATHS = [
        "training_outputs_final/best_model.pth",
        "../training_outputs_final/best_model.pth",
        "best_model.pth"
    ]

    SAVE_DIR = "training_outputs_resumed"

# =============================================================================
# DATASET
# =============================================================================

def convert_mask(mask):
    arr = np.array(mask)
    out = np.zeros_like(arr, dtype=np.uint8)
    for k, v in Config.VALUE_MAP.items():
        out[arr == k] = v
    return Image.fromarray(out)

def image_transform(augment=True):
    t = [transforms.Resize((Config.IMG_HEIGHT, Config.IMG_WIDTH))]
    if augment:
        t += [
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
            transforms.RandomAffine(10, translate=(0.1, 0.1), scale=(0.9, 1.1))
        ]
    t += [
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ]
    return transforms.Compose(t)

class SegmentationDataset(Dataset):
    def __init__(self, root_dir, augment=True):
        self.image_dir = os.path.join(root_dir, "Color_Images")
        self.mask_dir = os.path.join(root_dir, "Segmentation")
        self.transform = image_transform(augment)

        self.files = []
        for f in sorted(os.listdir(self.image_dir)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                base = os.path.splitext(f)[0]
                for m in [f, base+".png", base+".jpg"]:
                    if os.path.exists(os.path.join(self.mask_dir, m)):
                        self.files.append((f, m))
                        break

        print(f"✓ Loaded {len(self.files)} samples from {root_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img, mask = self.files[idx]
        image = Image.open(os.path.join(self.image_dir, img)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, mask))
        mask = convert_mask(mask)

        image = self.transform(image)
        mask = mask.resize((Config.IMG_WIDTH, Config.IMG_HEIGHT), Image.NEAREST)
        mask = torch.from_numpy(np.array(mask)).long()
        return image, mask

# =============================================================================
# MODEL
# =============================================================================

class SegmentationHead(nn.Module):
    def __init__(self, in_ch, num_classes, th, tw):
        super().__init__()
        self.th, self.tw = th, tw

        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, 256, 1),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        self.block = nn.Sequential(
            nn.Conv2d(256, 256, 7, padding=3, groups=256),
            nn.GELU(),
            nn.Conv2d(256, 256, 1),
            nn.GELU(),
            nn.Dropout2d(Config.DROPOUT)
        )

        # ✅ FIX: MATCHES ORIGINAL TRAINING SCRIPT
        self.classifier = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(128, num_classes, 1)
        )

    def forward(self, x):
        b, n, c = x.shape
        x = x.reshape(b, self.th, self.tw, c).permute(0, 3, 1, 2)
        x = self.proj(x)
        x = self.block(x)
        return self.classifier(x)

# =============================================================================
# METRICS
# =============================================================================

def mean_iou(pred, target, num_classes):
    pred = torch.argmax(pred, dim=1)
    ious = []
    for c in range(num_classes):
        p = pred == c
        t = target == c
        union = (p | t).sum().float()
        if union > 0:
            ious.append((p & t).sum().float() / union)
    return torch.mean(torch.stack(ious)).item() if ious else 0.0

def pixel_acc(pred, target):
    return (torch.argmax(pred, dim=1) == target).float().mean().item()

# =============================================================================
# RESUME TRAINING
# =============================================================================

def resume_training():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(Config.SAVE_DIR, exist_ok=True)

    checkpoint_path = next((p for p in Config.CHECKPOINT_PATHS if os.path.exists(p)), None)
    if checkpoint_path is None:
        print("❌ No checkpoint found")
        return
    print(f"✓ Found checkpoint at: {checkpoint_path}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    dataset_root = os.path.join(base_dir, "Offroad_Segmentation_Training_Dataset",
                                "Offroad_Segmentation_Training_Dataset")

    train_ds = SegmentationDataset(os.path.join(dataset_root, "train"), True)
    val_ds = SegmentationDataset(os.path.join(dataset_root, "val"), False)

    train_loader = DataLoader(train_ds, Config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, Config.BATCH_SIZE)

    backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14_reg")
    backbone.eval().to(device)

    with torch.no_grad():
        dummy = next(iter(train_loader))[0][:1].to(device)
        feat = backbone.forward_features(dummy)["x_norm_patchtokens"]
        emb_dim = feat.shape[-1]

    head = SegmentationHead(emb_dim, Config.NUM_CLASSES,
                            Config.IMG_HEIGHT // 14,
                            Config.IMG_WIDTH // 14).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        head.load_state_dict(checkpoint["model_state_dict"])
    else:
        head.load_state_dict(checkpoint)

    for p in backbone.parameters():
        p.requires_grad = False
    for block in backbone.blocks[-2:]:
        for p in block.parameters():
            p.requires_grad = True

    optimizer = optim.AdamW(
        [
            {"params": head.parameters(), "lr": Config.HEAD_LR},
            {"params": [p for p in backbone.parameters() if p.requires_grad],
             "lr": Config.BACKBONE_LR}
        ],
        weight_decay=1e-4
    )

    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=5, eta_min=1e-6)

    if device.type == "cuda":
        Config.CLASS_WEIGHTS = Config.CLASS_WEIGHTS.cuda()
    criterion = nn.CrossEntropyLoss(weight=Config.CLASS_WEIGHTS)

    scaler = GradScaler("cuda", enabled=Config.USE_AMP)

    best_iou = 0.3135
    patience = 0

    print("🚀 RESUME TRAINING STARTED")

    for epoch in range(Config.RESUME_EPOCHS):
        head.train()
        backbone.eval()

        for imgs, masks in tqdm(train_loader):
            imgs, masks = imgs.to(device), masks.to(device)
            feats = backbone.forward_features(imgs)["x_norm_patchtokens"]

            optimizer.zero_grad()
            with autocast(device_type="cuda", enabled=Config.USE_AMP):
                out = head(feats)
                out = F.interpolate(out, imgs.shape[2:], mode="bilinear", align_corners=False)
                loss = criterion(out, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        print(f"Epoch {epoch+1}/{Config.RESUME_EPOCHS} done")

    torch.save(head.state_dict(), os.path.join(Config.SAVE_DIR, "final_resumed_head.pth"))
    print("✅ Resume training complete")

if __name__ == "__main__":
    resume_training()
