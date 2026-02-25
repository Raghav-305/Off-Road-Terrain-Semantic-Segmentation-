"""
TEST SCRIPT FOR FIRST TRAINING (training_outputs_final)
✔ Matches ORIGINAL train.py exactly
✔ 11 classes (includes class 600)
✔ Correct image size
✔ Correct backbone (dinov2_vitb14_reg)
✔ Computes IoU, Pixel Acc, Dice
✔ SAVES predictions to predictions/
"""

import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import cv2

# =============================================================================
# CONFIG (MATCHES FIRST TRAIN SCRIPT)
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

# Color palette for visualization
COLOR_PALETTE = np.array([
    [0, 0, 0],
    [34, 139, 34],
    [0, 255, 0],
    [210, 180, 140],
    [139, 90, 43],
    [128, 128, 0],
    [154, 205, 50],
    [139, 69, 19],
    [128, 128, 128],
    [160, 82, 45],
    [135, 206, 235]
], dtype=np.uint8)

# =============================================================================
# DATASET
# =============================================================================

def convert_mask(mask):
    arr = np.array(mask)
    out = np.zeros_like(arr, dtype=np.uint8)
    for k, v in Config.VALUE_MAP.items():
        out[arr == k] = v
    return out

class SegmentationDataset(Dataset):
    def __init__(self, root_dir):
        self.image_dir = os.path.join(root_dir, "Color_Images")
        self.mask_dir = os.path.join(root_dir, "Segmentation")

        self.files = []
        for f in sorted(os.listdir(self.image_dir)):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                base = os.path.splitext(f)[0]
                for m in [f, base + ".png", base + ".jpg", base + ".PNG"]:
                    if os.path.exists(os.path.join(self.mask_dir, m)):
                        self.files.append((f, m))
                        break

        print(f"✓ Loaded {len(self.files)} test samples from {root_dir}")

        self.img_tf = transforms.Compose([
            transforms.Resize((Config.IMG_HEIGHT, Config.IMG_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_name, mask_name = self.files[idx]

        img = Image.open(os.path.join(self.image_dir, img_name)).convert("RGB")
        mask = Image.open(os.path.join(self.mask_dir, mask_name))

        img = self.img_tf(img)

        mask = convert_mask(mask)
        mask = Image.fromarray(mask)
        mask = mask.resize((Config.IMG_WIDTH, Config.IMG_HEIGHT), Image.NEAREST)
        mask = torch.from_numpy(np.array(mask)).long()

        return img, mask, img_name

# =============================================================================
# MODEL (EXACT MATCH TO FIRST TRAIN)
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
            nn.Dropout2d(0.05)
        )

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

def mean_iou(pred, target):
    pred = torch.argmax(pred, dim=1)
    ious = []
    for c in range(Config.NUM_CLASSES):
        p = pred == c
        t = target == c
        union = (p | t).sum().float()
        if union > 0:
            ious.append((p & t).sum().float() / union)
    return torch.mean(torch.stack(ious)).item() if ious else 0.0

def pixel_acc(pred, target):
    return (torch.argmax(pred, 1) == target).float().mean().item()

def dice_coeff(pred, target):
    pred = torch.argmax(pred, dim=1)
    dices = []
    for c in range(Config.NUM_CLASSES):
        p = pred == c
        t = target == c
        if (p.sum() + t.sum()) > 0:
            dices.append((2 * (p & t).sum() / (p.sum() + t.sum())).item())
    return float(np.mean(dices)) if dices else 0.0

def mask_to_color(mask):
    color = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for i in range(Config.NUM_CLASSES):
        color[mask == i] = COLOR_PALETTE[i]
    return color

# =============================================================================
# MAIN
# =============================================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)

    test_root = os.path.join(
        base_dir,
        "Offroad_Segmentation_testImages",
        "Offroad_Segmentation_testImages"
    )

    model_path = os.path.join(
        script_dir,
        "training_outputs_final",
        "best_model.pth"
    )

    # Output folders
    output_dir = os.path.join(script_dir, "predictions")
    raw_dir = os.path.join(output_dir, "masks")
    color_dir = os.path.join(output_dir, "masks_color")

    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(color_dir, exist_ok=True)

    dataset = SegmentationDataset(test_root)
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=False)

    backbone = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14_reg"
    ).to(device).eval()

    with torch.no_grad():
        dummy = dataset[0][0].unsqueeze(0).to(device)
        emb_dim = backbone.forward_features(dummy)["x_norm_patchtokens"].shape[-1]

    head = SegmentationHead(
        emb_dim,
        Config.NUM_CLASSES,
        Config.IMG_HEIGHT // 14,
        Config.IMG_WIDTH // 14
    ).to(device)

    head.load_state_dict(torch.load(model_path, map_location=device))
    head.eval()

    ious, accs, dices = [], [], []
    idx = 0

    with torch.no_grad():
        for imgs, masks, names in tqdm(loader):
            imgs, masks = imgs.to(device), masks.to(device)

            feats = backbone.forward_features(imgs)["x_norm_patchtokens"]
            out = head(feats)
            out = F.interpolate(out, imgs.shape[2:], mode="bilinear", align_corners=False)

            preds = torch.argmax(out, dim=1)

            ious.append(mean_iou(out, masks))
            accs.append(pixel_acc(out, masks))
            dices.append(dice_coeff(out, masks))

            for b in range(preds.size(0)):
                pm = preds[b].cpu().numpy().astype(np.uint8)

                Image.fromarray(pm).save(
                    os.path.join(raw_dir, f"{names[b]}")
                )

                color = mask_to_color(pm)
                cv2.imwrite(
                    os.path.join(color_dir, f"{names[b]}"),
                    cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
                )

                idx += 1

    print("=" * 60)
    print(f"Mean IoU : {np.mean(ious):.4f}")
    print(f"Pixel Acc: {np.mean(accs):.4f}")
    print(f"Dice     : {np.mean(dices):.4f}")
    print("=" * 60)
    print(f"Predictions saved to: {output_dir}")

if __name__ == "__main__":
    main()
