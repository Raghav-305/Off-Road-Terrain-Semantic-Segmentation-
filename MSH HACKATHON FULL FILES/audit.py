import os
import numpy as np
from PIL import Image
import cv2
from collections import Counter

# ================== CONFIG ==================
BASE_DIR = r"C:\trash\microsoft hackathon\Offroad_Segmentation_Training_Dataset\Offroad_Segmentation_Training_Dataset"
SPLIT = "train"   # change to "val" if needed

IMAGE_DIR = os.path.join(BASE_DIR, SPLIT, "Color_Images")
MASK_DIR  = os.path.join(BASE_DIR, SPLIT, "Segmentation")

KNOWN_VALUES = {0, 100, 200, 300, 500, 550, 700, 800, 7100, 10000}
# ============================================

print("\n" + "="*70)
print("DATASET AUDIT SCRIPT")
print("="*70)

# ---------- 1. Directory checks ----------
print("\n[1] Checking directories...")
for path in [IMAGE_DIR, MASK_DIR]:
    if not os.path.exists(path):
        raise RuntimeError(f"❌ Missing directory: {path}")
    else:
        print(f"✓ Found: {path}")

# ---------- 2. File matching ----------
print("\n[2] Checking image-mask matching...")
images = sorted(os.listdir(IMAGE_DIR))
masks  = sorted(os.listdir(MASK_DIR))

missing_masks = [f for f in images if f not in masks]
if missing_masks:
    raise RuntimeError(f"❌ Missing masks for images: {missing_masks[:5]}")
else:
    print("✓ All images have matching masks")

# ---------- 3. Scan all mask values ----------
print("\n[3] Scanning all mask values...")
value_counter = Counter()
empty_masks = []

for fname in masks:
    mask = np.array(Image.open(os.path.join(MASK_DIR, fname)))
    unique_vals = np.unique(mask)

    if len(unique_vals) == 1 and unique_vals[0] == 0:
        empty_masks.append(fname)

    for v in unique_vals:
        value_counter[int(v)] += 1

print("\nUnique mask values found:")
for k in sorted(value_counter.keys()):
    print(f"  {k}")

unknown_values = set(value_counter.keys()) - KNOWN_VALUES
if unknown_values:
    print(f"\n⚠️ UNKNOWN MASK VALUES DETECTED: {unknown_values}")
else:
    print("\n✓ No unknown mask values detected")

# ---------- 4. Empty mask analysis ----------
print("\n[4] Empty mask analysis...")
total_masks = len(masks)
empty_count = len(empty_masks)
empty_ratio = empty_count / total_masks * 100

print(f"Empty masks: {empty_count}/{total_masks} ({empty_ratio:.2f}%)")

if empty_ratio > 30:
    print("⚠️ WARNING: Too many empty masks — dataset may be weak")
else:
    print("✓ Empty mask ratio acceptable")

# ---------- 5. Class distribution ----------
print("\n[5] Class distribution (raw values):")
total_pixels = sum(value_counter.values())
for k, v in value_counter.items():
    print(f"  Value {k:>5}: {v/total_pixels*100:6.2f}%")

# ---------- 6. Visualize unknown values ----------
if unknown_values:
    print("\n[6] Visualizing UNKNOWN values (press any key to continue)...")
    for fname in masks:
        mask_path = os.path.join(MASK_DIR, fname)
        mask = np.array(Image.open(mask_path))
        found = set(np.unique(mask)) & unknown_values
        if found:
            img = cv2.imread(os.path.join(IMAGE_DIR, fname))

            for val in found:
                highlight = np.zeros_like(mask, dtype=np.uint8)
                highlight[mask == val] = 255
                highlight = cv2.applyColorMap(highlight, cv2.COLORMAP_JET)
                overlay = cv2.addWeighted(img, 0.7, highlight, 0.3, 0)

                cv2.imshow(f"Unknown value {val}", overlay)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            break

# ---------- 7. Final verdict ----------
print("\n" + "="*70)
print("FINAL VERDICT")
print("="*70)

if unknown_values:
    print("❌ DATASET IS NOT SAFE TO TRAIN")
    print("→ Unknown mask values must be mapped")
else:
    print("✓ Dataset is SAFE to train")

if empty_ratio > 50:
    print("⚠️ Model may overfit due to too many empty masks")

print("\nAudit complete.")
