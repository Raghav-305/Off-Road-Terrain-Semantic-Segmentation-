# Off-Road Terrain Semantic Segmentation  
Duality Falcon Hackathon – Segmentation Track

---

## 1. Project Overview

This project implements a **semantic segmentation pipeline** for off-road desert terrain scenes.
The objective is to classify each pixel in an RGB image into one of **11 semantic terrain classes**
such as vegetation, ground clutter, rocks, logs, landscape, and sky.

The solution uses a **frozen self-supervised Vision Transformer (DINOv2 ViT-B/14)** as a backbone
and a **lightweight ConvNeXt-style segmentation head** trained on the dataset provided for this hackathon.

The model is evaluated **only on unseen test images**, strictly following the competition rules.

---

## 2. Dataset Description

The dataset is provided by **Duality Falcon** as part of the hackathon.

### Dataset Structure
```
Offroad_Segmentation_Training_Dataset/
├── train/
│   ├── Color_Images/
│   └── Segmentation/
├── val/
│   ├── Color_Images/
│   └── Segmentation/
└── Offroad_Segmentation_testImages/
    ├── Color_Images/
    └── Segmentation/
```

- **train/**: Used for model training  
- **val/**: Used for validation during training  
- **testImages/**: Used strictly for final evaluation  

⚠️ **Important:**  
Test images were **never used** during training, validation, or hyperparameter tuning.

---

## 3. Environment & Dependencies

### Required Software
- Windows OS
- Anaconda or Miniconda
- NVIDIA GPU (recommended)
- CUDA-enabled PyTorch

### Environment Setup

1. Open **Anaconda Prompt**
2. Navigate to the environment setup folder:
```bash
cd ENV_SETUP
```

3. Create the environment:
```bash
setup_env.bat
```

4. Activate the environment:
```bash
conda activate EDU
```

The EDU environment installs all required dependencies including:
- PyTorch
- torchvision
- NumPy
- OpenCV
- Matplotlib
- tqdm

---

## 4. Training the Model (Reproducibility)

### Train From Scratch
To train the segmentation head from scratch:
```bash
python train_segmentation.py
```

This will:
- Load training and validation data
- Freeze the DINOv2 backbone
- Train the segmentation head
- Save checkpoints and logs

Training outputs are saved to:
```
training_outputs_final/
```

This folder includes:
- `best_model.pth` – best validation IoU model
- `final_model.pth` – final trained model
- `training_curves.png` – loss & metric plots
- `training_history.csv` – logged metrics
- `config.json` – training configuration

### Resume Training (Optional)
To continue training from a saved checkpoint:
```bash
python resume.py
```

Resumed outputs are saved to:
```
training_outputs_resumed/
```

---

## 5. Testing on Unseen Images

### Run Evaluation
To evaluate the trained model on unseen test images:
```bash
python test_segmentation.py
```

The test script:
- Loads the trained segmentation head
- Uses the frozen DINOv2 backbone
- Runs inference on unseen test images
- Computes evaluation metrics

---

## 6. Expected Outputs & Interpretation

After running `test_segmentation.py`, the following metrics are printed:

```
Mean IoU : 0.1408
Pixel Acc: 0.4616
Dice     : 0.1989
```

### Metric Explanation

**Mean IoU (Intersection over Union)**
- Measures overlap between predicted and ground-truth regions for each class.
- This is the primary judging metric.

**Pixel Accuracy**
- Percentage of pixels classified correctly across the image.

**Dice Score**
- Measures region overlap, especially useful for imbalanced classes.

These results were computed on 1002 unseen test images.

---

## 7. Model Architecture Summary

- **Backbone**: DINOv2 ViT-B/14 (frozen)
- **Segmentation Head**: ConvNeXt-style CNN
- **Input Resolution**: 672 × 378
- **Number of Classes**: 11
- **Loss Function**: Class-weighted Cross Entropy
- **Optimizer**: AdamW

---

## 8. Reproducibility Notes

- Training, validation, and test datasets are strictly separated.
- Only the provided dataset was used.
- No test images were used during training.
- All experiments can be reproduced using the provided scripts and environment.

---

## 9. Known Limitations & Future Improvements

**Current Limitations:**
- Small or occluded objects (e.g., logs, low shrubs) are harder to segment.
- Strong class imbalance affects mean IoU.

**Future Work:**
- Fine-tuning backbone layers
- Improved class balancing
- Post-processing (CRF)
- Multi-view or temporal data

---

## 10. How to Reproduce Final Results (Quick Summary)

```bash
conda activate EDU
python train_segmentation.py
python test_segmentation.py
```

---

## 11. Final Notes

This project follows all hackathon rules regarding dataset usage and evaluation.
All reported results are based on unseen test images and reflect true generalization performance.
