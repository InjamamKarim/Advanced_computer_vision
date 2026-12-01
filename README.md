# Advanced Computer Vision

A four-part progression through modern computer vision—moving from **building Transformer attention mechanisms from first principles**, to **anchor-free and set-based object detection**, to **instance re-identification (ReID) and multi-object tracking (MOT)** in video, and finally **fine-tuning pretrained Deformable DETR** with modern Hugging Face tooling.

---

## The Story

Each notebook builds on the core ideas of the previous one:

1. **Part 1 — Understanding Representations & Attention from Scratch**  
   Before relying on high-level deep learning abstractions, we implement single-head and multi-head scaled dot-product attention, Rotary Position Embeddings (RoPE), LayerNorm, and a complete Vision Transformer encoder + MLP classification head **without using `torch.nn`**. We then train it on tokenized CIFAR-100 patches (`8×8` grids of 48-dim tokens), diagnose severe overfitting, and run a random hyperparameter search.

2. **Part 2 — Localizing & Classifying Objects in Images**  
   Moving from image-level classification to spatial localization, we implement core detection building blocks—pairwise IoU, Focal Loss, and interpolated Average Precision (AP)—then adapt our Part 1 attention mechanism into a **DETR-style cross-attention decoder head** trained with **Hungarian bipartite matching**. Finally, we build and train a multi-level **FCOS** (Fully Convolutional One-Stage) object detector with a **ResNet-18 + FPN** backbone on a 2,000-image subset of MS COCO `val2017`.

3. **Part 3 — Recognizing & Tracking Instances Across Time**  
   Extending spatial detection into temporal video understanding, we first train a **ResNet-50 instance discrimination (ReID)** model with Triplet Margin Loss and data augmentations on 114 segmented horse crops, comparing background masking (`multiply`) vs. alpha-channel concatenation (`concat`) and inspecting embedding clusters via **t-SNE**. We then build a **Multi-Object Tracker** combining IoU association, **Hungarian assignment**, and an **8-state Kalman filter** to track horses across 7 video sequences and render side-by-side comparison videos.

4. **Part 4 — Productionizing Set-Based Detection with Deformable DETR**  
   Closing the loop from our custom DETR prototype in Part 2 to an end-to-end modern pipeline, we fine-tune **`SenseTime/deformable-detr`** on the **COCO80** dataset using Hugging Face `transformers`, `datasets`, and `albumentations`, followed by `pycocotools` mAP evaluation and single-image inference visualization.

---

## Repository Structure

```text
Advanced_computer_vision/
├── README.md
├── .gitignore
└── notebooks/
    ├── 01_vision_transformer_from_scratch.ipynb
    ├── 02_object_detection_detr_and_fcos.ipynb
    ├── 03_reid_and_multi_object_tracking.ipynb
    └── 04_deformable_detr_fine_tuning.ipynb
```

---

## Module Breakdown

### 1. [Vision Transformer from Scratch](notebooks/01_vision_transformer_from_scratch.ipynb)
- **Constraint:** Implemented using raw PyTorch tensors and manual parameter management (`torch.nn` disallowed).
- **Key Components:**
  - Single-head & 4-head scaled dot-product self-attention with per-head attention weight visualization.
  - Rotary Position Embeddings (RoPE) applied across paired embedding dimensions.
  - Custom `TransformerEncoderLayer` (LayerNorm, multi-head self-attention, residual connections, 2-layer ReLU MLP) and `MLPHead` with Xavier uniform initialization and custom cross-entropy loss.
- **Experiments & Findings:**
  - Trained on 10,000 CIFAR-100 samples (`8×8×48` tokens) with an 80/20 train/validation split.
  - Initial 100-epoch run showed strong overfitting (~20% validation accuracy).
  - Ran a 5-trial random hyperparameter search over learning rate, transformer depth, head width/depth, and number of heads (best validation accuracy: `0.1815` with 3 encoder layers, 6 heads, `hidden_dim=1024`, `lr=5.3e-5`), followed by test-set label prediction (`5,000` samples).

### 2. [Object Detection: DETR & FCOS](notebooks/02_object_detection_detr_and_fcos.ipynb)
- **Constraint:** Restricted `torch.nn` usage for Parts 1–3 (`Module`, `Parameter`, `ConvXd`, `Linear`); full PyTorch/`torchvision` for Part 4.
- **Key Components:**
  - **Metrics & Losses:** Pairwise IoU computation + visual heatmap/box overlay, custom `FocalLoss` (`γ = 2.0`), and point-interpolated **Average Precision** (`0.6311` on the benchmark `scored_detections` list).
  - **Set-Based Detection (DETR Head):** `TransformerDecoderLayerCrossOnly` cross-attending 20 learned query tokens to `7×7×256` feature tokens, paired with a 2-layer `DETRHead` (`[cx, cy, w, h]` + confidence) and `scipy.optimize.linear_sum_assignment` Hungarian L1 matching loss over 10 synthetic target boxes.
  - **Dense One-Stage Detector (FCOS):** ResNet-18 backbone + `FeaturePyramidNetwork` with multi-level classification, box regression, and centerness heads, trained with multi-level FCOS loss (`sigmoid_focal_loss` + regression/centerness) on 2,000 MS COCO `val2017` images (`224×224`).

### 3. [Instance Re-Identification & Multi-Object Tracking](notebooks/03_reid_and_multi_object_tracking.ipynb)
- **Key Components:**
  - **Horse ReID (Instance Discrimination):**
    - Extracted 114 horse crops from COCO `val2017` using segmentation masks under two preprocessing strategies: 3-channel background masking (`multiply`) and 4-channel RGB+Mask concatenation (`concat`).
    - Trained L2-normalized **ResNet-50** embedding models (`embedding_dim=128`) for 100 epochs using `TripletMarginLoss` (`margin=1.0`) with random resized crop, horizontal flip, color jitter, and rotation augmentations.
    - Visualized learned feature spaces with **t-SNE** image scatter plots.
  - **Multi-Object Tracking (MOT):**
    - Frame-to-frame bounding box matching via IoU matrices and **Hungarian matching** (`linear_sum_assignment`).
    - **8-state Kalman Filter** (`[x, y, w, h, vx, vy, vw, vh]`) integrated into `simple_IOU_tracker` to smooth trajectories and handle appearing/disappearing detections.
    - Rendered annotated side-by-side comparison videos (`horse_1_combined.mp4` through `horse_7_combined.mp4`).

### 4. [Deformable DETR Fine-Tuning on COCO80](notebooks/04_deformable_detr_fine_tuning.ipynb)
- **Key Components:**
  - End-to-end object detection pipeline using Hugging Face `DeformableDetrImageProcessor` and `DeformableDetrForObjectDetection` (`SenseTime/deformable-detr`) with optional backbone freezing.
  - `albumentations` augmentation pipeline (`800×800` resize, horizontal flip, color jitter, ImageNet normalization) wrapped in a custom `COCODetectionDataset`.
  - Fine-tuning via Hugging Face `Trainer`, evaluation with `pycocotools` (`mAP@0.5:0.95`, `mAP@0.5`), and single-image inference visualization.

---

## Tech Stack

- **Core:** Python 3, PyTorch, Torchvision
- **Transformers & Augmentation:** Hugging Face `transformers`, `datasets`, `albumentations`
- **Scientific & Vision:** NumPy, SciPy (`linear_sum_assignment`), scikit-learn (`TSNE`, `confusion_matrix`), OpenCV (`cv2`), Pillow, `pycocotools`
- **Visualization & Utilities:** Matplotlib, Seaborn, `tqdm`, `fastprogress`, Pandas

---

## Data & Reproducibility Notes

Large datasets, checkpoints, and video files are excluded from version control (see [`.gitignore`](.gitignore)). To re-run the notebooks end-to-end, provide the following external inputs referenced in the code:
- **Notebook 1:** `exercise1_data.pth` (pre-tokenized attention/RoPE/CIFAR-100 tensors).
- **Notebook 2:** MS COCO `val2017` images (`http://images.cocodataset.org/zips/val2017.zip`) and corresponding subset annotation JSONs.
- **Notebook 3:** MS COCO `val2017`, `horse_annotations.json`, `horse_tracking_detections.json`, and the horse tracking video archive (`horse.zip`).
- **Notebook 4:** COCO 2017 dataset loaded via Hugging Face `datasets` (`SenseTime/deformable-detr` pretrained weights).
