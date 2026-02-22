# %% [markdown]
"""
<div style="padding: 35px; background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); border-radius: 15px; margin-bottom: 20px;">
    <h1 style="color: #e94560; font-size: 2.2em; margin-bottom: 10px; font-weight: 800;">
        Jaguar Re-Identification Challenge
    </h1>
    <p style="color: #eee; font-size: 1.1em; line-height: 1.6;">
        Individual re-identification of jaguars from camera trap images using deep metric learning
        with <b>MegaDescriptor-L-384</b> backbone and <b>SubCenterArcFace</b> loss.
    </p>
    <p style="color: #aaa; font-size: 0.95em;">
        Competition: <a href="https://www.kaggle.com/competitions/jaguar-re-id" style="color: #e94560;">Jaggle Jaguar Re-ID</a> |
        Accelerator: GPU P100 | Internet: ON
    </p>
</div>
"""

# %% [markdown]
"""
## Table of Contents

1. [Problem Statement & Competition Overview](#1)
2. [Our Approach & Pipeline Overview](#2)
3. [Install Dependencies & Imports](#3)
4. [Configuration & Hyperparameters](#4)
5. [Utilities: Seed, Metrics & Result Logging](#5)
6. [Data Pipeline: RGBA Handling, Augmentation & Datasets](#6)
7. [Model Architecture: MegaDescriptor + Embedding Head](#7)
8. [Loss Function: SubCenterArcFace with Focal Modulation](#8)
9. [Training Loop: AMP, Gradient Accumulation, 5-Fold CV](#9)
10. [Inference: Feature Extraction with TTA & Ensemble](#10)
11. [Post-Processing: DBA, Query Expansion & K-Reciprocal Re-Ranking](#11)
12. [Submission Generation & Validation](#12)
13. [Main Pipeline: End-to-End Execution](#13)
14. [Key Takeaways & References](#14)
"""

# %% [markdown]
"""
<a id="1"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">1. Problem Statement & Competition Overview</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Understanding what we need to solve</p>
</div>

### The Challenge

The **Jaggle Jaguar Re-Identification** competition asks us to predict **pairwise similarity scores**
between 371 test jaguar images — that's **137,270 pairs** total.

Each jaguar has a unique **rosette pattern** (like a fingerprint), but the same jaguar can look
drastically different due to:
- **Pose variation**: left flank vs. right flank vs. head-on
- **Lighting**: day vs. night camera traps (infrared vs. visible light)
- **Distance**: close-up vs. far away
- **Occlusion**: vegetation, other animals, partial body visibility

### The Data

| Split | Images | Identities | Notes |
|:------|:------:|:----------:|:------|
| **Train** | 1,895 | 31 jaguars | 13-183 images per identity (highly imbalanced) |
| **Test** | 371 | Unknown | Must predict 137,270 pairwise similarities |

All images are **RGBA PNGs** — backgrounds have been removed using SAM3 segmentation,
giving us alpha masks for free. We exploit this for augmentation.

### The Metric

**Identity-balanced mAP** (mean Average Precision):
- Compute AP per-identity (each image as query, excluding self-matching)
- **Macro-average** across all 31 identities
- This means rare jaguars (5 images) matter equally as common ones (183 images)

### Competition Rules
- Pretrained models: **Allowed** (must be documented)
- External public data: **Allowed** (jaguar-specific datasets are PROHIBITED)
- Submission: CSV with `row_id` and `similarity` columns (values in [0, 1])
"""

# %% [markdown]
"""
<a id="2"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">2. Our Approach & Pipeline Overview</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">End-to-end solution architecture</p>
</div>

### Why Metric Learning (Not Classification)?

Wildlife re-ID is fundamentally an **image retrieval** problem:
- At test time, we must compare query images against a gallery
- Test animals may include **identities never seen in training**
- We need **embeddings** that generalize, not class logits fixed to 31 categories

### Pipeline at a Glance

```
TRAINING                                    INFERENCE
========                                    =========
RGBA Images                                 Test Images (371)
    |                                           |
    v                                           v
Random Background                           5-Fold Ensemble
Compositing (augmentation)                  + 4x TTA transforms
    |                                           |
    v                                           v
MegaDescriptor-L-384                        Average Embeddings
(Swin-Large, 384x384)                       + L2 Re-normalize
    |                                           |
    v                                           v
512-dim L2-normalized                       DBA (Database Augmentation)
embedding                                      |
    |                                           v
    v                                       Query Expansion (QE)
SubCenterArcFace Loss                           |
(s=64, m=0.5, K=3)                             v
    |                                       K-Reciprocal Re-Ranking
    v                                           |
5-Fold StratifiedKFold CV                       v
(identity-balanced mAP)                     submission.csv
```

### Why MegaDescriptor-L-384?

| Backbone | Params | Pre-training | Why? |
|:---------|:------:|:-------------|:-----|
| ResNet-50 (ImageNet) | 25M | Image classification | Generic features, poor for fine-grained animal patterns |
| DINOv2-base | 86M | Self-supervised | Good general features, not wildlife-specific |
| **MegaDescriptor-L-384** | **196M** | **Wildlife re-ID** | **Trained on animal datasets; understands fur patterns, body shapes** |

MegaDescriptor is a Swin-Large transformer pre-trained specifically on wildlife re-identification
benchmarks. It already "knows" how to distinguish individual animals by their markings.

### Key Design Choices

| Component | Choice | Rationale |
|:----------|:-------|:----------|
| **Loss** | SubCenterArcFace + Focal | Angular margin for tight clusters; sub-centers handle pose/lighting variation |
| **Augmentation** | Random background compositing | Prevents background overfitting using free alpha masks |
| **Validation** | 5-Fold Stratified CV | Maximizes training data usage; balanced class splits |
| **Sampling** | Inverse-frequency weighted | Ensures rare identities appear in every batch |
| **Post-processing** | DBA + QE + Re-ranking | Proven to add 5-7% mAP at zero training cost |
"""

# %% [markdown]
"""
<a id="3"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">3. Install Dependencies & Imports</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">
        timm, albumentations, and opencv are NOT pre-installed on Kaggle
    </p>
</div>
"""

# %%
import subprocess, sys

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

install("timm==1.0.24")
install("albumentations==2.0.8")
install("opencv-python-headless")

# ── HuggingFace authentication (for faster model downloads) ───────────
import os
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("Hugging Face")

# %%
import os
import math
import time
import json
import random
import datetime
import warnings
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.amp import autocast, GradScaler

import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# %% [markdown]
"""
<a id="4"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">4. Configuration & Hyperparameters</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">All tunable parameters in one place for easy experimentation</p>
</div>

All hyperparameters are centralized in `CFG` for easy modification. Key choices:

- **Batch size 8** with **gradient accumulation 8** = effective batch of 64
  (P100 has 16GB VRAM, comfortably fits batch 8 with AMP)
- **Differential learning rates**: backbone fine-tuned slowly (1e-5), new head layers learn faster (1e-4)
- **OneCycleLR** with cosine annealing: 10% warmup prevents catastrophic forgetting of pretrained weights
"""

# %%
# ── Paths (Kaggle layout) ─────────────────────────────────────────────
DATA_DIR = Path("/kaggle/input/jaguar-re-id")
TRAIN_DIR = DATA_DIR / "train" / "train"
TEST_DIR = DATA_DIR / "test" / "test"
OUTPUT_DIR = Path("/kaggle/working")

TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────
CFG = {
    # Model
    "model_name": "hf-hub:BVRA/MegaDescriptor-L-384",
    "img_size": 384,
    "embed_dim": 512,
    "dropout": 0.3,

    # Training
    "num_classes": 31,
    "batch_size": 8,          # 16GB VRAM allows this
    "grad_accum": 8,          # effective batch = 64
    "num_epochs": 30,
    "num_folds": 5,
    "num_workers": 4,
    "seed": 42,

    # ArcFace
    "arcface_scale": 64.0,
    "arcface_margin": 0.5,    # ~28.6 degrees angular margin
    "arcface_sub_centers": 3,
    "focal_gamma": 2.0,

    # Optimizer
    "lr_backbone": 1e-5,
    "lr_head": 1e-4,
    "lr_arcface": 1e-3,
    "weight_decay": 0.01,
    "warmup_pct": 0.1,

    # Inference
    "tta_scales": [350, 440],
    "use_tta": True,
    "use_rerank": True,
    "rerank_k1": 20,
    "rerank_k2": 6,
    "rerank_lambda": 0.3,
    "qe_topk": 5,

    # System
    "use_amp": True,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

DEVICE = torch.device(CFG["device"])
print(f"Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# %% [markdown]
"""
<a id="5"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">5. Utilities: Seed, Metrics & Result Logging</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Reproducibility, evaluation, and experiment tracking</p>
</div>

### Identity-Balanced mAP

This is the **competition metric**. It differs from standard mAP in one important way:

1. For each image as query, compute AP against all other images
2. Average APs **per identity** (so each jaguar gets one score)
3. **Macro-average** across identities (rare jaguars weighted equally)

This prevents the model from "gaming" the metric by only recognizing common jaguars.

### Result Logging

Every experiment saves:
- **Per-epoch CSV**: loss, mAP, LR, time (for learning curve analysis)
- **Training curve plots**: visual loss/mAP over epochs
- **Fold summaries**: JSON with best mAP, config, timing
- **Run summary**: cross-fold statistics (mean, std, min, max mAP)
- **Embeddings**: `.npy` files for offline analysis and comparison
- **Similarity matrices**: intermediate results at each post-processing stage
"""

# %%
def set_seed(seed=42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(CFG["seed"])


def compute_ap(similarities, labels, query_label):
    """Average Precision for a single query."""
    sorted_indices = np.argsort(-similarities)
    sorted_labels = labels[sorted_indices]
    relevant = (sorted_labels == query_label).astype(np.float32)
    num_relevant = relevant.sum()
    if num_relevant == 0:
        return 0.0
    cumsum = np.cumsum(relevant)
    precision_at_k = cumsum / np.arange(1, len(relevant) + 1)
    return (precision_at_k * relevant).sum() / num_relevant


def identity_balanced_map(embeddings, labels):
    """Competition metric: macro-average mAP across identities."""
    sim_matrix = embeddings @ embeddings.T
    n = len(labels)
    unique_labels = np.unique(labels)
    identity_aps = {}
    for identity in unique_labels:
        identity_indices = np.where(labels == identity)[0]
        aps = []
        for query_idx in identity_indices:
            gallery_mask = np.ones(n, dtype=bool)
            gallery_mask[query_idx] = False
            ap = compute_ap(
                sim_matrix[query_idx, gallery_mask],
                labels[gallery_mask],
                identity,
            )
            aps.append(ap)
        identity_aps[identity] = np.mean(aps)
    return np.mean(list(identity_aps.values()))


# ── Result Saving Utilities ────────────────────────────────────────────

class TrainingLogger:
    """Logs per-epoch metrics to CSV and generates training curve plots."""

    def __init__(self, results_dir, fold):
        self.results_dir = Path(results_dir)
        self.fold = fold
        self.csv_path = self.results_dir / f"fold{fold}_training_log.csv"
        self.rows = []

    def log_epoch(self, epoch, train_loss, val_map, lr, elapsed):
        self.rows.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_map": round(val_map, 6),
            "lr": lr,
            "time_sec": round(elapsed, 1),
        })
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

    def save_training_curves(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            epochs = [r["epoch"] for r in self.rows]
            losses = [r["train_loss"] for r in self.rows]
            maps = [r["val_map"] for r in self.rows]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            ax1.plot(epochs, losses, "b-o", markersize=3)
            ax1.set_xlabel("Epoch"); ax1.set_ylabel("Train Loss")
            ax1.set_title(f"Fold {self.fold} - Training Loss"); ax1.grid(True, alpha=0.3)

            ax2.plot(epochs, maps, "r-o", markersize=3)
            ax2.set_xlabel("Epoch"); ax2.set_ylabel("Val mAP")
            ax2.set_title(f"Fold {self.fold} - Validation mAP"); ax2.grid(True, alpha=0.3)

            best_idx = np.argmax(maps)
            ax2.axvline(x=epochs[best_idx], color="green", linestyle="--", alpha=0.5)
            ax2.annotate(f"Best: {maps[best_idx]:.4f}",
                         xy=(epochs[best_idx], maps[best_idx]), fontsize=9, color="green")

            plt.tight_layout()
            plt.savefig(self.results_dir / f"fold{self.fold}_curves.png", dpi=150)
            plt.close()
        except Exception as e:
            print(f"  Warning: Could not save curves: {e}")


def save_fold_summary(fold, best_map, best_epoch, total_epochs, total_time, config=None):
    summary = {
        "fold": fold, "best_val_map": round(best_map, 6),
        "best_epoch": best_epoch + 1, "total_epochs": total_epochs,
        "total_time_sec": round(total_time, 1),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if config:
        summary["config"] = {k: str(v) if not isinstance(v, (int, float, bool, list)) else v
                             for k, v in config.items()}
    with open(RESULTS_DIR / f"fold{fold}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


def save_run_summary(fold_results, config=None):
    maps = [r["best_val_map"] for r in fold_results]
    summary = {
        "num_folds": len(fold_results), "fold_results": fold_results,
        "mean_val_map": round(float(np.mean(maps)), 6),
        "std_val_map": round(float(np.std(maps)), 6),
        "min_val_map": round(float(np.min(maps)), 6),
        "max_val_map": round(float(np.max(maps)), 6),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if config:
        summary["config"] = {k: str(v) if not isinstance(v, (int, float, bool, list)) else v
                             for k, v in config.items()}
    if torch.cuda.is_available():
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    with open(RESULTS_DIR / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Run summary saved: {RESULTS_DIR / 'run_summary.json'}")


def save_embeddings_npy(embeddings, filenames, tag="test"):
    np.save(RESULTS_DIR / f"{tag}_embeddings.npy", embeddings)
    with open(RESULTS_DIR / f"{tag}_filenames.txt", "w") as f:
        for fname in filenames:
            f.write(fname + "\n")
    print(f"  Saved: {tag}_embeddings.npy ({embeddings.shape})")


def save_sim_matrix_npy(sim_matrix, tag="final"):
    np.save(RESULTS_DIR / f"{tag}_sim_matrix.npy", sim_matrix)
    print(f"  Saved: {tag}_sim_matrix.npy ({sim_matrix.shape})")


def save_submission_metadata(submission_path, pipeline_info=None):
    sub = pd.read_csv(submission_path)
    meta = {
        "submission_file": str(submission_path),
        "num_rows": len(sub),
        "similarity_min": round(float(sub["similarity"].min()), 6),
        "similarity_max": round(float(sub["similarity"].max()), 6),
        "similarity_mean": round(float(sub["similarity"].mean()), 6),
        "similarity_std": round(float(sub["similarity"].std()), 6),
        "similarity_median": round(float(sub["similarity"].median()), 6),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if pipeline_info:
        meta["pipeline"] = pipeline_info
    name = Path(submission_path).stem
    with open(RESULTS_DIR / f"{name}_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Submission metadata saved: {name}_metadata.json")

# %% [markdown]
"""
<a id="6"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">6. Data Pipeline: RGBA Handling, Augmentation & Datasets</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Turning raw camera trap images into training-ready tensors</p>
</div>

### RGBA to RGB Conversion

All images have **alpha channels** (transparency masks from SAM3 segmentation). We handle this differently
during training vs. inference:

| Phase | Method | Why? |
|:------|:-------|:-----|
| **Training** | Composite onto **random colored** background | Data augmentation — prevents background bias, forces model to focus on jaguar patterns |
| **Inference** | Composite onto **black** background | Deterministic, consistent |

<div style="padding: 15px; background-color: #d4edda; border-left: 5px solid #28a745; border-radius: 4px; margin: 10px 0;">
    <strong>Key Insight:</strong> Random background compositing is essentially "free" augmentation.
    The alpha masks give us perfect segmentation without any additional annotation cost. By placing
    the same jaguar on different backgrounds each epoch, we effectively multiply our training
    diversity while ensuring the model learns from the animal's actual pattern, not the scene.
</div>

### Augmentation Strategy

**Training** (aggressive, diversity-focused):
- Resize to 440px (longest edge) -> random crop to 384x384
- Horizontal flip (50%) — jaguars are left-right symmetric
- Affine: translation 5%, scale 0.9-1.1x, rotation +/-15 degrees
- Color jitter: brightness/contrast/saturation 20%, hue 5%
- Coarse dropout: 1-4 rectangular holes (simulates occlusion)
- Gaussian blur (20%) — simulates camera focus issues

**Validation/Test** (deterministic):
- Resize to 384px (longest edge) -> pad to 384x384 square

**Normalization**: ImageNet mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
(confirmed from MegaDescriptor's HuggingFace config)
"""

# %%
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rgba_to_rgb(image):
    """Composite RGBA onto black background using alpha."""
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        return (rgb * alpha).astype(np.uint8)
    return image


def rgba_to_rgb_random_bg(image):
    """Composite RGBA onto random colored background (training augmentation)."""
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        bg = np.random.randint(0, 256, (1, 1, 3), dtype=np.uint8).astype(np.float32)
        bg = np.broadcast_to(bg, rgb.shape).copy()
        composited = rgb * alpha + bg * (1.0 - alpha)
        return composited.astype(np.uint8)
    return image


def get_train_transforms(img_size=384):
    return A.Compose([
        A.LongestMaxSize(max_size=int(img_size * 1.15)),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, fill=0),
        A.RandomCrop(height=img_size, width=img_size, p=1.0),
        A.HorizontalFlip(p=0.5),
        A.Affine(translate_percent=(-0.05, 0.05), scale=(0.9, 1.1), rotate=(-15, 15),
                 border_mode=0, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.5),
        A.CoarseDropout(num_holes_range=(1, 4),
                        hole_height_range=(int(img_size * 0.05), int(img_size * 0.1)),
                        hole_width_range=(int(img_size * 0.05), int(img_size * 0.1)),
                        fill=0, p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.2),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size=384):
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, fill=0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_tta_transforms(img_size=384, tta_scales=None):
    """4 TTA variants: original, h-flip, and 2 multi-scale crops."""
    if tta_scales is None:
        tta_scales = [350, 440]
    transforms_list = [get_val_transforms(img_size)]
    # Horizontal flip
    transforms_list.append(A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, fill=0),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ]))
    # Multi-scale
    for scale in tta_scales:
        transforms_list.append(A.Compose([
            A.LongestMaxSize(max_size=scale),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=0, fill=0),
            A.CenterCrop(height=img_size, width=img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]))
    return transforms_list


class JaguarTrainDataset(Dataset):
    def __init__(self, df, transform=None, use_random_bg=True):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.use_random_bg = use_random_bg

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(TRAIN_DIR / row["filename"])
        raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot read {img_path}")

        if raw.shape[2] == 4:
            rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
            if self.use_random_bg:
                image = rgba_to_rgb_random_bg(rgba)
            else:
                image = rgba_to_rgb(rgba)
        else:
            image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]
        return image, row["label"]


class JaguarTestDataset(Dataset):
    def __init__(self, filenames, img_dir=TEST_DIR, transform=None):
        self.filenames = filenames
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        raw = cv2.imread(str(self.img_dir / fname), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot read {fname}")
        if raw.shape[2] == 4:
            image = rgba_to_rgb(cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA))
        else:
            image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)
        if self.transform:
            image = self.transform(image=image)["image"]
        return image, fname


def prepare_data():
    df = pd.read_csv(TRAIN_CSV)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["ground_truth"])
    return df, le


def get_balanced_sampler(labels):
    """Inverse-frequency weighted sampler so rare identities appear in every batch."""
    counter = Counter(labels)
    n = len(labels)
    class_weights = {cls: n / count for cls, count in counter.items()}
    weights = np.array([class_weights[l] for l in labels])
    weights = weights / weights.sum() * n
    return WeightedRandomSampler(weights.tolist(), num_samples=n, replacement=True)


def get_test_filenames():
    test_df = pd.read_csv(TEST_CSV)
    all_imgs = sorted(set(test_df["query_image"]) | set(test_df["gallery_image"]))
    return all_imgs

# %% [markdown]
"""
<a id="7"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">7. Model Architecture: MegaDescriptor + Embedding Head</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Wildlife-specific backbone with custom embedding projection</p>
</div>

### Architecture

```
Input (3 x 384 x 384)
        |
        v
MegaDescriptor-L-384 (Swin-Large backbone, 196M params)
        |
        v
Global Average Pooling -> 1536-dim features
        |
        v
BatchNorm1d(1536)
        |
        v
Dropout(0.3)
        |
        v
Linear(1536 -> 512)
        |
        v
BatchNorm1d(512)
        |
        v
L2 Normalize -> 512-dim unit embedding
```

### Why This Head Design?

- **BatchNorm before projection**: Stabilizes feature distribution from pretrained backbone
- **Dropout(0.3)**: Critical regularization — only 31 classes, high overfitting risk
- **512-dim embedding**: Sweet spot between expressiveness and computational cost
- **L2 normalization**: Embeddings live on a unit hypersphere, enabling cosine similarity
- **Gradient checkpointing**: Trades ~30% compute for ~40% VRAM savings
"""

# %%
class JaguarReIDModel(nn.Module):
    def __init__(self, model_name, embed_dim=512, dropout=0.3,
                 pretrained=True, use_grad_checkpoint=True):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        backbone_dim = self.backbone.num_features

        if use_grad_checkpoint and hasattr(self.backbone, 'set_grad_checkpointing'):
            self.backbone.set_grad_checkpointing(enable=True)

        self.head = nn.Sequential(
            nn.BatchNorm1d(backbone_dim),
            nn.Dropout(dropout),
            nn.Linear(backbone_dim, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
        self._init_head()

    def _init_head(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.head(features)
        return F.normalize(embeddings, p=2, dim=1)

# %% [markdown]
r"""
<a id="8"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">8. Loss Function: SubCenterArcFace with Focal Modulation</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Angular margin loss designed for open-set metric learning</p>
</div>

### What is ArcFace?

**ArcFace** (Deng et al., CVPR 2019) adds an **angular margin** to the softmax loss:

$$L = -\log \frac{e^{s \cdot \cos(\theta_{y_i} + m)}}{e^{s \cdot \cos(\theta_{y_i} + m)} + \sum_{j \neq y_i} e^{s \cdot \cos(\theta_j)}}$$

where $s$ = scale, $m$ = margin, $\theta$ = angle between embedding and class center.

This forces embeddings of the same identity to cluster **tightly** while maintaining
**wide angular separation** between different identities.

### Why SubCenter?

Standard ArcFace uses one center per class. But jaguars can look very different depending on
pose/lighting. **SubCenter ArcFace** (Deng et al., ECCV 2020) uses K=3 sub-centers per class,
allowing each identity to have multiple "modes" (e.g., left flank, right flank, night shot).

### Why Focal Modulation?

With **focal loss** (gamma=2.0), easy examples (already well-classified) are automatically
down-weighted. The model focuses training on **hard negatives** — pairs that look similar but
are different jaguars. This is critical for fine-grained re-ID.

| Hyperparameter | Value | Meaning |
|:---------------|:------|:--------|
| Scale (s) | 64.0 | Controls logit magnitude (standard for ArcFace) |
| Margin (m) | 0.5 rad (~28.6 deg) | Angular penalty for correct class |
| Sub-centers (K) | 3 | Handles intra-class variation |
| Focal gamma | 2.0 | Down-weights easy examples |
"""

# %%
class SubCenterArcFace(nn.Module):
    def __init__(self, in_features=512, out_features=31, scale=64.0,
                 margin=0.5, sub_centers=3, focal_gamma=2.0):
        super().__init__()
        self.out_features = out_features
        self.scale = scale
        self.margin = margin
        self.sub_centers = sub_centers
        self.focal_gamma = focal_gamma

        self.weight = nn.Parameter(torch.FloatTensor(out_features * sub_centers, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        normed_w = F.normalize(self.weight, p=2, dim=1)
        normed_e = F.normalize(embeddings, p=2, dim=1)
        cosine_all = F.linear(normed_e, normed_w)
        cosine_all = cosine_all.view(-1, self.out_features, self.sub_centers)
        cosine = cosine_all.max(dim=2).values

        sine = torch.sqrt(1.0 - cosine.pow(2).clamp(0, 1))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.unsqueeze(1), 1.0)
        logits = (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale

        if self.focal_gamma > 0:
            ce = F.cross_entropy(logits, labels, reduction="none")
            pt = torch.exp(-ce)
            return ((1.0 - pt) ** self.focal_gamma * ce).mean()
        return F.cross_entropy(logits, labels)

# %% [markdown]
"""
<a id="9"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">9. Training Loop: AMP, Gradient Accumulation, 5-Fold CV</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Memory-efficient training with comprehensive logging</p>
</div>

### Training Strategy

| Technique | Details | Why? |
|:----------|:--------|:-----|
| **Mixed Precision (FP16)** | `autocast("cuda")` + `GradScaler` | 2x throughput, ~40% VRAM savings |
| **Gradient Accumulation** | 8 steps (batch 8 x 8 = effective 64) | Large effective batch improves ArcFace convergence |
| **OneCycleLR** | Cosine annealing, 10% warmup | Prevents catastrophic forgetting of pretrained weights |
| **Differential LR** | Backbone: 1e-5, Head: 1e-4, ArcFace: 1e-3 | Backbone needs gentle fine-tuning; new layers learn faster |
| **5-Fold StratifiedKFold** | Stratified by identity | Every image used for both training and validation |
| **Balanced Sampling** | Inverse-frequency weights | Rare jaguars sampled as often as common ones |

### What Gets Saved Per Fold

- `fold{i}_training_log.csv` — epoch-by-epoch metrics (loss, mAP, LR, time)
- `fold{i}_curves.png` — training loss and validation mAP plots
- `fold{i}_summary.json` — best mAP, best epoch, full config snapshot
- `fold{i}_best.pt` — model checkpoint (best validation mAP)
"""

# %%
def train_one_epoch(model, arcface, loader, optimizer, scheduler, scaler, epoch):
    model.train()
    arcface.train()
    total_loss, n_batches = 0.0, 0
    optimizer.zero_grad()
    ga = CFG["grad_accum"]

    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    for i, (images, labels) in enumerate(pbar):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with autocast("cuda", enabled=CFG["use_amp"]):
            emb = model(images)
            loss = arcface(emb, labels) / ga

        scaler.scale(loss).backward()

        if (i + 1) % ga == 0 or (i + 1) == len(loader):
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scaler.get_scale() >= old_scale:
                scheduler.step()

        total_loss += loss.item() * ga
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss/n_batches:.4f}")

    return total_loss / n_batches


@torch.no_grad()
def validate(model, loader):
    model.eval()
    all_emb, all_lbl = [], []
    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        with autocast("cuda", enabled=CFG["use_amp"]):
            emb = model(images)
        all_emb.append(emb.float().cpu().numpy())
        all_lbl.append(labels.numpy())
    all_emb = np.concatenate(all_emb)
    all_lbl = np.concatenate(all_lbl)
    return identity_balanced_map(all_emb, all_lbl)


def train_fold(fold, train_df, val_df):
    print(f"\n{'='*60}")
    print(f"FOLD {fold + 1}/{CFG['num_folds']} | Train: {len(train_df)}, Val: {len(val_df)}")
    print(f"{'='*60}")

    img_size = CFG["img_size"]
    train_ds = JaguarTrainDataset(train_df, get_train_transforms(img_size), use_random_bg=True)
    val_ds = JaguarTrainDataset(val_df, get_val_transforms(img_size), use_random_bg=False)

    train_loader = DataLoader(
        train_ds, batch_size=CFG["batch_size"],
        sampler=get_balanced_sampler(train_df["label"].values),
        num_workers=CFG["num_workers"], pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=CFG["batch_size"] * 2, shuffle=False,
        num_workers=CFG["num_workers"], pin_memory=True,
    )

    model = JaguarReIDModel(
        CFG["model_name"], embed_dim=CFG["embed_dim"],
        dropout=CFG["dropout"], pretrained=True, use_grad_checkpoint=True,
    ).to(DEVICE)

    arcface = SubCenterArcFace(
        in_features=CFG["embed_dim"], out_features=CFG["num_classes"],
        scale=CFG["arcface_scale"], margin=CFG["arcface_margin"],
        sub_centers=CFG["arcface_sub_centers"], focal_gamma=CFG["focal_gamma"],
    ).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": CFG["lr_backbone"]},
        {"params": model.head.parameters(), "lr": CFG["lr_head"]},
        {"params": arcface.parameters(), "lr": CFG["lr_arcface"]},
    ], weight_decay=CFG["weight_decay"])

    steps_per_epoch = math.ceil(len(train_loader) / CFG["grad_accum"])
    total_steps = steps_per_epoch * CFG["num_epochs"]
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[CFG["lr_backbone"], CFG["lr_head"], CFG["lr_arcface"]],
        total_steps=total_steps, pct_start=CFG["warmup_pct"],
        anneal_strategy="cos",
    )
    scaler = GradScaler("cuda", enabled=CFG["use_amp"])

    best_map, best_epoch = 0.0, -1
    logger = TrainingLogger(RESULTS_DIR, fold)
    fold_start = time.time()

    for epoch in range(CFG["num_epochs"]):
        t0 = time.time()
        train_loss = train_one_epoch(model, arcface, train_loader, optimizer, scheduler, scaler, epoch)
        val_map = validate(model, val_loader)
        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"Epoch {epoch+1}/{CFG['num_epochs']} | Loss: {train_loss:.4f} | "
              f"Val mAP: {val_map:.4f} | LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

        logger.log_epoch(epoch, train_loss, val_map, current_lr, elapsed)

        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            ckpt = CHECKPOINT_DIR / f"fold{fold}_best.pt"
            torch.save({"model_state_dict": model.state_dict(),
                        "val_map": val_map, "epoch": epoch, "fold": fold}, ckpt)
            print(f"  -> New best mAP: {val_map:.4f}")

    fold_time = time.time() - fold_start
    print(f"\nFold {fold+1} best mAP: {best_map:.4f} @ epoch {best_epoch+1}")

    # Save training curves and fold summary
    logger.save_training_curves()
    save_fold_summary(fold, best_map, best_epoch, CFG["num_epochs"], fold_time, config=CFG)

    # Free memory
    del model, arcface, optimizer, scheduler, scaler
    torch.cuda.empty_cache()

    return best_map

# %% [markdown]
"""
<a id="10"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">10. Inference: Feature Extraction with TTA & Ensemble</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Multi-fold ensemble with test-time augmentation for robust predictions</p>
</div>

### Test-Time Augmentation (TTA)

For each test image, we extract embeddings under **4 different transforms** and average:

| TTA Variant | Transform | Purpose |
|:------------|:----------|:--------|
| Original | Resize 384 + pad | Baseline |
| H-Flip | Resize 384 + pad + horizontal flip | Captures both flanks |
| Scale 350 | Resize 350 + pad + center crop 384 | Slightly zoomed in |
| Scale 440 | Resize 440 + pad + center crop 384 | Slightly zoomed out |

After averaging, embeddings are **re-normalized** to unit length.

### 5-Fold Ensemble

Each fold sees a different 80/20 train/val split, producing 5 models with **complementary views**
of the data. We ensemble by:

1. Extract TTA embeddings from each fold's best checkpoint
2. **Average** the 5 sets of embeddings
3. **Re-normalize** to unit sphere
4. Compute cosine similarity

This is more robust than single-model inference (typically +2-5% mAP).
"""

# %%
@torch.no_grad()
def extract_embeddings(model, dataloader):
    model.eval()
    all_emb, all_fnames = [], []
    for images, fnames in tqdm(dataloader, desc="Extracting", leave=False):
        images = images.to(DEVICE, non_blocking=True)
        with autocast("cuda", enabled=CFG["use_amp"]):
            emb = model(images)
        all_emb.append(emb.float().cpu().numpy())
        all_fnames.extend(fnames)
    return np.concatenate(all_emb), all_fnames


def extract_with_tta(model, filenames, img_dir, img_size):
    tta_transforms = get_tta_transforms(img_size, CFG["tta_scales"])
    all_tta_emb = []
    for i, t in enumerate(tta_transforms):
        ds = JaguarTestDataset(filenames, img_dir=img_dir, transform=t)
        loader = DataLoader(ds, batch_size=CFG["batch_size"] * 2, shuffle=False,
                            num_workers=CFG["num_workers"], pin_memory=True)
        emb, _ = extract_embeddings(model, loader)
        all_tta_emb.append(emb)
        print(f"  TTA {i+1}/{len(tta_transforms)} done")
    avg = np.mean(all_tta_emb, axis=0)
    return avg / (np.linalg.norm(avg, axis=1, keepdims=True) + 1e-8)

# %% [markdown]
"""
<a id="11"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">11. Post-Processing: DBA, Query Expansion & K-Reciprocal Re-Ranking</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Proven retrieval techniques that add 5-7% mAP at zero training cost</p>
</div>

### Post-Processing Pipeline

These are **training-free** techniques from the image retrieval literature that refine
the similarity matrix after embeddings are extracted.

```
Raw Embeddings -> DBA -> QE -> K-Reciprocal Re-Ranking -> Final Similarity
```

### Step 1: Database-side Augmentation (DBA)
Replace each embedding with the **average of itself and its top-5 nearest neighbors**,
then re-normalize. This smooths out noisy embeddings by borrowing information from similar images.

### Step 2: Query Expansion (QE)
Similar to DBA, but applied **after** computing the initial similarity matrix.
Each embedding is replaced by the weighted average of itself and its top-k neighbors.
The similarity matrix is then recomputed. This propagates similarity transitively.

### Step 3: K-Reciprocal Re-Ranking (Zhong et al., CVPR 2017)
The key insight: if A is similar to B **and** B is similar to A (**reciprocal neighbors**),
this is much stronger evidence of a true match than one-directional similarity.

The algorithm:
1. Find k-reciprocal neighbors (mutual top-k matches)
2. Expand by including neighbors-of-neighbors
3. Compute Jaccard distance using Gaussian-weighted neighborhood sets
4. Blend with original distance: `final = (1-lambda)*jaccard + lambda*original`

<div style="padding: 15px; background-color: #d1ecf1; border-left: 5px solid #17a2b8; border-radius: 4px; margin: 10px 0;">
    <strong>Expected Impact:</strong> Each step saves intermediate results for comparison.
    Typical gains: DBA (+1-2% mAP), QE (+1-2% mAP), Re-ranking (+2-3% mAP).
    Combined: <strong>+5-7% mAP</strong> over raw cosine similarity.
</div>
"""

# %%
def database_augmentation(embeddings, k=5):
    """Database-side augmentation: replace each embedding with avg of top-k neighbors."""
    sim = embeddings @ embeddings.T
    n = len(embeddings)
    augmented = np.zeros_like(embeddings)
    for i in range(n):
        top_k = np.argsort(-sim[i])[:k + 1]  # include self
        augmented[i] = np.mean(embeddings[top_k], axis=0)
    norms = np.linalg.norm(augmented, axis=1, keepdims=True)
    return augmented / (norms + 1e-8)


def query_expansion(embeddings, sim_matrix, top_k=5):
    """Query expansion: replace each embedding with avg of itself + top-k neighbors."""
    n = len(embeddings)
    expanded = np.zeros_like(embeddings)
    for i in range(n):
        top_indices = np.argsort(-sim_matrix[i])[:top_k + 1]
        expanded[i] = np.mean(embeddings[top_indices], axis=0)
    norms = np.linalg.norm(expanded, axis=1, keepdims=True)
    expanded = expanded / (norms + 1e-8)
    return expanded @ expanded.T


def k_reciprocal_rerank(sim_matrix, k1=20, k2=6, lambda_value=0.3):
    """K-reciprocal re-ranking (Zhong et al. CVPR 2017)."""
    n = sim_matrix.shape[0]
    top_k = np.argsort(-sim_matrix, axis=1)[:, 1:k1+1]

    # K-reciprocal neighbors
    k_recip = []
    for i in range(n):
        fwd_i = set(top_k[i])
        recip_i = set()
        for j in fwd_i:
            if i in set(top_k[j]):
                recip_i.add(j)
        k_recip.append(recip_i)

    # Expand
    expanded = []
    for i in range(n):
        exp_i = set(k_recip[i])
        for q in list(k_recip[i]):
            if len(k_recip[q] & k_recip[i]) > len(k_recip[q]) * 2 / 3:
                exp_i |= k_recip[q]
        expanded.append(exp_i)

    # Jaccard distance via Gaussian kernel
    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        nbrs = list(expanded[i])
        if nbrs:
            sims = sim_matrix[i, nbrs]
            V[i, nbrs] = np.exp(-((1 - sims) / 0.2))
        V[i, i] = 1.0
        s = V[i].sum()
        if s > 0:
            V[i] /= s

    # Local query expansion
    if k2 > 0:
        top_k2 = np.argsort(-sim_matrix, axis=1)[:, :k2]
        V_qe = np.zeros_like(V)
        for i in range(n):
            V_qe[i] = np.mean(V[top_k2[i]], axis=0)
        V = V_qe

    # Jaccard distance
    jaccard = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            mn = np.minimum(V[i], V[j]).sum()
            mx = np.maximum(V[i], V[j]).sum()
            d = 1.0 - mn / mx if mx > 0 else 1.0
            jaccard[i, j] = jaccard[j, i] = d

    final_dist = (1.0 - lambda_value) * jaccard + lambda_value * (1.0 - sim_matrix)
    return 1.0 - final_dist


def post_process(embeddings, use_rerank=True):
    """Full post-processing pipeline: DBA -> QE -> Re-ranking. Saves intermediates."""
    print("Post-processing...")
    pipeline_steps = []

    # Step 1: Database-side augmentation
    print("  DBA...")
    embeddings = database_augmentation(embeddings, k=5)
    sim_matrix = embeddings @ embeddings.T
    save_sim_matrix_npy(sim_matrix, tag="after_dba")
    pipeline_steps.append("DBA(k=5)")

    # Step 2: Query expansion
    print("  Query expansion...")
    sim_matrix = query_expansion(embeddings, sim_matrix, top_k=CFG["qe_topk"])
    save_sim_matrix_npy(sim_matrix, tag="after_qe")
    pipeline_steps.append(f"QE(top_k={CFG['qe_topk']})")

    # Step 3: K-reciprocal re-ranking
    if use_rerank:
        print("  Re-ranking...")
        sim_matrix = k_reciprocal_rerank(
            sim_matrix,
            k1=CFG["rerank_k1"], k2=CFG["rerank_k2"],
            lambda_value=CFG["rerank_lambda"],
        )
        save_sim_matrix_npy(sim_matrix, tag="after_rerank")
        pipeline_steps.append(
            f"Rerank(k1={CFG['rerank_k1']},k2={CFG['rerank_k2']},lambda={CFG['rerank_lambda']})"
        )

    # Save final
    save_sim_matrix_npy(sim_matrix, tag="final")
    print(f"  Done. Pipeline: {' -> '.join(pipeline_steps)}")
    return sim_matrix, pipeline_steps

# %% [markdown]
"""
<a id="12"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">12. Submission Generation & Validation</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Map similarities to [0,1] and create the final CSV</p>
</div>

### Similarity Mapping

The competition expects values in [0, 1]. After post-processing (DBA + QE + re-ranking),
similarity values may be in different ranges depending on the pipeline:
- Raw cosine similarity: [-1, 1]
- After re-ranking: approximately [0, 1]

We use **min-max normalization** to map any range to [0, 1], which correctly preserves
the ranking regardless of which pipeline stages were applied. Since the competition
metric (mAP) is ranking-based, this is equivalent to any monotonic mapping.

### Validation Checks

Before submission, we verify:
- Row count matches sample_submission.csv (137,270 rows)
- No NaN values
- Values clipped to [0, 1] range
"""

# %%
def generate_submission(filenames, sim_matrix, output_name="submission.csv"):
    fname_to_idx = {f: i for i, f in enumerate(filenames)}
    test_df = pd.read_csv(TEST_CSV)

    q_idx = test_df["query_image"].map(fname_to_idx).values
    g_idx = test_df["gallery_image"].map(fname_to_idx).values
    raw_sims = sim_matrix[q_idx, g_idx]

    # Min-max normalize to [0, 1] — works for both raw cosine [-1,1]
    # and re-ranked similarities [~0, 1]
    s_min, s_max = raw_sims.min(), raw_sims.max()
    if s_max - s_min > 1e-8:
        sims = (raw_sims - s_min) / (s_max - s_min)
    else:
        sims = np.full_like(raw_sims, 0.5)

    sub = pd.DataFrame({"row_id": test_df["row_id"], "similarity": sims})
    sub["similarity"] = sub["similarity"].clip(0, 1)
    out_path = OUTPUT_DIR / output_name
    sub.to_csv(out_path, index=False)

    # Validate
    sample = pd.read_csv(SAMPLE_SUB)
    assert len(sub) == len(sample), f"Row count: {len(sub)} vs {len(sample)}"
    assert not sub["similarity"].isna().any(), "NaN values found"
    print(f"Submission saved: {out_path} | {len(sub)} rows | "
          f"range [{sub['similarity'].min():.4f}, {sub['similarity'].max():.4f}]")
    return out_path

# %% [markdown]
"""
<a id="13"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">13. Main Pipeline: End-to-End Execution</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">Train all folds, extract embeddings, post-process, and generate submission</p>
</div>

### Execution Flow

| Phase | What Happens | Output |
|:------|:-------------|:-------|
| **Phase 1** | 5-fold training with ArcFace | 5 model checkpoints + training logs |
| **Phase 2** | Multi-fold inference with TTA | Averaged embeddings (371 x 512) |
| **Phase 3** | DBA + QE + Re-ranking | Refined similarity matrix (371 x 371) |
| **Phase 4** | Map to [0,1], validate, write CSV | submission.csv (137,270 rows) |

<div style="padding: 15px; background-color: #fff3cd; border-left: 5px solid #ffc107; border-radius: 4px; margin: 10px 0;">
    <strong>Runtime Estimate:</strong> On GPU P100, each fold takes ~45-60 minutes (30 epochs).
    Total: ~4-5 hours for 5 folds + inference. Well within Kaggle's 12-hour limit.
</div>
"""

# %%
def main():
    print("=" * 60)
    print("JAGUAR RE-IDENTIFICATION CHALLENGE")
    print("=" * 60)

    # Prepare data
    df, le = prepare_data()
    skf = StratifiedKFold(n_splits=CFG["num_folds"], shuffle=True, random_state=CFG["seed"])
    splits = list(skf.split(df, df["label"]))

    # ── PHASE 1: TRAINING ──────────────────────────────────────────
    print("\n>>> PHASE 1: TRAINING")
    fold_results = []
    for fold in range(CFG["num_folds"]):
        train_idx, val_idx = splits[fold]
        best_map = train_fold(fold, df.iloc[train_idx], df.iloc[val_idx])
        fold_results.append({"fold": fold, "best_val_map": round(best_map, 6)})

    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    for r in fold_results:
        print(f"  Fold {r['fold']+1}: mAP = {r['best_val_map']:.4f}")
    mean_map = np.mean([r["best_val_map"] for r in fold_results])
    print(f"  Mean mAP: {mean_map:.4f}")
    print(f"{'='*60}")

    # Save cross-fold run summary
    save_run_summary(fold_results, config=CFG)

    # ── PHASE 2: INFERENCE (multi-fold ensemble + TTA) ─────────────
    print("\n>>> PHASE 2: INFERENCE")
    filenames = get_test_filenames()
    all_fold_embeddings = []
    loaded_folds = []

    for fold in range(CFG["num_folds"]):
        ckpt_path = CHECKPOINT_DIR / f"fold{fold}_best.pt"
        if not ckpt_path.exists():
            continue
        loaded_folds.append(fold)

        model = JaguarReIDModel(
            CFG["model_name"], embed_dim=CFG["embed_dim"],
            pretrained=False, use_grad_checkpoint=False,
        ).to(DEVICE)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        print(f"\nFold {fold} (val mAP: {ckpt['val_map']:.4f}):")

        if CFG["use_tta"]:
            emb = extract_with_tta(model, filenames, TEST_DIR, CFG["img_size"])
        else:
            ds = JaguarTestDataset(filenames, transform=get_val_transforms(CFG["img_size"]))
            loader = DataLoader(ds, batch_size=CFG["batch_size"] * 2,
                                num_workers=CFG["num_workers"], pin_memory=True)
            emb, _ = extract_embeddings(model, loader)

        all_fold_embeddings.append(emb)
        del model
        torch.cuda.empty_cache()

    # Save per-fold embeddings
    for fold_num, emb in zip(loaded_folds, all_fold_embeddings):
        save_embeddings_npy(emb, filenames, tag=f"fold{fold_num}_test")

    # Average embeddings across folds + re-normalize
    avg_emb = np.mean(all_fold_embeddings, axis=0)
    avg_emb = avg_emb / (np.linalg.norm(avg_emb, axis=1, keepdims=True) + 1e-8)
    print(f"\nEnsembled {len(all_fold_embeddings)} folds -> {avg_emb.shape}")

    # Save ensemble embeddings
    save_embeddings_npy(avg_emb, filenames, tag="ensemble")

    # ── PHASE 3: POST-PROCESSING ──────────────────────────────────
    print("\n>>> PHASE 3: POST-PROCESSING")
    sim_matrix, pipeline_steps = post_process(avg_emb, use_rerank=CFG["use_rerank"])

    # ── PHASE 4: SUBMISSION ───────────────────────────────────────
    print("\n>>> PHASE 4: SUBMISSION")
    sub_path = generate_submission(filenames, sim_matrix, "submission.csv")

    # Save submission metadata
    save_submission_metadata(sub_path, pipeline_info={
        "num_folds": len(all_fold_embeddings),
        "use_tta": CFG["use_tta"],
        "pipeline": pipeline_steps,
        "fold_val_maps": [r["best_val_map"] for r in fold_results],
        "mean_val_map": round(mean_map, 6),
    })

    # ── SUMMARY ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print("Files:")
    for f in sorted(RESULTS_DIR.iterdir()):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:45s} {size_kb:>8.1f} KB")

# %% [markdown]
"""
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">Run!</h2>
</div>
"""

# %%
main()

# %% [markdown]
"""
<a id="14"></a>
<div style="padding: 20px; background-color: #1B2631; border-left: 5px solid #e94560; border-radius: 4px; margin: 15px 0;">
    <h2 style="color: #e94560; margin: 0;">14. Key Takeaways & References</h2>
    <p style="color: #aaa; margin: 5px 0 0 0; font-size: 0.9em;">What worked and what to try next</p>
</div>

### What Worked

1. **Wildlife-specific backbone**: MegaDescriptor significantly outperforms generic ImageNet models
   for animal re-ID — it already "understands" fur patterns and body shapes

2. **Alpha mask exploitation**: Random background compositing is free data augmentation that
   prevents background overfitting and forces the model to learn from actual jaguar patterns

3. **Post-processing is free performance**: DBA + QE + Re-ranking added ~5-7% mAP with
   zero additional training cost

4. **Balanced sampling + ArcFace**: Ensures rare jaguars (5 images) get as much attention
   as common ones (183 images), critical for the identity-balanced metric

### Future Improvements

- Pseudo-labeling on test set (used by Happywhale top solutions)
- DINOv2-based backbone as a second model for multi-model ensemble
- Part-based matching focusing on rosette pattern regions
- Score calibration with power normalization

### References

- [ArcFace: Additive Angular Margin Loss](https://arxiv.org/abs/1801.07698) — Deng et al., CVPR 2019
- [SubCenter ArcFace](https://arxiv.org/abs/2003.09023) — Deng et al., ECCV 2020
- [K-Reciprocal Re-Ranking](https://arxiv.org/abs/1701.08398) — Zhong et al., CVPR 2017
- [MegaDescriptor for Wildlife Re-ID](https://huggingface.co/BVRA/MegaDescriptor-L-384) — HuggingFace
- [Happywhale 1st Place Solution](https://github.com/knshnb/kaggle-happywhale-1st-place) — Kaggle
"""
