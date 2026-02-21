"""Hyperparameters, paths, and constants for Jaguar Re-ID."""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
ROOT = Path("D:/Jaguar Re-Identification Challenge")
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train" / "train"
TEST_DIR = DATA_DIR / "test" / "test"
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
SAMPLE_SUB = DATA_DIR / "sample_submission.csv"
CHECKPOINT_DIR = ROOT / "checkpoints"
SUBMISSION_DIR = ROOT / "submissions"
RESULTS_DIR = ROOT / "results"

# ── Model ──────────────────────────────────────────────────────────────
MODEL_NAME = "hf-hub:BVRA/MegaDescriptor-L-384"
FALLBACK_MODEL = "hf-hub:BVRA/MegaDescriptor-S-224"
IMG_SIZE = 384
FALLBACK_IMG_SIZE = 224
EMBED_DIM = 512
BACKBONE_DIM = 1536  # Swin-Large output dim
FALLBACK_BACKBONE_DIM = 768  # Swin-Small output dim
DROPOUT = 0.3

# ── Training ───────────────────────────────────────────────────────────
NUM_CLASSES = 31
BATCH_SIZE = 2
GRAD_ACCUM = 8  # effective batch = 16
NUM_EPOCHS = 30
NUM_FOLDS = 5
NUM_WORKERS = 2
SEED = 42

# ── ArcFace ────────────────────────────────────────────────────────────
ARCFACE_SCALE = 64.0
ARCFACE_MARGIN = 0.5  # ~28.6 degrees
ARCFACE_SUB_CENTERS = 3
FOCAL_GAMMA = 2.0

# ── Optimizer ──────────────────────────────────────────────────────────
LR_BACKBONE = 1e-5
LR_HEAD = 1e-4
LR_ARCFACE = 1e-3
WEIGHT_DECAY = 0.01
WARMUP_PCT = 0.1

# ── Inference ──────────────────────────────────────────────────────────
TTA_SCALES = [350, 440]
USE_TTA = True
USE_RERANK = True
RERANK_K1 = 20
RERANK_K2 = 6
RERANK_LAMBDA = 0.3

# ── Mixed precision ───────────────────────────────────────────────────
USE_AMP = True

# ── Device ─────────────────────────────────────────────────────────────
import torch
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
