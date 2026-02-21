# Jaguar Re-Identification Challenge

Solution for the [Kaggle Jaggle Jaguar Re-ID Competition](https://www.kaggle.com/competitions/jaguar-re-id) — predicting pairwise similarity between jaguar camera trap images using deep metric learning.

## Problem

Given 371 test jaguar images, predict similarity scores for all 137,270 pairs. The metric is **identity-balanced mAP** (macro-averaged across 31 jaguar identities).

## Approach

| Component | Choice |
|:----------|:-------|
| **Backbone** | MegaDescriptor-L-384 (Swin-Large, pre-trained on wildlife re-ID) |
| **Embedding** | 512-dim, L2-normalized (BN → Dropout → Linear → BN) |
| **Loss** | SubCenterArcFace (s=64, m=0.5, K=3) + Focal (gamma=2.0) |
| **Training** | 5-fold StratifiedKFold, AdamW with differential LR, OneCycleLR |
| **Augmentation** | Random background compositing (using alpha masks), affine, color jitter, coarse dropout |
| **Inference** | 5-fold ensemble + 4x TTA (original, h-flip, 2 multi-scale) |
| **Post-processing** | Database Augmentation → Query Expansion → K-Reciprocal Re-Ranking |

### Pipeline

```
RGBA Images → Random BG Compositing → MegaDescriptor-L-384 → 512-dim Embedding → ArcFace Loss
                                                                        ↓
Test Images → 5-Fold Ensemble + TTA → DBA → QE → Re-Ranking → submission.csv
```

## Project Structure

```
├── src/
│   ├── config.py          # Hyperparameters, paths, constants
│   ├── dataset.py         # RGBA→RGB conversion, train/test datasets
│   ├── transforms.py      # Augmentation pipelines (train/val/TTA)
│   ├── model.py           # MegaDescriptor backbone + embedding head
│   ├── losses.py          # SubCenterArcFace with focal modulation
│   ├── sampler.py         # Inverse-frequency class-balanced sampler
│   ├── train.py           # Training loop (AMP, grad accumulation, CV)
│   ├── inference.py       # Feature extraction + TTA
│   ├── submission.py      # CSV generation + validation
│   ├── rerank.py          # K-reciprocal re-ranking
│   ├── ensemble.py        # Multi-fold & multi-model ensemble
│   ├── utils.py           # Metrics, seed, result logging
│   └── eda.py             # Exploratory data analysis
├── kaggle_notebook.py     # Single-file Kaggle notebook (Jupyter percent format)
├── requirements.txt       # Pinned dependencies
└── README.md
```

## Data

- **Train**: 1,895 RGBA PNGs, 31 jaguar identities (13–183 images each)
- **Test**: 371 RGBA PNGs
- Images have alpha channels (backgrounds removed via SAM3 segmentation)

Download from the [competition page](https://www.kaggle.com/competitions/jaguar-re-id/data) and place in `data/`.

```
data/
├── train/train/    # Training images
├── test/test/      # Test images
├── train.csv       # filename, ground_truth
├── test.csv        # row_id, query_image, gallery_image
└── sample_submission.csv
```

## Setup (Local)

```bash
# Install PyTorch with CUDA 12.4
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Local (modular)

```bash
# Run EDA
python -m src.eda

# Train (single fold)
python -m src.train --folds 0

# Train (all 5 folds)
python -m src.train --folds 0,1,2,3,4

# If OOM on small GPU, use fallback model
python -m src.train --folds 0 --fallback
```

### Kaggle (single notebook)

1. Create a new Kaggle notebook
2. Settings: **GPU P100**, **Internet ON**
3. Add the competition dataset (`jaguar-re-id`)
4. Add HuggingFace token as a Kaggle Secret (`Hugging Face`)
5. Copy each section from `kaggle_notebook.py` into cells (markdown + code)
6. Click **Save & Run All**

## Results Saved

Every run saves comprehensive results to `results/`:

| File | Content |
|:-----|:--------|
| `fold{i}_training_log.csv` | Per-epoch loss, mAP, LR, time |
| `fold{i}_curves.png` | Training loss + validation mAP plots |
| `fold{i}_summary.json` | Best mAP, best epoch, config |
| `run_summary.json` | Cross-fold stats (mean/std/min/max mAP) |
| `*_embeddings.npy` | Saved embeddings for offline analysis |
| `*_sim_matrix.npy` | Similarity matrices at each post-processing stage |
| `submission_metadata.json` | Submission stats and pipeline info |

## Key Dependencies

- PyTorch 2.6.0 (CUDA 12.4)
- timm 1.0.24
- albumentations 2.0.8
- pytorch-metric-learning
- faiss-cpu, scikit-learn, scipy

## References

- [ArcFace](https://arxiv.org/abs/1801.07698) — Deng et al., CVPR 2019
- [SubCenter ArcFace](https://arxiv.org/abs/2003.09023) — Deng et al., ECCV 2020
- [K-Reciprocal Re-Ranking](https://arxiv.org/abs/1701.08398) — Zhong et al., CVPR 2017
- [MegaDescriptor-L-384](https://huggingface.co/BVRA/MegaDescriptor-L-384) — HuggingFace
- [Happywhale 1st Place](https://github.com/knshnb/kaggle-happywhale-1st-place) — Kaggle

## License

This project is for the Kaggle competition only. The MegaDescriptor model is subject to its own license on HuggingFace.
