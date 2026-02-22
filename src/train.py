"""Training loop with AMP, gradient accumulation, and 5-fold CV."""

import sys
import math
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from pathlib import Path

from src.config import (
    BATCH_SIZE, GRAD_ACCUM, NUM_EPOCHS, NUM_FOLDS, NUM_WORKERS,
    LR_BACKBONE, LR_HEAD, LR_ARCFACE, WEIGHT_DECAY, WARMUP_PCT,
    ARCFACE_SCALE, ARCFACE_MARGIN, ARCFACE_SUB_CENTERS, FOCAL_GAMMA,
    EMBED_DIM, NUM_CLASSES, DEVICE, USE_AMP, CHECKPOINT_DIR, IMG_SIZE,
    SEED, MODEL_NAME,
)
from src.dataset import JaguarTrainDataset, prepare_train_df, get_fold_splits
from src.transforms import get_train_transforms, get_val_transforms
from src.sampler import get_balanced_sampler
from src.model import JaguarReIDModel
from src.losses import SubCenterArcFace
from src.utils import (
    set_seed, identity_balanced_map, save_checkpoint,
    TrainingLogger, save_fold_summary, save_run_summary,
)


def train_one_epoch(model, arcface, loader, optimizer, scheduler, scaler, epoch, grad_accum):
    model.train()
    arcface.train()
    total_loss = 0.0
    num_batches = 0
    optimizer.zero_grad()

    pbar = tqdm(loader, desc=f"Epoch {epoch+1} [Train]", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        with autocast("cuda", enabled=USE_AMP):
            embeddings = model(images)
            loss = arcface(embeddings, labels)
            loss = loss / grad_accum

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum == 0 or (batch_idx + 1) == len(loader):
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scaler.get_scale() >= old_scale:
                scheduler.step()

        total_loss += loss.item() * grad_accum
        num_batches += 1
        pbar.set_postfix(loss=f"{total_loss/num_batches:.4f}")

    return total_loss / num_batches


@torch.no_grad()
def validate(model, loader):
    model.eval()
    all_embeddings = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Validating", leave=False):
        images = images.to(DEVICE, non_blocking=True)

        with autocast("cuda", enabled=USE_AMP):
            embeddings = model(images)

        all_embeddings.append(embeddings.float().cpu().numpy())
        all_labels.append(labels.numpy())

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Compute identity-balanced mAP
    mAP = identity_balanced_map(all_embeddings, all_labels)
    return mAP


def train_fold(fold, train_df, val_df, use_fallback=False):
    """Train a single fold."""
    from src.config import RESULTS_DIR

    print(f"\n{'='*60}")
    print(f"FOLD {fold + 1}/{NUM_FOLDS}")
    print(f"{'='*60}")
    print(f"Train: {len(train_df)}, Val: {len(val_df)}")

    # Determine model and image size
    img_size = IMG_SIZE
    model_name = MODEL_NAME
    if use_fallback:
        from src.config import FALLBACK_MODEL, FALLBACK_IMG_SIZE
        model_name = FALLBACK_MODEL
        img_size = FALLBACK_IMG_SIZE
        print(f"Using fallback model: {model_name} @ {img_size}px")

    # Datasets & loaders
    train_ds = JaguarTrainDataset(train_df, transform=get_train_transforms(img_size))
    val_ds = JaguarTrainDataset(val_df, transform=get_val_transforms(img_size))

    train_sampler = get_balanced_sampler(train_df["label"].values)
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, sampler=train_sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    # Model
    model = JaguarReIDModel(
        model_name=model_name, embed_dim=EMBED_DIM,
        pretrained=True, use_grad_checkpoint=True,
    ).to(DEVICE)

    # ArcFace loss
    arcface = SubCenterArcFace(
        in_features=EMBED_DIM, out_features=NUM_CLASSES,
        scale=ARCFACE_SCALE, margin=ARCFACE_MARGIN,
        sub_centers=ARCFACE_SUB_CENTERS, focal_gamma=FOCAL_GAMMA,
    ).to(DEVICE)

    # Optimizer with differential LR
    param_groups = [
        {"params": model.backbone.parameters(), "lr": LR_BACKBONE},
        {"params": model.head.parameters(), "lr": LR_HEAD},
        {"params": arcface.parameters(), "lr": LR_ARCFACE},
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    # Scheduler
    steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM)
    total_steps = steps_per_epoch * NUM_EPOCHS
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[LR_BACKBONE, LR_HEAD, LR_ARCFACE],
        total_steps=total_steps, pct_start=WARMUP_PCT,
        anneal_strategy="cos",
    )

    scaler = GradScaler("cuda", enabled=USE_AMP)

    # Result logger
    logger = TrainingLogger(RESULTS_DIR, fold)

    best_map = 0.0
    best_epoch = -1
    fold_start = time.time()

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()

        # Train
        train_loss = train_one_epoch(
            model, arcface, train_loader, optimizer, scheduler, scaler, epoch, GRAD_ACCUM,
        )

        # Validate
        val_map = validate(model, val_loader)

        elapsed = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch+1}/{NUM_EPOCHS} | "
            f"Loss: {train_loss:.4f} | Val mAP: {val_map:.4f} | "
            f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s"
        )

        # Log to CSV
        logger.log_epoch(epoch, train_loss, val_map, current_lr, elapsed)

        # Save best
        if val_map > best_map:
            best_map = val_map
            best_epoch = epoch
            ckpt_path = CHECKPOINT_DIR / f"fold{fold}_best.pt"
            save_checkpoint(
                model, optimizer, scheduler, epoch, fold, val_map, ckpt_path,
            )
            print(f"  -> New best mAP: {val_map:.4f} (saved to {ckpt_path})")

    fold_time = time.time() - fold_start
    print(f"\nFold {fold + 1} done. Best mAP: {best_map:.4f} at epoch {best_epoch + 1}")

    # Save training curves and fold summary
    logger.save_training_curves()
    save_fold_summary(
        RESULTS_DIR, fold, best_map, best_epoch, NUM_EPOCHS, fold_time,
        config_dict={
            "model_name": model_name, "img_size": img_size,
            "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
            "lr_backbone": LR_BACKBONE, "lr_head": LR_HEAD,
            "lr_arcface": LR_ARCFACE, "arcface_margin": ARCFACE_MARGIN,
            "arcface_scale": ARCFACE_SCALE, "sub_centers": ARCFACE_SUB_CENTERS,
            "focal_gamma": FOCAL_GAMMA, "embed_dim": EMBED_DIM,
        },
    )

    return best_map


def main():
    from src.config import RESULTS_DIR

    parser = argparse.ArgumentParser(description="Train Jaguar Re-ID model")
    parser.add_argument("--folds", type=str, default="all",
                        help="Comma-separated fold indices or 'all'")
    parser.add_argument("--fallback", action="store_true",
                        help="Use smaller MegaDescriptor-S-224 model")
    args = parser.parse_args()

    set_seed(SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare data
    df, label_encoder = prepare_train_df()
    splits = get_fold_splits(df)

    # Determine which folds to train
    if args.folds == "all":
        fold_indices = list(range(NUM_FOLDS))
    else:
        fold_indices = [int(f) for f in args.folds.split(",")]

    fold_results = []
    for fold in fold_indices:
        train_idx, val_idx = splits[fold]
        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]

        try:
            best_map = train_fold(fold, train_df, val_df, use_fallback=args.fallback)
        except torch.cuda.OutOfMemoryError:
            print("\n OOM detected! Retrying with fallback model...")
            torch.cuda.empty_cache()
            best_map = train_fold(fold, train_df, val_df, use_fallback=True)

        fold_results.append({"fold": fold, "best_val_map": round(best_map, 6)})

    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*60}")
    for r in fold_results:
        print(f"  Fold {r['fold']+1}: mAP = {r['best_val_map']:.4f}")
    print(f"  Mean mAP: {np.mean([r['best_val_map'] for r in fold_results]):.4f}")

    # Save cross-fold summary
    save_run_summary(RESULTS_DIR, fold_results, config_dict={
        "model_name": MODEL_NAME, "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM,
        "num_epochs": NUM_EPOCHS, "seed": SEED,
    })


if __name__ == "__main__":
    main()
