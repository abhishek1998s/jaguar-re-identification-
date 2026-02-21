"""Exploratory data analysis for Jaguar Re-ID dataset."""

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from tqdm import tqdm

from src.config import TRAIN_CSV, TRAIN_DIR, TEST_DIR


def image_size_distribution():
    """Plot width/height distribution of training images."""
    df = pd.read_csv(TRAIN_CSV)
    widths, heights = [], []

    for fname in tqdm(df["filename"], desc="Reading image sizes"):
        img = cv2.imread(str(TRAIN_DIR / fname), cv2.IMREAD_UNCHANGED)
        if img is not None:
            heights.append(img.shape[0])
            widths.append(img.shape[1])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(widths, bins=50, edgecolor="black", alpha=0.7)
    axes[0].set_title("Width Distribution")
    axes[0].set_xlabel("Width (px)")
    axes[0].set_ylabel("Count")

    axes[1].hist(heights, bins=50, edgecolor="black", alpha=0.7)
    axes[1].set_title("Height Distribution")
    axes[1].set_xlabel("Height (px)")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    plt.savefig("eda_size_distribution.png", dpi=150)
    plt.show()

    print(f"Width: min={min(widths)}, max={max(widths)}, mean={np.mean(widths):.0f}")
    print(f"Height: min={min(heights)}, max={max(heights)}, mean={np.mean(heights):.0f}")


def class_distribution():
    """Plot class distribution bar chart."""
    df = pd.read_csv(TRAIN_CSV)
    class_counts = df["ground_truth"].value_counts().sort_values()

    plt.figure(figsize=(12, 6))
    plt.barh(class_counts.index, class_counts.values, color="steelblue", edgecolor="black")
    plt.xlabel("Number of Images")
    plt.title(f"Jaguar Identity Distribution ({len(class_counts)} identities, {len(df)} images)")
    plt.tight_layout()
    plt.savefig("eda_class_distribution.png", dpi=150)
    plt.show()

    print(f"Min images: {class_counts.min()} ({class_counts.idxmin()})")
    print(f"Max images: {class_counts.max()} ({class_counts.idxmax()})")
    print(f"Mean: {class_counts.mean():.1f}, Median: {class_counts.median():.1f}")


def alpha_mask_quality():
    """Inspect alpha mask quality of sample images."""
    df = pd.read_csv(TRAIN_CSV)
    sample = df.sample(min(20, len(df)), random_state=42)

    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    axes = axes.flatten()

    for i, (_, row) in enumerate(sample.iterrows()):
        img = cv2.imread(str(TRAIN_DIR / row["filename"]), cv2.IMREAD_UNCHANGED)
        if img is not None and img.shape[2] == 4:
            alpha = img[:, :, 3]
            axes[i].imshow(alpha, cmap="gray")
            axes[i].set_title(f"{row['ground_truth']}\n{row['filename']}", fontsize=8)
        axes[i].axis("off")

    plt.suptitle("Alpha Mask Quality Inspection", fontsize=14)
    plt.tight_layout()
    plt.savefig("eda_alpha_masks.png", dpi=150)
    plt.show()


def sample_per_identity():
    """Show one sample image per identity."""
    df = pd.read_csv(TRAIN_CSV)
    identities = sorted(df["ground_truth"].unique())
    n_ids = len(identities)
    cols = 8
    rows = (n_ids + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = axes.flatten()

    for i, identity in enumerate(identities):
        subset = df[df["ground_truth"] == identity]
        fname = subset.iloc[0]["filename"]
        img = cv2.imread(str(TRAIN_DIR / fname), cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.shape[2] == 4:
                alpha = img[:, :, 3:4].astype(np.float32) / 255.0
                rgb = img[:, :, :3].astype(np.float32)
                rgb = (rgb * alpha).astype(np.uint8)
                img = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[i].imshow(img)
            axes[i].set_title(f"{identity} ({len(subset)})", fontsize=8)
        axes[i].axis("off")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample per Jaguar Identity", fontsize=14)
    plt.tight_layout()
    plt.savefig("eda_identity_samples.png", dpi=150)
    plt.show()


def run_eda():
    """Run all EDA analyses."""
    print("=== Image Size Distribution ===")
    image_size_distribution()

    print("\n=== Class Distribution ===")
    class_distribution()

    print("\n=== Alpha Mask Quality ===")
    alpha_mask_quality()

    print("\n=== Sample Per Identity ===")
    sample_per_identity()


if __name__ == "__main__":
    run_eda()
