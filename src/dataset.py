"""Dataset classes for Jaguar Re-ID with RGBA→RGB conversion."""

import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from src.config import TRAIN_CSV, TRAIN_DIR, TEST_DIR, TEST_CSV, NUM_FOLDS, SEED


def rgba_to_rgb(image):
    """Composite RGBA image onto black background."""
    if image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        rgb = image[:, :, :3].astype(np.float32)
        rgb = (rgb * alpha).astype(np.uint8)
        return rgb
    return image


class JaguarTrainDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(TRAIN_DIR / row["filename"])

        raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot read {img_path}")

        if raw.shape[2] == 4:
            image = rgba_to_rgb(cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA))
        else:
            image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        label = row["label"]
        return image, label


class JaguarTestDataset(Dataset):
    def __init__(self, filenames, img_dir=TEST_DIR, transform=None):
        self.filenames = filenames
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = str(self.img_dir / fname)

        raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Cannot read {img_path}")

        if raw.shape[2] == 4:
            image = rgba_to_rgb(cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA))
        else:
            image = cv2.cvtColor(raw, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, fname


def prepare_train_df():
    """Load and encode training CSV."""
    df = pd.read_csv(TRAIN_CSV)
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["ground_truth"])
    return df, le


def get_fold_splits(df, n_folds=NUM_FOLDS, seed=SEED):
    """Generate StratifiedKFold splits."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = []
    for train_idx, val_idx in skf.split(df, df["label"]):
        splits.append((train_idx, val_idx))
    return splits


def get_test_filenames():
    """Get unique test filenames from test.csv."""
    test_df = pd.read_csv(TEST_CSV)
    query_images = test_df["query_image"].unique()
    gallery_images = test_df["gallery_image"].unique()
    all_images = sorted(set(query_images) | set(gallery_images))
    return all_images
