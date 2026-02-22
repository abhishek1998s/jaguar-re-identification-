"""Feature extraction + TTA + similarity computation."""

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.amp import autocast
from tqdm import tqdm

from src.config import (
    BATCH_SIZE, NUM_WORKERS, DEVICE, USE_AMP, IMG_SIZE,
    EMBED_DIM, CHECKPOINT_DIR, USE_TTA, TTA_SCALES, RESULTS_DIR,
)
from src.dataset import JaguarTestDataset, get_test_filenames
from src.transforms import get_val_transforms, get_tta_transforms
from src.model import JaguarReIDModel


@torch.no_grad()
def extract_embeddings(model, dataloader):
    """Extract L2-normalized embeddings from a dataloader."""
    model.eval()
    all_embeddings = []
    all_filenames = []

    for images, fnames in tqdm(dataloader, desc="Extracting embeddings", leave=False):
        images = images.to(DEVICE, non_blocking=True)

        with autocast("cuda", enabled=USE_AMP):
            embeddings = model(images)

        all_embeddings.append(embeddings.float().cpu().numpy())
        all_filenames.extend(fnames)

    all_embeddings = np.concatenate(all_embeddings, axis=0)
    return all_embeddings, all_filenames


def extract_with_tta(model, filenames, img_dir, img_size=IMG_SIZE):
    """Extract embeddings with test-time augmentation (average + re-normalize)."""
    tta_transforms = get_tta_transforms(img_size, TTA_SCALES)
    all_tta_embeddings = []

    for i, transform in enumerate(tta_transforms):
        dataset = JaguarTestDataset(filenames, img_dir=img_dir, transform=transform)
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True,
        )
        embeddings, _ = extract_embeddings(model, loader)
        all_tta_embeddings.append(embeddings)
        print(f"  TTA transform {i+1}/{len(tta_transforms)} done")

    # Average embeddings and re-normalize
    avg_embeddings = np.mean(all_tta_embeddings, axis=0)
    norms = np.linalg.norm(avg_embeddings, axis=1, keepdims=True)
    avg_embeddings = avg_embeddings / (norms + 1e-8)

    return avg_embeddings


def compute_similarity_matrix(embeddings):
    """Compute cosine similarity matrix from L2-normalized embeddings."""
    return embeddings @ embeddings.T


def load_model_from_checkpoint(ckpt_path, model_name=None, img_size=None):
    """Load model from checkpoint."""
    from src.config import MODEL_NAME

    if model_name is None:
        model_name = MODEL_NAME

    model = JaguarReIDModel(
        model_name=model_name, embed_dim=EMBED_DIM,
        pretrained=False, use_grad_checkpoint=False,
    )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()

    print(f"Loaded checkpoint: {ckpt_path} (val mAP: {checkpoint.get('val_map', 'N/A'):.4f})")
    return model


def run_inference(fold=None, use_tta=True, model_name=None, save_results=True):
    """
    Full inference pipeline for test images.

    Args:
        fold: fold index (None = use fold 0)
        use_tta: whether to use test-time augmentation
        model_name: override model name (for fallback)
        save_results: whether to save embeddings and sim matrix to disk

    Returns:
        embeddings: (N, 512) array
        filenames: list of test filenames
        sim_matrix: (N, N) cosine similarity matrix
    """
    from src.config import MODEL_NAME, TEST_DIR

    if fold is None:
        fold = 0

    if model_name is None:
        model_name = MODEL_NAME

    ckpt_path = CHECKPOINT_DIR / f"fold{fold}_best.pt"
    model = load_model_from_checkpoint(ckpt_path, model_name=model_name)
    filenames = get_test_filenames()

    if use_tta:
        embeddings = extract_with_tta(model, filenames, TEST_DIR)
    else:
        dataset = JaguarTestDataset(filenames, transform=get_val_transforms(IMG_SIZE))
        loader = DataLoader(
            dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
            num_workers=NUM_WORKERS, pin_memory=True,
        )
        embeddings, filenames = extract_embeddings(model, loader)

    sim_matrix = compute_similarity_matrix(embeddings)

    # Save results for later reference
    if save_results:
        from src.utils import save_embeddings, save_similarity_matrix
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_embeddings(RESULTS_DIR, embeddings, filenames, tag=f"fold{fold}_test")
        save_similarity_matrix(RESULTS_DIR, sim_matrix, tag=f"fold{fold}_raw_sim")

    return embeddings, filenames, sim_matrix
