"""Multi-fold and multi-model ensemble for Jaguar Re-ID."""

import numpy as np
from pathlib import Path

from src.config import (
    CHECKPOINT_DIR, NUM_FOLDS, DEVICE, BATCH_SIZE,
    NUM_WORKERS, USE_AMP, IMG_SIZE, EMBED_DIM, USE_TTA, TTA_SCALES,
    RESULTS_DIR,
)
from src.dataset import get_test_filenames, JaguarTestDataset
from src.transforms import get_val_transforms
from src.inference import (
    load_model_from_checkpoint, extract_embeddings, extract_with_tta,
    compute_similarity_matrix,
)
from src.rerank import rerank
from src.submission import generate_submission


def ensemble_folds(
    folds=None,
    model_name=None,
    use_tta=True,
    use_rerank=True,
    k1=20, k2=6, lambda_value=0.3,
    output_name="ensemble_submission.csv",
):
    """
    Multi-fold ensemble: average embeddings across fold checkpoints.

    Args:
        folds: list of fold indices (None = all folds)
        model_name: model name for loading checkpoints
        use_tta: whether to use TTA
        use_rerank: whether to apply re-ranking
        output_name: submission filename
    """
    from src.config import MODEL_NAME, TEST_DIR
    from torch.utils.data import DataLoader

    if folds is None:
        folds = list(range(NUM_FOLDS))
    if model_name is None:
        model_name = MODEL_NAME

    filenames = get_test_filenames()
    all_fold_embeddings = []

    for fold in folds:
        ckpt_path = CHECKPOINT_DIR / f"fold{fold}_best.pt"
        if not ckpt_path.exists():
            print(f"Skipping fold {fold} (no checkpoint)")
            continue

        print(f"\nFold {fold}:")
        model = load_model_from_checkpoint(ckpt_path, model_name=model_name)

        if use_tta:
            embeddings = extract_with_tta(model, filenames, TEST_DIR)
        else:
            dataset = JaguarTestDataset(
                filenames, transform=get_val_transforms(IMG_SIZE),
            )
            loader = DataLoader(
                dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True,
            )
            embeddings, _ = extract_embeddings(model, loader)

        all_fold_embeddings.append(embeddings)

        # Free GPU memory
        del model
        import torch
        torch.cuda.empty_cache()

    if not all_fold_embeddings:
        raise RuntimeError("No fold checkpoints found!")

    from src.utils import save_embeddings, save_similarity_matrix
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Average embeddings and re-normalize
    avg_embeddings = np.mean(all_fold_embeddings, axis=0)
    norms = np.linalg.norm(avg_embeddings, axis=1, keepdims=True)
    avg_embeddings = avg_embeddings / (norms + 1e-8)

    print(f"\nEnsembled {len(all_fold_embeddings)} folds")

    # Save ensemble embeddings
    save_embeddings(RESULTS_DIR, avg_embeddings, filenames, tag="ensemble")

    # Similarity matrix
    sim_matrix = compute_similarity_matrix(avg_embeddings)
    save_similarity_matrix(RESULTS_DIR, sim_matrix, tag="ensemble_raw_sim")

    # Re-ranking
    if use_rerank:
        sim_matrix = rerank(sim_matrix, k1=k1, k2=k2, lambda_value=lambda_value)
        save_similarity_matrix(RESULTS_DIR, sim_matrix, tag="ensemble_reranked_sim")

    # Query expansion
    sim_matrix = query_expansion(avg_embeddings, sim_matrix, top_k=5)
    save_similarity_matrix(RESULTS_DIR, sim_matrix, tag="ensemble_final_sim")

    # Generate submission
    output_path = generate_submission(filenames, sim_matrix, output_name)
    return output_path


def query_expansion(embeddings, sim_matrix, top_k=5):
    """
    Average query expansion: replace each embedding with
    average of itself + top-k neighbors, re-normalize.
    """
    n = embeddings.shape[0]
    expanded = np.zeros_like(embeddings)

    for i in range(n):
        # Top-k neighbors (including self)
        top_indices = np.argsort(-sim_matrix[i])[:top_k + 1]
        expanded[i] = np.mean(embeddings[top_indices], axis=0)

    # Re-normalize
    norms = np.linalg.norm(expanded, axis=1, keepdims=True)
    expanded = expanded / (norms + 1e-8)

    # Recompute similarity
    return compute_similarity_matrix(expanded)


def multi_model_ensemble(
    model_configs,
    use_tta=True,
    use_rerank=True,
    output_name="multi_model_submission.csv",
):
    """
    Multi-model ensemble: average similarity matrices from different models.

    Args:
        model_configs: list of dicts with keys:
            - model_name: timm model name
            - checkpoint: path to checkpoint
            - img_size: image size
            - weight: ensemble weight
        use_tta: whether to use TTA
        use_rerank: whether to apply re-ranking
    """
    from src.config import TEST_DIR
    from torch.utils.data import DataLoader

    filenames = get_test_filenames()
    weighted_sim = None
    total_weight = 0

    for cfg in model_configs:
        print(f"\nModel: {cfg['model_name']}")
        model = load_model_from_checkpoint(
            cfg["checkpoint"], model_name=cfg["model_name"],
        )

        img_size = cfg.get("img_size", IMG_SIZE)

        if use_tta:
            embeddings = extract_with_tta(model, filenames, TEST_DIR, img_size)
        else:
            dataset = JaguarTestDataset(
                filenames, transform=get_val_transforms(img_size),
            )
            loader = DataLoader(
                dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
                num_workers=NUM_WORKERS, pin_memory=True,
            )
            embeddings, _ = extract_embeddings(model, loader)

        sim = compute_similarity_matrix(embeddings)
        weight = cfg.get("weight", 1.0)

        if weighted_sim is None:
            weighted_sim = sim * weight
        else:
            weighted_sim += sim * weight
        total_weight += weight

        del model
        import torch
        torch.cuda.empty_cache()

    weighted_sim /= total_weight

    if use_rerank:
        weighted_sim = rerank(weighted_sim)

    output_path = generate_submission(filenames, weighted_sim, output_name)
    return output_path
