"""Utility functions: identity-balanced mAP, seed setting, result logging, helpers."""

import os
import json
import random
import datetime
from pathlib import Path

import numpy as np
import torch


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_ap(similarities, labels, query_label):
    """Compute Average Precision for a single query."""
    # Sort by similarity descending
    sorted_indices = np.argsort(-similarities)
    sorted_labels = labels[sorted_indices]

    # Binary relevance: same identity = 1
    relevant = (sorted_labels == query_label).astype(np.float32)
    num_relevant = relevant.sum()

    if num_relevant == 0:
        return 0.0

    # Cumulative precision at each relevant position
    cumsum = np.cumsum(relevant)
    precision_at_k = cumsum / np.arange(1, len(relevant) + 1)
    ap = (precision_at_k * relevant).sum() / num_relevant

    return ap


def identity_balanced_map(embeddings, labels):
    """
    Compute identity-balanced mAP (the competition metric).

    For each image as query, compute AP against all other images.
    Then macro-average AP across identities so rare jaguars matter equally.

    Args:
        embeddings: (N, D) numpy array of L2-normalized embeddings
        labels: (N,) numpy array of integer labels

    Returns:
        float: identity-balanced mAP
    """
    # Cosine similarity matrix
    sim_matrix = embeddings @ embeddings.T
    n = len(labels)
    unique_labels = np.unique(labels)

    # Per-identity APs
    identity_aps = {}
    for identity in unique_labels:
        identity_mask = labels == identity
        identity_indices = np.where(identity_mask)[0]
        aps = []

        for query_idx in identity_indices:
            # Exclude self
            gallery_mask = np.ones(n, dtype=bool)
            gallery_mask[query_idx] = False

            sims = sim_matrix[query_idx, gallery_mask]
            gallery_labels = labels[gallery_mask]

            ap = compute_ap(sims, gallery_labels, identity)
            aps.append(ap)

        identity_aps[identity] = np.mean(aps)

    # Macro-average across identities
    mAP = np.mean(list(identity_aps.values()))
    return mAP


def save_checkpoint(model, optimizer, scheduler, epoch, fold, val_map, path):
    """Save a training checkpoint."""
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "fold": fold,
        "val_map": val_map,
    }, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None):
    """Load a training checkpoint."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return checkpoint.get("epoch", 0), checkpoint.get("val_map", 0.0)


# ── Result Saving ─────────────────────────────────────────────────────

class TrainingLogger:
    """Logs per-epoch metrics to CSV and generates training curve plots."""

    def __init__(self, results_dir, fold):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.fold = fold
        self.csv_path = self.results_dir / f"fold{fold}_training_log.csv"
        self.rows = []

    def log_epoch(self, epoch, train_loss, val_map, lr, elapsed):
        row = {
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_map": round(val_map, 6),
            "lr": lr,
            "time_sec": round(elapsed, 1),
        }
        self.rows.append(row)
        # Write incrementally (overwrite each time so it's always complete)
        import pandas as pd
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

    def save_training_curves(self):
        """Save loss and mAP curves as PNG."""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            epochs = [r["epoch"] for r in self.rows]
            losses = [r["train_loss"] for r in self.rows]
            maps = [r["val_map"] for r in self.rows]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

            ax1.plot(epochs, losses, "b-o", markersize=3)
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Train Loss")
            ax1.set_title(f"Fold {self.fold} — Training Loss")
            ax1.grid(True, alpha=0.3)

            ax2.plot(epochs, maps, "r-o", markersize=3)
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Val mAP")
            ax2.set_title(f"Fold {self.fold} — Validation mAP")
            ax2.grid(True, alpha=0.3)

            # Mark best epoch
            best_idx = np.argmax(maps)
            ax2.axvline(x=epochs[best_idx], color="green", linestyle="--", alpha=0.5)
            ax2.annotate(f"Best: {maps[best_idx]:.4f}",
                         xy=(epochs[best_idx], maps[best_idx]),
                         fontsize=9, color="green")

            plt.tight_layout()
            plot_path = self.results_dir / f"fold{self.fold}_curves.png"
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"  Training curves saved: {plot_path}")
        except Exception as e:
            print(f"  Warning: Could not save training curves: {e}")


def save_fold_summary(results_dir, fold, best_map, best_epoch, total_epochs,
                      total_time, config_dict=None):
    """Save a JSON summary for a single fold."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "fold": fold,
        "best_val_map": round(best_map, 6),
        "best_epoch": best_epoch + 1,
        "total_epochs": total_epochs,
        "total_time_sec": round(total_time, 1),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if config_dict:
        summary["config"] = config_dict

    path = results_dir / f"fold{fold}_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Fold summary saved: {path}")


def save_run_summary(results_dir, fold_results, config_dict=None):
    """Save overall run summary across all folds."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    maps = [r["best_val_map"] for r in fold_results]
    summary = {
        "num_folds": len(fold_results),
        "fold_results": fold_results,
        "mean_val_map": round(float(np.mean(maps)), 6),
        "std_val_map": round(float(np.std(maps)), 6),
        "min_val_map": round(float(np.min(maps)), 6),
        "max_val_map": round(float(np.max(maps)), 6),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if config_dict:
        summary["config"] = config_dict

    # Include GPU info
    if torch.cuda.is_available():
        summary["gpu"] = torch.cuda.get_device_name(0)
        summary["vram_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 1
        )

    path = results_dir / "run_summary.json"
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Run summary saved: {path}")


def save_embeddings(results_dir, embeddings, filenames, tag="test"):
    """Save embeddings and filenames as numpy/text files."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    np.save(results_dir / f"{tag}_embeddings.npy", embeddings)
    with open(results_dir / f"{tag}_filenames.txt", "w") as f:
        for fname in filenames:
            f.write(fname + "\n")
    print(f"  Embeddings saved: {tag}_embeddings.npy ({embeddings.shape})")


def save_similarity_matrix(results_dir, sim_matrix, tag="final"):
    """Save similarity matrix as numpy file."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    np.save(results_dir / f"{tag}_sim_matrix.npy", sim_matrix)
    print(f"  Similarity matrix saved: {tag}_sim_matrix.npy ({sim_matrix.shape})")


def save_submission_metadata(results_dir, submission_path, sim_stats=None):
    """Save submission metadata (stats, timestamp) to JSON."""
    import pandas as pd
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    sub = pd.read_csv(submission_path)
    meta = {
        "submission_file": str(submission_path),
        "num_rows": len(sub),
        "similarity_min": round(float(sub["similarity"].min()), 6),
        "similarity_max": round(float(sub["similarity"].max()), 6),
        "similarity_mean": round(float(sub["similarity"].mean()), 6),
        "similarity_std": round(float(sub["similarity"].std()), 6),
        "similarity_median": round(float(sub["similarity"].median()), 6),
        "num_nans": int(sub["similarity"].isna().sum()),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    if sim_stats:
        meta["pipeline"] = sim_stats

    name = Path(submission_path).stem
    path = results_dir / f"{name}_metadata.json"
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Submission metadata saved: {path}")
