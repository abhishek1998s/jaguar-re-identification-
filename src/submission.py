"""Generate and validate submission CSV."""

import pandas as pd
import numpy as np
from pathlib import Path

from src.config import TEST_CSV, SUBMISSION_DIR, SAMPLE_SUB, RESULTS_DIR


def generate_submission(filenames, sim_matrix, output_name="submission.csv"):
    """
    Generate submission CSV from similarity matrix.

    Uses min-max normalization to map any similarity range to [0, 1].
    Works for both raw cosine [-1, 1] and re-ranked [~0, 1] similarities.

    Args:
        filenames: list of test filenames (sorted)
        sim_matrix: (N, N) similarity matrix
        output_name: output filename
    """
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

    # Build filename-to-index mapping
    fname_to_idx = {fname: idx for idx, fname in enumerate(filenames)}

    # Load test pairs
    test_df = pd.read_csv(TEST_CSV)

    # Vectorized lookup
    q_idx = test_df["query_image"].map(fname_to_idx).values
    g_idx = test_df["gallery_image"].map(fname_to_idx).values
    raw_sims = sim_matrix[q_idx, g_idx]

    # Min-max normalize to [0, 1]
    s_min, s_max = raw_sims.min(), raw_sims.max()
    if s_max - s_min > 1e-8:
        similarities = (raw_sims - s_min) / (s_max - s_min)
    else:
        similarities = np.full_like(raw_sims, 0.5)

    submission = pd.DataFrame({
        "row_id": test_df["row_id"],
        "similarity": similarities,
    })

    output_path = SUBMISSION_DIR / output_name
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")

    # Validate
    validate_submission(output_path)

    # Save submission metadata for later comparison
    from src.utils import save_submission_metadata
    save_submission_metadata(RESULTS_DIR, output_path)

    return output_path


def validate_submission(path):
    """Validate submission CSV against competition requirements."""
    sub = pd.read_csv(path)
    sample = pd.read_csv(SAMPLE_SUB)

    errors = []

    # Check row count
    if len(sub) != len(sample):
        errors.append(f"Row count mismatch: {len(sub)} vs expected {len(sample)}")

    # Check columns
    if list(sub.columns) != ["row_id", "similarity"]:
        errors.append(f"Column mismatch: {list(sub.columns)}")

    # Check row_id order
    if not (sub["row_id"].values == sample["row_id"].values).all():
        errors.append("row_id order mismatch")

    # Check values in [0, 1]
    if sub["similarity"].min() < 0 or sub["similarity"].max() > 1:
        errors.append(f"Values out of range: [{sub['similarity'].min():.4f}, {sub['similarity'].max():.4f}]")

    # Check NaNs
    if sub["similarity"].isna().any():
        errors.append(f"Found {sub['similarity'].isna().sum()} NaN values")

    if errors:
        print("VALIDATION ERRORS:")
        for e in errors:
            print(f"  - {e}")
    else:
        print(f"Submission valid: {len(sub)} rows, "
              f"range [{sub['similarity'].min():.4f}, {sub['similarity'].max():.4f}], "
              f"mean {sub['similarity'].mean():.4f}")

    # Symmetry check (sample pairs)
    test_df = pd.read_csv(TEST_CSV)
    sim_dict = dict(zip(
        zip(test_df["query_image"], test_df["gallery_image"]),
        sub["similarity"],
    ))

    sym_diffs = []
    checked = 0
    for (q, g), s in list(sim_dict.items())[:1000]:
        if (g, q) in sim_dict:
            diff = abs(s - sim_dict[(g, q)])
            sym_diffs.append(diff)
            checked += 1

    if sym_diffs:
        max_diff = max(sym_diffs)
        mean_diff = np.mean(sym_diffs)
        print(f"Symmetry check ({checked} pairs): max_diff={max_diff:.6f}, mean_diff={mean_diff:.6f}")

    return len(errors) == 0
