"""K-reciprocal re-ranking for Jaguar Re-ID."""

import numpy as np
from scipy.sparse import csr_matrix


def k_reciprocal_neighbors(sim_matrix, k):
    """Find k-reciprocal nearest neighbors."""
    n = sim_matrix.shape[0]
    # Get top-k neighbors for each sample (excluding self)
    top_k = np.argsort(-sim_matrix, axis=1)[:, 1:k+1]

    k_reciprocal = []
    for i in range(n):
        # Forward neighbors of i
        forward_i = set(top_k[i])
        reciprocal_i = set()
        for j in forward_i:
            # Check if i is in j's forward neighbors
            forward_j = set(top_k[j])
            if i in forward_j:
                reciprocal_i.add(j)
        k_reciprocal.append(reciprocal_i)

    return k_reciprocal


def compute_jaccard_distance(sim_matrix, k1=20, k2=6):
    """Compute Jaccard distance matrix from k-reciprocal neighbors."""
    n = sim_matrix.shape[0]

    # Step 1: Get k-reciprocal neighbors
    k_recip = k_reciprocal_neighbors(sim_matrix, k1)

    # Step 2: Expand k-reciprocal by checking 1/2 overlap
    expanded = []
    for i in range(n):
        expanded_i = set(k_recip[i])
        for q in list(k_recip[i]):
            q_recip = k_recip[q]
            # If > 2/3 of q's reciprocal neighbors are in i's set
            overlap = len(q_recip & k_recip[i])
            if overlap > len(q_recip) * 2 / 3:
                expanded_i |= q_recip
        expanded.append(expanded_i)

    # Step 3: Encode as sparse vectors with Gaussian kernel weights
    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        neighbors = list(expanded[i])
        if neighbors:
            sims = sim_matrix[i, neighbors]
            weights = np.exp(-((1 - sims) / 0.2))  # Gaussian kernel
            V[i, neighbors] = weights
        V[i, i] = 1.0
        # Normalize
        total = V[i].sum()
        if total > 0:
            V[i] /= total

    # Step 4: Local query expansion with k2
    if k2 > 0:
        top_k2 = np.argsort(-sim_matrix, axis=1)[:, :k2]
        V_qe = np.zeros_like(V)
        for i in range(n):
            V_qe[i] = np.mean(V[top_k2[i]], axis=0)
        V = V_qe

    # Step 5: Jaccard distance
    jaccard_dist = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            min_sum = np.minimum(V[i], V[j]).sum()
            max_sum = np.maximum(V[i], V[j]).sum()
            if max_sum > 0:
                jaccard_dist[i, j] = 1.0 - min_sum / max_sum
            else:
                jaccard_dist[i, j] = 1.0
            jaccard_dist[j, i] = jaccard_dist[i, j]

    return jaccard_dist


def rerank(sim_matrix, k1=20, k2=6, lambda_value=0.3):
    """
    Apply k-reciprocal re-ranking.

    Final distance = (1 - lambda) * jaccard + lambda * (1 - original_sim)
    Final similarity = 1 - final_distance

    Args:
        sim_matrix: (N, N) cosine similarity matrix
        k1: k for k-reciprocal neighbors
        k2: k for local query expansion
        lambda_value: weight for original distance

    Returns:
        (N, N) re-ranked similarity matrix
    """
    n = sim_matrix.shape[0]
    print(f"Re-ranking {n}x{n} matrix (k1={k1}, k2={k2}, lambda={lambda_value})...")

    # Compute Jaccard distance
    jaccard_dist = compute_jaccard_distance(sim_matrix, k1=k1, k2=k2)

    # Original distance
    original_dist = 1.0 - sim_matrix

    # Combined distance
    final_dist = (1.0 - lambda_value) * jaccard_dist + lambda_value * original_dist

    # Convert back to similarity
    final_sim = 1.0 - final_dist

    print("Re-ranking done.")
    return final_sim
