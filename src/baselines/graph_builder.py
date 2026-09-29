import numpy as np
import torch


def build_adjacency_matrix_from_batches(batches, n_features, threshold=0.3):
    """Exact train-only Pearson graph without materialising every window in RAM."""
    count = 0
    sums = np.zeros(n_features, dtype=np.float64)
    products = np.zeros((n_features, n_features), dtype=np.float64)
    for batch in batches:
        x = np.asarray(batch, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != n_features:
            raise ValueError("Adjacency batches must have shape [windows, features].")
        count += len(x)
        sums += x.sum(axis=0)
        products += x.T @ x
    if count < 2:
        return torch.eye(n_features)
    centered = products - np.outer(sums, sums) / count
    variance = np.maximum(np.diag(centered), 0.0)
    denom = np.sqrt(np.outer(variance, variance))
    corr = np.divide(centered, denom, out=np.zeros_like(centered), where=denom > 0)
    adj = (np.abs(corr) > threshold).astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    return torch.from_numpy(adj)


def build_adjacency_matrix_from_sequences(X_seq, lengths, threshold=0.3):
    """
    Build adjacency matrix (F x F) from training sequences using Pearson correlation.
    X_seq: (N, T, F)
    lengths: (N,)
    """
    parts = []
    for i, L in enumerate(lengths):
        if L > 0:
            parts.append(X_seq[i, :L])
    if not parts:
        n_feat = X_seq.shape[2]
        adj = np.eye(n_feat, dtype=np.float32)
        return torch.tensor(adj)

    data = np.concatenate(parts, axis=0)
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
    adj = (corr > threshold).astype(np.float32)
    np.fill_diagonal(adj, 1.0)
    return torch.tensor(adj)
