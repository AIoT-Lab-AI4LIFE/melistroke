import numpy as np
import torch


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
