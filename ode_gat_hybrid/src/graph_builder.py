import numpy as np
import pandas as pd
import torch

def build_adjacency_matrix(df_features: pd.DataFrame, threshold: float = 0.3) -> torch.Tensor:
    """
    Build an adjacency matrix based on Pearson correlation of feature vectors.

    Args:
        df_features (pd.DataFrame): DataFrame containing feature vectors.
        threshold (float): Cosine similarity threshold to determine edges.

    Returns:
        torch.Tensor: Adjacency matrix as a PyTorch tensor.
    """
    corr_matrix = df_features.corr(method='pearson').abs().fillna(0).values
    adj_matrix = (corr_matrix > threshold).astype(np.float32)

    np.fill_diagonal(adj_matrix, 1.0)
    
    return torch.tensor(adj_matrix)  
