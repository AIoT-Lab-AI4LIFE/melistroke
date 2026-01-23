"""
Utility functions for Stroke Classification Project
Includes logging, seeding, metrics calculation, and data utilities
"""
import os
import logging
import random
import numpy as np
import pandas as pd
import torch
from datetime import datetime
from typing import List, Optional, Dict, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================================
# Logging Setup
# ============================================================================

def setup_logger(log_dir: str, experiment_name: str = None) -> logging.Logger:
    """
    Setup logger with file and console handlers
    
    Args:
        log_dir: Directory to save log files
        experiment_name: Optional experiment name for log file
        
    Returns:
        Configured logger instance
    """
    os.makedirs(log_dir, exist_ok=True)
    
    # Create timestamp-based log filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if experiment_name:
        log_file = os.path.join(log_dir, f"{experiment_name}_{timestamp}.log")
    else:
        log_file = os.path.join(log_dir, f"experiment_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger()
    logger.info(f"Logger initialized. Log file: {log_file}")
    
    return logger


# ============================================================================
# Reproducibility
# ============================================================================

def set_seed(seed: int = 42):
    """
    Set random seeds for reproducibility across all libraries
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    print(f"🎲 Random seed set to: {seed}")


# ============================================================================
# Metrics Calculation
# ============================================================================

def calculate_metrics(
    y_true: np.ndarray, 
    y_pred: np.ndarray, 
    y_prob: np.ndarray = None,
    average: str = 'binary'
) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (for AUC calculation)
        average: Averaging strategy for multiclass ('binary', 'macro', 'micro', 'weighted')
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average=average, zero_division=0),
    }
    
    # Add AUC if probabilities provided
    if y_prob is not None:
        try:
            metrics["AUC"] = roc_auc_score(y_true, y_prob)
        except ValueError:
            metrics["AUC"] = 0.0
    
    # Add specificity for binary classification
    if average == 'binary':
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics["Specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics["TP"] = int(tp)
        metrics["TN"] = int(tn)
        metrics["FP"] = int(fp)
        metrics["FN"] = int(fn)
    
    return metrics


def print_metrics(metrics: Dict[str, Any], title: str = "Metrics"):
    """
    Pretty print metrics dictionary
    
    Args:
        metrics: Dictionary of metric names and values
        title: Title for the metrics output
    """
    print(f"\n{'='*50}")
    print(f"📊 {title}")
    print(f"{'='*50}")
    
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            print(f"   {metric_name:15s}: {value:.4f}")
        else:
            print(f"   {metric_name:15s}: {value}")
    
    print(f"{'='*50}\n")


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: List[str] = None
) -> str:
    """
    Get detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Optional class names
        
    Returns:
        Classification report string
    """
    return classification_report(y_true, y_pred, target_names=target_names)


# ============================================================================
# Class Weights Computation
# ============================================================================

def compute_class_weights(
    labels: pd.Series, 
    method: str = 'balanced'
) -> List[float]:
    """
    Compute class weights for imbalanced datasets
    
    Args:
        labels: Series of class labels
        method: Weight computation method
                - 'balanced': sklearn balanced weights
                - 'inverse': inverse frequency
                - 'sqrt': square root of inverse frequency
        
    Returns:
        List of class weights
    """
    unique_classes = np.unique(labels)
    
    if method == 'balanced':
        weights = compute_class_weight(
            class_weight='balanced',
            classes=unique_classes,
            y=labels
        )
    elif method == 'inverse':
        class_counts = labels.value_counts().sort_index()
        weights = 1.0 / class_counts.values
        weights = weights / weights.sum() * len(unique_classes)
    elif method == 'sqrt':
        class_counts = labels.value_counts().sort_index()
        weights = 1.0 / np.sqrt(class_counts.values)
        weights = weights / weights.sum() * len(unique_classes)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'balanced', 'inverse', or 'sqrt'")
    
    return weights.tolist()


# ============================================================================
# Data Utilities
# ============================================================================

def filter_empty_notes(
    df: pd.DataFrame, 
    text_col: str = 'combined_text',
    min_length: int = 5
) -> pd.DataFrame:
    """
    Filter out samples with insufficient text
    
    Args:
        df: DataFrame with text column
        text_col: Name of text column to check
        min_length: Minimum word count
        
    Returns:
        Filtered DataFrame
    """
    df['_word_count'] = df[text_col].str.split().str.len()
    df_filtered = df[df['_word_count'] >= min_length].copy()
    
    removed = len(df) - len(df_filtered)
    print(f"   📝 Filtered {removed} samples with < {min_length} words")
    print(f"   📊 Remaining samples: {len(df_filtered)}")
    
    return df_filtered.drop(columns=['_word_count'])


def print_class_distribution(
    df: pd.DataFrame, 
    label_col: str = 'stroke_label',
    class_names: Dict[int, str] = None
):
    """
    Print class distribution statistics with visualization
    
    Args:
        df: DataFrame with label column
        label_col: Name of label column
        class_names: Optional mapping of class indices to names
    """
    dist = df[label_col].value_counts().sort_index()
    
    print(f"\n   📊 Class Distribution:")
    for cls, count in dist.items():
        pct = count / len(df) * 100
        class_name = class_names.get(cls, f"Class {cls}") if class_names else f"Class {cls}"
        print(f"      {class_name:20s}: {count:5d} ({pct:5.2f}%)")
    
    # Calculate and display imbalance ratio
    if len(dist) > 1:
        ratio = dist.max() / dist.min()
        print(f"      {'Imbalance ratio':20s}: {ratio:.2f}:1")


def save_dataframe(
    df: pd.DataFrame,
    output_path: str,
    index: bool = False,
    verbose: bool = True
):
    """
    Save DataFrame with proper handling
    
    Args:
        df: DataFrame to save
        output_path: Output file path
        index: Whether to save index
        verbose: Whether to print confirmation
    """
    # Create directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save based on extension
    if output_path.endswith('.csv'):
        df.to_csv(output_path, index=index)
    elif output_path.endswith('.parquet'):
        df.to_parquet(output_path, index=index)
    elif output_path.endswith('.pkl'):
        df.to_pickle(output_path)
    else:
        raise ValueError(f"Unsupported file format: {output_path}")
    
    if verbose:
        print(f"   💾 Data saved to: {output_path}")


def save_predictions(
    predictions: pd.DataFrame,
    output_path: str,
    fold_id: Optional[int] = None,
    experiment_name: Optional[str] = None
):
    """
    Save predictions with optional fold and experiment naming
    
    Args:
        predictions: DataFrame with predictions
        output_path: Base output file path
        fold_id: Fold number (appended to filename if provided)
        experiment_name: Experiment name (prepended if provided)
    """
    # Modify path based on parameters
    path_parts = output_path.rsplit('.', 1)
    base_path = path_parts[0]
    extension = path_parts[1] if len(path_parts) > 1 else 'csv'
    
    if experiment_name:
        base_path = f"{experiment_name}_{base_path}"
    
    if fold_id is not None:
        base_path = f"{base_path}_fold{fold_id}"
    
    final_path = f"{base_path}.{extension}"
    
    save_dataframe(predictions, final_path, index=False, verbose=True)


# ============================================================================
# Results Aggregation
# ============================================================================

def aggregate_fold_results(
    all_fold_results: List[Dict[str, float]],
    metrics_to_report: List[str] = None
) -> pd.DataFrame:
    """
    Aggregate results across folds with statistics
    
    Args:
        all_fold_results: List of metric dictionaries from each fold
        metrics_to_report: List of metric names to include (None = all)
        
    Returns:
        DataFrame with mean, std, min, max for each metric
    """
    if metrics_to_report is None:
        # Get all float metrics from first fold
        metrics_to_report = [
            k for k, v in all_fold_results[0].items() 
            if isinstance(v, (int, float))
        ]
    
    results = []
    for metric in metrics_to_report:
        values = [fold[metric] for fold in all_fold_results if metric in fold]
        
        if values:
            results.append({
                'Metric': metric,
                'Mean': np.mean(values),
                'Std': np.std(values),
                'Min': np.min(values),
                'Max': np.max(values)
            })
    
    return pd.DataFrame(results)


def print_fold_summary(all_fold_results: List[Dict[str, float]]):
    """
    Print summary statistics across all folds
    
    Args:
        all_fold_results: List of metrics dictionaries from each fold
    """
    print("\n" + "="*70)
    print("🏆 FINAL RESULTS SUMMARY (MEAN ± STD)")
    print("="*70)
    
    # Calculate statistics for each metric
    metrics_to_report = ['AUC', 'F1-Score', 'Precision', 'Recall', 'Accuracy']
    
    # Add Specificity if available
    if 'Specificity' in all_fold_results[0]:
        metrics_to_report.append('Specificity')
    
    for metric in metrics_to_report:
        if metric in all_fold_results[0]:
            values = [fold[metric] for fold in all_fold_results]
            mean_val = np.mean(values)
            std_val = np.std(values)
            print(f"   {metric:12s}: {mean_val:.4f} ± {std_val:.4f}")
    
    # Print confusion matrix if available
    if 'TP' in all_fold_results[0]:
        print(f"\n   📊 Average Confusion Matrix:")
        avg_tp = np.mean([fold['TP'] for fold in all_fold_results])
        avg_tn = np.mean([fold['TN'] for fold in all_fold_results])
        avg_fp = np.mean([fold['FP'] for fold in all_fold_results])
        avg_fn = np.mean([fold['FN'] for fold in all_fold_results])
        
        print(f"      TN: {avg_tn:6.1f}  FP: {avg_fp:6.1f}")
        print(f"      FN: {avg_fn:6.1f}  TP: {avg_tp:6.1f}")
    
    print("="*70 + "\n")


# ============================================================================
# File and Directory Management
# ============================================================================

def create_experiment_dirs(
    root_dir: str,
    experiment_name: str,
    subdirs: List[str] = None
) -> Dict[str, str]:
    """
    Create directory structure for experiment
    
    Args:
        root_dir: Root output directory
        experiment_name: Name of current experiment
        subdirs: List of subdirectories to create (default: models, logs, results)
        
    Returns:
        Dictionary mapping subdir names to full paths
    """
    if subdirs is None:
        subdirs = ['models', 'logs', 'results', 'predictions']
    
    exp_dir = os.path.join(root_dir, experiment_name)
    
    paths = {'root': exp_dir}
    for subdir in subdirs:
        path = os.path.join(exp_dir, subdir)
        os.makedirs(path, exist_ok=True)
        paths[subdir] = path
    
    print(f"   📁 Created experiment directory: {exp_dir}")
    
    return paths


def get_device(cuda: bool = True, cuda_device: int = 0) -> torch.device:
    """
    Get PyTorch device with proper configuration
    
    Args:
        cuda: Whether to use CUDA if available
        cuda_device: GPU index (-1 for auto-select)
        
    Returns:
        PyTorch device
    """
    if cuda and torch.cuda.is_available():
        if cuda_device == -1:
            device = torch.device('cuda')
        else:
            device = torch.device(f'cuda:{cuda_device}')
        
        device_name = torch.cuda.get_device_name(device)
        print(f"   🖥️  Using device: {device} ({device_name})")
    else:
        device = torch.device('cpu')
        print(f"   🖥️  Using device: CPU")
    
    return device


# ============================================================================
# Configuration Helpers
# ============================================================================

def validate_config(config: Dict, required_keys: List[str]) -> bool:
    """
    Validate that config contains all required keys
    
    Args:
        config: Configuration dictionary
        required_keys: List of required key paths (use '.' for nested)
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    missing_keys = []
    
    for key_path in required_keys:
        keys = key_path.split('.')
        current = config
        
        for key in keys:
            if key not in current:
                missing_keys.append(key_path)
                break
            current = current[key]
    
    if missing_keys:
        raise ValueError(f"Missing required config keys: {missing_keys}")
    
    return True


def merge_configs(base_config: Dict, override_config: Dict) -> Dict:
    """
    Merge two configuration dictionaries (deep merge)
    
    Args:
        base_config: Base configuration
        override_config: Configuration to override base
        
    Returns:
        Merged configuration dictionary
    """
    import copy
    merged = copy.deepcopy(base_config)
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged