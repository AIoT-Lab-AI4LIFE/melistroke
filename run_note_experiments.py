"""
Main Experiment Runner for Stroke Classification with Clinical Notes
Supports 5-fold cross-validation with comprehensive evaluation
"""
import logging
import pandas as pd
import numpy as np
import yaml
import os
import torch
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

# Import project modules
from src.text.preprocessor import TextPreprocessor
from src.text.dataset import StrokeNoteDataset
from src.text.model_factory import TextModelFactory
from src.text.trainer import NoteTrainer
from src.utils import (
    set_seed, 
    compute_class_weights, 
    filter_empty_notes,
    print_class_distribution
)


def load_and_prepare_data(config: dict) -> pd.DataFrame:
    """
    Load and preprocess clinical notes data
    
    Args:
        config: Global configuration dictionary
        
    Returns:
        Prepared DataFrame with combined text and labels
    """
    print("\n" + "="*70)
    print("📂 LOADING AND PREPARING DATA")
    print("="*70)
    
    # Load raw data
    df_note = pd.read_csv(config['data']['note_path'])
    df_tabular = pd.read_csv(
        config['data']['tabular_path'],
        usecols=[config['data']['id_col'], config['data']['label_col']]
    )
    
    print(f"   📄 Loaded {len(df_note)} note records")
    print(f"   📄 Loaded {len(df_tabular)} tabular records")
    
    # Merge to get labels
    df = df_note.merge(df_tabular, on=config['data']['id_col'], how='inner')
    print(f"   🔗 Merged dataset: {len(df)} samples")
    
    # Filter empty notes if configured
    if config['data'].get('remove_empty_notes', True):
        has_clinical = df[config['data']['clinical_col']].notna() & \
                      (df[config['data']['clinical_col']].str.strip() != "")
        has_radiology = df[config['data']['radiology_col']].notna() & \
                       (df[config['data']['radiology_col']].str.strip() != "")
        
        df_filtered = df[has_clinical | has_radiology].reset_index(drop=True)
        
        removed = len(df) - len(df_filtered)
        print(f"   🗑️  Removed {removed} samples with no text ({removed/len(df)*100:.1f}%)")
        df = df_filtered
    
    # Preprocess and combine text
    preprocessor = TextPreprocessor(lowercase=True)
    
    print(f"   🔧 Combining clinical and radiology notes...")
    df['combined_text'] = df.apply(
        lambda x: preprocessor.combine_notes(
            x[config['data']['clinical_col']], 
            x[config['data']['radiology_col']]
        ),
        axis=1
    )
    
    # Filter by minimum text length
    min_length = config['data'].get('min_text_length', 5)
    df = filter_empty_notes(df, min_length=min_length)
    
    # Print class distribution
    print_class_distribution(df, config['data']['label_col'])
    
    # Compute class weights if not provided
    if config['data']['class_weights'] is None:
        weights = compute_class_weights(df[config['data']['label_col']])
        config['data']['class_weights'] = weights
        print(f"\n   ⚖️  Auto-computed class weights: {[f'{w:.2f}' for w in weights]}")
    
    return df


def create_data_loaders(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    tokenizer,
    exp_config: dict
) -> tuple:
    """
    Create PyTorch data loaders
    
    Args:
        df_train: Training DataFrame
        df_val: Validation DataFrame
        tokenizer: HuggingFace tokenizer
        exp_config: Experiment configuration
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = StrokeNoteDataset(
        df_train, 
        tokenizer, 
        max_length=exp_config['max_length']
    )
    
    val_dataset = StrokeNoteDataset(
        df_val,
        tokenizer,
        max_length=exp_config['max_length']
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=exp_config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=exp_config['batch_size'],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader


def run_single_fold(
    fold_id: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    config: dict,
    exp_config: dict
) -> dict:
    """
    Run training and evaluation for a single fold
    
    Args:
        fold_id: Current fold number
        train_idx: Training indices
        test_idx: Test indices
        df: Full DataFrame
        config: Global configuration
        exp_config: Experiment configuration
        
    Returns:
        Dictionary of test metrics
    """
    print("\n" + "="*70)
    print(f"🌟 FOLD {fold_id}/{config['cv']['n_folds']}")
    print("="*70)
    
    # Split data
    df_train_val = df.iloc[train_idx]
    df_test = df.iloc[test_idx]
    
    # Further split train into train/val
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=config['cv']['val_split'],
        random_state=config['cv']['random_state'],
        stratify=df_train_val[config['data']['label_col']]
    )
    
    print(f"   📊 Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")
    
    # Create tokenizer and data loaders
    tokenizer = TextModelFactory.get_tokenizer(exp_config)
    train_loader, val_loader = create_data_loaders(
        df_train, df_val, tokenizer, exp_config
    )
    test_loader = DataLoader(
        StrokeNoteDataset(df_test, tokenizer, exp_config['max_length']),
        batch_size=exp_config['batch_size'],
        shuffle=False
    )
    
    # Create model
    model = TextModelFactory.create_model(exp_config)
    
    # Initialize trainer
    trainer = NoteTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        exp_config=exp_config,
        global_config=config,
        fold_id=fold_id
    )

    resume_checkpoint = os.path.join(
        trainer.save_dir,
        f"fold_{fold_id}_epoch_*.pth"  # Will match latest
    )
    import glob
    resume_files = glob.glob(resume_checkpoint)
    if resume_files and config.get('training', {}).get('resume', False):
        # Get latest checkpoint
        latest_checkpoint = max(resume_files, key=os.path.getctime)
        trainer.resume_from_checkpoint(latest_checkpoint)
    
    # Train
    trainer.train()
    
    # Load best checkpoint and evaluate on test set
    trainer.load_best_checkpoint()
    test_loss, test_metrics = trainer.evaluate(test_loader)
    
    print(f"\n   ✅ FOLD {fold_id} TEST RESULTS:")

    import logging
    logger = logging.getLogger(f"Fold_{fold_id}")

    logger.info("="*70)
    logger.info(f"FOLD {fold_id} TEST EVALUATION")
    logger.info("="*70)
    logger.info(f"Test Loss: {test_loss:.4f}")
    for metric, value in test_metrics.items():
        if isinstance(value, float):
            logger.info(f"{metric}: {value:.4f}")
        else:
            logger.info(f"{metric}: {value}")
    logger.info("="*70)

    print(f"      Loss: {test_loss:.4f}")
    for metric, value in test_metrics.items():
        if isinstance(value, float):
            print(f"      {metric}: {value:.4f}")
        else:
            print(f"      {metric}: {value}")
    
    return test_metrics


def summarize_results(all_fold_results: list):
    """
    Print summary statistics across all folds
    
    Args:
        all_fold_results: List of metrics dictionaries from each fold
    """
    print("\n" + "="*70)
    print("🏆 FINAL RESULTS SUMMARY (MEAN ± STD)")
    print("="*70)

    logger = logging.getLogger()

    logger.info("="*70)
    logger.info("FINAL CROSS-VALIDATION RESULTS")
    logger.info("="*70)
    
    # Calculate statistics for each metric
    metrics_to_report = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity']
    
    for metric in metrics_to_report:
        values = [fold[metric] for fold in all_fold_results]
        mean_val = np.mean(values)
        std_val = np.std(values)
        print(f"   {metric:12s}: {mean_val:.4f} ± {std_val:.4f}")
        logger.info(f"{metric:12s}: {mean_val:.4f} ± {std_val:.4f}")
    
    # Calculate average confusion matrix
    print(f"\n   Average Confusion Matrix:")
    avg_tp = np.mean([fold['TP'] for fold in all_fold_results])
    avg_tn = np.mean([fold['TN'] for fold in all_fold_results])
    avg_fp = np.mean([fold['FP'] for fold in all_fold_results])
    avg_fn = np.mean([fold['FN'] for fold in all_fold_results])
    
    print(f"      TN: {avg_tn:.1f}  FP: {avg_fp:.1f}")
    print(f"      FN: {avg_fn:.1f}  TP: {avg_tp:.1f}")


def save_results_to_csv(all_fold_results: list, config: dict):
    """Save detailed results to CSV file"""
    output_dir = Path(config['output']['root_dir']) / config['current_experiment']
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save fold-level results
    results_df = pd.DataFrame(all_fold_results)
    results_df['fold'] = range(1, len(all_fold_results) + 1)
    
    output_path = output_dir / 'fold_results.csv'
    results_df.to_csv(output_path, index=False)
    print(f"\n   💾 Detailed results saved to: {output_path}")


def main():
    """Main experiment pipeline"""
    # Load configuration
    config_path = 'configs/note_config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    import logging
    from src.utils import setup_logger

    # Setup experiment logger
    log_dir = os.path.join(
        config['output']['root_dir'],
        config['current_experiment'],
        'logs'
    )
    logger = setup_logger(log_dir, config['current_experiment'])

    logger.info("="*70)
    logger.info(f"Experiment: {config['current_experiment']}")
    logger.info(f"Config: {config_path}")
    logger.info("="*70)    
    
    # Set random seed for reproducibility
    set_seed(config['random_seed'])
    
    # Get current experiment config
    current_exp = config['current_experiment']
    exp_config = config['experiments'][current_exp]
    
    print("\n" + "="*70)
    print(f"🚀 STROKE CLASSIFICATION - {current_exp.upper()}")
    print("="*70)
    print(f"   Model: {exp_config['checkpoint']}")
    print(f"   Max Length: {exp_config['max_length']}")
    print(f"   Batch Size: {exp_config['batch_size']}")
    print(f"   Learning Rate: {exp_config['learning_rate']}")
    print(f"   Epochs: {exp_config['epochs']}")
    
    # Load and prepare data
    df = load_and_prepare_data(config)
    
    # 5-Fold Cross-Validation
    print("\n" + "="*70)
    print("🔄 STARTING 5-FOLD CROSS-VALIDATION")
    print("="*70)
    
    skf = StratifiedKFold(
        n_splits=config['cv']['n_folds'],
        shuffle=True,
        random_state=config['cv']['random_state']
    )
    
    all_fold_results = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(df, df[config['data']['label_col']])):
        fold_id = fold + 1
        
        # Run single fold
        test_metrics = run_single_fold(
            fold_id=fold_id,
            train_idx=train_idx,
            test_idx=test_idx,
            df=df,
            config=config,
            exp_config=exp_config
        )
        
        all_fold_results.append(test_metrics)
    
    # Summarize results
    summarize_results(all_fold_results)
    
    # Save results
    if config['output'].get('save_metrics_csv', True):
        save_results_to_csv(all_fold_results, config)
    
    print("\n" + "="*70)
    print("✨ EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()