import yaml
import pandas as pd
import numpy as np
import os
import json
from src.data_loader import DataLoader
from src.utils import setup_logger, set_seed, calculate_metrics
from src.ensemble.oof_generator import OOFGenerator
from src.ensemble.strategies import (
    WeightedEnsemble, 
    StackingEnsemble,
    CalibratedEnsemble,
    GreedyEnsembleSelector
)
from datetime import datetime


def main():
    # Load config
    with open("configs/config.yaml") as f: 
        base_config = yaml.safe_load(f)
    with open("configs/config_ensemble.yaml") as f:
        ensemble_config = yaml.safe_load(f)
    
    config = {**base_config, **ensemble_config}
    
    set_seed(config['cv_strategy']['random_state'])
    logger = setup_logger(config['output']['log_dir'])
    
    # Tạo thư mục output
    ensemble_dir = os.path.join(config['output']['result_dir'], 'ensemble')
    os.makedirs(ensemble_dir, exist_ok=True)
    
    # Dictionary lưu tất cả kết quả
    all_results = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'config': config['ensemble'],
        'diversity_analysis': {},
        'model_selection': {},
        'single_models': {},
        'weighted_ensemble': {},
        'stacking_ensemble': {},
        'comparison': {}
    }
    
    logger.info("="*80)
    logger.info("🚀 ENSEMBLE BENCHMARK - SOTA VERSION")
    logger.info("="*80)
    
    # 1. Load Data
    loader = DataLoader(config)
    X_base, y_base = loader.load_data()
    folds = None
    
    # === FAIRNESS FIX: align với text folds snapshot nếu có ===
    SNAPSHOT_PATH = "configs/text_folds_snapshot.csv"
    if os.path.exists(SNAPSHOT_PATH):
        df_snapshot = pd.read_csv(SNAPSHOT_PATH)
        logger.info(f"   📖 Loaded snapshot folds: {len(df_snapshot)} rows")
        
        # Đọc lại data gốc để lấy hadm_id và ghép fold_id
        df_full = pd.read_csv(loader.data_path)
        df_full.replace([np.inf, -np.inf], np.nan, inplace=True)
        
        df_merged = df_full.merge(df_snapshot[['hadm_id', 'fold_id']], on='hadm_id', how='inner')
        logger.info(f"   ✅ Aligned ensemble dataset size: {len(df_merged)}")
        
        folds = df_merged['fold_id'].values
        cols_to_drop = loader.drop_cols + ['fold_id', 'hadm_id', loader.target_col]
        X = df_merged.drop(columns=[c for c in cols_to_drop if c in df_merged.columns], errors='ignore')
        y = df_merged[loader.target_col]
        
        # Cho phép override model_dir để dùng models train trên snapshot
        default_model_dir = config['ensemble'].get('model_dir') or "./results_tabular_filter_data/models"
        config['ensemble']['model_dir'] = default_model_dir
        logger.info(f"   📦 Using base models from: {config['ensemble']['model_dir']}")
    else:
        logger.warning(f"Snapshot not found at {SNAPSHOT_PATH}, falling back to standard StratifiedKFold.")
        X, y = X_base, y_base
        default_model_dir = config['ensemble'].get('model_dir') or os.path.join(config['output']['result_dir'], 'models')
        config['ensemble']['model_dir'] = default_model_dir
        logger.info(f"   📦 Using base models from: {config['ensemble']['model_dir']}")
    
    # 2. Generate OOF predictions
    oof_gen = OOFGenerator(X, y, logger, config, folds=folds)
    all_folds_data = oof_gen.get_fold_predictions()
    
    # ============================================
    # DIVERSITY ANALYSIS
    # ============================================
    if config['ensemble']['diversity_analysis']['enable']:
        logger.info("\n" + "="*80)
        logger.info("📊 DIVERSITY ANALYSIS")
        logger.info("="*80)
        
        # Gộp OOF để tính diversity
        models = [k for k in all_folds_data[0].keys() if k != 'y_true']
        full_oof = pd.DataFrame({
            m: np.concatenate([f[m] for f in all_folds_data]) 
            for m in models
        })
        full_y = np.concatenate([f['y_true'] for f in all_folds_data])
        
        # Import diversity calculator
        from src.ensemble.strategies import EnsembleStrategy
        diversity_calc = EnsembleStrategy(logger, config)
        div_metrics = diversity_calc.calculate_diversity_metrics(full_oof, full_y)
        
        logger.info(f"   Average Correlation: {div_metrics['avg_correlation']:.4f}")
        logger.info(f"   Average Q-Statistic: {div_metrics['avg_q_statistic']:.4f}")
        logger.info(f"   Average Disagreement: {div_metrics['avg_disagreement']:.4f}")
        logger.info("\n   Correlation Matrix:")
        logger.info(div_metrics['correlation_matrix'].to_string())
        
        # Lưu kết quả diversity
        all_results['diversity_analysis'] = {
            'avg_correlation': float(div_metrics['avg_correlation']),
            'avg_q_statistic': float(div_metrics['avg_q_statistic']),
            'avg_disagreement': float(div_metrics['avg_disagreement']),
            'correlation_matrix': div_metrics['correlation_matrix'].to_dict()
        }
        
        # Lưu correlation matrix ra CSV
        corr_path = os.path.join(ensemble_dir, 'correlation_matrix.csv')
        div_metrics['correlation_matrix'].to_csv(corr_path)
        logger.info(f"\n   💾 Saved correlation matrix to {corr_path}")
        
        # Filter highly correlated models
        corr_threshold = config['ensemble']['diversity_analysis']['correlation_threshold']
        corr_matrix = div_metrics['correlation_matrix']
        
        to_remove = set()
        for i in range(len(models)):
            for j in range(i+1, len(models)):
                if corr_matrix.iloc[i, j] > corr_threshold:
                    # Loại model có AUC thấp hơn
                    auc_i = roc_auc_score(full_y, full_oof[models[i]])
                    auc_j = roc_auc_score(full_y, full_oof[models[j]])
                    if auc_i < auc_j:
                        to_remove.add(models[i])
                    else:
                        to_remove.add(models[j])
        
        if to_remove:
            logger.info(f"\n   ⚠️ Removing highly correlated models: {to_remove}")
            config['ensemble']['selected_models'] = [m for m in models if m not in to_remove]
            all_results['diversity_analysis']['removed_models'] = list(to_remove)
        else:
            logger.info("\n   ✅ No highly correlated models found")
            all_results['diversity_analysis']['removed_models'] = []
    
    # ============================================
    # GREEDY MODEL SELECTION
    # ============================================
    if config['ensemble']['model_selection']['greedy_selection']['enable']:
        logger.info("\n" + "="*80)
        logger.info("🎯 GREEDY MODEL SELECTION")
        logger.info("="*80)
        
        selector = GreedyEnsembleSelector(logger, config)
        selected_models = selector.select(all_folds_data, metric='auc')
        
        # Update config to use only selected models
        config['ensemble']['selected_models'] = selected_models
        
        # Lưu kết quả selection
        all_results['model_selection'] = {
            'method': 'greedy',
            'selected_models': selected_models,
            'n_selected': len(selected_models)
        }
    
    # ============================================
    # CALIBRATION
    # ============================================
    calibrated_folds_data = all_folds_data
    
    if config['ensemble']['calibration']['enable']:
        logger.info("\n" + "="*80)
        logger.info("🎯 CALIBRATING PREDICTIONS")
        logger.info("="*80)
        
        method = config['ensemble']['calibration']['method']
        calibrated_folds_data = []
        
        for fold_id, fold_data in enumerate(all_folds_data):
            models = [k for k in fold_data.keys() if k != 'y_true']
            oof_df = pd.DataFrame({m: fold_data[m] for m in models})
            y_true = fold_data['y_true']
            
            calibrator = CalibratedEnsemble(logger, method=method)
            calibrator.fit(oof_df, y_true)
            calibrated_df = calibrator.transform(oof_df)
            
            # Reconstruct fold_data với predictions đã calibrate
            new_fold_data = {m: calibrated_df[m].values for m in models}
            new_fold_data['y_true'] = y_true
            calibrated_folds_data.append(new_fold_data)
        
        logger.info(f"   ✅ Calibration completed using {method}")
    
    # ============================================
    # WEIGHTED ENSEMBLE
    # ============================================
    if config['ensemble']['weighted']['enable']:
        logger.info("\n" + "="*80)
        logger.info("⚖️ WEIGHTED ENSEMBLE")
        logger.info("="*80)
        
        averaging_methods = config['ensemble']['weighted'].get('averaging', ['arithmetic'])
        
        for avg_method in averaging_methods:
            logger.info(f"\n--- Method: {avg_method.upper()} ---")
            
            we = WeightedEnsemble(logger, config)
            we.fit(calibrated_folds_data)
            
            we_metrics_list = []
            for fold_id, fold_data in enumerate(calibrated_folds_data):
                models = config['ensemble']['selected_models']
                fold_df = pd.DataFrame({m: fold_data[m] for m in models if m in fold_data})
                y_fold_true = fold_data['y_true']
                
                y_prob = we.predict(fold_df, averaging=avg_method)
                y_pred = (y_prob >= 0.5).astype(int)
                
                metrics = calculate_metrics(y_fold_true, y_pred, y_prob)
                we_metrics_list.append(metrics)
            
            report_results(logger, f"WEIGHTED ({avg_method})", we_metrics_list)
            
            we_summary = report_results(logger, f"WEIGHTED ({avg_method})", we_metrics_list)
            # Lưu vào all_results để sau này append vào summary CSV
            all_results['weighted_ensemble'][avg_method] = {
                'metrics': {
                    k: {'mean': we_summary[k], 'std': np.std([m[k] for m in we_metrics_list])}
                    for k in we_summary
                }
            }
            # Optional: lưu thêm fold-level nếu cần
            all_results['weighted_ensemble'][avg_method]['per_fold'] = we_metrics_list

            # Save weights
            save_weights(config, we.global_weights, we.models, f"weighted_{avg_method}", 
            ensemble_dir, threshold=we.optimal_threshold)

    
    # ============================================
    # STACKING ENSEMBLE
    # ============================================
    if config['ensemble']['stacking']['enable']:
        logger.info("\n" + "="*80)
        logger.info("🏗️ STACKING ENSEMBLE")
        logger.info("="*80)
        
        stacker = StackingEnsemble(logger, config)
        stacker.fit(calibrated_folds_data)
        
        st_metrics_list = []
        for fold_id, fold_data in enumerate(calibrated_folds_data):
            models = config['ensemble']['selected_models']
            fold_df = pd.DataFrame({m: fold_data[m] for m in models if m in fold_data})
            y_fold_true = fold_data['y_true']
            
            y_prob = stacker.predict(fold_df)
            y_pred = (y_prob >= 0.5).astype(int)
            
            metrics = calculate_metrics(y_fold_true, y_pred, y_prob)
            st_metrics_list.append(metrics)
        
        report_results(logger, "STACKING ENSEMBLE", st_metrics_list)

        # === THÊM ĐOẠN NÀY ===
        st_summary = report_results(logger, "STACKING ENSEMBLE", st_metrics_list)
        # Lưu vào all_results để append vào summary CSV và dùng trong comparison
        all_results['stacking_ensemble'] = {
            'metrics': {
                k: {'mean': st_summary[k], 'std': np.std([m[k] for m in st_metrics_list])}
                for k in st_summary
            }
        }
        # Optional: lưu per_fold
        all_results['stacking_ensemble']['per_fold'] = st_metrics_list
        
        # Save stacking model
        import joblib
        model_path = os.path.join(config['output']['result_dir'], 'models', 'stacking_ensemble.joblib')
        joblib.dump(stacker, model_path)
        logger.info(f"   💾 Saved stacking ensemble to {model_path}")
    
    # ============================================
    # COMPARISON WITH BEST SINGLE MODEL
    # ============================================
    logger.info("\n" + "="*80)
    logger.info("📈 COMPARISON: ENSEMBLE vs BEST SINGLE MODEL")
    logger.info("="*80)
    
    # Tính performance của từng model đơn lẻ
    models = config['ensemble']['selected_models']
    single_model_results = {}
    
    for model_name in models:
        metrics_list = []
        for fold_data in calibrated_folds_data:
            if model_name in fold_data:
                y_true = fold_data['y_true']
                y_prob = fold_data[model_name]
                y_pred = (y_prob >= 0.5).astype(int)
                metrics = calculate_metrics(y_true, y_pred, y_prob)
                metrics_list.append(metrics)
        
        if metrics_list:
            avg_metrics = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
            std_metrics = {k: np.std([m[k] for m in metrics_list]) for k in metrics_list[0].keys()}
            single_model_results[model_name] = {
                'mean': avg_metrics,
                'std': std_metrics,
                'per_fold': metrics_list
            }
    
    # Lưu single model results
    all_results['single_models'] = single_model_results
    
    # Show comparison
    logger.info("\n   Single Model Performance:")
    for model_name, results in single_model_results.items():
        metrics = results['mean']
        logger.info(f"   {model_name:20s}: AUC={metrics['AUC']:.4f}, F1={metrics['F1-Score']:.4f}")
    
    best_single_model = max(single_model_results.items(), key=lambda x: x[1]['mean']['AUC'])
    logger.info(f"\n   🏆 Best Single Model: {best_single_model[0]} (AUC={best_single_model[1]['mean']['AUC']:.4f})")
    
    # Comparison summary
    all_results['comparison'] = {
        'best_single_model': {
            'name': best_single_model[0],
            'metrics': best_single_model[1]['mean']
        }
    }
    
    # So sánh ensemble vs best single
    if 'arithmetic' in all_results['weighted_ensemble']:
        we_auc = all_results['weighted_ensemble']['arithmetic']['metrics']['AUC']['mean']
        we_f1 = all_results['weighted_ensemble']['arithmetic']['metrics']['F1-Score']['mean']
        improvement_auc = ((we_auc - best_single_model[1]['mean']['AUC']) / 
                          best_single_model[1]['mean']['AUC'] * 100)
        improvement_f1 = ((we_f1 - best_single_model[1]['mean']['F1-Score']) / 
                         best_single_model[1]['mean']['F1-Score'] * 100)
        
        logger.info(f"\n   📊 Weighted Ensemble vs Best Single:")
        logger.info(f"      AUC improvement: {improvement_auc:+.2f}%")
        logger.info(f"      F1 improvement: {improvement_f1:+.2f}%")
        
        all_results['comparison']['weighted_vs_single'] = {
            'auc_improvement_pct': float(improvement_auc),
            'f1_improvement_pct': float(improvement_f1)
        }
    
    if 'metrics' in all_results['stacking_ensemble']:
        st_auc = all_results['stacking_ensemble']['metrics']['AUC']['mean']
        st_f1 = all_results['stacking_ensemble']['metrics']['F1-Score']['mean']
        improvement_auc = ((st_auc - best_single_model[1]['mean']['AUC']) / 
                          best_single_model[1]['mean']['AUC'] * 100)
        improvement_f1 = ((st_f1 - best_single_model[1]['mean']['F1-Score']) / 
                         best_single_model[1]['mean']['F1-Score'] * 100)
        
        logger.info(f"\n   📊 Stacking Ensemble vs Best Single:")
        logger.info(f"      AUC improvement: {improvement_auc:+.2f}%")
        logger.info(f"      F1 improvement: {improvement_f1:+.2f}%")
        
        all_results['comparison']['stacking_vs_single'] = {
            'auc_improvement_pct': float(improvement_auc),
            'f1_improvement_pct': float(improvement_f1)
        }
    
    # ============================================
    # SAVE ALL RESULTS
    # ============================================
    
    # 1. Save detailed JSON
    json_path = os.path.join(ensemble_dir, 'ensemble_results_detailed.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"\n   💾 Saved detailed results to {json_path}")
    
    # 2. Save summary CSV
    summary_data = []
    
    # Single models
    for model_name, results in single_model_results.items():
        row = {
            'Model': model_name,
            'Type': 'Single',
            **{k: results['mean'][k] for k in results['mean'].keys()},
            **{f'{k}_Std': results['std'][k] for k in results['std'].keys()}
        }
        summary_data.append(row)
    
    # Weighted ensembles
    for method, results in all_results['weighted_ensemble'].items():
        row = {
            'Model': f'Weighted_{method}',
            'Type': 'Ensemble',
            **{k: v['mean'] for k, v in results['metrics'].items()},
            **{f'{k}_Std': v['std'] for k, v in results['metrics'].items()}
        }
        summary_data.append(row)
    
    # Stacking
    if 'metrics' in all_results['stacking_ensemble']:
        row = {
            'Model': 'Stacking',
            'Type': 'Ensemble',
            **{k: v['mean'] for k, v in all_results['stacking_ensemble']['metrics'].items()},
            **{f'{k}_Std': v['std'] for k, v in all_results['stacking_ensemble']['metrics'].items()}
        }
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    csv_path = os.path.join(ensemble_dir, 'ensemble_summary.csv')
    summary_df.to_csv(csv_path, index=False)
    logger.info(f"   💾 Saved summary CSV to {csv_path}")
    
    # 3. Save best ensemble predictions (OOF)
    if 'arithmetic' in all_results['weighted_ensemble']:
        best_ensemble_name = 'weighted_arithmetic'
        logger.info(f"\n   💾 Saving OOF predictions for {best_ensemble_name}...")
        
        # Recreate predictions
        we = WeightedEnsemble(logger, config)
        we.fit(calibrated_folds_data)
        
        oof_predictions = []
        oof_true_labels = []
        oof_indices = []
        
        idx_offset = 0
        for fold_id, fold_data in enumerate(calibrated_folds_data):
            models = config['ensemble']['selected_models']
            fold_df = pd.DataFrame({m: fold_data[m] for m in models if m in fold_data})
            y_fold_true = fold_data['y_true']
            
            y_prob = we.predict(fold_df, averaging='arithmetic')
            
            oof_predictions.extend(y_prob)
            oof_true_labels.extend(y_fold_true)
            oof_indices.extend(range(idx_offset, idx_offset + len(y_fold_true)))
            idx_offset += len(y_fold_true)
        
        oof_df = pd.DataFrame({
            'index': oof_indices,
            'y_true': oof_true_labels,
            'y_prob': oof_predictions,
            'y_pred': (np.array(oof_predictions) >= we.optimal_threshold).astype(int)
        })
        
        oof_path = os.path.join(ensemble_dir, f'{best_ensemble_name}_oof_predictions.csv')
        oof_df.to_csv(oof_path, index=False)
        logger.info(f"   💾 Saved OOF predictions to {oof_path}")
    
    logger.info("\n" + "="*80)
    logger.info("✅ ENSEMBLE BENCHMARK COMPLETED")
    logger.info("="*80)


def report_results(logger, name, metrics_list):
    """Report mean ± std của metrics"""
    logger.info(f"\n🏆 {name} RESULTS (Mean ± Std over {len(metrics_list)} Folds):")
    
    summary = {}
    for key in metrics_list[0].keys():
        vals = [m[key] for m in metrics_list]
        mean_v, std_v = np.mean(vals), np.std(vals)
        summary[key] = mean_v
        logger.info(f"   {key:<15}: {mean_v:.4f} ± {std_v:.4f}")
    
    return summary


def save_weights(config, weights, models, method_name, ensemble_dir, threshold=None):
    """Lưu weights ra file JSON"""
    weights_dict = {
        'method': method_name,
        'weights': {m: float(w) for m, w in zip(models, weights)},
        'models': models,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    if threshold is not None:
        weights_dict['optimal_threshold'] = float(threshold)
    
    weights_path = os.path.join(ensemble_dir, f'{method_name}_weights.json')
    
    with open(weights_path, 'w') as f:
        json.dump(weights_dict, f, indent=2)
    

if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    
    from sklearn.metrics import roc_auc_score
    main()
