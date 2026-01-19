import yaml
import pandas as pd
import os
from tqdm import tqdm  # <--- Import tqdm
from src.utils import setup_logger, set_seed
from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.trainer import Trainer

def main():
    with open("configs/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    set_seed(config['data']['random_state'])
    logger = setup_logger(config['output']['log_dir'])
    logger.info("Initializing Project...")

    loader = DataLoader(config)
    X_train, X_test, y_train, y_test = loader.load_data()
    logger.info(f"Data Loaded. Train: {X_train.shape}, Test: {X_test.shape}")

    preprocessor = DataPreprocessor(X_train)
    trainer = Trainer(X_train, y_train, X_test, y_test, preprocessor, logger, config)

    results = []
    models = config['models_to_run']
    
    # THÊM TQDM Ở ĐÂY: Thanh tiến trình tổng thể (Ví dụ: Model 1/6, 2/6...)
    progress_bar = tqdm(models, desc="🏃 Overall Progress", unit="model")
    
    for model_name in progress_bar:
        progress_bar.set_postfix_str(f"Current: {model_name}") # Hiện tên model đang chạy
        try:
            metrics = trainer.run_experiment(model_name)
            metrics['Model'] = model_name
            results.append(metrics)
        except Exception as e:
            logger.error(f"Failed to run {model_name}: {e}", exc_info=True)

    # Save Results
    res_df = pd.DataFrame(results)
    cols = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    res_df = res_df[cols] if not res_df.empty else res_df
    
    os.makedirs(config['output']['result_dir'], exist_ok=True)
    res_df.to_csv(os.path.join(config['output']['result_dir'], "final_benchmark.csv"), index=False)
    
    logger.info("\n" + "="*50)
    logger.info("FINAL BENCHMARK RESULTS")
    logger.info("\n" + str(res_df))
    logger.info("="*50)

if __name__ == "__main__":
    main()