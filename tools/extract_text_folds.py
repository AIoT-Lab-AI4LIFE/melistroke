import pandas as pd
import numpy as np
import yaml
import os
import sys
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath('.'))

from src.text.preprocessor import TextPreprocessor

def main():
    print("🚀 STARTING: Extracting Folds from Text Experiment Logic...")
    
    # 1. Load Config cũ (để đảm bảo giống hệt tham số)
    config_path = 'configs/note_config.yaml'
    if not os.path.exists(config_path):
        print(f"❌ Error: Config file not found at {config_path}")
        return

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 2. Load Data
    print(f"   📂 Loading raw data...")
    print(f"      - Note: {config['data']['note_path']}")
    print(f"      - Tabular: {config['data']['tabular_path']}")
    
    df_note = pd.read_csv(config['data']['note_path'])
    df_tabular = pd.read_csv(config['data']['tabular_path'], 
                             usecols=[config['data']['id_col'], config['data']['label_col']])
    
    # 3. Merge (Inner Join giống run_note_experiments.py)
    df = df_note.merge(df_tabular, on=config['data']['id_col'], how='inner')
    print(f"   🔗 Initial Merged Size: {len(df)}")
    
    # 4. Filter Empty Notes (Logic COPY từ run_note_experiments.py)
    if config['data'].get('remove_empty_notes', True):
        cli_col = config['data']['clinical_col']
        rad_col = config['data']['radiology_col']
        
        has_clinical = df[cli_col].notna() & (df[cli_col].str.strip() != "")
        has_radiology = df[rad_col].notna() & (df[rad_col].str.strip() != "")
        
        df_filtered = df[has_clinical | has_radiology].reset_index(drop=True)
        removed = len(df) - len(df_filtered)
        print(f"   🗑️  Filtered empty notes: Removed {removed} rows.")
        df = df_filtered

    # 5. Combine & Filter Length (Logic COPY từ run_note_experiments.py)
    print("   🔧 Processing text (combining & checking length)...")
    preprocessor = TextPreprocessor(lowercase=True)
    
    df['combined_text'] = df.apply(
        lambda x: preprocessor.combine_notes(
            x[config['data']['clinical_col']], 
            x[config['data']['radiology_col']]
        ),
        axis=1
    )
    
    min_length = config['data'].get('min_text_length', 5)
    df['word_count'] = df['combined_text'].apply(lambda x: len(str(x).split()))
    
    initial_len = len(df)
    df = df[df['word_count'] >= min_length].reset_index(drop=True)
    print(f"   🗑️  Filtered short texts (<{min_length} words): Removed {initial_len - len(df)} rows.")
    print(f"   ✅ FINAL DATASET SIZE: {len(df)} (Should match your Text Experiment logs)")

    # 6. Re-create Splits (Tái tạo lại Fold)
    print("\n   🔄 Re-creating StratifiedKFold (Seed=42)...")
    
    skf = StratifiedKFold(
        n_splits=config['cv']['n_folds'],
        shuffle=True,
        random_state=config['cv']['random_state']
    )
    
    df['fold_id'] = -1
    target_col = config['data']['label_col']
    id_col = config['data']['id_col']
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(df, df[target_col])):
        fold_num = fold + 1
        df.loc[val_idx, 'fold_id'] = fold_num
        
        n_val = len(val_idx)
        n_pos = df.iloc[val_idx][target_col].sum()
        print(f"      - Fold {fold_num}: {n_val} samples (Pos: {n_pos})")

    # 7. Save Snapshot
    output_path = 'configs/text_folds_snapshot.csv'
    
    df_snapshot = df[[id_col, target_col, 'fold_id']]
    df_snapshot.to_csv(output_path, index=False)
    
    print("\n" + "="*50)
    print(f"💾 SAVED SNAPSHOT TO: {output_path}")
    print("="*50)
    print("⚠️  PLEASE CHECK: The 'FINAL DATASET SIZE' above must match exactly")
    print("    with the number of samples in your Text Experiment logs.")

if __name__ == "__main__":
    main()