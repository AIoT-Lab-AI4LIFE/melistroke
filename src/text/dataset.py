import torch
from torch.utils.data import Dataset
from typing import Dict
import pandas as pd

class StrokeNoteDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int):
        """
        Dataset for clinical notes with stroke labels
        
        Args:
            df: DataFrame with 'combined_text' and 'stroke_label' columns
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length for tokenization
        """
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Validate required columns
        required_cols = ['combined_text', 'stroke_label']
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get tokenized sample
        
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        row = self.df.iloc[idx]
        text = str(row['combined_text'])
        label = int(row['stroke_label'])
        
        # Tokenize with proper settings for BERT-style models
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
    
    def get_class_distribution(self) -> Dict[int, int]:
        """Get distribution of classes in dataset"""
        return self.df['stroke_label'].value_counts().to_dict()