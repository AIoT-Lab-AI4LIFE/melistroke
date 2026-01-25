import re
from typing import Optional

class TextPreprocessor:
    def __init__(self, lowercase: bool = True):
        """
        Initialize preprocessor with configurable options
        
        Args:
            lowercase: Whether to convert text to lowercase
        """
        self.lowercase = lowercase
        
        # Regex patterns for MIMIC-IV note cleaning
        self.clean_patterns = [
            # De-identification markers: [** ... **]
            (r'\[\*\*[^\]]*\*\*\]', '[MASK]'),
            
            # Remove excessive underscores/dashes (often used as separators)
            (r'_{3,}', ' '),
            (r'-{3,}', ' '),
            
            # Remove excessive newlines/whitespace
            (r'\n+', ' '),
            (r'\s+', ' '),
            
            # Remove special characters but keep medical abbreviations
            (r'[^\w\s\.\,\:\;\-\/\(\)\[\]]', ' '),
        ]
    
    def clean(self, text: Optional[str]) -> str:
        """
        Clean individual text field
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        if not text or not isinstance(text, str) or text.strip() == "":
            return ""
        
        # Apply lowercase if configured
        if self.lowercase:
            text = text.lower()
        
        # Apply cleaning patterns
        for pattern, replacement in self.clean_patterns:
            text = re.sub(pattern, replacement, text)
        
        return text.strip()
    
    def combine_notes(self, clinical: Optional[str], radiology: Optional[str]) -> str:
        """
        Combine clinical and radiology notes with structural markers
        
        Args:
            clinical: Clinical history note
            radiology: Radiology report
            
        Returns:
            Combined text with section markers for better model understanding
        """
        # Clean both texts
        cli_clean = self.clean(clinical)
        rad_clean = self.clean(radiology)
        
        # Handle empty cases with informative placeholders
        cli_text = cli_clean if cli_clean else "no clinical history"
        rad_text = rad_clean if rad_clean else "no radiology report"
        
        # Combine with clear section markers (helps BERT understand structure)
        combined = f"clinical: {cli_text} [SEP] radiology: {rad_text}"
        
        return combined
    
    def get_text_stats(self, text: str) -> dict:
        """
        Get statistics about processed text (useful for debugging/analysis)
        
        Args:
            text: Processed text
            
        Returns:
            Dictionary with text statistics
        """
        words = text.split()
        return {
            'word_count': len(words),
            'char_count': len(text),
            'has_clinical': 'clinical:' in text and 'no clinical history' not in text,
            'has_radiology': 'radiology:' in text and 'no radiology report' not in text,
        }