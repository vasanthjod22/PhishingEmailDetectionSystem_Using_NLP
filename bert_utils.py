"""
BERT Phishing Detector - Utility Module
Reusable components for integration and batch processing
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Union
from predict_bert import BertPhishingPredictor


class PhishingDetectionPipeline:
    """
    Complete pipeline for processing emails through BERT classifier
    Includes batch processing, threshold tuning, and export utilities
    """
    
    def __init__(self, model_dir='./bert_model', safe_threshold=0.5):
        """
        Args:
            model_dir: Path to saved BERT model
            safe_threshold: Confidence threshold (0.5-1.0)
        """
        self.predictor = BertPhishingPredictor(model_dir=model_dir)
        self.safe_threshold = safe_threshold
    
    def process_csv(self, csv_path: str, email_column='Email Text',
                    output_path=None):
        """
        Process entire CSV file and add predictions
        
        Args:
            csv_path: Path to input CSV
            email_column: Name of email text column
            output_path: Path to save results (optional)
            
        Returns:
            DataFrame with predictions added
        """
        print(f"Loading {csv_path}...")
        df = pd.read_csv(csv_path)
        
        print(f"Processing {len(df)} emails...")
        predictions = []
        
        for idx, email in enumerate(df[email_column]):
            if idx % 100 == 0:
                print(f"  Progress: {idx}/{len(df)}")
            
            result = self.predictor.predict(email, return_probabilities=True)
            predictions.append(result)
        
        # Convert to DataFrame
        pred_df = pd.DataFrame(predictions)
        result_df = pd.concat([df, pred_df], axis=1)
        
        # Save if requested
        if output_path:
            result_df.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")
        
        return result_df
    
    def get_summary_stats(self, predictions_df: pd.DataFrame):
        """Get summary statistics from prediction results"""
        total = len(predictions_df)
        phishing = (predictions_df['is_phishing']).sum()
        safe = total - phishing
        avg_confidence = predictions_df['confidence'].mean()
        
        return {
            'total_emails': total,
            'phishing_count': int(phishing),
            'phishing_percentage': float(phishing / total * 100),
            'safe_count': int(safe),
            'safe_percentage': float(safe / total * 100),
            'avg_confidence': float(avg_confidence),
            'min_confidence': float(predictions_df['confidence'].min()),
            'max_confidence': float(predictions_df['confidence'].max())
        }
    
    def get_risky_emails(self, predictions_df: pd.DataFrame,
                        confidence_threshold=0.7):
        """
        Filter emails with high phishing confidence
        
        Args:
            predictions_df: DataFrame with predictions
            confidence_threshold: Min confidence to flag as risky
            
        Returns:
            DataFrame of risky emails
        """
        risky = predictions_df[
            (predictions_df['is_phishing'] == True) &
            (predictions_df['confidence'] >= confidence_threshold)
        ].copy()
        
        risky = risky.sort_values('confidence', ascending=False)
        return risky
    
    def export_report(self, predictions_df: pd.DataFrame, output_dir='./reports'):
        """Generate comprehensive report"""
        Path(output_dir).mkdir(exist_ok=True)
        
        # Summary stats
        stats = self.get_summary_stats(predictions_df)
        
        with open(f'{output_dir}/summary.json', 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Confidence distribution
        conf_stats = {
            'by_class': {
                'phishing_avg_confidence': float(
                    predictions_df[predictions_df['is_phishing']][
                        'confidence'
                    ].mean()
                ),
                'safe_avg_confidence': float(
                    predictions_df[~predictions_df['is_phishing']][
                        'confidence'
                    ].mean()
                )
            }
        }
        
        with open(f'{output_dir}/confidence_stats.json', 'w') as f:
            json.dump(conf_stats, f, indent=2)
        
        # Risky emails
        risky = self.get_risky_emails(predictions_df, 0.8)
        risky.to_csv(f'{output_dir}/high_risk_emails.csv', index=False)
        
        print(f"Reports saved to {output_dir}/")
        print(f"  - summary.json: Overall statistics")
        print(f"  - confidence_stats.json: Confidence breakdown")
        print(f"  - high_risk_emails.csv: Flagged emails")


def compare_threshold_policies(predictions_df: pd.DataFrame):
    """
    Analyze email classification under different threshold policies
    
    Args:
        predictions_df: DataFrame with predictions
        
    Returns:
        DataFrame comparing policies
    """
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    results = []
    
    for thresh in thresholds:
        blocked = (
            (predictions_df['is_phishing'] == True) &
            (predictions_df['confidence'] >= thresh)
        ).sum()
        
        allowed = len(predictions_df) - blocked
        false_positive_risk = 0  # Would need labeled validation data
        
        results.append({
            'threshold': thresh,
            'emails_blocked': int(blocked),
            'emails_allowed': int(allowed),
            'block_percentage': float(blocked / len(predictions_df) * 100)
        })
    
    return pd.DataFrame(results)


def create_deployment_bundle(model_dir='./bert_model',
                             output_dir='./deployment'):
    """
    Create a deployment-ready bundle with model and utilities
    
    Args:
        model_dir: Path to trained model
        output_dir: Where to save bundle
    """
    Path(output_dir).mkdir(exist_ok=True)
    
    # Copy model files
    import shutil
    model_path = Path(model_dir)
    
    for file in model_path.glob('*'):
        if file.is_file():
            shutil.copy(file, f'{output_dir}/{file.name}')
    
    # Create README
    readme = """# BERT Phishing Detector - Deployment Bundle

## Usage

```python
from predict_bert import BertPhishingPredictor

predictor = BertPhishingPredictor(model_dir='./')
result = predictor.predict("Your email text here")
print(result['prediction'])
```

## Files
- pytorch_model.bin: Fine-tuned model weights
- config.json: Model configuration
- vocab.txt: BERT vocabulary
- All other files needed for tokenization

## Size
~500 MB (can be compressed)

## Python Requirements
- torch >= 2.0.0
- transformers >= 4.30.0
"""
    
    with open(f'{output_dir}/README.md', 'w') as f:
        f.write(readme)
    
    print(f"Deployment bundle created at {output_dir}/")


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == '__main__':
    print("BERT Phishing Detection - Utility Module")
    print("=" * 60)
    
    # Example 1: Process CSV
    print("\n1. Processing CSV file...")
    pipeline = PhishingDetectionPipeline(model_dir='./bert_model')
    
    # Uncomment to process your data:
    # df = pipeline.process_csv(
    #     csv_path='new_emails.csv',
    #     email_column='Email Text',
    #     output_path='predictions.csv'
    # )
    
    # Example 2: Get statistics
    print("\n2. Get summary statistics...")
    # stats = pipeline.get_summary_stats(df)
    # print(f"Total emails: {stats['total_emails']}")
    # print(f"Phishing: {stats['phishing_percentage']:.1f}%")
    # print(f"Safe: {stats['safe_percentage']:.1f}%")
    
    # Example 3: Compare thresholds
    print("\n3. Threshold policy comparison:")
    print("(Would compare different confidence thresholds)")
    
    # Example 4: Create deployment bundle
    print("\n4. Creating deployment bundle...")
    # create_deployment_bundle(
    #     model_dir='./bert_model',
    #     output_dir='./bert_model_deployment'
    # )
    
    print("\nUtility module ready for integration!")
