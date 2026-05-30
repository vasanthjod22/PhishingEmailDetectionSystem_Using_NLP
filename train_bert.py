"""
BERT-based Phishing Email Detection - Training Pipeline
Uses bert-base-uncased with PyTorch and HuggingFace Transformers
"""

import os
import json
import numpy as np
import pandas as pd
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class PhishingEmailDataset(Dataset):
    """Custom Dataset for phishing emails"""
    
    def __init__(self, texts, labels, tokenizer, max_length=128):
        """
        Args:
            texts: List of email texts
            labels: List of labels (0=Safe, 1=Phishing)
            tokenizer: BERT tokenizer
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        
        # Tokenize with truncation and padding
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class BertPhishingClassifier:
    """BERT Phishing Email Classifier"""
    
    def __init__(self, model_name='bert-base-uncased', num_labels=2, device=None):
        """
        Args:
            model_name: HuggingFace model name
            num_labels: Number of output classes
            device: torch device ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        self.num_labels = num_labels
        
        logger.info(f"Using device: {self.device}")
        if self.device == 'cuda':
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Load tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels
        ).to(self.device)
    
    def prepare_data(self, csv_path, test_size=0.2, random_state=42):
        """
        Load and prepare data from CSV
        
        Args:
            csv_path: Path to CSV file
            test_size: Test/validation split ratio
            random_state: Random seed
            
        Returns:
            train_dataset, val_dataset
        """
        logger.info(f"Loading data from {csv_path}")
        df = pd.read_csv(csv_path)
        
        # Map email types to labels
        label_map = {'Phishing Email': 1, 'Safe Email': 0}
        df['Label'] = df['Email Type'].map(label_map)
        
        # Verify mapping
        if df['Label'].isna().any():
            raise ValueError(
                f"Unknown email types. Expected 'Phishing Email' or 'Safe Email'. "
                f"Found: {df['Email Type'].unique()}"
            )
        
        logger.info(f"Total samples: {len(df)}")
        logger.info(f"Phishing emails: {(df['Label'] == 1).sum()}")
        logger.info(f"Safe emails: {(df['Label'] == 0).sum()}")
        
        # Split data
        texts = df['Email Text'].values
        labels = df['Label'].values
        
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels
        )
        
        logger.info(f"Training set size: {len(train_texts)}")
        logger.info(f"Validation set size: {len(val_texts)}")
        
        # Create datasets
        train_dataset = PhishingEmailDataset(
            train_texts, train_labels, self.tokenizer
        )
        val_dataset = PhishingEmailDataset(
            val_texts, val_labels, self.tokenizer
        )
        
        return train_dataset, val_dataset
    
    def train(self, train_dataset, val_dataset, batch_size=16, epochs=3,
              learning_rate=2e-5, warmup_steps=0, output_dir='./bert_model'):
        """
        Train the BERT model
        
        Args:
            train_dataset: Training dataset
            val_dataset: Validation dataset
            batch_size: Batch size for training
            epochs: Number of epochs
            learning_rate: Learning rate
            warmup_steps: Warmup steps for scheduler
            output_dir: Directory to save model
        """
        # Create dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )
        
        # Optimizer and scheduler
        total_steps = len(train_loader) * epochs
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        logger.info(f"Total training steps: {total_steps}")
        logger.info(f"Learning rate: {learning_rate}")
        
        # Training loop
        best_val_f1 = 0.0
        training_history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': []
        }
        
        for epoch in range(epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch + 1}/{epochs}")
            logger.info(f"{'='*60}")
            
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss
                
                train_loss += loss.item()
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                
                optimizer.step()
                scheduler.step()
                
                if (batch_idx + 1) % 50 == 0:
                    logger.info(
                        f"Batch {batch_idx + 1}/{len(train_loader)}, "
                        f"Loss: {loss.item():.4f}"
                    )
            
            avg_train_loss = train_loss / len(train_loader)
            logger.info(f"Average Training Loss: {avg_train_loss:.4f}")
            training_history['train_loss'].append(avg_train_loss)
            
            # Validation phase
            val_loss, metrics = self._evaluate(val_loader)
            
            logger.info(f"Validation Loss: {val_loss:.4f}")
            logger.info(f"Validation Accuracy: {metrics['accuracy']:.4f}")
            logger.info(f"Validation Precision: {metrics['precision']:.4f}")
            logger.info(f"Validation Recall: {metrics['recall']:.4f}")
            logger.info(f"Validation F1 Score: {metrics['f1']:.4f}")
            
            training_history['val_loss'].append(val_loss)
            training_history['val_accuracy'].append(metrics['accuracy'])
            training_history['val_precision'].append(metrics['precision'])
            training_history['val_recall'].append(metrics['recall'])
            training_history['val_f1'].append(metrics['f1'])
            
            # Save best model
            if metrics['f1'] > best_val_f1:
                best_val_f1 = metrics['f1']
                self._save_model(output_dir)
                logger.info(f"✓ Model saved with F1 Score: {best_val_f1:.4f}")
        
        logger.info(f"\n{'='*60}")
        logger.info(f"Training Complete!")
        logger.info(f"Best Validation F1 Score: {best_val_f1:.4f}")
        logger.info(f"Model saved to: {output_dir}")
        logger.info(f"{'='*60}")
        
        return training_history
    
    def _evaluate(self, data_loader):
        """Evaluate model on validation set"""
        self.model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                loss = outputs.loss
                logits = outputs.logits
                
                val_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        avg_val_loss = val_loss / len(data_loader)
        
        metrics = {
            'accuracy': accuracy_score(all_labels, all_preds),
            'precision': precision_score(all_labels, all_preds, zero_division=0),
            'recall': recall_score(all_labels, all_preds, zero_division=0),
            'f1': f1_score(all_labels, all_preds, zero_division=0)
        }
        
        return avg_val_loss, metrics
    
    def _save_model(self, output_dir='./bert_model'):
        """Save model and tokenizer"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        # Save config
        config = {
            'model_name': self.model_name,
            'num_labels': self.num_labels,
            'label_map': {'Safe Email': 0, 'Phishing Email': 1}
        }
        with open(f'{output_dir}/config.json', 'w') as f:
            json.dump(config, f, indent=4)


def main():
    """Main training script"""
    # Configuration
    CSV_PATH = './Phishing_Email_Preprocessed.csv'
    MODEL_SAVE_DIR = './bert_model'
    BATCH_SIZE = 16
    EPOCHS = 4
    LEARNING_RATE = 2e-5
    WARMUP_STEPS = 500
    
    # Force GPU if available, otherwise CPU
    import os
    # Set CUDA environment variables for better compatibility
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    
    # Initialize classifier
    classifier = BertPhishingClassifier(
        model_name='bert-base-uncased',
        num_labels=2,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Prepare data
    train_dataset, val_dataset = classifier.prepare_data(CSV_PATH)
    
    # Train model
    history = classifier.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        output_dir=MODEL_SAVE_DIR
    )
    
    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(f'{MODEL_SAVE_DIR}/training_history.csv', index=False)
    logger.info(f"Training history saved to {MODEL_SAVE_DIR}/training_history.csv")


if __name__ == '__main__':
    main()
