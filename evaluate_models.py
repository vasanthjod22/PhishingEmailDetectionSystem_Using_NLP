import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')
import torch
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from predict_bert import BertPhishingPredictor
from src.prediction import Predictor as RFPredictor

def main():
    print("Loading data...")
    try:
        df = pd.read_csv('Phishing_Email.csv')
    except Exception as e:
        print(f"Could not load Phishing_Email.csv: {e}")
        return

    # Drop any rows with missing text or labels
    df = df.dropna(subset=['Email Text', 'Email Type'])
    
    print(f"Total emails in dataset: {len(df)}")
    
    # We evaluate on a 20% test split to match training process
    _, test_df = train_test_split(df, test_size=0.2, random_state=42)
    print(f"Evaluating on test split: {len(test_df)} emails\n")

    print("Loading Models...")
    bert_predictor = BertPhishingPredictor(model_dir='./bert_model', device='cuda' if torch.cuda.is_available() else 'cpu')
    rf_predictor = RFPredictor('working_phishing_model.pkl')
    
    # Convert labels: Phishing Email = 1, Safe Email = 0
    y_true = (test_df['Email Type'] == 'Phishing Email').astype(int).values
    texts = test_df['Email Text'].astype(str).tolist()
    
    print("Running Random Forest predictions...")
    rf_phishing_probs = []
    for i, text in enumerate(texts):
        if i > 0 and i % 1000 == 0:
            print(f"  RF progress: {i}/{len(texts)}")
        res = rf_predictor.predict_email(text)
        rf_phishing_probs.append(res['phishing_probability'])
        
    print("\nRunning BERT predictions...")
    bert_phishing_probs = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        if i > 0 and i % 1000 < batch_size:
            print(f"  BERT progress: {i}/{len(texts)}")
            
        batch_texts = texts[i:i+batch_size]
        
        encodings = bert_predictor.tokenizer(
            batch_texts, 
            max_length=128, 
            padding='max_length', 
            truncation=True, 
            return_tensors='pt'
        )
        input_ids = encodings['input_ids'].to(bert_predictor.device)
        attention_mask = encodings['attention_mask'].to(bert_predictor.device)
        
        with torch.no_grad():
            outputs = bert_predictor.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            temperature = 2.5
            probs = torch.nn.functional.softmax(logits / temperature, dim=1)
            
            # Index 1 is Phishing
            phishing_probs = probs[:, 1].cpu().numpy()
            bert_phishing_probs.extend(phishing_probs)
            
    # Combine and calculate
    bert_phishing_probs = np.array(bert_phishing_probs)
    rf_phishing_probs = np.array(rf_phishing_probs)
    
    # Fusion equation: 70% BERT, 30% RF
    fused_phishing_probs = (0.7 * bert_phishing_probs) + (0.3 * rf_phishing_probs)
    
    bert_acc = accuracy_score(y_true, bert_phishing_probs > 0.5)
    rf_acc = accuracy_score(y_true, rf_phishing_probs > 0.5)
    fused_acc = accuracy_score(y_true, fused_phishing_probs > 0.5)
    
    print("\n" + "="*50)
    print("REAL EVALUATION RESULTS (On 20% Test Set)")
    print("="*50)
    print(f"BERT Accuracy:          {bert_acc*100:.2f}%")
    print(f"Random Forest Accuracy: {rf_acc*100:.2f}%")
    print(f"Fused System Accuracy:  {fused_acc*100:.2f}%")
    print("="*50)

if __name__ == '__main__':
    main()
