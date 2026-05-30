"""
BERT-based Phishing Email Detection - Prediction Script
Load trained model and make predictions on new emails
"""

import json
import torch
import logging
from pathlib import Path
from transformers import BertTokenizer, BertForSequenceClassification

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class BertPhishingPredictor:
    """BERT Phishing Email Predictor"""
    
    def __init__(self, model_dir='./bert_model', device=None):
        """
        Initialize predictor with saved model
        
        Args:
            model_dir: Directory containing saved model and tokenizer
            device: torch device ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_dir = model_dir
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Loading model from {model_dir}")
        
        # Check if model directory exists
        if not Path(model_dir).exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}\n"
                f"Please train the model first using train_bert.py"
            )
        
        # Load tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_dir)
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        # Load config
        config_path = Path(model_dir) / 'config.json'
        if config_path.exists():
            with open(config_path, 'r') as f:
                self.config = json.load(f)
        else:
            self.config = {
                'label_map': {'Safe Email': 0, 'Phishing Email': 1}
            }
        
        # Reverse label map for predictions
        self.id_to_label = {
            v: k for k, v in self.config['label_map'].items()
        }
        
        logger.info("Model loaded successfully!")
    
    def predict(self, email_text, return_probabilities=True):
        """
        Predict if email is phishing
        
        Args:
            email_text: The email text to classify
            return_probabilities: If True, return probability scores
            
        Returns:
            dict with prediction, label, and probabilities
        """
        # Tokenize input
        encoding = self.tokenizer(
            email_text,
            max_length=128,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            logits = outputs.logits
            # Apply temperature scaling to prevent extreme confidence (overfitting smoothing)
            # Higher T = softer, more varied probabilities
            temperature = 2.5
            probabilities = torch.nn.functional.softmax(logits / temperature, dim=1)
        
        # Extract results
        pred_class = torch.argmax(logits, dim=1).item()
        pred_label = self.id_to_label.get(pred_class, 'Unknown')
        
        probs = probabilities[0].cpu().numpy()
        safe_prob = probs[0]
        phishing_prob = probs[1]
        
        result = {
            'prediction': pred_label,
            'is_phishing': pred_class == 1,
            'phishing_class': pred_class
        }
        
        if return_probabilities:
            result['safe_email_probability'] = float(safe_prob)
            result['phishing_email_probability'] = float(phishing_prob)
            result['confidence'] = float(max(safe_prob, phishing_prob))
        
        return result
    
    def predict_batch(self, email_texts, return_probabilities=True):
        """
        Predict multiple emails at once
        
        Args:
            email_texts: List of email texts
            return_probabilities: If True, return probability scores
            
        Returns:
            List of prediction dicts
        """
        predictions = []
        for email in email_texts:
            pred = self.predict(email, return_probabilities)
            predictions.append(pred)
        
        return predictions
    
    def predict_with_threshold(self, email_text, threshold=0.5):
        """
        Predict with custom confidence threshold
        
        Args:
            email_text: The email text to classify
            threshold: Confidence threshold (0.5-1.0)
            
        Returns:
            dict with prediction and confidence information
        """
        result = self.predict(email_text, return_probabilities=True)
        phishing_confidence = result['phishing_email_probability']
        
        if phishing_confidence >= threshold:
            result['decision'] = 'BLOCK (High confidence)',
            result['action'] = 'quarantine'
        elif phishing_confidence >= threshold * 0.7:
            result['decision'] = 'REVIEW (Medium confidence)',
            result['action'] = 'review'
        else:
            result['decision'] = 'ALLOW (Low confidence)',
            result['action'] = 'allow'
        
        return result


def demo_with_user_input(predictor):
    """Interactive demo for testing predictions"""
    print("\n" + "="*70)
    print("BERT Phishing Email Detector - Interactive Demo")
    print("="*70)
    print("Enter email text to classify (type 'quit' to exit)\n")
    
    while True:
        email_text = input("\nEnter email text:\n> ").strip()
        
        if email_text.lower() == 'quit':
            print("Exiting...")
            break
        
        if not email_text:
            print("Please enter valid email text.")
            continue
        
        # Make prediction
        result = predictor.predict_with_threshold(email_text, threshold=0.6)
        
        # Display results
        print("\n" + "-"*70)
        print("PREDICTION RESULTS:")
        print("-"*70)
        print(f"Classification: {result['prediction']}")
        print(f"Is Phishing: {'YES' if result['is_phishing'] else 'NO'}")
        print(f"Safe Email Probability: {result['safe_email_probability'][0]:.4f}")
        print(f"Phishing Email Probability: {result['phishing_email_probability'][0]:.4f}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Decision: {result['decision'][0]}")
        print(f"Recommended Action: {result['action'][0]}")
        print("-"*70)


def main():
    """Main prediction script"""
    import sys
    
    # Initialize predictor
    predictor = BertPhishingPredictor(model_dir='./bert_model')
    
    # Demo examples
    example_phishing = (
        "Dear Customer, Your account has been suspended due to suspicious activity. "
        "Click here immediately to verify your information and restore access. "
        "https://verify-account.com/login"
    )
    
    example_safe = (
        "Hi Sarah, Following up on our meeting yesterday. I've attached the Q4 "
        "financial report as discussed. Please review and let me know if you have "
        "any questions."
    )
    
    print("\n" + "="*70)
    print("BERT Phishing Email Detector - Example Predictions")
    print("="*70)
    
    print("\n" + "-"*70)
    print("Example 1: Phishing Email")
    print("-"*70)
    print(f"Text: {example_phishing}\n")
    
    result1 = predictor.predict_with_threshold(example_phishing, threshold=0.6)
    print(f"Prediction: {result1['prediction']}")
    print(f"Is Phishing: {'YES' if result1['is_phishing'] else 'NO'}")
    print(f"Phishing Probability: {result1['phishing_email_probability'][0]:.4f}")
    print(f"Decision: {result1['decision'][0]}")
    
    print("\n" + "-"*70)
    print("Example 2: Safe Email")
    print("-"*70)
    print(f"Text: {example_safe}\n")
    
    result2 = predictor.predict_with_threshold(example_safe, threshold=0.6)
    print(f"Prediction: {result2['prediction']}")
    print(f"Is Phishing: {'YES' if result2['is_phishing'] else 'NO'}")
    print(f"Phishing Probability: {result2['phishing_email_probability'][0]:.4f}")
    print(f"Decision: {result2['decision'][0]}")
    
    print("\n" + "="*70)
    
    # Interactive mode if user provides input
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        demo_with_user_input(predictor)
    else:
        print("\nTip: Run with --interactive flag for interactive testing:")
        print("python predict_bert.py --interactive")


if __name__ == '__main__':
    main()
