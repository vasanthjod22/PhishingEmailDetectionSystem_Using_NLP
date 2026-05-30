# src/bert_predictor.py
"""
BERT-based predictor for phishing email detection.
Loads a fine-tuned DistilBERT model and runs inference.
"""

import os
os.environ["USE_TF"] = "0"

import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification


class BERTPredictor:
    """Predicts whether an email is phishing or safe using fine-tuned DistilBERT."""

    def __init__(self, model_path: str):
        """
        Args:
            model_path: Path to the directory containing the saved
                        DistilBERT model and tokenizer.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
        self.model = DistilBertForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        # Label mapping (must match training)
        self.id2label = {0: "Phishing Email", 1: "Safe Email"}

    def predict_email(self, email_text: str) -> dict:
        """
        Predict whether a single email is phishing or safe.

        Returns:
            dict with keys: prediction, confidence, phishing_probability,
            safe_probability
        """
        # Tokenise
        inputs = self.tokenizer(
            email_text,
            return_tensors="pt",
            truncation=True,
            max_length=256,
            padding=True,
        ).to(self.device)

        # Inference (no gradient computation)
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Softmax over the 2-class logits → [P(phishing), P(safe)]
        probs = torch.softmax(outputs.logits, dim=1)[0].cpu()

        phishing_prob = float(probs[0])
        safe_prob = float(probs[1])
        is_phishing = phishing_prob > safe_prob
        prediction = "Phishing Email" if is_phishing else "Safe Email"
        confidence = float(probs.max())

        return {
            "prediction": prediction,
            "confidence": confidence,
            "phishing_probability": phishing_prob,
            "safe_probability": safe_prob,
        }
