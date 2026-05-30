# src/prediction.py

import joblib
from scipy.sparse import hstack


class Predictor:
    def __init__(self, bundle_path):
        """
        bundle_path: path to a single .pkl containing
        {
            'model': ...,
            'vectorizer': ...,
            'scaler': ...
        }
        """
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.vectorizer = bundle["vectorizer"]
        self.scaler = bundle["scaler"]

    def extract_numerical_features(self, email_text):
        """Extract the same 8 numerical features used during training."""
        text_length = len(email_text)
        word_count = len(email_text.split())
        exclamation_count = email_text.count("!")
        question_count = email_text.count("?")

        uppercase_ratio = (
            sum(c.isupper() for c in email_text) / len(email_text)
            if len(email_text) > 0
            else 0
        )

        email_lower = email_text.lower()
        has_url = 1 if any(x in email_lower for x in ["http", "www", ".com"]) else 0
        has_email = 1 if "@" in email_text else 0

        suspicious_keywords = [
            "urgent", "verify", "click", "free",
            "winner", "prize", "congratulations",
        ]
        suspicious_count = sum(
            1 for word in suspicious_keywords if word in email_lower
        )

        return [
            text_length,
            word_count,
            exclamation_count,
            question_count,
            uppercase_ratio,
            has_url,
            has_email,
            suspicious_count,
        ]

    def predict_email(self, email_text: str):
        # Text features via TF-IDF
        text_vector = self.vectorizer.transform([email_text])

        # Numerical features (same 8 as training)
        num_features = self.extract_numerical_features(email_text)
        num_scaled = self.scaler.transform([num_features])

        # Combine text + numerical features
        combined = hstack([text_vector, num_scaled])

        # Predict
        prob = self.model.predict_proba(combined)[0]
        # prob[0] = Phishing probability, prob[1] = Safe probability
        prediction = "Phishing Email" if prob[0] > prob[1] else "Safe Email"

        return {
            "prediction": prediction,
            "confidence": float(max(prob)),
            "phishing_probability": float(prob[0]),
            "safe_probability": float(prob[1]),
        }
