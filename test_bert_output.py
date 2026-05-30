import torch
from predict_bert import BertPhishingPredictor

predictor = BertPhishingPredictor(model_dir='./bert_model')

test_emails = [
    "Hey! Are we still on for lunch tomorrow? Let me know.", # Very Safe
    "URGENT: Your bank account has been compromised. Click here immediately to verify your identity: http://secure-bank-update.com" # Very Phishing
]

print("BERT Prediction Test Results:")
print("=" * 30)

for email in test_emails:
    result = predictor.predict(email, return_probabilities=True)
    print(f"Content: {email[:50]}...")
    print(f"Result: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Probabilities: {result['phishing_prob']:.4f} (Phishing) / {result['safe_prob']:.4f} (Safe)")
    print("-" * 30)
