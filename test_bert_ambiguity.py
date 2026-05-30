import torch
from predict_bert import BertPhishingPredictor

predictor = BertPhishingPredictor(model_dir='./bert_model')

test_emails = [
    "Hello.", # Ambiguous
    "Test 1, 2, 3", # Ambiguous
    "Meeting today.", # Ambiguous but might be safer
]

print("BERT Ambiguity Test Results:")
print("=" * 30)

for email in test_emails:
    result = predictor.predict(email, return_probabilities=True)
    print(f"Content: {email}")
    print(f"Result: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Phishing Prob: {result['phishing_email_probability']:.4f}")
    print("-" * 30)
