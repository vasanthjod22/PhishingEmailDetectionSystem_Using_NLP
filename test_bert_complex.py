import torch
from predict_bert import BertPhishingPredictor

predictor = BertPhishingPredictor(model_dir='./bert_model')

test_emails = [
    # Safe Business
    "Dear Team, Please review the attached quarterly report and provide feedback by Friday EOD. Best, Sarah.",
    # Subtle Phishing
    "Verify your account now to avoid service interruption. Click here for immediate access: http://verify-portal.net"
]

print("BERT Complex Test Results:")
print("=" * 30)

for email in test_emails:
    result = predictor.predict(email, return_probabilities=True)
    print(f"Content: {email[:50]}...")
    print(f"Result: {result['prediction']}")
    print(f"Phishing Prob: {result['phishing_email_probability']:.4f}")
    print("-" * 30)
