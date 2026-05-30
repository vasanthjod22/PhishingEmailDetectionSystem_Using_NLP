import torch
from predict_bert import BertPhishingPredictor

predictor = BertPhishingPredictor(model_dir='./bert_model')

test_emails = [
    "Hello.", 
    "Meeting today.",
]

print("BERT Raw Logits Test:")
print("=" * 30)

for email in test_emails:
    # Manual tokenization to get logits
    encoding = predictor.tokenizer(
        email, max_length=128, padding='max_length', truncation=True, return_tensors='pt'
    )
    with torch.no_grad():
        outputs = predictor.model(**{k: v.to(predictor.device) for k, v in encoding.items()})
        logits = outputs.logits
        print(f"Content: {email}")
        print(f"Raw Logits: {logits[0].cpu().numpy()}")
        print("-" * 30)
