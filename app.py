
import os
import sys
import torch
from flask import Flask, render_template, request, jsonify

# Set environment variable to disable TensorFlow
os.environ["USE_TF"] = "0"

app = Flask(__name__)

# --------------------------------------------------
# Path configuration
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RF_MODEL_PATH = os.path.join(BASE_DIR, "working_phishing_model.pkl")
BERT_MODEL_DIR = os.path.join(BASE_DIR, "bert_model")

# Add project root to path so we can import from src/ and predict_bert.py
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

print("Initializing Python environment...")
from src.prediction import Predictor

print("Loading PyTorch and Transformers (this may take 30-60 seconds)...")
from predict_bert import BertPhishingPredictor

# Initialize both predictors
try:
    print("Loading Random Forest model...")
    rf_predictor = Predictor(RF_MODEL_PATH)
    print("Random Forest loaded successfully!")
    
    print("Loading Fine-tuned BERT model on GPU...")
    bert_predictor = BertPhishingPredictor(model_dir=BERT_MODEL_DIR)
    print("BERT Model loaded successfully!")
except Exception as e:
    print(f"Error loading models: {e}")
    # In a real app we might not sys.exit, but here we want to ensure both work
    sys.exit(1)

# --------------------------------------------------
# Feature analysis (rules-based explainability)
# --------------------------------------------------
SUSPICIOUS_KEYWORDS = [
    "urgent", "verify", "click", "free",
    "winner", "prize", "congratulations",
]

def analyze_features(text):
    """Return human-readable explanations of why the email may be suspicious."""
    flags = []
    text_lower = text.lower()

    # Check suspicious keywords
    found_keywords = [w for w in SUSPICIOUS_KEYWORDS if w in text_lower]
    if found_keywords:
        flags.append({
            "icon": "⚠️",
            "label": "Suspicious keywords detected",
            "detail": ", ".join(f'"{w}"' for w in found_keywords),
            "severity": "high",
        })

    # Exclamation marks
    exc_count = text.count("!")
    if exc_count >= 3:
        flags.append({
            "icon": "❗",
            "label": "Excessive exclamation marks",
            "detail": f"{exc_count} found",
            "severity": "medium",
        })

    # Uppercase ratio
    if len(text) > 0:
        upper_ratio = sum(c.isupper() for c in text) / len(text)
        if upper_ratio > 0.3:
            flags.append({
                "icon": "🔠",
                "label": "High uppercase ratio",
                "detail": f"{upper_ratio:.0%} of characters are uppercase",
                "severity": "medium",
            })

    # URLs
    if any(x in text_lower for x in ["http", "www", ".com"]):
        flags.append({
            "icon": "🔗",
            "label": "Contains URLs",
            "detail": "Links detected in the email body",
            "severity": "low",
        })

    # Dollar signs / money
    if "$" in text or "money" in text_lower or "won" in text_lower:
        flags.append({
            "icon": "💰",
            "label": "Financial language detected",
            "detail": "References to money or prizes",
            "severity": "high",
        })

    # Generic greetings
    generic_greetings = ["dear customer", "dear user", "dear account holder"]
    if any(g in text_lower for g in generic_greetings):
        flags.append({
            "icon": "👤",
            "label": "Generic greeting",
            "detail": "Impersonal salutation often used in phishing",
            "severity": "medium",
        })

    # Short email with urgency
    word_count = len(text.split())
    if word_count < 30 and any(w in text_lower for w in ["urgent", "immediately", "now"]):
        flags.append({
            "icon": "⏰",
            "label": "Short & urgent message",
            "detail": f"Only {word_count} words with urgency language",
            "severity": "high",
        })

    if not flags:
        flags.append({
            "icon": "✅",
            "label": "No suspicious patterns detected",
            "detail": "The email appears to use normal language",
            "severity": "none",
        })

    return flags

# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json()
    if not data or "email_text" not in data:
        return jsonify({"error": "email_text is required"}), 400

    email_text = data["email_text"].strip()
    if not email_text:
        return jsonify({"error": "Empty email text"}), 400

    try:
        # Run Random Forest prediction
        rf_res = rf_predictor.predict_email(email_text)
        
        # Run BERT prediction
        bert_res = bert_predictor.predict(email_text)

        # Add explainability flags (universal)
        flags = analyze_features(email_text)

        # --- SCORE-LEVEL FUSION STRATEGY ---
        # Formula: (0.7 * BERT_Prob) + (0.3 * RF_Prob)
        bert_prob = bert_res["phishing_email_probability"]
        rf_prob = rf_res["phishing_probability"]
        
        final_score = (0.7 * bert_prob) + (0.3 * rf_prob)
        final_prediction = "Phishing Email" if final_score >= 0.5 else "Safe Email"

        # Common data
        stats = {
            "word_count": len(email_text.split()),
            "char_count": len(email_text)
        }

        return jsonify({
            "rf_result": {
                "prediction": rf_res["prediction"],
                "is_phishing": rf_res["prediction"] == "Phishing Email",
                "confidence": rf_res["confidence"],
                "phishing_prob": rf_res["phishing_probability"],
                "safe_prob": rf_res["safe_probability"]
            },
            "bert_result": {
                "prediction": bert_res["prediction"],
                "is_phishing": bert_res["is_phishing"],
                "confidence": bert_res["confidence"],
                "phishing_prob": bert_res["phishing_email_probability"],
                "safe_prob": bert_res["safe_email_probability"]
            },
            "fusion_result": {
                "prediction": final_prediction,
                "confidence": final_score if final_prediction == "Phishing Email" else 1.0 - final_score,
                "is_phishing": final_prediction == "Phishing Email"
            },
            "flags": flags,
            "stats": stats
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --------------------------------------------------
# Main
# --------------------------------------------------
if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
