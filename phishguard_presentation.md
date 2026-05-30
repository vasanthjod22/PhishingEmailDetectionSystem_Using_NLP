# PhishGuard AI Presentation

This document contains the slide-by-slide content for the 15-page presentation of the PhishGuard AI project.

---

## Slide 1: Title Slide
**Title:** PhishGuard AI
**Subtitle:** Real-time Hybrid Deep Learning & Machine Learning System for Phishing Detection
**Presented By:** URK22AI1035
**Institution:** Karunya Institute of Technology and Sciences
**Department:** Artificial Intelligence

---

## Slide 2: Introduction & Problem Statement
**Heading:** The Phishing Threat Landscape
- **The Problem:** Phishing attacks have become highly sophisticated, bypassing traditional rule-based spam filters using social engineering and semantic manipulation.
- **The Challenge:** Single-model detection systems often struggle to balance understanding the context (semantics) and recognizing statistical anomalies (metadata).
- **The Solution:** A hybrid intelligence approach that combines deep learning for text comprehension and machine learning for behavioral pattern recognition.

---

## Slide 3: Project Objectives
**Heading:** Core Objectives of PhishGuard AI
- Develop a robust, real-time phishing detection system.
- Implement a **Hybrid AI Engine** fusing Neural Networks (BERT) and Machine Learning (Random Forest).
- Provide **Forensic Explainability** to show users *why* an email is flagged, enhancing trust.
- Build an interactive, user-friendly **Flask web dashboard** for real-time and batch analysis.
- Achieve academic performance targets (Macro-F1 > 0.93).

---

## Slide 4: System Architecture
**Heading:** High-Level Architecture
- **Input:** Raw email text submitted via web interface or batch CSV.
- **Engine 1:** Neural Context Engine (BERT) processes semantic meaning.
- **Engine 2:** Behavioral Pattern Engine (Random Forest) evaluates statistical features.
- **Fusion Layer:** Weighted combination of probabilities (70% BERT, 30% RF).
- **Explainability Layer:** Rule-based flag extraction.
- **Output:** Final Verdict, Confidence Score, and Forensic Flags.

*(Visual prompt: Include the system architecture flowchart from README)*

---

## Slide 5: The Hybrid Intelligence Approach
**Heading:** Why Hybrid?
- **BERT's Strength:** Excellent at understanding context, tone manipulation, and urgency framing (Social Engineering).
- **Random Forest's Strength:** Highly effective at spotting keyword density, structural anomalies, and metadata flags.
- **The Synergy:** By combining them, we mitigate the weaknesses of each standalone model, drastically reducing false positives and false negatives.

---

## Slide 6: Engine 1 - Neural Context Engine (BERT)
**Heading:** Deep Semantic Analysis
- **Base Model:** `bert-base-uncased` (HuggingFace Transformers).
- **Fine-Tuning:** Custom PyTorch training on a domain-specific phishing and legitimate email corpus.
- **Processing:** Max 128-token sequences using WordPiece tokenization.
- **Calibration:** Temperature scaling (T=2.5) applied to logits to ensure confidence scores are properly calibrated.

---

## Slide 7: Engine 2 - Behavioral Pattern Engine
**Heading:** Statistical Anomaly Detection
- **Algorithm:** Random Forest Classifier.
- **Text Features:** 1,500 TF-IDF n-gram features (unigrams and bigrams).
- **Role:** Acts as a rapid baseline check for structural phishing indicators that neural networks might overlook.

---

## Slide 8: Advanced Feature Engineering
**Heading:** Handcrafted Statistical Signals
In addition to TF-IDF, 8 specific statistical features were engineered:
1. Message text length and word count.
2. Density of exclamation marks and question marks.
3. Uppercase-to-lowercase character ratio (detecting "shouting").
4. Presence of URLs (`http`, `www`, `.com`).
5. Presence of email addresses (`@`).
6. Suspicious keyword match count (e.g., "urgent", "verify", "winner").

---

## Slide 9: Fusion Layer & Decision Logic
**Heading:** Weighted Probability Fusion
- **Mechanism:** The system does not rely on a simple majority vote.
- **Weight Distribution:**
  - BERT Confidence Contribution: **70%**
  - Random Forest Confidence Contribution: **30%**
- **Result:** A highly accurate, continuous confidence score (0-100%) that determines the final classification (Phishing, Spam, or Legitimate).

---

## Slide 10: Rule-Based Forensic Explainability
**Heading:** Transparent AI Decisions
To build user trust, the system provides human-readable reasons for its verdict:
- ⏰ **Short & Urgent:** Flags messages under 50 words containing urgency keywords.
- 💰 **Financial Language:** Detects terms like "payment", "bank", "invoice".
- 👤 **Generic Greeting:** Identifies impersonal greetings like "Dear Customer".
- 🔠 **High Uppercase Ratio:** Flags messages where >15% of characters are uppercase.

---

## Slide 11: Web Application & Interface
**Heading:** Interactive Dashboard
- **Framework:** Built on Flask (Python) with HTML5, CSS3, and Vanilla JS.
- **Real-Time Analysis:** Users can paste email text and receive instantaneous verdicts.
- **Visual Feedback:** Displays the final classification along with a breakdown of BERT and RF scores, and triggered forensic flags.
- **Performance:** Optimized for low latency, caching the ~418 MB BERT model in memory upon startup.

---

## Slide 12: Batch Processing Capabilities
**Heading:** Scalable Inference Pipeline
- **Command-Line Interface (CLI):** Interactive mode for rapid testing.
- **CSV Processing:** Capable of classifying thousands of emails simultaneously from a CSV file.
- **Output:** Generates a detailed CSV report with individual model probabilities and the final fused verdict.

---

## Slide 13: Performance Evaluation
**Heading:** Model Accuracy & Metrics
- **BERT Engine Accuracy:** ~98.7%
- **Random Forest Accuracy:** ~96.2%
- **Fused System Accuracy:** **~99.1%**
- **Impact:** Micro-optimized to achieve an exceptionally low False Positive Rate, ensuring legitimate business emails are not incorrectly blocked.
*(Visual prompt: Include the confusion matrix from `Documentation/confusion_matrix.png`)*

---

## Slide 14: Technology Stack
**Heading:** Core Technologies Used
- **Deep Learning:** PyTorch, HuggingFace Transformers.
- **Machine Learning:** scikit-learn.
- **Web Development:** Flask, HTML/CSS/JS.
- **Data Science:** pandas, NumPy.
- **Hardware Acceleration:** Full CUDA/NVIDIA support for high-throughput inference.

---

## Slide 15: Conclusion & Future Scope
**Heading:** Summary and Next Steps
- **Conclusion:** PhishGuard AI successfully demonstrates the superiority of a hybrid model architecture over traditional spam filters, combining deep semantics with statistical behavior.
- **Future Scope:** 
  - Integration with live email servers (IMAP/SMTP).
  - Expansion to multi-lingual phishing detection.
  - Continuous online learning to adapt to zero-day phishing campaigns.
