from pptx import Presentation
from pptx.util import Inches, Pt
import os

def create_presentation():
    prs = Presentation()

    # Define some helper functions
    def add_title_slide(title_text, subtitle_text):
        slide_layout = prs.slide_layouts[0]
        slide = prs.slides.add_slide(slide_layout)
        title = slide.shapes.title
        subtitle = slide.placeholders[1]
        title.text = title_text
        subtitle.text = subtitle_text

    def add_bullet_slide(title_text, bullet_points):
        slide_layout = prs.slide_layouts[1]
        slide = prs.slides.add_slide(slide_layout)
        title = slide.shapes.title
        body = slide.placeholders[1]
        title.text = title_text
        tf = body.text_frame
        
        for i, point in enumerate(bullet_points):
            if i == 0:
                tf.text = point
            else:
                p = tf.add_paragraph()
                p.text = point
                p.level = 0

    # Slide 1
    add_title_slide(
        "PhishGuard AI",
        "Real-time Hybrid Deep Learning & Machine Learning System for Phishing Detection\n\nPresented By: URK22AI1035\nKarunya Institute of Technology and Sciences"
    )

    # Slide 2
    add_bullet_slide(
        "Introduction & Problem Statement",
        [
            "The Problem: Phishing attacks bypass traditional rule-based filters using social engineering.",
            "The Challenge: Single-model systems struggle to balance semantic context and statistical anomalies.",
            "The Solution: A hybrid intelligence approach combining deep learning and machine learning."
        ]
    )

    # Slide 3
    add_bullet_slide(
        "Project Objectives",
        [
            "Develop a robust, real-time phishing detection system.",
            "Implement a Hybrid AI Engine fusing BERT and Random Forest.",
            "Provide Forensic Explainability to show users why an email is flagged.",
            "Build an interactive Flask web dashboard for real-time analysis.",
            "Achieve academic performance targets (Macro-F1 > 0.93)."
        ]
    )

    # Slide 4
    add_bullet_slide(
        "System Architecture",
        [
            "Input: Raw email text via web interface or batch CSV.",
            "Engine 1: Neural Context Engine (BERT) processes semantic meaning.",
            "Engine 2: Behavioral Pattern Engine (Random Forest) evaluates statistical features.",
            "Fusion Layer: Weighted combination of probabilities (70% BERT, 30% RF).",
            "Explainability Layer: Rule-based flag extraction.",
            "Output: Final Verdict, Confidence Score, and Forensic Flags."
        ]
    )

    # Slide 5
    add_bullet_slide(
        "The Hybrid Intelligence Approach",
        [
            "Why Hybrid?",
            "BERT's Strength: Excellent at understanding context, tone manipulation, and urgency framing.",
            "Random Forest's Strength: Spotting keyword density, structural anomalies, and metadata flags.",
            "The Synergy: Mitigates weaknesses of each standalone model, reducing false positives."
        ]
    )

    # Slide 6
    add_bullet_slide(
        "Engine 1 - Neural Context Engine (BERT)",
        [
            "Deep Semantic Analysis",
            "Base Model: bert-base-uncased (HuggingFace Transformers).",
            "Fine-Tuning: Custom PyTorch training on phishing/legitimate email corpus.",
            "Processing: Max 128-token sequences using WordPiece tokenization.",
            "Calibration: Temperature scaling (T=2.5) applied to logits."
        ]
    )

    # Slide 7
    add_bullet_slide(
        "Engine 2 - Behavioral Pattern Engine",
        [
            "Statistical Anomaly Detection",
            "Algorithm: Random Forest Classifier.",
            "Text Features: 1,500 TF-IDF n-gram features.",
            "Role: Rapid baseline check for structural phishing indicators."
        ]
    )

    # Slide 8
    add_bullet_slide(
        "Advanced Feature Engineering",
        [
            "Handcrafted Statistical Signals:",
            "1. Message text length and word count.",
            "2. Density of exclamation marks and question marks.",
            "3. Uppercase-to-lowercase character ratio.",
            "4. Presence of URLs (http, www, .com).",
            "5. Presence of email addresses (@).",
            "6. Suspicious keyword match count."
        ]
    )

    # Slide 9
    add_bullet_slide(
        "Fusion Layer & Decision Logic",
        [
            "Weighted Probability Fusion",
            "BERT Confidence Contribution: 70%",
            "Random Forest Confidence Contribution: 30%",
            "Result: A highly accurate confidence score determining the final classification."
        ]
    )

    # Slide 10
    add_bullet_slide(
        "Rule-Based Forensic Explainability",
        [
            "Transparent AI Decisions:",
            "Short & Urgent: Flags messages under 50 words with urgency keywords.",
            "Financial Language: Detects terms like payment, bank, invoice.",
            "Generic Greeting: Identifies impersonal greetings like 'Dear Customer'.",
            "High Uppercase Ratio: Flags messages with >15% uppercase characters."
        ]
    )

    # Slide 11
    add_bullet_slide(
        "Web Application & Interface",
        [
            "Interactive Dashboard",
            "Framework: Flask (Python), HTML5, CSS3, Vanilla JS.",
            "Real-Time Analysis: Instantaneous verdicts for pasted email text.",
            "Visual Feedback: Displays classification, model scores, and forensic flags.",
            "Performance: Cached BERT model for low latency."
        ]
    )

    # Slide 12
    add_bullet_slide(
        "Batch Processing Capabilities",
        [
            "Scalable Inference Pipeline",
            "CLI: Interactive mode for rapid testing.",
            "CSV Processing: Classify thousands of emails simultaneously.",
            "Output: Generates a detailed CSV report with model probabilities."
        ]
    )

    # Slide 13
    add_bullet_slide(
        "Performance Evaluation",
        [
            "Model Accuracy & Metrics:",
            "BERT Engine Accuracy: ~98.7%",
            "Random Forest Accuracy: ~96.2%",
            "Fused System Accuracy: ~99.1%",
            "Impact: Micro-optimized for an exceptionally low False Positive Rate."
        ]
    )

    # Slide 14
    add_bullet_slide(
        "Technology Stack",
        [
            "Core Technologies Used:",
            "Deep Learning: PyTorch, HuggingFace Transformers.",
            "Machine Learning: scikit-learn.",
            "Web Development: Flask, HTML/CSS/JS.",
            "Hardware Acceleration: CUDA/NVIDIA support."
        ]
    )

    # Slide 15
    add_bullet_slide(
        "Conclusion & Future Scope",
        [
            "Conclusion: PhishGuard AI proves the superiority of a hybrid model architecture.",
            "Future Scope:",
            "- Integration with live email servers (IMAP/SMTP).",
            "- Expansion to multi-lingual phishing detection.",
            "- Continuous online learning for zero-day threats."
        ]
    )

    output_path = "PhishGuard_Presentation.pptx"
    prs.save(output_path)
    print(f"Presentation successfully saved to {output_path}")

if __name__ == "__main__":
    try:
        create_presentation()
    except Exception as e:
        print(f"Error creating presentation: {e}")
