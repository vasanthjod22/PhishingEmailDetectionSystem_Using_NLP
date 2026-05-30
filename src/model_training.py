import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score


def train(data_path="Phishing_Email.csv"):
    """Train a Logistic Regression phishing email classifier."""

    # === Load Dataset ===
    df = pd.read_csv(data_path)

    # === Columns in Your Dataset ===
    TEXT_COL = "Email Text"
    LABEL_COL = "Email Type"

    # === Clean Missing Values ===
    df = df.dropna(subset=[TEXT_COL, LABEL_COL])
    df[TEXT_COL] = df[TEXT_COL].astype(str).fillna("")

    # === Encode Labels (Phishing Email → 0, Safe Email → 1) ===
    encoder = LabelEncoder()
    df[LABEL_COL] = encoder.fit_transform(df[LABEL_COL])

    # === Features and Labels ===
    X = df[TEXT_COL]
    y = df[LABEL_COL]

    # === Split Data ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # === TF-IDF Vectorizer ===
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # === Train Logistic Regression Model ===
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # === Evaluate ===
    y_pred = model.predict(X_test_tfidf)
    print("✅ Model Training Complete!")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("\nClassification Report:\n", classification_report(
        y_test, y_pred, target_names=encoder.classes_
    ))

    # === Save Model and Vectorizer ===
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/best_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")

    print("💾 Model and vectorizer saved successfully in the 'models/' folder!")
    return model, vectorizer


if __name__ == "__main__":
    train()
