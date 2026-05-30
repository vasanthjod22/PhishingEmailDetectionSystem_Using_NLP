from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib

class FeatureEngineer:
    def __init__(self, config):
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.scaler = StandardScaler(with_mean=False)

    def fit_transform(self, texts):
        X = self.vectorizer.fit_transform(texts)
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled

    def transform(self, texts):
        X = self.vectorizer.transform(texts)
        X_scaled = self.scaler.transform(X)
        return X_scaled

    def save(self, path):
        joblib.dump({'vectorizer': self.vectorizer, 'scaler': self.scaler}, path)

    def load(self, path):
        components = joblib.load(path)
        self.vectorizer = components['vectorizer']
        self.scaler = components['scaler']
