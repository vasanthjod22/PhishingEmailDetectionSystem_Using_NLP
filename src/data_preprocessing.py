import pandas as pd
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self, config):
        self.text_column = config['data']['text_column']
        self.label_column = config['data']['label_column']

    def load_data(self, path):
        df = pd.read_csv(path)
        df.dropna(subset=[self.text_column, self.label_column], inplace=True)
        return df

    def preprocess_labels(self, df):
        df[self.label_column] = df[self.label_column].map({
            'Phishing Email': 0,
            'Safe Email': 1
        })
        return df

    def split_data(self, df, test_size=0.2, random_state=42):
        return train_test_split(
            df[self.text_column],
            df[self.label_column],
            test_size=test_size,
            random_state=random_state
        )

    def preprocess_single_email(self, text):
        return str(text).lower().strip()
