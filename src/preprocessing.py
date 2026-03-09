import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    # remove duplicate rows
    df = df.drop_duplicates()
    # remove empty columns
    df = df.dropna(axis=1, how='all')
    # fill missing values
    df = df.ffill()
    # encode categorical columns
    encoder = LabelEncoder()
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = encoder.fit_transform(df[col].astype(str))
    return df
