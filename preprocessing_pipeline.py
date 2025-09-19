"""
Preprocessing pipeline for CA Housing (skeleton).
Edit as needed for your dataset.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import pandas as pd

def build_preprocessing(num_features, cat_features):
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", num_pipe, num_features),
        ("cat", cat_pipe, cat_features)
    ])
    return preprocessor

def load_and_process(csv_path, target_col, num_features, cat_features):
    df = pd.read_csv(csv_path)
    y = df[target_col].copy()
    X = df.drop(columns=[target_col])
    pre = build_preprocessing(num_features, cat_features)
    X_ready = pre.fit_transform(X)
    return X_ready, y, pre
