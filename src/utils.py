import sys
import os
sys.path.append(os.path.dirname(__file__))

import pandas as pd
import logging
import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report
from constants import FEATURE_NAMES, TARGET_COLUMN, CLASS_ENCODING, DROP_COLUMNS, CATEGORICAL_FEATURES, CLASS_LABELS


def preprocess_data(df):
    y = df[TARGET_COLUMN].map(CLASS_ENCODING).values
    feature_cols = [c for c in FEATURE_NAMES if c not in [TARGET_COLUMN] + DROP_COLUMNS]
    X = df[feature_cols].copy()
    X = pd.get_dummies(X, columns=CATEGORICAL_FEATURES, drop_first=False)
    return X, y


def split_dataset(X, y):
    logger.info("Splitting dataset into train/val/test")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.333, random_state=42)
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_model(X, y):
    scale_pos_weight = (y == 0).sum() / (y == 1).sum()
    logger.info(f"Class ratio (scale_pos_weight): {scale_pos_weight:.2f}")
    model = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42
    )
    model.fit(X, y)
    logger.info("Model training complete")
    return model


def evaluate_model(model, X, y, threshold=0.3):
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y, y_pred),
        "f1":       f1_score(y, y_pred),
        "roc_auc":  roc_auc_score(y, y_prob),
    }
    logger.info(f"Threshold: {threshold} | Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}")
    print(classification_report(y, y_pred, target_names=["Renewed", "Did_Not_Renew"]))
    return metrics


def predict(model, X, threshold=0.3):
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return pd.DataFrame({"prediction": [CLASS_LABELS[p] for p in y_pred], "churn_probability": y_prob})


def load_data(file):
    logger.info("Converting XLSX to dataframe")
    df = pd.read_excel(file)
    assert list(df.columns[:len(FEATURE_NAMES)]) == FEATURE_NAMES, \
        f"Column mismatch: expected {FEATURE_NAMES}, got {list(df.columns)}"
    return df


def cluster_customers(X, y, features, n_clusters=3):
    X_cluster = X[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_cluster)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    X_cluster['segment'] = kmeans.fit_predict(X_scaled)
    X_cluster['churn'] = y
    return X_cluster


def profile_segments(X, results, X_cluster):
    profile_df = X[['Tenure_Years', 'Call_Sentiment_Avg', 'Service_Tickets_Last_12M', 'Annual_Spend']].copy()
    profile_df['churn_probability'] = results['churn_probability'].values
    profile_df['segment'] = X_cluster['segment'].values
    return profile_df


def plot_segments(X_cluster, features, output_path="segment_profiles.png"):
    fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4))
    for ax, feat in zip(axes, features):
        X_cluster.groupby('segment')[feat].mean().plot(kind='bar', ax=ax, title=feat)
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    logger.info(f"Segment plot saved to {output_path}")