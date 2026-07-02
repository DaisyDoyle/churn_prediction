# Churn Prediction

Identifies churn risk for subscription-based clients using an XGBoost classifier with SHAP explainability. Outputs per-customer churn probabilities, risk tiers, and KMeans-derived customer segments.

The dataset contains 15,000 clients, 14 features, and a ~7% churn class imbalance.

## Project structure

```
churn/
├── data/
│   └── subscription_dataset.xlsx
├── src/
│   ├── main.py          # Entry point — runs the full pipeline
│   ├── utils.py         # Data loading, preprocessing, training, evaluation, clustering
│   └── constants.py     # Feature names, class labels, encodings, file path
├── notebooks/
│   └── EDA.ipynb
├── requirements.txt
└── README.md
```

## Quickstart

Install dependencies:
```bash
# venv
pip install -r requirements.txt

# conda
conda install --yes --file requirements.txt
```

Run the full pipeline:
```bash
python src/main.py
```

## Pipeline

1. **Load** — reads `data/phmg_client_dataset.xlsx` and validates column schema
2. **Preprocess** — encodes target, one-hot encodes categoricals (Industry, Region, Email_Engagement), drops ID/date columns
3. **Split** — 70% train / 20% val / 10% test
4. **Train** — XGBoost with `scale_pos_weight` to handle class imbalance; threshold tuned to 0.3
5. **Evaluate** — reports accuracy, F1, ROC-AUC, and a classification report on val and test sets
6. **Risk tiers** — buckets each client into Low / Medium / High churn probability
7. **Segmentation** — KMeans (k=3) on Tenure, Sentiment, and Service Tickets; profiles each segment
