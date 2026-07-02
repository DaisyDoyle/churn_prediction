import pandas as pd
import shap
import utils
import logging
from constants import DATA_FILEPATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

shap.initjs()

CLUSTER_FEATURES = ['Tenure_Years', 'Call_Sentiment_Avg', 'Service_Tickets_Last_12M']


def build_risk_tiers(results, y):
    results = results.copy()
    results['actual'] = y
    results['risk_tier'] = pd.cut(
        results['churn_probability'],
        bins=[0, 0.2, 0.4, 1.0],
        labels=['Low', 'Medium', 'High']
    )
    return results


def main():
    df = utils.load_data(DATA_FILEPATH)
    X, y = utils.preprocess_data(df)

    X_train, y_train, X_val, y_val, X_test, y_test = utils.split_dataset(X, y)

    model = utils.train_model(X_train, y_train)

    logging.info("\n--- Validation ---")
    utils.evaluate_model(model, X_val, y_val)

    logging.info("\n--- Test ---")
    utils.evaluate_model(model, X_test, y_test)

    logging.info("\n--- Sample Inference ---")
    logging.info(utils.predict(model, X_test.head(5)))

    results = utils.predict(model, X)
    results = build_risk_tiers(results, y)
    logging.info(results.groupby('risk_tier')['actual'].mean())
    logging.info(results['risk_tier'].value_counts())

    X_cluster = utils.cluster_customers(X, y, CLUSTER_FEATURES)
    logging.info(X_cluster.groupby('segment').mean())

    profile_df = utils.profile_segments(X, results, X_cluster)
    logging.info(profile_df.groupby('segment').mean().round(2))

    utils.plot_segments(X_cluster, CLUSTER_FEATURES)


if __name__ == "__main__":
    main()
