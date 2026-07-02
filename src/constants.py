from pathlib import Path

DATA_FILEPATH = Path(__file__).parent.parent / "data" / "subscription_dataset.xlsx"
TARGET_COLUMN = "Renewal_Outcome"

FEATURE_NAMES = [
    "Client_ID", "Start_Date", "Renewal_Date",
    "Renewal_Outcome", "Tenure_Years", "Annual_Spend",
    "Add_Rev_Last_12M", "Industry", "Region",
    "Usage_Frequency", "Call_Sentiment_Avg", "Service_Tickets_Last_12M",
    "Email_Engagement", "Tentative_Flag"
]

CLASS_LABELS = {1: "Did_Not_Renew", 0: "Renewed"}

CLASS_ENCODING = {"Did_Not_Renew": 1, "Renewed": 0}

DROP_COLUMNS = ["Client_ID", "Start_Date", "Renewal_Date"]

CATEGORICAL_FEATURES = ["Industry", "Region", "Email_Engagement"]