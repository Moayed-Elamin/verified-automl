import time

import pandas as pd
from flaml import AutoML
from sklearn.model_selection import train_test_split

df = pd.read_parquet(
    r"D:\SAIT\ML projects\Enterprise Customer Churn Prediction (KKBox)\data\processed\processed_data_hist_v1.parquet"
)

y = df["is_churn"]
X = df.drop(columns=["msno", "is_churn", "split_time"])

for col in X.select_dtypes(include=["object", "string"]).columns:
    X[col] = X[col].astype("category")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

automl = AutoML()

start = time.time()
automl.fit(
    X_train=X_train,
    y_train=y_train,
    task="classification",
    metric="roc_auc",
    time_budget=600,
)
elapsed = time.time() - start

print(f"Best model type: {automl.best_estimator}")
print(f"Validation ROC AUC: {1 - automl.best_loss:.4f}")
print(f"Total wall-clock time: {elapsed:.2f} seconds")
