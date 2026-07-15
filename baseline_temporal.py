import time

import pandas as pd
from flaml import AutoML
from sklearn.metrics import roc_auc_score

df = pd.read_parquet(
    r"D:\SAIT\ML projects\Enterprise Customer Churn Prediction (KKBox)\data\processed\processed_data_hist_v1.parquet"
)

df = df.sort_values("split_time", ascending=True).reset_index(drop=True)

split_idx = int(len(df) * 0.8)
df_train = df.iloc[:split_idx]
df_test = df.iloc[split_idx:]

y_train = df_train["is_churn"]
X_train = df_train.drop(columns=["msno", "is_churn", "split_time"])

y_test = df_test["is_churn"]
X_test = df_test.drop(columns=["msno", "is_churn", "split_time"])

for col in X_train.select_dtypes(include=["object", "string"]).columns:
    X_train[col] = X_train[col].astype("category")
    X_test[col] = X_test[col].astype("category")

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

test_pred_proba = automl.predict_proba(X_test)[:, 1]
test_auc = roc_auc_score(y_test, test_pred_proba)

print(f"Best model type: {automl.best_estimator}")
print(f"Temporal test set ROC AUC: {test_auc:.4f}")
print(f"Total wall-clock time: {elapsed:.2f} seconds")
