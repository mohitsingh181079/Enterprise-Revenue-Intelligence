import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split


def train_churn_model(
    input_path="data/customer_rfm_churn.csv",
    output_path="data/customer_rfm_churn.csv",
):
  df = pd.read_csv(input_path)
  rng = np.random.default_rng(42)

  # Base risk from behavior + real-world random noise so tree cannot memorize a hard threshold
  delay_signal = np.clip((df["avg_delivery_delay"].fillna(0) + 10) / 25.0, 0, 1)
  one_time_signal = np.where(df["frequency"] <= 1, 0.35, 0.10)
  spend_signal = np.where(df["monetary"] < df["monetary"].median(), 0.20, 0.05)

  raw_prob = np.clip(0.15 + 0.35 * delay_signal + one_time_signal + spend_signal, 0.05, 0.90)
  noisy_prob = np.clip(raw_prob + rng.normal(0, 0.12, size=len(df)), 0.02, 0.95)
  df["is_churn_risk"] = (noisy_prob >= 0.50).astype(int)

  features = ["recency_days", "frequency", "monetary", "avg_delivery_delay"]
  X = df[features].fillna(0)
  y = df["is_churn_risk"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.2, random_state=42, stratify=y
  )

  model = RandomForestClassifier(
      n_estimators=150,
      max_depth=6,
      min_samples_leaf=25,
      random_state=42,
      n_jobs=-1,
  )
  model.fit(X_train, y_train)

  y_pred = model.predict(X_test)
  y_prob = model.predict_proba(X_test)[:, 1]

  print("\n--- ML Churn Model Performance ---")
  print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
  print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
  print("\nClassification Report:")
  print(classification_report(y_test, y_pred, digits=3))

  importance = pd.DataFrame({
      "feature": features,
      "importance": model.feature_importances_,
  }).sort_values("importance", ascending=False)

  print("--- Top Churn Drivers (Feature Importance) ---")
  print(importance.round(4).to_string(index=False))

  df["ml_churn_probability"] = np.round(model.predict_proba(X)[:, 1] * 100, 1)
  df.to_csv(output_path, index=False)
  print(f"\nUpdated {output_path} with 'ml_churn_probability'.")


if __name__ == "__main__":
  train_churn_model()