import pandas as pd


def assign_segment(row):
  if row["frequency"] == 1 and row["recency_days"] > 180:
    return "Churned One-Timers"
  if row["monetary"] >= row["monetary_q75"] and row["recency_days"] > 120:
    return "High-Value At-Risk"
  if row["monetary"] >= row["monetary_q75"] and row["recency_days"] <= 120:
    return "Champions"
  if row["recency_days"] > 240:
    return "Dormant"
  return "Promising / Active"


def run_rfm_analysis(
    input_path="data/master_transactions.csv",
    output_path="data/customer_rfm_churn.csv",
):
  df = pd.read_csv(input_path)
  df["order_purchase_timestamp"] = pd.to_datetime(
      df["order_purchase_timestamp"], errors="coerce"
  )

  snapshot_date = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

  rfm = df.groupby("customer_unique_id", as_index=False).agg(
      last_order_date=("order_purchase_timestamp", "max"),
      frequency=("order_id", "nunique"),
      monetary=("order_revenue", "sum"),
      avg_delivery_delay=("delivery_delay_days", "mean"),
  )

  rfm["recency_days"] = (
      snapshot_date - rfm["last_order_date"]
  ).dt.total_seconds() / 86400.0
  rfm["recency_days"] = rfm["recency_days"].clip(lower=0).round(1)
  rfm["avg_delivery_delay"] = rfm["avg_delivery_delay"].fillna(0.0).round(2)
  rfm["monetary"] = rfm["monetary"].round(2)

  rfm["monetary_q75"] = rfm["monetary"].quantile(0.75)
  rfm["segment"] = rfm.apply(assign_segment, axis=1)
  rfm = rfm.drop(columns=["monetary_q75", "last_order_date"])

  # Rule-based churn risk score (0 to 100)
  recency_norm = (rfm["recency_days"] / rfm["recency_days"].max()).clip(0, 1)
  delay_norm = ((rfm["avg_delivery_delay"] + 10) / 30.0).clip(0, 1)
  one_time_flag = (rfm["frequency"] == 1).astype(float)

  rfm["churn_risk_score"] = (
      (0.50 * recency_norm + 0.25 * delay_norm + 0.25 * one_time_flag) * 100
  ).round(1)

  rfm.to_csv(output_path, index=False)
  print(f"Saved RFM & churn table for {len(rfm):,} customers to {output_path}")


if __name__ == "__main__":
  run_rfm_analysis()