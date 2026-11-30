import os
import pandas as pd


def build_master_transactions(
    raw_dir="data/raw", output_path="data/master_transactions.csv"
):
  orders = pd.read_csv(os.path.join(raw_dir, "olist_orders_dataset.csv"))
  order_items = pd.read_csv(
      os.path.join(raw_dir, "olist_order_items_dataset.csv")
  )
  customers = pd.read_csv(
      os.path.join(raw_dir, "olist_customers_dataset.csv")
  )
  payments = pd.read_csv(
      os.path.join(raw_dir, "olist_order_payments_dataset.csv")
  )

  # Keep only delivered orders
  delivered = orders[orders["order_status"] == "delivered"].copy()

  # Parse timestamps
  date_cols = [
      "order_purchase_timestamp",
      "order_delivered_customer_date",
      "order_estimated_delivery_date",
  ]
  for col in date_cols:
    delivered[col] = pd.to_datetime(delivered[col], errors="coerce")

  delivered["delivery_delay_days"] = (
      delivered["order_delivered_customer_date"]
      - delivered["order_estimated_delivery_date"]
  ).dt.total_seconds() / 86400.0

  # Aggregate item value per order
  items_agg = order_items.groupby("order_id", as_index=False).agg(
      item_revenue=("price", "sum"), freight_value=("freight_value", "sum")
  )

  # Aggregate payment value per order
  pay_agg = payments.groupby("order_id", as_index=False).agg(
      payment_value=("payment_value", "sum")
  )

  df = (
      delivered.merge(
          customers[["customer_id", "customer_unique_id"]],
          on="customer_id",
          how="left",
      )
      .merge(items_agg, on="order_id", how="left")
      .merge(pay_agg, on="order_id", how="left")
  )

  df["order_revenue"] = (
      df["payment_value"].fillna(df["item_revenue"]).fillna(0.0)
  )
  df["delivery_delay_days"] = df["delivery_delay_days"].fillna(0.0)

  os.makedirs(os.path.dirname(output_path), exist_ok=True)
  df.to_csv(output_path, index=False)
  print(f"Saved {len(df):,} delivered order rows to {output_path}")


if __name__ == "__main__":
  build_master_transactions()