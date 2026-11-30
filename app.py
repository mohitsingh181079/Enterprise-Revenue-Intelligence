import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Enterprise Revenue & Churn Intelligence", layout="wide"
)

st.title("Enterprise Revenue & Customer Retention Intelligence")
st.write(
    "Revenue protection & churn intelligence built on 96,478 delivered Olist"
    " orders."
)

rfm_path = "data/customer_rfm_churn.csv"
tx_path = "data/master_transactions.csv"

if not os.path.exists(rfm_path) or not os.path.exists(tx_path):
  st.error(
      "Missing processed data files. Run pipeline, RFM, and ML scripts first."
  )
  st.stop()

rfm = pd.read_csv(rfm_path)
tx = pd.read_csv(tx_path)

has_ml = "ml_churn_probability" in rfm.columns
risk_col = "ml_churn_probability" if has_ml else "churn_risk_score"

# Segment filter
segments = ["All Segments"] + sorted(rfm["segment"].dropna().unique().tolist())
selected_segment = st.selectbox("Filter by Customer Segment", segments)

filtered_rfm = (
    rfm if selected_segment == "All Segments" else rfm[rfm["segment"] == selected_segment]
)

high_risk_df = filtered_rfm[filtered_rfm[risk_col] >= 60]
at_risk_revenue = high_risk_df["monetary"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers in View", f"{len(filtered_rfm):,}")
c2.metric("Delivered Revenue", f"{filtered_rfm['monetary'].sum():,.2f}")
c3.metric("High-Risk Revenue (Score >= 60)", f"{at_risk_revenue:,.2f}")
c4.metric("Avg Delivery Delay (Days)", f"{tx['delivery_delay_days'].mean():.2f}")

st.divider()

st.subheader("Customer Segment Breakdown")
agg_dict = {
    "customers": ("customer_unique_id", "count"),
    "revenue": ("monetary", "sum"),
    "avg_rule_risk": ("churn_risk_score", "mean"),
    "avg_delay_days": ("avg_delivery_delay", "mean"),
}
if has_ml:
  agg_dict["avg_ml_churn_prob_%"] = ("ml_churn_probability", "mean")

seg_summary = (
    rfm.groupby("segment")
    .agg(**agg_dict)
    .sort_values("revenue", ascending=False)
    .round(2)
)
st.dataframe(seg_summary, use_container_width=True)

# Visual charts by segment
ch1, ch2 = st.columns(2)
with ch1:
  st.caption("Total Revenue by Segment")
  st.bar_chart(seg_summary["revenue"])

with ch2:
  st.caption("Average Risk by Segment")
  chart_risk_col = "avg_ml_churn_prob_%" if has_ml else "avg_rule_risk"
  st.bar_chart(seg_summary[chart_risk_col])

st.divider()

st.subheader("Retention Campaign Impact Simulator")
col_a, col_b, col_c = st.columns(3)
target_pct = col_a.slider("Target High-Risk Customers (%)", 5, 100, 25)
save_rate = col_b.slider("Expected Retention Recovery Rate (%)", 5, 60, 20)
cost_per_user = col_c.number_input(
    "Incentive / Outreach Cost per Targeted User",
    min_value=0.0,
    value=15.0,
    step=5.0,
)

targeted_users = int(len(high_risk_df) * (target_pct / 100.0))
targeted_rev = at_risk_revenue * (target_pct / 100.0)
recovered_rev = targeted_rev * (save_rate / 100.0)
campaign_cost = targeted_users * cost_per_user
net_gain = recovered_rev - campaign_cost

r1, r2, r3 = st.columns(3)
r1.metric("Targeted At-Risk Users", f"{targeted_users:,}")
r2.metric("Estimated Recovered Revenue", f"{recovered_rev:,.2f}")
r3.metric("Net Gain After Campaign Cost", f"{net_gain:,.2f}")