import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from detector import analyse

st.title("Fake Discount Detector")
up = st.file_uploader("Price history CSV (columns: date, price)", type="csv")
try:
    df = pd.read_csv(up or "data/prices.csv")
    if not up:
        st.caption("Showing the synthetic sample data.")
    if "product_id" in df:
        df = df[df.product_id == st.selectbox("Product", df.product_id.unique())]
    df = df.assign(date=pd.to_datetime(df.date)).sort_values("date")
    pid = str(df.product_id.iloc[0]) if "product_id" in df else "upload"
    sale = pd.to_datetime(df.sale_date.iloc[0]) if "sale_date" in df else df.date.max()
    claimed = df.claimed_original.iloc[0] if "claimed_original" in df else df.price.max()
    if pd.isna(claimed):
        claimed = df.price.max()
    if not np.isfinite(claimed):
        st.error("Claimed original price must be a finite number.")
        st.stop()
    sale = st.date_input("Sale start date", sale, key=f"d{pid}")
    claimed = st.number_input("Claimed original price (₹)", value=float(claimed), key=f"c{pid}")
    r = analyse(df, sale, claimed)
    show = {"Genuine": st.success, "Suspicious": st.error, "Uncertain": st.warning}
    show[r["status"]](f"Discount status: {r['status']}")
    st.metric("Volatility score (0 to 1)", r["volatility"])
    st.write(r["explanation"])
    st.plotly_chart(px.line(df, x="date", y="price", line_shape="hv"))
except Exception as e:
    st.error(f"Could not analyse this file: {e}")
