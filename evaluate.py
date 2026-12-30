import pandas as pd
from detector import analyse

df = pd.read_csv("data/prices.csv")
rows = []
for pid, g in df.groupby("product_id"):
    f = g.iloc[0]
    r = analyse(g, f.sale_date, f.claimed_original)
    naive = "Genuine" if 1 - r["price"] / f.claimed_original >= 0.10 else "Suspicious"
    rows.append((f.scenario, f.label, r["status"], naive, (r.get("ml_share") or 0) >= 0.10))
t = pd.DataFrame(rows, columns=["case", "label", "ours", "naive", "ml_flag"])
print(pd.crosstab(t.label, t.ours))
print(f"Detector accuracy: {(t.ours == t.label).mean():.0%}")
print(f"Trusting the advertised discount: {(t.naive == t.label).mean():.0%}")
print("Share of each case flagged by Isolation Forest:")
print(t.groupby("case").ml_flag.mean())
