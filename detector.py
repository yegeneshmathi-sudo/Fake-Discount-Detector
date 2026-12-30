"""Judges one discount using only prices from BEFORE the sale."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

def ml_check(past, sale_date):
    """Unsupervised: learns this product's older prices (no labels), then returns the share
    of the 45 days before the sale that look unusually HIGH. None if too little data."""
    cut = sale_date - pd.Timedelta(days=45)
    old, run_up = past[past.date < cut], past[past.date >= cut]
    if len(old) < 30 or run_up.empty:
        return None
    x = past[["price"]].to_numpy()          # all pre-sale prices, so a far-off spike can be isolated
    model = IsolationForest(n_estimators=100, random_state=42).fit(x)
    unusual = model.score_samples(run_up[["price"]].to_numpy()) < -0.60
    return float((unusual & (run_up.price > old.price.median()).to_numpy()).mean())

def analyse(df, sale_date, claimed):
    prices = pd.to_numeric(df["price"], errors="raise")
    df = df.assign(date=pd.to_datetime(df["date"]), price=prices).dropna(subset=["price"]).sort_values("date")
    sale_date = pd.Timestamp(sale_date)
    on_sale, past = df[df.date >= sale_date], df[df.date < sale_date]
    try:
        claimed = float(claimed)
    except (TypeError, ValueError):
        raise ValueError("Claimed original price must be a finite positive number.") from None
    if (on_sale.empty or not np.isfinite(claimed) or claimed <= 0
            or not np.isfinite(df.price).all() or (df.price <= 0).any()):
        raise ValueError(
            "Need a price on/after the sale date, only finite positive prices, "
            "and a finite positive claimed original price."
        )
    price = float(on_sale.price.iloc[0])
    cv = float(past.price.std(ddof=0) / past.price.mean()) if len(past) else 0.0
    vol = round(min(cv / 0.25, 1.0), 2)          # 0 = steady, 1 = very volatile
    days = (sale_date - past.date.min()).days if len(past) else 0
    recent = past[past.date >= sale_date - pd.Timedelta(days=30)]
    if days < 30 or len(recent) < 10:
        return {"status": "Uncertain", "volatility": vol, "price": price,
                "explanation": f"Not enough history before the sale ({len(past)} prices over {days} days)."}

    low30 = float(recent.price.min())
    usual = float(past[past.date >= sale_date - pd.Timedelta(days=90)].price.median())
    vs_low, vs_usual = 1 - price / low30, 1 - price / usual
    advertised = 1 - price / claimed
    charged = float((past.price >= 0.98 * claimed).mean())
    inflated = charged < 0.10 and advertised - vs_usual > 0.10

    why = [f"Advertised discount: {advertised:.0%}.",
           f"Against the lowest price of the previous 30 days (₹{low30:,.0f}): {vs_low:.0%}.",
           f"Against the usual price (90-day median, ₹{usual:,.0f}): {vs_usual:.0%}."]
    if inflated:
        why.append(f"The claimed original ₹{claimed:,.0f} was charged on only {charged:.0%} of earlier days.")
    if inflated or vs_low < 0.05 or vs_usual < 0.05:
        status = "Suspicious"
    elif vs_low >= 0.10 and vs_usual >= 0.10 and not (vol > 0.6 and vs_low < 0.20):
        status = "Genuine"
    else:
        status = "Uncertain"
        why.append("The saving is small or within this product's normal price swings.")
    share = ml_check(past, sale_date)
    if share is None:
        why.append("ML check: not enough older history.")
    else:
        found = "unusually high prices" if share >= 0.10 else "no clear unusual rise"
        why.append(f"ML check (Isolation Forest): {found} before the sale "
                   f"({share:.0%} of the previous 45 days flagged).")
    return {"status": status, "volatility": vol, "price": price, "ml_share": share,
            "explanation": " ".join(why)}
