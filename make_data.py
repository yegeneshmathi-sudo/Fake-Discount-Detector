"""Creates synthetic sample and showcase daily price histories."""
import numpy as np, pandas as pd

CASES = {"real_sale": "Genuine", "pre_sale_spike": "Suspicious", "fake_mrp": "Suspicious",
         "slow_hike": "Suspicious", "tiny_discount": "Suspicious", "short_history": "Uncertain"}
PRODUCT_TYPES = {
    "real_sale": "Nuvora Wireless Earbuds",
    "pre_sale_spike": "Velmora Air Fryer",
    "fake_mrp": "Orivelle Smartwatch",
    "slow_hike": "Tavino Blender",
    "tiny_discount": "Lunexa Desk Lamp",
    "short_history": "Mirello Travel Backpack",
}

def make(seed=7, per_case=10):
    rng, out = np.random.default_rng(seed), []
    for case, label in CASES.items():
        for i in range(per_case):
            n = int(rng.integers(12, 25)) if case == "short_history" else 150
            base = round(float(rng.lognormal(6.9, 0.8)))
            # shop-like prices: flat for a week or two, then a small step
            p = []
            while len(p) < n:
                p += [round(base * rng.uniform(0.97, 1.03))] * int(rng.integers(5, 15))
            p = np.array(p[:n], float)
            claimed, s = base, n - 5          # s = first day of the sale
            if case in ("real_sale", "short_history"):
                p[s:] = round(base * rng.uniform(0.6, 0.8))
            elif case == "pre_sale_spike":
                claimed = round(base * rng.uniform(1.3, 1.6))
                p[s - int(rng.integers(5, 15)):s] = claimed
                p[s:] = base
            elif case == "fake_mrp":
                claimed = round(base * rng.uniform(1.5, 2.0))
                p[s:] = base
            elif case == "slow_hike":
                claimed = round(base * 1.35)
                p[s - int(rng.integers(35, 45)):s] = claimed
                p[s:] = base
            else:
                p[s:] = round(base * 0.98)
            dates = pd.date_range(end="2026-12-30", periods=n)
            out.append(pd.DataFrame({"product_id": f"{PRODUCT_TYPES[case]} {i+1:02d}",
                "scenario": case, "date": dates.date,
                "price": p, "claimed_original": claimed, "sale_date": dates[s].date(), "label": label}))
    return pd.concat(out)

def make_showcase():
    """Create a small, deterministic dataset covering useful demo outcomes."""
    dates = pd.date_range(end="2026-12-30", periods=90)
    products = [
        ("Averune Espresso Machine", "genuine_drop", "Genuine", 1000, 700,
         np.full(90, 1000.0)),
        ("Cendrix Portable Projector", "inflated_reference_price", "Suspicious", 1800, 950,
         np.full(90, 1000.0)),
        ("Mistralix Robot Vacuum", "pre_sale_spike", "Suspicious", 1500, 1000,
         np.array([1000.0] * 78 + [1500.0] * 11 + [1000.0])),
        ("Ovelia Smart Thermostat", "small_discount", "Uncertain", 1000, 930,
         np.full(90, 1000.0)),
        ("Quorvan Electric Scooter", "volatile_history", "Genuine", 1200, 600,
         np.array([800.0, 1200.0] * 45)),
    ]
    output = []
    for product, scenario, expected_status, claimed, sale_price, prices in products:
        prices = prices.copy()
        prices[-1] = sale_price
        output.append(pd.DataFrame({
            "product_id": product,
            "scenario": scenario,
            "expected_status": expected_status,
            "date": dates.date,
            "price": prices,
            "claimed_original": claimed,
            "sale_date": dates[-1].date(),
        }))
    return pd.concat(output, ignore_index=True)

if __name__ == "__main__":
    make().to_csv("data/prices.csv", index=False)
    make_showcase().to_csv("data/showcase_prices.csv", index=False)
