# Fake Discount Detector
Judges a discount from price history, without needing labels to make the decision.

## Run
    pip install -r requirements.txt
    python make_data.py  # creates the default sample and showcase CSVs
    python evaluate.py
    python -m pytest -q
    streamlit run app.py

## Data input
CSV with `date, price`. Optional: `product_id, sale_date, claimed_original`.
If missing, the app assumes the last date and the highest price (editable).
`data/showcase_prices.csv` is a small synthetic example with multiple products
and expected outcomes for demonstrations. Its `scenario` and `expected_status`
columns are reference metadata; the detector does not use them.

## Detection logic
Only prices before the sale are used.
1. Fewer than 30 days (or under 10 recent prices): **Uncertain**.
2. **Suspicious** if the sale price is less than 5% below the 30-day low or the 90-day median,
   or if the claimed original was rarely charged and overstates the saving.
3. **Genuine** if at least 10% below both (20% below the 30-day low for very volatile products).
4. Otherwise **Uncertain**.

Volatility score = (standard deviation / mean) / 0.25, capped at 1.
The thresholds are design choices, not learned values.

## ML check
Isolation Forest (unsupervised) is fitted on each product's pre-sale prices, then flags unusually high prices in the last 45 days. It adds a line to the
explanation and does not change the status.
The -0.60 score cut-off and 10% share were chosen on synthetic data, and it misses some cases.

## Limitations
- The sample data is synthetic and built around the same tricks as the rules,
  so its accuracy does not show real-world accuracy.
- A genuine sale repeated within 30 days can be flagged.
- A price raised more than about 45 days before the sale can pass.
- One product, one seller; no live scraping.
