import pandas as pd
import pytest
from detector import analyse

def series(prices):
    return pd.DataFrame({"date": pd.date_range("2026-01-01", periods=len(prices)), "price": prices})

def test_real_drop():
    assert analyse(series([100]*60 + [70]), "2026-03-02", 100)["status"] == "Genuine"

def test_spike_then_sale():
    assert analyse(series([100]*50 + [150]*10 + [100]), "2026-03-02", 150)["status"] == "Suspicious"

def test_short_history():
    assert analyse(series([100]*10 + [70]), "2026-01-11", 100)["status"] == "Uncertain"

@pytest.mark.parametrize("claimed", [float("nan"), float("inf")])
def test_non_finite_claimed_price_is_rejected(claimed):
    with pytest.raises(ValueError, match="claimed original price"):
        analyse(series([100]*60 + [70]), "2026-03-02", claimed)

def test_infinite_history_price_is_rejected():
    prices = [100.0] * 60 + [70.0]
    prices[0] = float("inf")
    with pytest.raises(ValueError, match="finite positive prices"):
        analyse(series(prices), "2026-03-02", 100)
