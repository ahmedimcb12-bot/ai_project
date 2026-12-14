"""thresholds.py - signal mapper (FR11), a rule layer on the Bayes outputs."""
from . import config

BUY, SELL, HOLD = "BUY", "SELL", "HOLD"
LABELS = {BUY: "BUY", SELL: "SELL", HOLD: "HOLD"}


def map_signal(csp_ok, p_up, mu, buy_p=None, sell_p=None):
    buy_p = config.BUY_P_UP if buy_p is None else buy_p
    sell_p = config.SELL_P_UP if sell_p is None else sell_p
    if not csp_ok:
        return HOLD
    if p_up >= buy_p and mu > 0:
        return BUY
    # a "Down" day can still have a small positive return, so SELL needs mu < 0
    if p_up <= sell_p and mu < 0:
        return SELL
    return HOLD


def strength(mu, sigma):
    """Risk-adjusted score used to rank signals against each other."""
    return float(mu / sigma) if sigma and sigma > 0 else 0.0
