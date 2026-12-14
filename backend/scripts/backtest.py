"""
Walk-forward backtest (no look-ahead):  python scripts/backtest.py HBL TRG FFC
At every 5-day step the model is refit (every 63 days) using ONLY earlier data, the
signal is read, and the REAL next-5-day return is recorded.
Reports: avg 5-day return after BUY / HOLD / SELL, and a simple strategy
(hold stock after BUY, cash otherwise) vs buy-and-hold.  Use --synthetic to smoke test.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from core import config, csp, thresholds
from core.features import (add_indicators, make_evidence, make_hmm_obs, _synthetic_prices)
from core.prob_engine import _fit_bundle, regime_series

STEP, REFIT_EVERY, WARMUP = config.HORIZON, 63, 700


def run(df):
    enr = add_indicators(df, min_rows=config.MIN_ROWS)
    close = enr["Close"].to_numpy()
    rows, bundle, last_fit = [], None, -10**9
    for i in range(WARMUP, len(enr) - STEP, STEP):
        if bundle is None or i - last_fit >= REFIT_EVERY:
            bundle = _fit_bundle(enr.iloc[:i], enr.index[i - 1]); last_fit = i
        hist = enr.iloc[:i]                                   # only the past
        ev = make_evidence(hist, bundle["edges"])
        obs, dates = make_hmm_obs(hist, bundle["edges"], n_symbols=config.HMM_SYMBOLS)
        ev["Regime"], _ = regime_series(bundle["hmm"], obs, dates)
        pred = bundle["bn"].predict(ev.iloc[-1])
        sw, run_ = csp.regime_stability(bundle["hmm"].viterbi(obs[-120:]))
        profile = config.RISK_PROFILES["moderate"]
        ok, _ = csp.check_stock(
            pred["n"], len(hist), sw, run_,
            min_n=profile["min_n"],
            regime_max_switches=profile["regime_max_switches"],
            regime_min_run=profile["regime_min_run"],
        )
        sig = thresholds.map_signal(ok, pred["p_up"], pred["mu"])
        rows.append({"date": enr.index[i - 1], "signal": sig, "fwd": close[i - 1 + STEP] / close[i - 1] - 1})
    return pd.DataFrame(rows)


def report(name, r):
    print(f"\n== {name}: {len(r)} decisions")
    print(r.groupby("signal")["fwd"].agg(count="size", avg_5d_return="mean").round(4))
    strat = np.where(r["signal"] == "BUY", r["fwd"], 0.0)
    print(f"strategy (BUY only, else cash): {np.prod(1+strat)-1:+.1%}   buy&hold: {np.prod(1+r['fwd'])-1:+.1%}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--synthetic" in sys.argv:
        report("synthetic", run(_synthetic_prices(1500)))
    else:
        from core.data_fetcher import StockDataFetcher
        f = StockDataFetcher()
        for t in args or ["HBL", "TRG", "FFC"]:
            df, err = f.get_stock_data(t, config.HISTORY_PERIOD)
            report(t, run(df)) if df is not None else print(t, "no data:", err)
