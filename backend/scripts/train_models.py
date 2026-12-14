"""
Train (learn + save) one model per stock.   Run from backend/:

    python scripts/train_models.py            # all 40 stocks
    python scripts/train_models.py HBL TRG    # only these

Prints validation / test Brier vs baseline so you can see whether the Bayes net
beats "always predict the base rate". Writes reports/results/validation.csv.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from core import config
from core.data_fetcher import StockDataFetcher
from core.prob_engine import ProbEngine
from api.app import ALL_PSX_STOCKS


def main(tickers):
    engine = ProbEngine(StockDataFetcher())
    rows = []
    for t in tickers:
        try:
            m = engine.train(t)
            v, te = m["val"], m["test"]
            beats = (v["brier"] is not None) and v["brier"] < v["baseline"]
            print(f"{t:7s} rows={m['n_rows']:5d} | val brier {v['brier']:.4f} vs base {v['baseline']:.4f} "
                  f"acc {v['accuracy']:.3f} {'OK' if beats else 'no gain'}")
            rows.append({"ticker": t, "rows": m["n_rows"],
                         **{f"val_{k}": v.get(k) for k in ("n", "brier", "baseline", "accuracy")},
                         **{f"test_{k}": te.get(k) for k in ("n", "brier", "baseline", "accuracy")}})
        except Exception as e:                      # one bad ticker never stops the rest
            print(f"{t:7s} FAILED -> {e}")
    if rows:
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        out = os.path.join(config.RESULTS_DIR, "validation.csv")
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"\nSaved {len(rows)} models to {config.ARTIFACT_DIR}\nTable: {out}")


if __name__ == "__main__":
    main([a.upper() for a in sys.argv[1:]] or ALL_PSX_STOCKS)
