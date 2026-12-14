"""
prob_engine.py - the probabilistic brain. Replaces the hard-coded rule_engine.

  prices -> features -> HMM regime -> Bayes net (p_up, mu, sigma, n)
         -> CSP trust check -> signal mapper -> explanation

train(ticker)   learns + saves artifacts/<TICKER>.pkl   (run rarely)
analyze(ticker) loads the artifact, predicts today      (run daily)
scan(tickers)   analyze() for many stocks in parallel
"""
import os
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd

from . import config, csp, explainer, thresholds
from .features import (add_indicators, fit_bins, make_evidence,
                       make_forward_returns, make_hmm_obs, make_labels,
                       train_index_with_embargo)
from .models.bayes import BayesNet
from .models.hmm import DiscreteHMM

_BEARISH_FIRST = list(config.REGIME_NAMES)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def regime_series(hmm, obs, dates):
    """FORWARD FILTER only (uses data up to day t), never smoothing -> no leakage."""
    beliefs = hmm.filter(obs)
    names = np.array(config.REGIME_NAMES)[beliefs.argmax(axis=1)]
    names = np.where(beliefs.max(axis=1) >= config.REGIME_MIN_BELIEF, names, "Uncertain")
    return pd.Series(names, index=dates, name="Regime"), beliefs


def _fit_bundle(enriched, tr_end):
    """Fit bins, HMM and Bayes net using ONLY rows up to tr_end."""
    edges = fit_bins(enriched[enriched.index <= tr_end])
    obs, dates = make_hmm_obs(enriched, edges, n_symbols=config.HMM_SYMBOLS)
    mask = np.asarray(dates <= tr_end)
    ret = enriched["ret"].to_numpy()

    hmm = DiscreteHMM(n_states=config.HMM_STATES, n_symbols=config.HMM_SYMBOLS)
    hmm.fit(obs[mask], n_iter=config.HMM_ITER, n_restarts=config.HMM_RESTARTS)
    hmm.label_by_values(obs[mask], ret[mask])        # state 0 = lowest mean return = Bear

    ev = make_evidence(enriched, edges)
    ev["Regime"], _ = regime_series(hmm, obs, dates)
    labels = make_labels(enriched, edges)
    fwd = make_forward_returns(enriched)
    idx = train_index_with_embargo(ev.index, tr_end)  # drop last 5 days (overlapping labels)
    bn = BayesNet().fit(ev.loc[idx], labels, fwd)
    return {"edges": edges, "hmm": hmm, "bn": bn}


def _evaluate(b, enriched, lo, hi):
    """Brier / accuracy on dates in (lo, hi]. hi=None means up to the end."""
    ev = make_evidence(enriched, b["edges"])
    obs, dates = make_hmm_obs(enriched, b["edges"], n_symbols=config.HMM_SYMBOLS)
    ev["Regime"], _ = regime_series(b["hmm"], obs, dates)
    labels = make_labels(enriched, b["edges"])
    idx = ev.index[(ev.index > lo) & ((ev.index <= hi) if hi is not None else True)]
    idx = idx.intersection(labels.index)
    if len(idx) < 30:
        return {"n": int(len(idx)), "brier": None, "baseline": None, "accuracy": None}
    out = b["bn"].predict_df(ev.loc[idx])
    y = (labels.loc[idx] == "Up").astype(int)
    return {
        "n": int(len(idx)),
        "brier": float(((out["p_up"] - y) ** 2).mean()),
        "baseline": float(((b["bn"].base_rate - y) ** 2).mean()),
        "accuracy": float(((out["p_up"] > 0.5).astype(int) == y).mean()),
        "mean_p_up": float(out["p_up"].mean()),
        "actual_up": float(y.mean()),
    }


def _snapshot(enriched):
    last, prev = enriched.iloc[-1], enriched.iloc[-2]
    ref = enriched["Close"].iloc[-22] if len(enriched) > 22 else enriched["Close"].iloc[0]
    return {
        "price": float(last["Close"]),
        "change": float(last["Close"] - prev["Close"]),
        "change_percent": float((last["Close"] / ref - 1) * 100),
        "rsi": float(last["rsi"]),
        "macd": float(last["macd"]),
        "volume": int(last["Volume"]),
        "as_of": str(enriched.index[-1].date()),
    }


# --------------------------------------------------------------------------
class ProbEngine:
    def __init__(self, fetcher=None):
        if fetcher is None:
            from .data_fetcher import StockDataFetcher
            fetcher = StockDataFetcher()
        self.fetcher = fetcher
        self._cache, self._art, self._locks = {}, {}, {}
        os.makedirs(config.ARTIFACT_DIR, exist_ok=True)

    # ---------------- artifacts ----------------
    def _path(self, ticker):
        return os.path.join(config.ARTIFACT_DIR, f"{ticker.upper()}.pkl")

    def load(self, ticker):
        t = ticker.upper()
        p = self._path(t)
        if not os.path.exists(p):
            return None
        mtime = os.path.getmtime(p)
        cached = self._art.get(t)
        if cached is not None and cached.get("_mtime") == mtime:   # retrained by script -> reload
            return cached
        with open(p, "rb") as f:
            art = pickle.load(f)
        art["hmm"] = DiscreteHMM.from_dict(art["hmm"])
        art["_mtime"] = mtime
        self._art[t] = art
        return art

    def has_model(self, ticker):
        return os.path.exists(self._path(ticker))

    # ---------------- training ----------------
    def train(self, ticker, df=None):
        t = ticker.upper()
        lock = self._locks.setdefault(t, threading.Lock())
        with lock:
            if df is None:
                df, err = self.fetcher.get_stock_data(t, config.HISTORY_PERIOD)
                if df is None:
                    raise ValueError(err or "no data")
            enriched = add_indicators(df, min_rows=config.MIN_ROWS)   # raises if too short
            n = len(enriched)
            tr_end = enriched.index[int(n * config.TRAIN_FRAC) - 1]
            va_end = enriched.index[int(n * (config.TRAIN_FRAC + config.VAL_FRAC)) - 1]

            # 1) honest evaluation: model sees TRAIN only
            b_eval = _fit_bundle(enriched, tr_end)
            val = _evaluate(b_eval, enriched, tr_end, va_end)
            test = _evaluate(b_eval, enriched, va_end, None)

            # 2) deployment model: refit on everything so it is not stale
            live = _fit_bundle(enriched, enriched.index[-1])
            art = {
                "edges": live["edges"], "hmm": live["hmm"].to_dict(), "bn": live["bn"],
                "meta": {"ticker": t, "trained_at": datetime.now().isoformat(timespec="seconds"),
                         "n_rows": int(n), "last_date": str(enriched.index[-1].date()),
                         "train_end": str(tr_end.date()), "val_end": str(va_end.date()),
                         "base_rate": live["bn"].base_rate, "val": val, "test": test},
            }
            with open(self._path(t), "wb") as f:
                pickle.dump(art, f)
            art["hmm"] = live["hmm"]
            art["_mtime"] = os.path.getmtime(self._path(t))
            self._art[t] = art
            self._cache = {
                key: value for key, value in self._cache.items() if key[0] != t
            }
            return art["meta"]

    # ---------------- prediction ----------------
    def analyze(self, ticker, df=None, auto_train=False, use_cache=True,
                risk_level="moderate"):
        """Full report for one stock. Returns None only if no price data at all."""
        t = ticker.upper()
        profile = config.RISK_PROFILES[risk_level]
        cache_key = (t, risk_level)
        if use_cache and df is None and cache_key in self._cache:
            ts, rep = self._cache[cache_key]
            if time.time() - ts < config.CACHE_TTL_SEC:
                return rep
        if df is None:
            df, err = self.fetcher.get_stock_data(t, config.LIVE_PERIOD)
            if df is None:
                return None
        enriched = add_indicators(df, min_rows=70)
        snap = _snapshot(enriched)

        art = self.load(t)
        if art is None and auto_train and config.AUTO_TRAIN_SINGLE:
            self.train(t)
            art = self.load(t)
        if art is None:
            return self._stub(t, snap, ["Model not trained yet (run scripts/train_models.py)"])

        edges, hmm, bn, meta = art["edges"], art["hmm"], art["bn"], art["meta"]
        ev = make_evidence(enriched, edges)
        obs, dates = make_hmm_obs(enriched, edges, n_symbols=config.HMM_SYMBOLS)
        ev["Regime"], beliefs = regime_series(hmm, obs, dates)
        row = ev.iloc[-1]
        pred = bn.predict(row)

        path = hmm.viterbi(obs[-120:])                 # offline, stability check only
        switches, run = csp.regime_stability(path)
        ok, reasons = csp.check_stock(
            pred["n"], meta["n_rows"], switches, run,
            min_n=profile["min_n"],
            regime_max_switches=profile["regime_max_switches"],
            regime_min_run=profile["regime_min_run"],
        )
        signal = thresholds.map_signal(ok, pred["p_up"], pred["mu"])

        why = bn.explain(row).to_dict("records")
        why.sort(key=lambda w: abs(np.log(max(w["ratio"], 1e-6))), reverse=True)
        age = (datetime.now() - datetime.fromisoformat(meta["trained_at"])).days
        warnings = [f"Model is {age} days old; retrain recommended"] if age > config.MODEL_MAX_AGE_DAYS else []

        rep = {
            "ticker": t, "model_available": True, "signal": signal, "horizon": config.HORIZON,
            "p_up": pred["p_up"], "mu": pred["mu"], "sigma": pred["sigma"], "n": pred["n"],
            "strength": thresholds.strength(pred["mu"], pred["sigma"]),
            "confidence": round(pred["p_up"] * 100, 1),
            "regime": str(row["Regime"]), "regime_belief": float(beliefs[-1].max()),
            "regime_probs": {n: float(p) for n, p in zip(config.REGIME_NAMES, beliefs[-1])},
            "regime_switches": switches, "regime_run": run,
            "csp_pass": ok, "reasons": reasons, "warnings": warnings,
            "evidence": {k: str(row[k]) for k in bn.features},
            "why": [{"feature": w["feature"], "value": str(w["value"]), "ratio": float(w["ratio"]),
                     "p_up_given": float(w["P(v|Up)"]), "p_down_given": float(w["P(v|Down)"])} for w in why],
            "trust": {"model_age_days": int(age), "train_rows": int(meta["n_rows"]),
                      "base_rate": float(meta["base_rate"]), "val": meta["val"], "test": meta["test"]},
            "sector": config.sector_of(t), **snap,
        }
        rep["signals"] = explainer.build_signals(rep)
        self._cache[cache_key] = (time.time(), rep)
        return rep

    def _stub(self, t, snap, reasons):
        rep = {"ticker": t, "model_available": False, "signal": thresholds.HOLD, "horizon": config.HORIZON,
               "p_up": 0.5, "mu": 0.0, "sigma": 0.0, "n": 0, "strength": 0.0, "confidence": 50.0,
               "regime": "Unknown", "regime_belief": 0.0, "regime_probs": {}, "regime_switches": 0,
               "regime_run": 0, "csp_pass": False, "reasons": reasons, "warnings": [],
               "evidence": {}, "why": [], "trust": {}, "sector": config.sector_of(t), **snap}
        rep["signals"] = explainer.build_signals(rep)
        return rep

    # ---------------- many stocks ----------------
    def scan(self, tickers, workers=None, risk_level="moderate"):
        def one(t):
            try:
                return self.analyze(t, risk_level=risk_level)
            except Exception as e:                       # one bad ticker never kills the scan
                print(f"[scan] {t}: {e}")
                return None
        with ThreadPoolExecutor(max_workers=workers or config.SCAN_WORKERS) as ex:
            return [r for r in ex.map(one, tickers) if r]
