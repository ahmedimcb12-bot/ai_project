"""Run from backend/:  python -m pytest tests -q   (or: python tests/test_pipeline.py)"""
import os, sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from core import config, csp, thresholds, lp_allocator
from core.features import _synthetic_prices
from core.models.hmm import DiscreteHMM
from core.portfolio_ai import PortfolioAI
from core.prob_engine import ProbEngine


def test_signal_mapper():
    assert thresholds.map_signal(False, .9, .05) == "HOLD"
    assert set(thresholds.LABELS) == {"BUY", "SELL", "HOLD"}
    assert thresholds.map_signal(True, .7, .02) == "BUY"
    assert thresholds.map_signal(True, .3, -.01) == "SELL"
    assert thresholds.map_signal(True, .3, +.01) == "HOLD"       # Down-ish but mu > 0 -> not a SELL
    assert thresholds.map_signal(True, .5, 0.0) == "HOLD"


def test_csp_rules_and_backtracking():
    ok, why = csp.check_stock(
        n=5, n_rows=300, switches=9, run=1,
        min_n=12, regime_max_switches=7, regime_min_run=2,
    )
    assert not ok and len(why) == 3
    cands = [{"ticker": t} for t in ["HBL", "MCB", "UBL", "OGDC", "FFC"]]   # 3 banks first
    pick = csp.select_portfolio(cands, max_names=4, per_sector=2)
    assert [c["ticker"] for c in pick] == ["HBL", "MCB", "OGDC", "FFC"]   # UBL dropped: sector cap


def test_csp_threshold_boundaries_without_evidence_backoff():
    thresholds = dict(min_n=12, regime_max_switches=7, regime_min_run=2)
    ok, reasons = csp.check_stock(n=12, n_rows=300, switches=7, run=2, **thresholds)
    assert ok and not reasons

    ok, reasons = csp.check_stock(n=11, n_rows=300, switches=7, run=2, **thresholds)
    assert not ok and reasons == ["Only 11 similar past days (need 12)"]

    ok, reasons = csp.check_stock(n=12, n_rows=299, switches=7, run=2, **thresholds)
    assert not ok and reasons == ["Only 299 rows of history (need 300)"]

    ok, reasons = csp.check_stock(n=12, n_rows=300, switches=8, run=2, **thresholds)
    assert not ok and reasons == ["Regime unstable: 8 switches in last 20 days"]

    ok, reasons = csp.check_stock(n=12, n_rows=300, switches=7, run=1, **thresholds)
    assert not ok and reasons == ["Regime only held 1 day(s) (need 2)"]

    conservative = config.RISK_PROFILES["conservative"]
    ok, reasons = csp.check_stock(
        n=10, n_rows=300, switches=10, run=3,
        min_n=conservative["min_n"],
        regime_max_switches=conservative["regime_max_switches"],
        regime_min_run=conservative["regime_min_run"],
    )
    assert not ok
    assert reasons == [
        "Only 10 similar past days (need 12)",
        "Regime unstable: 10 switches in last 20 days",
    ]


def _portfolio_report(ticker, signal="BUY", p_up=0.6, mu=0.02, price=100.0):
    return {
        "ticker": ticker, "signal": signal, "p_up": p_up, "mu": mu, "sigma": 0.02,
        "price": price, "strength": mu / 0.02, "confidence": p_up * 100,
        "rsi": 50.0, "macd": 0.1, "regime": "Bull", "sector": "Technology",
        "signals": [],
    }


def test_portfolio_fallback_is_labeled_and_excludes_unsafe_reports():
    reports = [
        _portfolio_report("HOLD1", signal="HOLD", p_up=0.54),
        _portfolio_report("SELL1", signal="SELL"),
        _portfolio_report("NEG1", mu=-0.01),
        _portfolio_report("BADPRICE", price=float("nan")),
    ]
    portfolio = PortfolioAI(None, []).generate_portfolio(
        10000, risk_level="conservative", reports=reports
    )

    assert portfolio["success"]
    assert portfolio["result_type"] == "fallback"
    assert [stock["ticker"] for stock in portfolio["stocks"]] == ["HOLD1"]
    assert portfolio["stocks"][0]["fallback_reasons"]


def test_portfolio_fallback_ranks_nearer_probability_first():
    reports = [
        _portfolio_report("FAR", signal="HOLD", p_up=0.52),
        _portfolio_report("NEAR", signal="HOLD", p_up=0.54),
    ]
    portfolio = PortfolioAI(None, []).generate_portfolio(
        10000, risk_level="conservative", reports=reports
    )

    assert portfolio["success"]
    assert portfolio["result_type"] == "fallback"
    assert [stock["ticker"] for stock in portfolio["stocks"]] == ["NEAR", "FAR"]


def test_portfolio_strict_selection_stays_strict():
    report = _portfolio_report("BUY1")
    portfolio = PortfolioAI(None, []).generate_portfolio(
        10000, risk_level="moderate", reports=[report]
    )

    assert portfolio["success"]
    assert portfolio["result_type"] == "strict"
    assert portfolio["summary"]["eligible_count"] == 1
    assert "fallback_reasons" not in portfolio["stocks"][0]


def test_portfolio_returns_no_portfolio_when_fallback_cannot_buy_shares():
    report = _portfolio_report("EXPENSIVE", signal="HOLD", p_up=0.54, price=10000)
    portfolio = PortfolioAI(None, []).generate_portfolio(
        1000, risk_level="conservative", reports=[report]
    )

    assert not portfolio["success"]
    assert portfolio["result_type"] == "none"
    assert portfolio["stocks"] == []


def test_portfolio_returns_no_portfolio_when_fallback_data_is_invalid():
    reports = [
        _portfolio_report("SELL1", signal="SELL"),
        _portfolio_report("NEG1", mu=-0.01),
        _portfolio_report("BADPRICE", price=float("nan")),
    ]
    portfolio = PortfolioAI(None, []).generate_portfolio(
        10000, risk_level="conservative", reports=reports
    )

    assert not portfolio["success"]
    assert portfolio["result_type"] == "none"
    assert portfolio["stocks"] == []


def test_lp_respects_constraints():
    w, st = lp_allocator.allocate([.03, .02, .01], [.04, .03, .02], cap=.4, risk_limit=.03)
    assert st == "optimal" and w.sum() <= 1 + 1e-9 and (w <= .4 + 1e-9).all()
    assert (w * np.array([.04, .03, .02])).sum() <= .03 + 1e-9


def test_hmm_save_load_and_causal_filter():
    obs = np.random.default_rng(0).integers(0, 5, 400)
    h = DiscreteHMM(3, 5); h.fit(obs, n_iter=20, n_restarts=1)
    h2 = DiscreteHMM.from_dict(h.to_dict())
    assert np.allclose(h.filter(obs), h2.filter(obs))
    assert np.allclose(h.filter(obs[:300]), h.filter(obs)[:300])       # no look-ahead


def test_engine_end_to_end(tmp_path):
    config.ARTIFACT_DIR = str(tmp_path)
    class F: pass
    e = ProbEngine(F()); df = _synthetic_prices(1300)
    e.train("TST", df)
    e.load("TST")["bn"]._combo_counts.clear()
    r = e.analyze("TST", df=df.iloc[-260:], use_cache=False)
    assert r["model_available"] is True
    assert r["n"] == 0
    assert 0.05 <= r["p_up"] <= 0.95 and r["sigma"] > 0 and r["signal"] in thresholds.LABELS
    assert abs(sum(r["regime_probs"].values()) - 1) < 1e-6


def test_untrained_stock_defaults_to_hold(tmp_path):
    config.ARTIFACT_DIR = str(tmp_path)
    class F: pass
    engine = ProbEngine(F())

    report = engine._stub("TST", {}, ["Model not trained yet"])

    assert report["model_available"] is False
    assert report["signal"] == "HOLD"
    assert report["csp_pass"] is False


def test_engine_scan_passes_risk_level(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ARTIFACT_DIR", str(tmp_path))

    class F: pass
    engine = ProbEngine(F())
    calls = []

    def analyze(ticker, risk_level="moderate"):
        calls.append((ticker, risk_level))
        return {"ticker": ticker}

    monkeypatch.setattr(engine, "analyze", analyze)
    reports = engine.scan(["TST"], workers=1, risk_level="aggressive")

    assert reports == [{"ticker": "TST"}]
    assert calls == [("TST", "aggressive")]


if __name__ == "__main__":
    import tempfile, pathlib
    for f in (
        test_signal_mapper, test_csp_rules_and_backtracking,
        test_portfolio_fallback_is_labeled_and_excludes_unsafe_reports,
        test_portfolio_fallback_ranks_nearer_probability_first,
        test_portfolio_strict_selection_stays_strict,
        test_portfolio_returns_no_portfolio_when_fallback_cannot_buy_shares,
        test_portfolio_returns_no_portfolio_when_fallback_data_is_invalid,
        test_lp_respects_constraints, test_hmm_save_load_and_causal_filter,
    ):
        f(); print("ok", f.__name__)
    test_engine_end_to_end(pathlib.Path(tempfile.mkdtemp())); print("ok test_engine_end_to_end")
