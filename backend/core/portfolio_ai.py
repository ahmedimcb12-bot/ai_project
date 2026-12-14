"""
portfolio_ai.py - Portfolio builder:  Bayes outputs -> CSP (who is eligible)
-> LP (how much each) -> whole shares.   Risk tolerance = Conservative / Moderate / Aggressive.
"""
import math
from numbers import Real

from . import config, csp, lp_allocator


class PortfolioAI:
    def __init__(self, engine, universe):
        self.engine = engine
        self.universe = list(universe)

    @staticmethod
    def _has_valid_fallback_data(report):
        numeric_fields = (
            "price", "mu", "sigma", "p_up", "strength", "confidence", "rsi", "macd",
        )
        if not isinstance(report, dict):
            return False
        if not isinstance(report.get("ticker"), str) or not report["ticker"]:
            return False
        if not isinstance(report.get("signal"), str):
            return False
        if not isinstance(report.get("regime"), str) or not isinstance(report.get("sector"), str):
            return False
        if not isinstance(report.get("signals"), list):
            return False
        if any(
            not isinstance(report.get(field), Real)
            or not math.isfinite(report[field])
            for field in numeric_fields
        ):
            return False
        return (
            report["price"] > 0
            and report["mu"] > 0
            and report["sigma"] > 0
            and 0 <= report["p_up"] <= 1
            and report.get("signal") != "SELL"
        )

    @staticmethod
    def _fallback_reasons(report, profile):
        reasons = csp.eligibility_reasons(report, profile)
        if not report.get("csp_pass", True):
            reasons.extend(
                f"Model trust: {reason}" for reason in report.get("reasons", [])
            )
        return reasons

    @staticmethod
    def _fallback_rank(report, profile):
        reasons = csp.eligibility_reasons(report, profile)
        p_up_gap = max(0.0, profile["min_p_up"] - report["p_up"])
        regime_mismatch = (
            profile.get("avoid_bear")
            and report["regime"] in ("Bear", "Uncertain")
        )
        strength = report.get("strength", 0.0)
        if not isinstance(strength, Real) or not math.isfinite(strength):
            strength = 0.0
        return (
            len(reasons),
            p_up_gap,
            bool(regime_mismatch),
            -strength,
        )

    def generate_portfolio(self, budget, risk_level="moderate", reports=None):
        profile = config.RISK_PROFILES[risk_level]
        reports = reports if reports is not None else self.engine.scan(
            self.universe, risk_level=risk_level
        )

        # 1) Prefer stocks that meet every rule; only then consider near-matches.
        strict_cands = [
            r for r in reports
            if self._has_valid_fallback_data(r) and csp.eligible(r, profile)
        ]
        result_type = "strict"
        cands = strict_cands
        if not cands:
            cands = [
                r for r in reports
                if self._has_valid_fallback_data(r)
                and csp.eligibility_reasons(r, profile)
            ]
            cands.sort(key=lambda r: self._fallback_rank(r, profile))
            result_type = "fallback"
        else:
            cands.sort(key=lambda r: r["strength"], reverse=True)

        if not cands:
            return {"success": False, "stocks": [], "summary": {},
                    "result_type": "none",
                    "message": f"No stock passes the {risk_level} rules right now "
                               f"(model signals are not strong enough). Staying in cash is a valid answer."}

        # 2) CSP step B: backtracking pick under max-names and sector limits.
        chosen = csp.select_portfolio(cands, profile["max_names"], profile["per_sector"])

        # 3) LP: maximise expected 5-day return under risk budget and caps.
        mu = [c["mu"] for c in chosen]
        sg = [c["sigma"] for c in chosen]
        sig_ref = sorted(c["sigma"] for c in cands)[len(cands) // 2]  # median sigma
        risk_limit = profile["risk_factor"] * sig_ref
        w, status = lp_allocator.allocate(mu, sg, profile["cap"], risk_limit)

        # 4) Convert weights to whole shares.
        items, invested = [], 0.0
        for c, wi in zip(chosen, w):
            shares = int(budget * wi / c["price"]) if c["price"] > 0 else 0
            if shares < 1:
                continue
            inv = shares * c["price"]
            invested += inv
            items.append({
                "ticker": c["ticker"], "price": c["price"], "shares": shares, "investment": inv,
                "allocation_percent": 0.0, "lp_weight": float(wi),
                "confidence": c["confidence"], "rsi": c["rsi"], "macd": c["macd"],
                "signal": c["signal"], "p_up": c["p_up"], "mu": c["mu"], "sigma": c["sigma"],
                "regime": c["regime"], "sector": c["sector"], "signals": c["signals"][:6],
            })
            if result_type == "fallback":
                items[-1]["fallback_reasons"] = self._fallback_reasons(c, profile)
        for it in items:
            it["allocation_percent"] = it["investment"] / budget * 100

        exp_ret = sum(it["investment"] / budget * it["mu"] for it in items)
        risk5 = sum(it["investment"] / budget * it["sigma"] for it in items)
        message = (
            f"Optimised a {risk_level} portfolio of {len(items)} stocks with linear programming"
            if items else "Budget too small to buy whole shares"
        )
        if result_type == "fallback" and items:
            message = (
                f"Fallback portfolio of {len(items)} near-match stocks; "
                "one or more selected rules were not met"
            )
        return {
            "success": bool(items),
            "result_type": result_type if items else "none",
            "message": message,
            "stocks": items,
            "summary": {
                "total_budget": budget, "total_invested": invested,
                "cash_remaining": budget - invested, "num_stocks": len(items),
                "percent_invested": invested / budget * 100, "risk_level": risk_level,
                "allocation_strategy": "linear programming",
                "expected_return_5d_pct": exp_ret * 100, "risk_5d_pct": risk5 * 100,
                "risk_limit_pct": risk_limit * 100, "max_weight_pct": profile["cap"] * 100,
                "eligible_count": len(strict_cands), "lp_status": status,
                "rebalance_days": config.HORIZON,
            },
        }
