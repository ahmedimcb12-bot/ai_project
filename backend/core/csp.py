"""
csp.py - Constraint Satisfaction (course week 10).

1) check_stock(): is the model trustworthy for this stock today?
   (variables = rules, each is a constraint; a stock passes if all hold)
2) select_portfolio(): backtracking search that picks WHICH stocks are
   eligible for a portfolio under the risk profile (max names, sector limit).
   The LP then decides HOW MUCH to put in each.
"""
import numpy as np
from . import config


def regime_stability(path, window=None):
    """path = Viterbi state path (offline). Returns (switches_in_window, current_run)."""
    window = window or config.REGIME_WINDOW
    path = np.asarray(path)
    tail = path[-window:]
    switches = int((tail[1:] != tail[:-1]).sum()) if len(tail) > 1 else 0
    run = 1
    for i in range(len(path) - 2, -1, -1):
        if path[i] != path[-1]:
            break
        run += 1
    return switches, run


def check_stock(n, n_rows, switches, run, min_n, regime_max_switches,
                regime_min_run, p_up=None, min_p_up=0.0):
    """Returns (passed, reasons). Every failed rule adds a plain-language reason."""
    reasons = []
    if n_rows < config.CSP_MIN_ROWS:
        reasons.append(f"Only {n_rows} rows of history (need {config.CSP_MIN_ROWS})")
    if n < min_n:
        reasons.append(f"Only {n} similar past days (need {min_n})")
    if switches > regime_max_switches:
        reasons.append(f"Regime unstable: {switches} switches in last {config.REGIME_WINDOW} days")
    if run < regime_min_run:
        reasons.append(f"Regime only held {run} day(s) (need {regime_min_run})")
    if p_up is not None and p_up < min_p_up:
        reasons.append(f"P(up) {p_up:.0%} below minimum {min_p_up:.0%}")
    return (len(reasons) == 0), reasons


def eligibility_reasons(report, profile):
    """Return portfolio-level rules a report does not satisfy."""
    r = report
    reasons = []
    if r["signal"] not in profile["signals"]:
        reasons.append(f"Signal {r['signal']} is not allowed for this risk profile")
    if r["mu"] <= 0:
        reasons.append("Expected return is not positive")
    if r["p_up"] < profile["min_p_up"]:
        reasons.append(f"P(up) {r['p_up']:.0%} is below {profile['min_p_up']:.0%}")
    if profile.get("avoid_bear") and r["regime"] in ("Bear", "Uncertain"):
        reasons.append(f"{r['regime']} regime is not allowed for this risk profile")
    return reasons


def eligible(report, profile):
    """Portfolio-level eligibility of one analysed stock for a risk profile."""
    return not eligibility_reasons(report, profile)


def select_portfolio(candidates, max_names, per_sector):
    """
    Backtracking CSP. Variables: candidates (already ranked best-first).
    Domain: {take, skip}. Constraints: <= max_names total, <= per_sector per sector.
    Bound: a branch that cannot beat the best selection found so far is pruned.
    Returns the chosen list (best-first order kept).
    """
    best = []

    def bt(i, chosen, counts):
        nonlocal best
        if len(chosen) > len(best):
            best = list(chosen)
        if len(chosen) == max_names or i == len(candidates):
            return
        if len(chosen) + (len(candidates) - i) <= len(best):      # cannot improve
            return
        c = candidates[i]
        sec = config.sector_of(c["ticker"])
        if counts.get(sec, 0) < per_sector:                        # value 1: take
            counts[sec] = counts.get(sec, 0) + 1
            chosen.append(c)
            bt(i + 1, chosen, counts)
            chosen.pop()
            counts[sec] -= 1
        if len(best) < max_names:                                  # value 0: skip
            bt(i + 1, chosen, counts)

    bt(0, [], {})
    return best
