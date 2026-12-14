"""
lp_allocator.py - Linear Programming (course week 11).

maximize   sum(w_i * mu_i)                       expected 5-day return
subject to sum(w_i)           <= 1               rest stays in cash
           sum(w_i * sigma_i) <= risk_limit      portfolio risk budget
           0 <= w_i <= cap                       concentration limit
mu and sigma are on the 5-day horizon, so rebalance every 5 trading days.
"""
import numpy as np
from scipy.optimize import linprog


def allocate(mu, sigma, cap, risk_limit):
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    k = len(mu)
    if k == 0:
        return np.array([]), "no candidates"
    res = linprog(
        c=-mu,                                         # linprog minimises
        A_ub=np.vstack([np.ones(k), sigma]),
        b_ub=np.array([1.0, risk_limit]),
        bounds=[(0.0, cap)] * k,
        method="highs",
    )
    if not res.success:
        return np.zeros(k), res.message
    w = np.clip(res.x, 0.0, cap)
    w[w < 1e-6] = 0.0
    return w, "optimal"
