"""explainer.py - plain-language reasons (explainability, course week 15).
Strings keep the existing UI markers (checkmark / cross) so the frontend can colour them."""
from .thresholds import LABELS


def build_signals(r):
    out = []
    out.append(f"📊 Regime: {r['regime']} (belief {r['regime_belief']:.0%})")
    out.append(
        f"🎯 P(up, next {r['horizon']} days) = {r['p_up']:.0%}; expected return "
        f"{r['mu']*100:+.2f}% ± {r['sigma']*100:.2f}%; based on {r['n']} similar past days")
    for w in r["why"]:
        ratio = w["ratio"]
        if ratio >= 1.15:
            out.append(f"✅ BULLISH: {w['feature']} = {w['value']} pushes toward Up (x{ratio:.2f})")
        elif ratio <= 0.87:
            out.append(f"❌ BEARISH: {w['feature']} = {w['value']} pushes toward Down (x{ratio:.2f})")
        else:
            out.append(f"➖ NEUTRAL: {w['feature']} = {w['value']} (x{ratio:.2f}, little effect)")
    if r["reasons"]:
        for x in r["reasons"]:
            out.append(f"⚠️ {x}")
    for x in r.get("warnings", []):
        out.append(f"⚠️ {x}")
    out.append(f"🧠 Decision: {LABELS[r['signal']]}")
    return out
