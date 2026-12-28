"""Price the hypothetical HSCEI and KOSPI 200 autocallables with an 8% p.a. coupon.

Inputs (assumptions):
- r = 3% for both; q = 3% (HSCEI), 2% (KOSPI 200); constant over the 3 years.
- Base vol = 3-year realised vol to 18 Dec 2026 (fetch_data.py): HSCEI 24.92%, KOSPI 200 41.07%.
  We also reprice at the full-sample and 12-month realised vols.
- 100,000 paths, seed 42. Prices are % of notional, from the investor's side (value of the note held).
"""
import numpy as np

from autocallable import PRODUCTS, price_autocallable
from mc import simulate_gbm_paths

COUPON = 0.08
R = 0.03
N_PATHS = 100_000
SEED = 42

MARKET = {
    #             q      base (3y)  full sample  last 12m
    "HSCEI":     (0.03, {"3y": 0.2492, "full": 0.2889, "12m": 0.1921}),
    "KOSPI 200": (0.02, {"3y": 0.4107, "full": 0.2458, "12m": 0.6380}),
}


def run(name, sigma):
    q = MARKET[name][0]
    terms = PRODUCTS[name]
    paths = simulate_gbm_paths(100.0, R, q, sigma, terms["years"], N_PATHS, SEED)
    return price_autocallable(paths, terms, COUPON, R)


# ---------------------------------------------------------------- 1) zero-vol check
# With almost no vol the index barely moves (drift r - q is 0% or 1% a year), so every path
# is above 95% at the first observation: the note must be called at 6 months and pay 104%.
# Its price must be 104 discounted for half a year at 3%: 104 * exp(-0.015) = 102.4516.
for name in PRODUCTS:
    q = MARKET[name][0]
    paths = simulate_gbm_paths(100.0, R, q, 1e-6, 3.0, 1_000, SEED)
    res = price_autocallable(paths, PRODUCTS[name], COUPON, R)
    print(f"Zero-vol check, {name}: price {res['price']:.4f} (expected {104 * np.exp(-0.015):.4f}), "
          f"called at 6m: {res['p_call'][0]:.0%}")

# ---------------------------------------------------------------- 2) base case summary
results = {name: run(name, MARKET[name][1]["3y"]) for name in PRODUCTS}

print(f"\nSummary: 8% p.a. coupon, base-case vol, {N_PATHS:,} paths, seed {SEED}")
print("Prices are % of notional, investor's side.\n")
print(f"{'':32s}{'HSCEI':>12s}{'KOSPI 200':>12s}")
row = lambda label, f: print(f"{label:32s}" + "".join(f"{f(results[n]):>12s}" for n in PRODUCTS))
print(f"{'Knock-in barrier':32s}" + "".join(f"{PRODUCTS[n]['knock_in']:>12.0%}" for n in PRODUCTS))
print(f"{'Vol (3y realised)':32s}" + "".join(f"{MARKET[n][1]['3y']:>12.2%}" for n in PRODUCTS))
print(f"{'Dividend yield q':32s}" + "".join(f"{MARKET[n][0]:>12.0%}" for n in PRODUCTS))
row("Price (% notional)", lambda x: f"{x['price']:.2f}")
row("  std error", lambda x: f"{x['std_err']:.2f}")
for k, t in enumerate(results["HSCEI"]["obs_times"]):
    trig = PRODUCTS["HSCEI"]["triggers"][k]
    row(f"P(called at {t:.1f}y, trigger {trig:.0%})", lambda x, k=k: f"{x['p_call'][k]:.1%}")
row("P(matures, no knock-in)", lambda x: f"{x['p_maturity_no_ki']:.1%}")
row("P(matures, knocked in: loss)", lambda x: f"{x['p_maturity_ki']:.1%}")
row("  avg payout if loss", lambda x: f"{x['avg_loss_payoff']:.1f}")
row("P(knock-in while alive)", lambda x: f"{x['p_knock_in']:.1%}")
row("Average life (years)", lambda x: f"{x['avg_life']:.2f}")
row("Check: probabilities sum to", lambda x: f"{sum(x['p_call']) + x['p_maturity_no_ki'] + x['p_maturity_ki']:.4f}")

# ---------------------------------------------------------------- 3) vol sensitivity
print("\nPrice at other vols (% notional, investor's side)")
for name in PRODUCTS:
    parts = []
    for label, sigma in MARKET[name][1].items():
        res = results[name] if label == "3y" else run(name, sigma)
        parts.append(f"{label} vol {sigma:.2%}: {res['price']:.2f} (KI {res['p_knock_in']:.1%})")
    print(f"  {name:10s} " + "   ".join(parts))
