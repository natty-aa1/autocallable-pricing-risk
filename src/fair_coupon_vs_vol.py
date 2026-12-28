"""Fair coupon for both hypothetical notes, and fair coupon against volatility for the KOSPI 200 note.

Inputs (assumptions): r = 3%, q = 3% (HSCEI) / 2% (KOSPI 200), base vol = 3-year realised vol,
100,000 paths, seed 42. The fair coupon is the annual coupon that makes the note worth 100% of
notional to the investor (no issuer margin).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autocallable import PRODUCTS, fair_coupon, price_autocallable
from mc import simulate_gbm_paths

ROOT = Path(__file__).resolve().parents[1]
R = 0.03
N_PATHS = 100_000
SEED = 42
MARKET = {
    #             q      base (3y)  full sample  last 12m   (realised vols, fetch_data.py)
    "HSCEI":     (0.03, {"3y": 0.2492, "full": 0.2889, "12m": 0.1921}),
    "KOSPI 200": (0.02, {"3y": 0.4107, "full": 0.2458, "12m": 0.6380}),
}


def solve(name, sigma):
    """Simulate paths once, then solve for the fair coupon on those same paths."""
    q = MARKET[name][0]
    terms = PRODUCTS[name]
    paths = simulate_gbm_paths(100.0, R, q, sigma, terms["years"], N_PATHS, SEED)
    c = fair_coupon(paths, terms, R)
    check = price_autocallable(paths, terms, c, R)  # reprice at the answer: must be 100
    return c, check


# ---------------------------------------------------------------- 1) fair coupons
print(f"Fair coupon (note worth 100% of notional to the investor), {N_PATHS:,} paths, seed {SEED}\n")
print(f"  {'':10s} {'vol':>14s} {'fair coupon':>12s} {'price check':>12s} {'P(knock-in)':>12s} {'avg life':>9s}")
for name in PRODUCTS:
    for label, sigma in MARKET[name][1].items():
        c, chk = solve(name, sigma)
        tag = f"{label} {sigma:.2%}"
        print(f"  {name:10s} {tag:>14s} {c:>11.2%} {chk['price']:>12.4f} "
              f"{chk['p_knock_in']:>12.1%} {chk['avg_life']:>8.2f}y")

# ---------------------------------------------------------------- 2) fair coupon vs vol (KOSPI 200)
# Same seed at every vol (common random numbers), so the curve is smooth rather than jagged.
vols = np.arange(0.15, 0.6001, 0.025)
coupons = np.array([solve("KOSPI 200", v)[0] for v in vols])

print("\nKOSPI 200 fair coupon against vol")
for v, c in zip(vols, coupons):
    print(f"  vol {v:5.1%}: {c:6.2%}")
steps = np.diff(coupons)
print(f"  check: coupon rises with vol at every step: {bool((steps > 0).all())}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(vols * 100, coupons * 100, marker="o", linewidth=1.5, label="Fair coupon")
base = MARKET["KOSPI 200"][1]["3y"]
ax.axvline(base * 100, color="grey", linestyle="--", linewidth=1)
ax.text(base * 100 + 0.5, coupons.min() * 100, f"base case vol {base:.1%}", color="grey")
ax.axhline(8, color="tab:red", linestyle=":", linewidth=1)
ax.text(vols[0] * 100, 8.4, "8% p.a. coupon", color="tab:red")
ax.set_xlabel("Volatility (%)")
ax.set_ylabel("Fair coupon (% p.a.)")
ax.set_title("KOSPI 200 autocallable: fair coupon against volatility\n"
             "(3y, triggers 95% to 70%, 40% knock-in, r 3%, q 2%)")
ax.grid(alpha=0.3)
fig.tight_layout()
out = ROOT / "results" / "figures" / "kospi200_fair_coupon_vs_vol.png"
fig.savefig(out, dpi=150)
print(f"\nSaved figure -> {out.relative_to(ROOT)}")
