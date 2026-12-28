"""Price a 1-year at-the-money call by Monte Carlo and compare with Black-Scholes.

Inputs are the HSCEI base case: r = 3% and q = 3% (assumed, constant) and sigma = 24.92%
(HSCEI 3-year realised vol to 18 Dec 2026, from fetch_data.py).
Spot = 100, so prices read directly as % of the starting index level (= % of notional).
"""
from mc import bs_call, mc_call, simulate_gbm_paths

SPOT, STRIKE = 100.0, 100.0  # at the money
R, Q = 0.03, 0.03
SIGMA = 0.2492
YEARS = 1.0
SEED = 42

# 1) The exact answer from the formula
bs = bs_call(SPOT, STRIKE, R, Q, SIGMA, YEARS)

# 2) Monte Carlo with 100k paths, and the gap to Black-Scholes measured in standard errors
paths = simulate_gbm_paths(SPOT, R, Q, SIGMA, YEARS, n_paths=100_000, seed=SEED)
mc, se = mc_call(paths, STRIKE, R, YEARS)
print("1-year ATM European call (spot 100, r 3%, q 3%, vol 24.92%), price as % of spot")
print(f"  Black-Scholes : {bs:.4f}")
print(f"  Monte Carlo   : {mc:.4f}  (std error {se:.4f}, 100,000 paths, seed {SEED})")
print(f"  Difference    : {mc - bs:+.4f}  = {(mc - bs) / se:+.2f} std errors")

# Extra check: under risk-neutral GBM the average final price must equal the forward S*e^((r-q)T)
print(f"  Mean S_T      : {paths[:, -1].mean():.4f}  vs forward {SPOT:.4f} (r = q, so forward = spot)")

# 3) Convergence: same seed, more paths. The std error should shrink like 1/sqrt(paths).
print("\nConvergence (same seed)")
print(f"  {'paths':>8} {'MC price':>9} {'std err':>8} {'MC - BS':>8} {'in SEs':>7}")
for n in [10_000, 50_000, 100_000]:
    p, s = mc_call(simulate_gbm_paths(SPOT, R, Q, SIGMA, YEARS, n_paths=n, seed=SEED), STRIKE, R, YEARS)
    print(f"  {n:>8,} {p:>9.4f} {s:>8.4f} {p - bs:>+8.4f} {(p - bs) / s:>+7.2f}")
