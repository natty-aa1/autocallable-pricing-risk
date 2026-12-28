"""Reprice the hypothetical HSCEI note with a simple local-vol skew.

    vol(S) = ATM vol - skew * ln(S / initial), clipped to [10%, 80%]     (see localvol.py)

Inputs: ATM vol 24.92% (3y realised), r 3%, q 3%, coupon 8.85% (fair under FLAT vol),
100,000 paths, seed 42. The same random draws are used for every level, bump and skew
(common random numbers). Vega = bump the whole vol curve by +/- 1 vol point. Issuer = minus note.

Assumption: the skew (0.25, plus 0.15 and 0.35 as tests) is assumed, NOT calibrated to
market option prices. Real skew also changes with maturity; this one does not.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from autocallable import PRODUCTS, fair_coupon, price_autocallable
from localvol import lv_pv
from mc import simulate_gbm_paths

ROOT = Path(__file__).resolve().parents[1]
R, Q, ATM = 0.03, 0.03, 0.2492
N_PATHS, SEED = 100_000, 42
TERMS = PRODUCTS["HSCEI"]
SKEWS = [0.0, 0.15, 0.25, 0.35]          # 0 = flat vol
BASE_SKEW = 0.25
LEVELS = np.arange(120.0, 29.9, -5.0)     # 19 levels
TIMES_LEFT = [3.0, 1.0]
VOL_BUMP = 0.01


def draws(years_left):
    """Random draws for one time left: same seed as simulate_gbm_paths, so flat results match."""
    return np.random.default_rng(SEED).standard_normal((N_PATHS, int(round(years_left * 252))))


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


z3 = draws(3.0)
coupon = fair_coupon(simulate_gbm_paths(100.0, R, Q, ATM, 3.0, N_PATHS, SEED), TERMS, R)

# ---------------------------------------------------------------- 1) zero-skew check
flat_paths = simulate_gbm_paths(100.0, R, Q, ATM, 3.0, N_PATHS, SEED)
old = price_autocallable(flat_paths, TERMS, coupon, R)
del flat_paths
new = lv_pv(z3, TERMS, coupon, R, Q, ATM, skew=0.0)
print("1) Zero-skew check (3y left, level 100%, coupon "
      f"{coupon:.2%}): flat-vol pricer {old['price']:.4f} (se {old['std_err']:.4f}), "
      f"local-vol engine with skew 0 {new.mean():.4f}")
print(f"   difference {new.mean() - old['price']:+.2e} = "
      f"{(new.mean() - old['price']) / old['std_err']:+.2f} std errors "
      f"(same random draws, so it should be ~0, not just within noise)")

# ---------------------------------------------------------------- 2) price at 100%, by skew
print(f"\n2) Note price at 100% of initial, 3y left, coupon {coupon:.2%} (fair under flat vol). "
      "Investor's side, % of notional.")
print(f"   {'skew':>5s} {'price':>8s} {'(se)':>6s} {'change vs flat':>15s} {'(se)':>6s} "
      f"{'P(loss)':>11s} {'fair coupon':>12s}  local vol at 100% / 70% / 50%")
flat_pv = None
for k in SKEWS:
    pv = lv_pv(z3, TERMS, coupon, R, Q, ATM, skew=k)
    if k == 0.0:
        flat_pv = pv
    diff = pv - flat_pv
    # P(loss): share of paths that knocked in and repaid only the final level (< 70% of notional).
    # Their discounted payoff is below 100 x e^(-3r); every other outcome pays more than that.
    p_loss = (pv < 100.0 * np.exp(-R * 3.0) - 1e-9).mean()
    fc = brentq(lambda c: lv_pv(z3, TERMS, c, R, Q, ATM, skew=k).mean() - 100.0, 0.0, 1.0, xtol=1e-7)
    vols = [min(max(ATM - k * np.log(L / 100.0), 0.10), 0.80) for L in (100, 70, 50)]
    print(f"   {k:>5.2f} {pv.mean():>8.2f} {se(pv):>6.2f} {diff.mean():>+15.2f} {se(diff):>6.2f} "
          f"{p_loss:>10.1%}  {fc:>11.2%}   " + " / ".join(f"{v:.1%}" for v in vols))
print("   (P(loss) = share of paths that knocked in and lost capital at maturity)")

# ---------------------------------------------------------------- 3) issuer vega profiles
results = {}   # (time left, skew) -> (vega array, se array)
for T in TIMES_LEFT:
    z = z3 if T == 3.0 else draws(T)
    for k in SKEWS:
        v, e = [], []
        for L in LEVELS:
            up = lv_pv(z, TERMS, coupon, R, Q, ATM, skew=k, spot=L, bump=+VOL_BUMP, elapsed=3.0 - T)
            dn = lv_pv(z, TERMS, coupon, R, Q, ATM, skew=k, spot=L, bump=-VOL_BUMP, elapsed=3.0 - T)
            d = -(up - dn) / 2                     # issuer vega, per path
            v.append(d.mean())
            e.append(se(d))
        results[(T, k)] = (np.array(v), np.array(e))


def crossing(v):
    """First level, scanning down from the peak, where vega turns negative (interpolated)."""
    k = int(np.argmax(v))
    for j in range(k, len(LEVELS) - 1):
        if v[j] > 0 >= v[j + 1]:
            return LEVELS[j] + (LEVELS[j + 1] - LEVELS[j]) * v[j] / (v[j] - v[j + 1])
    return np.nan


print("\n3) Issuer vega (% of notional per vol point; whole vol curve bumped +/- 1 point)")
print(f"   {'time left':>9s} {'skew':>5s} {'peak level':>11s} {'peak vega':>10s} {'(se)':>6s} "
      f"{'vs flat':>8s} {'turns negative':>15s} {'vega at 100%':>13s}")
for T in TIMES_LEFT:
    flat_peak = results[(T, 0.0)][0].max()
    for k in SKEWS:
        v, e = results[(T, k)]
        i = int(np.argmax(v))
        x = crossing(v)
        print(f"   {T:>8.1f}y {k:>5.2f} {LEVELS[i]:>10.0f}% {v[i]:>10.4f} {e[i]:>6.4f} "
              f"{(v[i] / flat_peak - 1):>+8.0%} {(f'about {x:.1f}%' if not np.isnan(x) else 'none'):>15s} "
              f"{v[list(LEVELS).index(100.0)]:>13.4f}")

print("\n   Full profiles (issuer vega by level)")
print("   " + f"{'level':>6s}" + "".join(f"{f'{T:.0f}y k={k:.2f}':>12s}" for T in TIMES_LEFT for k in SKEWS))
for j, L in enumerate(LEVELS):
    print("   " + f"{L:>5.0f}%" + "".join(f"{results[(T, k)][0][j]:>12.3f}" for T in TIMES_LEFT for k in SKEWS))

# ---------------------------------------------------------------- 4) chart
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
style = {0.0: dict(color="black", lw=2, ls="-", label="Flat vol"),
         0.15: dict(color="tab:red", lw=1, ls="--", label="Skew 0.15"),
         0.25: dict(color="tab:red", lw=2, ls="-", label="Skew 0.25 (base)"),
         0.35: dict(color="tab:red", lw=1, ls=":", label="Skew 0.35")}
for ax, T in zip(axes, TIMES_LEFT):
    for k in SKEWS:
        v, e = results[(T, k)]
        ax.plot(LEVELS, v, marker="o", markersize=3, **style[k])
        if k in (0.0, BASE_SKEW):
            ax.fill_between(LEVELS, v - 2 * e, v + 2 * e, color=style[k]["color"], alpha=0.12)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(TERMS["knock_in"] * 100, color="tab:green", linestyle="--", linewidth=1,
               label="Knock-in (50%)")
    ax.invert_xaxis()
    ax.set_title(f"{T:.0f} year{'s' if T > 1 else ''} left")
    ax.set_xlabel("Index level today (% of initial)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Issuer vega (% of notional per vol point)")
axes[1].legend(fontsize=8)
fig.suptitle(f"HSCEI autocallable: issuer vega, flat vol vs local-vol skew "
             f"(ATM {ATM:.2%}, coupon {coupon:.2%}, issuer short the note)\n"
             "Skew assumed: vol = ATM - skew x ln(level / initial), clipped 10% to 80%; bands = ±2 std errors")
fig.tight_layout()
out = ROOT / "results" / "figures" / "hscei_vega_flat_vs_skew.png"
fig.savefig(out, dpi=150)
print(f"\nSaved figure -> {out.relative_to(ROOT)}")
