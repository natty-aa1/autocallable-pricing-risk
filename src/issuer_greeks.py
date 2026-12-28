"""Issuer Greeks of the hypothetical notes, by bump and reprice.

Part A: HSCEI note, 3 years left. Issuer delta, gamma and vega for index levels 120% down to 30%
        of initial in 5% steps, with standard errors. Plot all three.
Part B: Gamma stability check across 3 seeds.
Part C: KOSPI 200 issuer vega profile chart.

Setup
- Each note uses its fair coupon at base-case vol (fair_coupon_vs_vol.py), so it is worth 100% at a level of 100%.
- The issuer is short the note, so every issuer Greek = minus the note's (investor's) Greek.
- Bumps (central differences):
    delta: spot +/- 1% of initial
    gamma: spot +/- 5% of initial (a 1% bump is too noisy here: gamma comes out
           within 2 std errors of zero). A wider bump averages over the trigger/barrier jumps,
           at the cost of smoothing gamma over a 10-point range of levels.
    vega : vol +/- 1 vol point
- Common random numbers: every bumped price uses the same random draws (same seed), so price
  differences come from the bump, not from new noise.
- Levels already below the barrier count as knocked in (handled in price_autocallable).

Units: prices in % of notional, index level in % of initial.
  delta: change in value per 1% move in the index
  gamma: change in delta per 1% move in the index
  vega : change in value per 1 vol point

NOTE: bump-and-reprice Monte Carlo Greeks are noisy near barriers. Knock-in and autocall are on/off
events, so a small bump flips a few paths from "safe" to "knocked in" (or "called"), and the price
jumps instead of moving smoothly. Each Greek comes with a standard error so the noise is visible.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from autocallable import PRODUCTS, fair_coupon, price_autocallable
from mc import simulate_gbm_paths

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
R = 0.03
N_PATHS = 100_000
SEED = 42
GAMMA_SEEDS = [42, 7, 123]
MARKET = {"HSCEI": (0.03, 0.2492), "KOSPI 200": (0.02, 0.4107)}  # (q, base 3y vol)
DELTA_BUMP = 1.0   # % of initial
GAMMA_BUMP = 5.0   # % of initial
VOL_BUMP = 0.01    # 1 vol point


def simulate(name, sigma, seed=SEED):
    q = MARKET[name][0]
    return simulate_gbm_paths(100.0, R, q, sigma, PRODUCTS[name]["years"], N_PATHS, seed)


def price_at(paths, terms, coupon, spot):
    """Value of the note (investor's side) when today's index is `spot` % of the initial level.

    The paths start at 100. Starting at `spot` instead multiplies every path by spot/100.
    Dividing the unscaled paths by a smaller reference level, 100 * 100 / spot, gives exactly
    the same levels, without copying a 600 MB array for every level.
    """
    return price_autocallable(paths, terms, coupon, R, initial=100.0 * 100.0 / spot)


def se(per_path):
    """Standard error of a Monte Carlo average: std / sqrt(number of paths)."""
    return per_path.std(ddof=1) / np.sqrt(len(per_path))


def delta_gamma(paths, terms, coupon, spot):
    """Note (investor) delta and gamma at one level, with standard errors."""
    p0 = price_at(paths, terms, coupon, spot)["pv"]
    d_up = price_at(paths, terms, coupon, spot + DELTA_BUMP)["pv"]
    d_dn = price_at(paths, terms, coupon, spot - DELTA_BUMP)["pv"]
    g_up = price_at(paths, terms, coupon, spot + GAMMA_BUMP)["pv"]
    g_dn = price_at(paths, terms, coupon, spot - GAMMA_BUMP)["pv"]
    d = (d_up - d_dn) / (2 * DELTA_BUMP)           # per path
    g = (g_up - 2 * p0 + g_dn) / GAMMA_BUMP**2      # per path
    return p0.mean(), d.mean(), se(d), g.mean(), se(g)


# ================================================================ Part A: HSCEI Greeks profile
name = "HSCEI"
q, sigma = MARKET[name]
terms = PRODUCTS[name]
levels = np.arange(120.0, 29.9, -5.0)   # 19 levels: 120, 115, ..., 30

base = simulate(name, sigma)
coupon = fair_coupon(base, terms, R)
rows = [delta_gamma(base, terms, coupon, s) for s in levels]
del base  # free ~600 MB before simulating the vol-bumped paths

up_paths, dn_paths = simulate(name, sigma + VOL_BUMP), simulate(name, sigma - VOL_BUMP)
vega, vega_se = [], []
for s in levels:
    up, dn = price_at(up_paths, terms, coupon, s)["pv"], price_at(dn_paths, terms, coupon, s)["pv"]
    vega.append(((up - dn) / 2).mean())
    vega_se.append(se((up - dn) / 2))
del up_paths, dn_paths

price = np.array([r[0] for r in rows])
# Issuer side = minus the note's Greek (std errors are the same either way)
i_delta, delta_se = -np.array([r[1] for r in rows]), np.array([r[2] for r in rows])
i_gamma, gamma_se = -np.array([r[3] for r in rows]), np.array([r[4] for r in rows])
i_vega, vega_se = -np.array(vega), np.array(vega_se)

print(f"Part A: {name} ISSUER Greeks, 3 years left, fair coupon {coupon:.2%}, vol {sigma:.2%}, "
      f"r {R:.0%}, q {q:.0%}, {N_PATHS:,} paths, seed {SEED}")
print(f"Bumps: delta +/-{DELTA_BUMP:.0f}%, gamma +/-{GAMMA_BUMP:.0f}%, vega +/-1 vol point. "
      f"Issuer = minus the note (investor). Knock-in barrier {terms['knock_in']:.0%}.\n")
print(f"  {'level':>6s} {'note price':>10s} | {'delta':>8s} {'(se)':>7s} | {'gamma':>8s} {'(se)':>7s} | "
      f"{'vega':>8s} {'(se)':>7s}")
for i, s in enumerate(levels):
    print(f"  {s:>5.0f}% {price[i]:>10.2f} | {i_delta[i]:>8.4f} {delta_se[i]:>7.4f} | "
          f"{i_gamma[i]:>8.4f} {gamma_se[i]:>7.4f} | {i_vega[i]:>8.4f} {vega_se[i]:>7.4f}")


def significant(x, e):
    """Levels where the Greek is more than 2 standard errors away from zero."""
    return ", ".join(f"{s:.0f}" for s, v, err in zip(levels, x, e) if abs(v) > 2 * err) or "none"


k = int(np.argmax(i_vega))
print(f"\n  peak issuer vega: {i_vega[k]:.4f} at {levels[k]:.0f}% "
      f"(neighbours: {levels[max(k-1,0)]:.0f}% {i_vega[max(k-1,0)]:.4f}, "
      f"{levels[min(k+1,len(levels)-1)]:.0f}% {i_vega[min(k+1,len(levels)-1)]:.4f})")
for i in range(len(levels) - 1):
    a, b = i_vega[i], i_vega[i + 1]
    if a * b < 0:
        x = levels[i] + (levels[i + 1] - levels[i]) * a / (a - b)
        print(f"  issuer vega changes sign between {levels[i]:.0f}% and {levels[i+1]:.0f}% (about {x:.1f}%)")
print(f"  gamma more than 2 std errors from zero at levels (%): {significant(i_gamma, gamma_se)}")
print(f"  vega  more than 2 std errors from zero at levels (%): {significant(i_vega, vega_se)}")

# Chart: three panels sharing the x axis, each with a +/- 2 std error band
fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
panels = [(i_delta, delta_se, "Issuer delta\n(% notional per 1% move)"),
          (i_gamma, gamma_se, f"Issuer gamma\n(per 1% move, {GAMMA_BUMP:.0f}% bump)"),
          (i_vega, vega_se, "Issuer vega\n(% notional per vol point)")]
for ax, (y, e, label) in zip(axes, panels):
    ax.fill_between(levels, y - 2 * e, y + 2 * e, alpha=0.25, label="±2 std errors")
    ax.plot(levels, y, marker="o", markersize=4, linewidth=1.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(terms["knock_in"] * 100, color="tab:red", linestyle="--", linewidth=1,
               label=f"Knock-in ({terms['knock_in']:.0%})")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[2].plot(levels[k], i_vega[k], marker="*", markersize=14, color="tab:orange",
             label=f"Peak vega {i_vega[k]:.2f} at {levels[k]:.0f}%", zorder=5)
axes[0].legend(fontsize=8, loc="lower left")
axes[2].legend(fontsize=8, loc="upper right")
axes[2].invert_xaxis()  # read left to right as the index falls
axes[2].set_xlabel("Index level today (% of initial)")
axes[0].set_title(f"HSCEI autocallable: issuer Greeks with 3 years left\n"
                  f"(50% knock-in, fair coupon {coupon:.2%}, vol {sigma:.2%}, issuer short the note)")
fig.tight_layout()
out = FIGS / "hscei_issuer_greeks.png"
fig.savefig(out, dpi=150)
plt.close(fig)
print(f"\nSaved figure -> {out.relative_to(ROOT)}")

# ================================================================ Part B: gamma across 3 seeds
# Same note and coupon; only the random draws change. If gamma is well measured, the three seeds
# should agree to within a couple of standard errors at each level.
print(f"\nPart B: {name} issuer gamma ({GAMMA_BUMP:.0f}% bump) across seeds {GAMMA_SEEDS}")
gam = {}
for sd in GAMMA_SEEDS:
    paths = simulate(name, sigma, seed=sd)
    gam[sd] = np.array([-delta_gamma(paths, terms, coupon, s)[3] for s in levels])
    del paths
spread = np.max([gam[s] for s in GAMMA_SEEDS], axis=0) - np.min([gam[s] for s in GAMMA_SEEDS], axis=0)
print(f"  {'level':>6s} " + "".join(f"{'seed ' + str(s):>10s}" for s in GAMMA_SEEDS) +
      f"{'max-min':>9s} {'se':>7s} {'spread/se':>10s}")
for i, s in enumerate(levels):
    print(f"  {s:>5.0f}% " + "".join(f"{gam[sd][i]:>10.4f}" for sd in GAMMA_SEEDS) +
          f"{spread[i]:>9.4f} {gamma_se[i]:>7.4f} {spread[i] / gamma_se[i]:>10.1f}")
signs = np.sign([gam[s] for s in GAMMA_SEEDS])
agree = (signs == signs[0]).all(axis=0)
print(f"  max spread across seeds: {spread.max():.4f} at {levels[np.argmax(spread)]:.0f}%; "
      f"largest spread/se: {(spread / gamma_se).max():.1f}")
print(f"  all three seeds agree on the sign of gamma at {agree.sum()} of {len(levels)} levels"
      + ("" if agree.all() else f" (not at: {', '.join(f'{s:.0f}%' for s in levels[~agree])})"))

# ================================================================ Part C: KOSPI 200 vega chart
# Two path sets (vol +/- 1 point) reused at every level.
name = "KOSPI 200"
q, sigma = MARKET[name]
terms = PRODUCTS[name]
c = fair_coupon(simulate(name, sigma), terms, R)
spots = np.arange(120.0, 29.9, -2.5)    # 37 points: 120, 117.5, ..., 30
up_paths, dn_paths = simulate(name, sigma + VOL_BUMP), simulate(name, sigma - VOL_BUMP)
issuer_vega, k_se = [], []
for s in spots:
    up, dn = price_at(up_paths, terms, c, s)["pv"], price_at(dn_paths, terms, c, s)["pv"]
    issuer_vega.append(-((up - dn) / 2).mean())
    k_se.append(se((up - dn) / 2))
issuer_vega, k_se = np.array(issuer_vega), np.array(k_se)

i_peak = int(np.argmax(issuer_vega))
flips = []
for i in range(len(spots) - 1):
    a, b = issuer_vega[i], issuer_vega[i + 1]
    if a * b < 0:
        flips.append(spots[i] + (spots[i + 1] - spots[i]) * a / (a - b))
print(f"\nPart C: {name} issuer vega (fair coupon {c:.2%}, vol {sigma:.2%}, 3 years left)")
print(f"  peak {issuer_vega[i_peak]:.4f} at {spots[i_peak]:.1f}%; sign change at about "
      + (", ".join(f"{x:.1f}%" for x in flips) if flips else "none"))

fig, ax = plt.subplots(figsize=(9, 5))
ax.fill_between(spots, issuer_vega - 2 * k_se, issuer_vega + 2 * k_se,
                alpha=0.2, label="±2 std errors (MC noise)")
ax.plot(spots, issuer_vega, marker="o", markersize=4, linewidth=1.5, label="Issuer vega")
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(terms["knock_in"] * 100, color="tab:red", linestyle="--", linewidth=1,
           label=f"Knock-in barrier ({terms['knock_in']:.0%})")
ax.plot(spots[i_peak], issuer_vega[i_peak], marker="*", markersize=14, color="tab:orange",
        label=f"Peak: {issuer_vega[i_peak]:.2f} at {spots[i_peak]:.1f}%", zorder=5)
for j, x in enumerate(flips):
    ax.axvline(x, color="tab:green", linestyle=":", linewidth=1.2,
               label="Vega changes sign" if j == 0 else None)
    ax.annotate(f"{x:.1f}%", (x, 0), textcoords="offset points", xytext=(4, 6), color="tab:green")
ax.invert_xaxis()
ax.set_xlabel("Index level today (% of initial)")
ax.set_ylabel("Issuer vega (% of notional per vol point)")
ax.set_title(f"{name} autocallable: issuer vega as the index falls\n"
             f"(3y left, 40% knock-in, fair coupon {c:.2%}, vol {sigma:.2%}, issuer short the note)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = FIGS / "kospi200_issuer_vega_profile.png"
fig.savefig(out, dpi=150)
print(f"Saved figure -> {out.relative_to(ROOT)}")
