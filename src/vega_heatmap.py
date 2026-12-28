"""Heatmap of issuer vega for the hypothetical HSCEI note, by index level and time left.

Grid: index level 120% down to 30% of initial (5% steps) x time left 3, 2.5, 2, 1.5, 1, 0.5 years.

Method
- Same note throughout: initial level 100, fair coupon 8.85% (solved at issue), vol 24.92%,
  r 3%, q 3%. Issuer vega = -(note price at vol+1pt - note price at vol-1pt) / 2, per vol point.
- Flat vol: a path started at level L is just L/100 x a path started at 100. So for each time left
  we simulate the vol +/- 1pt paths ONCE (seed 42) and reuse them at every level (common random
  numbers across the whole grid).
- With time left T, the note is 3 - T years old: only the observation dates still ahead count,
  each with its own trigger, and a call pays the coupon accrued since issue.

Assumptions
- At each grid point the note is alive (not called before) and, if the level is at or above 50%,
  has NOT knocked in before. Levels below 50% count as knocked in. A real aged note at, say, 60%
  may have dipped below 50% earlier; this map is for notes that have not.
- The time-left grid sits on observation dates (just after one has passed without a call).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

from autocallable import PRODUCTS, fair_coupon, price_autocallable
from mc import simulate_gbm_paths

ROOT = Path(__file__).resolve().parents[1]
R, Q = 0.03, 0.03
N_PATHS = 100_000
SEED = 42
VOL_BUMP = 0.01
TERMS = PRODUCTS["HSCEI"]
LEVELS = np.arange(120.0, 29.9, -5.0)               # 19 levels
TIMES_LEFT = [3.0, 2.5, 2.0, 1.5, 1.0, 0.5]


def price_at(paths, coupon, level, elapsed):
    """Note value (investor's side) at `level` % of initial, `elapsed` years after issue.
    Paths start at 100; dividing by 100*100/level is the same as starting them at `level`."""
    return price_autocallable(paths, TERMS, coupon, R, initial=100.0 * 100.0 / level, elapsed=elapsed)


def vega_map(sigma, coupon):
    """Issuer vega and its std error on the full (time left x level) grid."""
    vega = np.zeros((len(TIMES_LEFT), len(LEVELS)))
    err = np.zeros_like(vega)
    for i, T in enumerate(TIMES_LEFT):
        up = simulate_gbm_paths(100.0, R, Q, sigma + VOL_BUMP, T, N_PATHS, SEED)
        dn = simulate_gbm_paths(100.0, R, Q, sigma - VOL_BUMP, T, N_PATHS, SEED)
        for j, L in enumerate(LEVELS):
            diff = (price_at(up, coupon, L, 3.0 - T)["pv"] - price_at(dn, coupon, L, 3.0 - T)["pv"]) / 2
            vega[i, j] = -diff.mean()                         # issuer = minus the note
            err[i, j] = diff.std(ddof=1) / np.sqrt(N_PATHS)
        del up, dn
    return vega, err


def summarise(vega, err, label):
    """Per time left: level and size of the peak, and where vega first turns negative going down."""
    print(f"\n{label}")
    print(f"  {'time left':>9s} {'peak level':>11s} {'peak vega':>10s} {'(se)':>7s} "
          f"{'vega turns negative at':>23s}")
    rows = []
    for i, T in enumerate(TIMES_LEFT):
        k = int(np.argmax(vega[i]))
        cross = np.nan
        for j in range(k, len(LEVELS) - 1):                   # scan downwards from the peak
            a, b = vega[i, j], vega[i, j + 1]
            if a > 0 >= b:
                cross = LEVELS[j] + (LEVELS[j + 1] - LEVELS[j]) * a / (a - b)
                break
        rows.append((T, LEVELS[k], vega[i, k], cross))
        print(f"  {T:>8.1f}y {LEVELS[k]:>10.0f}% {vega[i, k]:>10.4f} {err[i, k]:>7.4f} "
              f"{(f'about {cross:.1f}%' if not np.isnan(cross) else 'stays positive'):>23s}")
    print(f"  largest std error anywhere on the grid: {err.max():.4f}")
    return rows


# ---------------------------------------------------------------- 1) checks on the aged-note pricer
# Zero vol, level 100, 0.5 years left (2.5 years old): the only date left is maturity at 3y, where
# 100% >= 70% trigger, so the note is called and pays 100 + 3 years of coupon, discounted 0.5y.
c_test = 0.0885
tiny = simulate_gbm_paths(100.0, R, Q, 1e-6, 0.5, 1_000, SEED)
got = price_at(tiny, c_test, 100.0, 2.5)["price"]
print(f"Check, zero vol, 0.5y left, level 100: price {got:.4f}, "
      f"expected {(100 + 300 * c_test) * np.exp(-R * 0.5):.4f}")
# Zero vol, level 60, 0.5y left: 60% < 70% trigger and not knocked in -> pays 100 + 3y coupon at maturity
got = price_at(tiny, c_test, 60.0, 2.5)["price"]
print(f"Check, zero vol, 0.5y left, level 60:  price {got:.4f}, expected the same (not knocked in)")
# Zero vol, level 45 (below barrier = knocked in), 0.5y left -> pays the final level, about 45
got = price_at(tiny, c_test, 45.0, 2.5)["price"]
print(f"Check, zero vol, 0.5y left, level 45:  price {got:.4f}, "
      f"expected {45 * np.exp((R - Q) * 0.5) * np.exp(-R * 0.5):.4f} (knocked in: pays final level)")

# ---------------------------------------------------------------- 2) the heatmap
SIGMA = 0.2492
coupon = fair_coupon(simulate_gbm_paths(100.0, R, Q, SIGMA, 3.0, N_PATHS, SEED), TERMS, R)
vega, err = vega_map(SIGMA, coupon)
rows = summarise(vega, err, f"HSCEI issuer vega (vol {SIGMA:.2%}, fair coupon {coupon:.2%}, "
                            f"{N_PATHS:,} paths, seed {SEED}), % of notional per vol point")

# Full grid, for the record
print("\n  Full grid (rows = level, columns = time left)")
print("  " + f"{'level':>6s}" + "".join(f"{T:>8.1f}y" for T in TIMES_LEFT))
for j, L in enumerate(LEVELS):
    print("  " + f"{L:>5.0f}%" + "".join(f"{vega[i, j]:>9.3f}" for i in range(len(TIMES_LEFT))))

# ---------------------------------------------------------------- 3) chart
fig, ax = plt.subplots(figsize=(9, 9))
x = np.array(TIMES_LEFT)
# Cell edges so each cell is centred on its grid value
xe = np.concatenate([[x[0] + 0.25], (x[:-1] + x[1:]) / 2, [x[-1] - 0.25]])
ye = np.concatenate([[LEVELS[0] + 2.5], (LEVELS[:-1] + LEVELS[1:]) / 2, [LEVELS[-1] - 2.5]])
# One symmetric colour scale: -m to +m, so white = zero and equal sizes get equal strength of colour
m = np.abs(vega).max()
norm = Normalize(vmin=-m, vmax=m)
cmap = plt.get_cmap("RdBu_r")
mesh = ax.pcolormesh(xe, ye, vega.T, cmap=cmap, norm=norm, shading="flat")
fig.colorbar(mesh, ax=ax, label="Issuer vega (% of notional per vol point)")
# Each number sits on a patch of its own cell colour, drawn above the lines, so the lines
# (peak path, zero contour, barrier) stop at the numbers instead of covering them
for i, T in enumerate(TIMES_LEFT):
    for j, L in enumerate(LEVELS):
        ax.text(T, L, f"{vega[i, j]:.2f}", ha="center", va="center", fontsize=6.5, zorder=6,
                color="white" if abs(norm(vega[i, j]) - 0.5) > 0.35 else "black",
                bbox=dict(facecolor=cmap(norm(vega[i, j])), edgecolor="none", pad=1.0))
ax.contour(x, LEVELS, vega.T, levels=[0.0], colors="black", linewidths=1.5, linestyles="-")
ax.plot([], [], color="black", linewidth=1.5, label="Vega = 0")
# Peak at each time left: outline the cell, and join the cells with a line drawn behind the numbers
ax.plot([r[0] for r in rows], [r[1] for r in rows], color="gold", linewidth=2, zorder=3,
        label="Peak vega at each time left (outlined)")
for T, L, _, _ in rows:
    i = TIMES_LEFT.index(T)
    ax.add_patch(plt.Rectangle((xe[i + 1], L - 2.5), xe[i] - xe[i + 1], 5.0, fill=False,
                               edgecolor="gold", linewidth=2.5, zorder=5))
ax.axhline(TERMS["knock_in"] * 100, color="tab:green", linestyle="--", linewidth=1.5,
           label=f"Knock-in barrier ({TERMS['knock_in']:.0%})")
ax.set_xlim(xe[0], xe[-1])  # 3y on the left, 0.5y on the right: the note ages left to right
ax.set_xlabel("Time left (years)")
ax.set_ylabel("Index level (% of initial)")
ax.set_title(f"HSCEI autocallable: issuer vega by index level and time left\n"
             f"(50% knock-in, fair coupon {coupon:.2%}, flat vol {SIGMA:.2%}, issuer short the note)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, frameon=False)
fig.tight_layout()
out = ROOT / "results" / "figures" / "hscei_vega_heatmap.png"
fig.savefig(out, dpi=150)
print(f"\nSaved figure -> {out.relative_to(ROOT)}")
