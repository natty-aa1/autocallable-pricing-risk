"""Issuer delta-hedges hypothetical HSCEI notes on the real index path.

Part 1: one note issued on the first trading day of February 2021. Compare no hedge, weekly
        rebalancing and daily rebalancing. Plot index level, hedge size and cumulative hedged P&L.
Part 2: notes issued on the first trading day of every quarter from 2010, daily hedge. Plot hedged
        P&L against (realised vol over the note's life - pricing vol).

Terms: HSCEI version (triggers 95 to 70%, 50% knock-in), 8% p.a. coupon, r 3%, q 3%.
Pricing vol: realised vol over the 252 trading days before issue (no future data).
Repricing: numba Monte Carlo engine, 50,000 paths, seed 42, same draws every day.
P&L: issuer's side, % of notional, at the redemption date. No transaction costs.
This project does not model a vol hedge (a dealer would also trade options or sell vol).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autocallable import PRODUCTS
from fetch_data import LAST_DATE
from hedge import hedge_note
from replay import obs_dates

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
TODAY = pd.Timestamp(LAST_DATE)   # 18 Dec 2026
TERMS = PRODUCTS["HSCEI"]
COUPON, R, Q = 0.08, 0.03, 0.03
N_PATHS = 50_000

hscei = pd.read_csv(ROOT / "data" / "raw" / "HSCE.csv", index_col=0, parse_dates=True)["Close"].dropna()
hscei = hscei[hscei.index <= TODAY]
draws = {s: np.random.default_rng(s).standard_normal((N_PATHS, 800)) for s in (42, 7)}  # 800 days > 3y

# ================================================================ Part 1: February 2021 note
issue = hscei.index[hscei.index >= "2021-02-01"][0]
runs = {m: hedge_note(hscei, issue, TERMS, COUPON, R, Q, draws[42], rebalance=m, track=(m == "daily"))
        for m in ("none", "weekly", "daily")}
seed7 = hedge_note(hscei, issue, TERMS, COUPON, R, Q, draws[7], rebalance="daily")
d = runs["daily"]

print(f"Part 1: HSCEI note issued {issue.date()} at {hscei[issue]:.2f}; {d['status']} on {d['end'].date()}, "
      f"paid {d['payout']:.1f}% (knocked in {d['ki_date'].date() if d['ki_date'] is not None else 'never'})")
print(f"  pricing vol (252 days before issue): {d['pricing_vol']:.2%}   "
      f"realised vol over the note's life: {d['realised_vol']:.2%}   "
      f"(realised - pricing: {d['realised_vol'] - d['pricing_vol']:+.2%})")
print(f"  model value at issue (pricing vol): {d['value0']:.2f}% -> issue margin "
      f"{100 - d['value0']:+.2f}% of notional to the issuer")
print("\n  Issuer P&L at redemption, % of notional (issuer's side):")
for m in ("none", "weekly", "daily"):
    print(f"    {m:>6s} hedge: {runs[m]['pnl']:+7.2f}")
print(f"    daily hedge, seed 7 instead of 42: {seed7['pnl']:+7.2f}  (Monte Carlo noise in the deltas)")

tr = d["track"]
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
axes[0].plot(tr.index, tr.level, color="black", linewidth=1)
axes[0].axhline(50, color="tab:red", linestyle="--", linewidth=1, label="Knock-in barrier (50%)")
for k, (od, trig) in enumerate(zip(obs_dates(hscei, issue, TERMS), TERMS["triggers"])):
    if od is not None and od <= d["end"]:
        axes[0].plot(od, trig * 100, marker="_", markersize=14, color="tab:blue",
                     label="Autocall trigger" if k == 0 else None)
axes[0].set_ylabel("Index level\n(% of initial)")
axes[1].plot(tr.index, tr.hedge, color="tab:blue", linewidth=1)
axes[1].set_ylabel("Index held by issuer\n(% of notional)")
axes[2].plot(tr.index, tr.pnl, color="tab:green", linewidth=1)
axes[2].axhline(0, color="black", linewidth=0.8)
axes[2].set_ylabel("Cumulative hedged P&L\n(% of notional)")
for ax in axes:
    if d["ki_date"] is not None:
        ax.axvline(d["ki_date"], color="tab:red", linestyle=":", linewidth=1.2,
                   label=f"Knock-in {d['ki_date'].date()}" if ax is axes[0] else None)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=8)
axes[0].set_title(f"Issuer daily delta hedge of a hypothetical HSCEI note issued {issue.date()}\n"
                  f"(pricing vol {d['pricing_vol']:.1%} fixed; realised {d['realised_vol']:.1%}; "
                  f"final hedged P&L {d['pnl']:+.2f}% of notional; mark-to-model before the end)")
fig.tight_layout()
out = FIGS / "hscei_hedge_feb2021.png"
fig.savefig(out, dpi=150)
plt.close(fig)
print(f"\n  Saved figure -> {out.relative_to(ROOT)}")

# ================================================================ Part 2: quarterly notes since 2010
since = hscei[hscei.index >= "2010-01-01"]
firsts = since.groupby(since.index.to_period("Q")).head(1).index
issues = [x for x in firsts if obs_dates(hscei, x, TERMS)[-1] is not None]
rows = []
for x in issues:
    h = hedge_note(hscei, x, TERMS, COUPON, R, Q, draws[42], rebalance="daily")
    h0 = hedge_note(hscei, x, TERMS, COUPON, R, Q, draws[42], rebalance="none")
    rows.append(dict(issue=x.date(), status=h["status"], ki=h["knocked_in"], pricing=h["pricing_vol"],
                     realised=h["realised_vol"], margin=100 - h["value0"], hedged=h["pnl"], unhedged=h0["pnl"]))
res = pd.DataFrame(rows)
res["gap"] = res.realised - res.pricing

print(f"\nPart 2: {len(res)} quarterly notes, {res.issue.min()} to {res.issue.max()}, daily delta hedge")
print(f"  {'issue':>10s} {'outcome':>14s} {'KI':>3s} {'pricing vol':>11s} {'realised':>9s} {'gap':>7s} "
      f"{'margin':>7s} {'hedged P&L':>10s} {'unhedged':>9s}")
for _, r in res.iterrows():
    print(f"  {r.issue!s:>10s} {r.status:>14s} {('yes' if r.ki else ''):>3s} {r.pricing:>11.1%} {r.realised:>9.1%} "
          f"{r.gap:>+7.1%} {r.margin:>+7.2f} {r.hedged:>+10.2f} {r.unhedged:>+9.2f}")

slope, intercept = np.polyfit(res.gap * 100, res.hedged, 1)
corr = np.corrcoef(res.gap, res.hedged)[0, 1]
print(f"\n  hedged P&L:   mean {res.hedged.mean():+.2f}, std {res.hedged.std():.2f}, "
      f"min {res.hedged.min():+.2f}, max {res.hedged.max():+.2f}, positive in {(res.hedged > 0).mean():.0%}")
print(f"  unhedged P&L: mean {res.unhedged.mean():+.2f}, std {res.unhedged.std():.2f}, "
      f"min {res.unhedged.min():+.2f}, max {res.unhedged.max():+.2f}")
print(f"  hedged P&L vs (realised - pricing vol): slope {slope:+.3f}% of notional per vol point, "
      f"intercept {intercept:+.2f}, correlation {corr:+.2f}")
print(f"  mean issue margin {res.margin.mean():+.2f}% of notional")

# The coupon is fixed at 8% while pricing vol varies, so the issue margin (model value vs the 100
# received) varies a lot from note to note and partly offsets the vol effect. Taking it out shows
# the vol effect more clearly. (Margin is measured at issue; P&L at redemption.)
ex = res.hedged - res.margin
s2, i2 = np.polyfit(res.gap * 100, ex, 1)
print(f"  margin vs (realised - pricing vol): correlation {np.corrcoef(res.gap, res.margin)[0, 1]:+.2f}")
print(f"  hedged P&L minus issue margin vs (realised - pricing vol): slope {s2:+.3f}% per vol point, "
      f"correlation {np.corrcoef(res.gap, ex)[0, 1]:+.2f}")
longer = ~res.status.str.endswith("obs 1")
s3 = np.polyfit(res.gap[longer] * 100, ex[longer], 1)[0]
print(f"    notes not called at 6 months ({longer.sum()}): slope {s3:+.3f}% per vol point, "
      f"correlation {np.corrcoef(res.gap[longer], ex[longer])[0, 1]:+.2f}")

fig, ax = plt.subplots(figsize=(9, 5.5))
for ki, col, lab in [(False, "tab:blue", "no knock-in"), (True, "tab:red", "knocked in")]:
    m = res.ki == ki
    ax.scatter(res.gap[m] * 100, res.hedged[m], color=col, s=25, label=f"{lab} ({m.sum()})")
xs = np.linspace(res.gap.min() * 100, res.gap.max() * 100, 50)
ax.plot(xs, intercept + slope * xs, color="grey", linestyle="--",
        label=f"fit: {slope:+.2f}% per vol point (corr {corr:+.2f})")
ax.axhline(0, color="black", linewidth=0.8)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Realised vol over the note's life minus pricing vol (vol points)")
ax.set_ylabel("Issuer hedged P&L (% of notional)")
ax.set_title(f"Daily delta-hedged issuer P&L, {len(res)} hypothetical quarterly HSCEI notes "
             f"({res.issue.min().year} to {res.issue.max().year})\n(8% coupon, pricing vol = prior 252-day "
             "realised, no vol hedge, no costs; overlapping notes)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
out = FIGS / "hscei_hedge_pnl_vs_vol.png"
fig.savefig(out, dpi=150)
print(f"  Saved figure -> {out.relative_to(ROOT)}")
