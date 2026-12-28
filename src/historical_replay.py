"""Historical replay of hypothetical notes. "Today" = 18 Dec 2026, the last date in the data.

Part A: a hypothetical HSCEI note issued on the first trading day of every month from Jan 2010 to the
        last month with a full 3 years of data after it. HSCEI terms: 50% knock-in, 8% p.a. coupon.
Part B: two hypothetical KOSPI 200 notes (40% knock-in, 8% p.a. coupon): issued on the first trading
        day of Jan 2026, and on the June 2026 peak (highest close, 1,477.22 on 22 June 2026).

The monthly notes overlap (each lives up to 3 years, a new one starts every month), so their outcomes
are NOT independent observations: one crash hits many notes at once.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from autocallable import PRODUCTS, price_autocallable
from fetch_data import KS200_CSV, LAST_DATE, load_investing_csv
from mc import simulate_gbm_paths
from replay import obs_dates, run_note

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
TODAY = pd.Timestamp(LAST_DATE)   # 18 Dec 2026
COUPON = 0.08

# ================================================================ Part A: HSCEI monthly replay
hscei = pd.read_csv(ROOT / "data" / "raw" / "HSCE.csv", index_col=0, parse_dates=True)["Close"].dropna()
hscei = hscei[hscei.index <= TODAY]
terms = PRODUCTS["HSCEI"]

firsts = hscei[hscei.index >= "2010-01-01"].groupby(hscei[hscei.index >= "2010-01-01"].index.to_period("M")).head(1).index
# Keep issue dates whose final (3-year) observation date is in the data
issues = [d for d in firsts if obs_dates(hscei, d, terms)[-1] is not None]
notes = pd.DataFrame([run_note(hscei, d, terms, COUPON, today=TODAY) for d in issues])
assert (notes["status"] != "alive").all()

n = len(notes)
early = notes["called_at"].between(1, 5)
at_mat_call = notes["called_at"] == 6
whole = notes["status"] == "matured whole"
loss = notes["status"] == "capital loss"
print(f"Part A: HSCEI, {n} hypothetical notes, issued monthly {notes.issue.min().date()} to "
      f"{notes.issue.max().date()} (50% knock-in, {COUPON:.0%} p.a. coupon), data to {TODAY.date()}\n")
print(f"  called early (obs 1 to 5)      : {early.mean():6.1%}  ({early.sum()})")
for k in range(1, 7):
    m = notes["called_at"] == k
    print(f"    called at obs {k} ({0.5 * k:.1f}y)       {m.mean():6.1%}  ({m.sum()})")
print(f"  called at maturity (obs 6)     : {at_mat_call.mean():6.1%}  ({at_mat_call.sum()})")
print(f"  matured whole (no knock-in)    : {whole.mean():6.1%}  ({whole.sum()})")
print(f"  lost capital                   : {loss.mean():6.1%}  ({loss.sum()})")
print(f"  knocked in at some point       : {notes.knocked_in.mean():6.1%}  ({notes.knocked_in.sum()}; "
      f"{(notes.knocked_in & ~loss).sum()} of these were still called later)")
print(f"  average loss when capital lost : {(notes.loc[loss, 'payout'] - 100).mean():+.1f}% of notional "
      f"(worst {(notes.loc[loss, 'payout'] - 100).min():+.1f}%)")
print(f"  average annualised return      : {notes.ann_return.mean():+.2%} (all notes), "
      f"{notes.loc[~loss, 'ann_return'].mean():+.2%} (no loss), {notes.loc[loss, 'ann_return'].mean():+.2%} (loss)")

print("\n  Worst five issue months")
print(f"  {'issue':>10s} {'initial':>9s} {'outcome':>14s} {'knock-in date':>14s} {'redeemed':>11s} "
      f"{'payout':>7s} {'ann. return':>11s}")
for _, r in notes.nsmallest(5, "ann_return").iterrows():
    print(f"  {r.issue.date()!s:>10s} {r.initial:>9.2f} {r.status:>14s} "
          f"{(str(r.ki_date.date()) if r.ki_date is not None else '-'):>14s} {r.redeem_date.date()!s:>11s} "
          f"{r.payout:>7.1f} {r.ann_return:>+11.2%}")

# Losses by issue year: shows the overlap (losses come in clusters)
by_year = notes.groupby(notes.issue.dt.year).agg(notes=("status", "size"),
                                                   losses=("status", lambda s: (s == "capital loss").sum()))
print("\n  Capital losses by issue year: " +
      ", ".join(f"{y}: {r.losses}/{r.notes}" for y, r in by_year.iterrows() if r.losses))

fig, ax = plt.subplots(figsize=(11, 5))
colours = {"called": "tab:blue", "matured whole": "tab:green", "capital loss": "tab:red"}
group = np.where(loss, "capital loss", np.where(whole, "matured whole", "called"))
for g, col in colours.items():
    m = group == g
    ax.scatter(notes.issue[m], notes.ann_return[m] * 100, s=14, color=col, label=f"{g} ({m.sum()})")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("Investor annualised return (%)")
ax.set_xlabel("Issue date (first trading day of the month)")
ax.set_title(f"Hypothetical HSCEI autocallables issued monthly, {notes.issue.min().year} to "
             f"{notes.issue.max().year}\n(3y, triggers 95% to 70%, 50% knock-in, 8% p.a. coupon; "
             "overlapping notes, not independent)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
fig.tight_layout()
out = FIGS / "hscei_replay_returns.png"
fig.savefig(out, dpi=150)
plt.close(fig)
print(f"\n  Saved figure -> {out.relative_to(ROOT)}")

# ================================================================ Part B: KOSPI 200 2026 notes
kospi = load_investing_csv(KS200_CSV)["Close"].dropna()
kospi = kospi[kospi.index <= TODAY]
kterms = PRODUCTS["KOSPI 200"]
R, Q, SIGMA, N_PATHS, SEED = 0.03, 0.02, 0.4107, 100_000, 42   # KOSPI 200 3y realised vol

jan = kospi["2026-01"].index[0]
june = kospi["2026-06"].idxmax()
assert abs(kospi[june] - 1477.22) < 0.005, "June peak should be 1,477.22"
level_today = kospi[TODAY]
LEVELS = np.arange(120.0, 29.9, -5.0)


def vega_curve(elapsed, ki_already, extra_level):
    """Issuer vega by level for a KOSPI 200 note `elapsed` years old (KOSPI vol, 40% barrier)."""
    left = 3.0 - elapsed
    up = simulate_gbm_paths(100.0, R, Q, SIGMA + 0.01, left, N_PATHS, SEED)
    dn = simulate_gbm_paths(100.0, R, Q, SIGMA - 0.01, left, N_PATHS, SEED)
    lv = np.sort(np.append(LEVELS, extra_level))[::-1]
    v, e, value = [], [], None
    for L in lv:
        kw = dict(initial=1e4 / L, elapsed=elapsed, knocked_in_already=ki_already)
        a = price_autocallable(up, kterms, COUPON, R, **kw)["pv"]
        b = price_autocallable(dn, kterms, COUPON, R, **kw)["pv"]
        d = -(a - b) / 2
        v.append(d.mean())
        e.append(d.std(ddof=1) / np.sqrt(N_PATHS))
    mid = simulate_gbm_paths(100.0, R, Q, SIGMA, left, N_PATHS, SEED)
    value = price_autocallable(mid, kterms, COUPON, R, initial=1e4 / extra_level, elapsed=elapsed,
                               knocked_in_already=ki_already)
    return lv, np.array(v), np.array(e), value


print(f"\nPart B: KOSPI 200 hypothetical notes (40% knock-in, {COUPON:.0%} p.a. coupon). "
      f"Today = {TODAY.date()}, close {level_today:.2f}")
rows = []
for label, d in [("Jan 2026 issue", jan), ("June 2026 peak", june)]:
    r = run_note(kospi, d, kterms, COUPON, today=TODAY)
    pct = level_today / r["initial"] * 100
    row = dict(label=label, issue=d.date(), initial=r["initial"], pct=pct, status=r["status"],
               ki=r["knocked_in"], low=kospi[(kospi.index > d) & (kospi.index <= TODAY)].min() / r["initial"] * 100)
    if r["status"] == "alive":
        elapsed = (TODAY - d).days / 365.25
        lv, v, e, val = vega_curve(elapsed, r["knocked_in"], pct)
        i_now = int(np.where(np.isclose(lv, pct))[0][0])
        k = int(np.argmax(v))
        row.update(elapsed=elapsed, left=3 - elapsed, next_obs=r["next_obs"], next_trig=kterms["triggers"][r["next_obs_k"] - 1],
                   vega_now=v[i_now], vega_se=e[i_now], peak_level=lv[k], peak_vega=v[k],
                   value=val["price"], value_se=val["std_err"], p_ki=val["p_knock_in"], curve=(lv, v, e))
    else:
        row.update(redeem=r["redeem_date"].date(), payout=r["payout"], ann=r["ann_return"])
    rows.append(row)

for row in rows:
    print(f"\n  {row['label']}: issued {row['issue']} at {row['initial']:.2f}")
    print(f"    today's level       : {row['pct']:.1f}% of initial")
    print(f"    lowest close since  : {row['low']:.1f}% of initial")
    if row["status"] != "alive":
        print(f"    STATUS              : {row['status']} on {row['redeem']} -> paid {row['payout']:.1f}% "
              f"({row['ann']:+.1%} annualised). The note no longer exists, so it has no barrier "
              "distance or vega today.")
        continue
    print(f"    status              : alive, {row['elapsed']:.2f}y old, {row['left']:.2f}y left; "
          f"next observation {row['next_obs'].date()} (trigger {row['next_trig']:.0%})")
    print(f"    knocked in          : {'yes' if row['ki'] else 'no'}")
    print(f"    distance to barrier : {row['pct'] - 40:.1f} points of initial; the index must fall a further "
          f"{1 - 40 / row['pct']:.1%} to knock in (below {0.4 * row['initial']:.2f})")
    print(f"    model value today   : {row['value']:.2f}% of notional (se {row['value_se']:.2f}), investor's side; "
          f"P(knock-in from here) {row['p_ki']:.1%}")
    print(f"    issuer vega today   : {row['vega_now']:.4f} per vol point (se {row['vega_se']:.4f})")
    print(f"    vega map peak       : {row['peak_vega']:.4f} at {row['peak_level']:.0f}% of initial -> today's "
          f"level is {'BELOW' if row['pct'] < row['peak_level'] else 'ABOVE'} the peak, "
          f"{'past the peak, on the way down towards the sign flip at the barrier' if row['pct'] < row['peak_level'] else 'before the peak'}")

print("\n  Comparison")
print(f"  {'':16s} {'issued':>11s} {'initial':>9s} {'today % init':>13s} {'knocked in':>11s} {'status':>16s} "
      f"{'to barrier':>11s} {'issuer vega':>12s}")
for row in rows:
    alive = row["status"] == "alive"
    to_barrier = f"{1 - 40 / row['pct']:.1%} fall" if alive else "-"
    vega_txt = f"{row['vega_now']:.3f}" if alive else "-"
    ki_txt = "yes" if row["ki"] else "no"
    print(f"  {row['label']:16s} {row['issue']!s:>11s} {row['initial']:>9.2f} {row['pct']:>12.1f}% "
          f"{ki_txt:>11s} {row['status']:>16s} {to_barrier:>11s} {vega_txt:>12s}")

# Chart: vega map for each live note, with today's level marked
live = [r for r in rows if r["status"] == "alive"]
if live:
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in live:
        lv, v, e = row["curve"]
        ax.fill_between(lv, v - 2 * e, v + 2 * e, alpha=0.2)
        ax.plot(lv, v, marker="o", markersize=3, label=f"{row['label']} ({row['left']:.2f}y left)")
        ax.plot(row["pct"], row["vega_now"], marker="*", markersize=16, color="tab:orange", zorder=5,
                label=f"Today {TODAY.date()}: {row['pct']:.1f}% of initial")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axvline(40, color="tab:red", linestyle="--", linewidth=1, label="Knock-in barrier (40%)")
    ax.invert_xaxis()
    ax.set_xlabel("Index level (% of the note's initial level)")
    ax.set_ylabel("Issuer vega (% of notional per vol point)")
    ax.set_title(f"KOSPI 200 note issued at the June 2026 peak: where it sits on its vega map\n"
                 f"(vol {SIGMA:.2%}, 40% knock-in, {COUPON:.0%} coupon, issuer short the note; bands ±2 se)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = FIGS / "kospi200_2026_notes_vega.png"
    fig.savefig(out, dpi=150)
    print(f"\n  Saved figure -> {out.relative_to(ROOT)}")
