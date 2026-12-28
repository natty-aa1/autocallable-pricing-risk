"""The issuer delta-hedges one hypothetical HSCEI note on the real index path.

Issuer's books, per 100 of notional:
- Day 0: receives 100 in cash for the note, and buys the hedge.
- Each trading day: cash earns r; the index held earns the dividend yield q (paid into cash).
  On a rebalancing day the issuer reprices the note (Monte Carlo, flat vol fixed at issue) with its
  actual remaining dates, triggers and knock-in status, computes the note's delta, and holds that
  much index. The note's delta is positive (investor is long the index), so the issuer, being short
  the note, hedges by holding a LONG index position.
- On the redemption date (call or maturity): sells the index, pays the investor, and what is left
  in cash is the issuer's P&L (% of notional, in money of the redemption date).

Pricing inputs at each repricing: level today (% of initial), years to each remaining date, the
coupon accrued to each date, knock-in so far. Pricing vol = realised vol over the 252 trading days
before issue, held fixed, so nothing uses future data.

Assumptions: no transaction costs or bid/ask; trades at the close; constant r and q;
dividends paid continuously; days to each future date converted at 252 trading days per year;
the same random draws are reused every day (common random numbers), which keeps deltas smooth.
"""
import numpy as np
import pandas as pd

from localvol import pv_schedule
from replay import obs_dates, run_note

TRADING_DAYS = 252


def pricing_vol(closes, issue, window=TRADING_DAYS):
    """Annualised realised vol over the `window` trading days up to and including the issue date."""
    hist = closes[closes.index <= issue].iloc[-(window + 1):]
    return np.log(hist).diff().dropna().std() * np.sqrt(TRADING_DAYS)


def life_vol(closes, start, end):
    """Annualised realised vol of daily log returns from start to end (the note's actual life)."""
    s = closes[(closes.index >= start) & (closes.index <= end)]
    return np.log(s).diff().dropna().std() * np.sqrt(TRADING_DAYS)


def _schedule(today, issue, dates, terms):
    """Remaining observation dates seen from `today`: steps, coupon times, years to pay, triggers."""
    steps, ctimes, ptimes, trigs = [], [], [], []
    prev = 0
    for k, (d, trig) in enumerate(zip(dates, terms["triggers"]), start=1):
        if d > today:
            days = (d - today).days
            st = max(prev + 1, int(round(days / 365.25 * TRADING_DAYS)))  # at least one step, increasing
            steps.append(st)
            ctimes.append(0.5 * k)
            ptimes.append(days / 365.25)
            trigs.append(trig)
            prev = st
    return steps, ctimes, ptimes, trigs


def note_value_and_delta(z, today, issue, dates, terms, coupon, r, q, sigma, level, ki, want_value=False):
    """Note value (investor's side, % notional) and delta per 1 point of level (% of initial)."""
    steps, ct, pt, tr = _schedule(today, issue, dates, terms)
    args = (steps, ct, pt, tr, terms["knock_in"], coupon, r, q, sigma)
    up = pv_schedule(z, *args, spot=level + 1.0, ki_already=ki).mean()
    dn = pv_schedule(z, *args, spot=level - 1.0, ki_already=ki).mean()
    value = pv_schedule(z, *args, spot=level, ki_already=ki).mean() if want_value else np.nan
    return value, (up - dn) / 2.0


def hedge_note(closes, issue, terms, coupon, r, q, z, rebalance="daily", track=False):
    """Run the issuer's hedge for one note. rebalance: 'none', 'weekly' or 'daily'."""
    out = run_note(closes, issue, terms, coupon)                 # actual outcome on the real path
    end, payout = out["redeem_date"], out["payout"]
    dates = obs_dates(closes, issue, terms)
    sigma = pricing_vol(closes, issue)
    s0 = closes[issue]
    path = closes[(closes.index >= issue) & (closes.index <= end)]

    cash, units, ki = 100.0, 0.0, False                          # issuer receives 100 at issue
    rows = []
    value0 = None
    prev_day, prev_s = None, None
    for day, s in path.items():
        level = 100.0 * s / s0
        if prev_day is not None:                                 # carry from the previous close
            dt = (day - prev_day).days / 365.25
            cash *= np.exp(r * dt)                               # interest on cash
            cash += units * prev_s * (np.exp(q * dt) - 1.0)      # dividends on the index held
            if day > issue and s < terms["knock_in"] * s0:
                ki = True
        if day == end:                                           # redemption: unwind and pay
            cash += units * s
            cash -= payout
            units = 0.0
            rows.append(dict(date=day, level=level, hedge=0.0, pnl=cash, ki=ki))
            break
        week_change = prev_day is None or day.isocalendar()[1] != prev_day.isocalendar()[1]
        do_rebal = rebalance == "daily" or (rebalance == "weekly" and week_change)
        need_value = track or prev_day is None
        if do_rebal or need_value:
            value, delta = note_value_and_delta(z, day, issue, dates, terms, coupon, r, q, sigma,
                                                level, ki, want_value=need_value)
            if prev_day is None:
                value0 = value
        if do_rebal and rebalance != "none":
            new_units = delta * level / s                        # index holding worth delta x level % of notional
            cash -= (new_units - units) * s
            units = new_units
        if track:                                                # issuer mark-to-model: cash + hedge - note
            rows.append(dict(date=day, level=level, hedge=units * s, pnl=cash + units * s - value, ki=ki))
        prev_day, prev_s = day, s

    return dict(issue=issue, end=end, status=out["status"], payout=payout, knocked_in=out["knocked_in"],
                ki_date=out["ki_date"], pricing_vol=sigma, realised_vol=life_vol(closes, issue, end),
                value0=value0, pnl=cash, track=pd.DataFrame(rows).set_index("date") if track else None)
