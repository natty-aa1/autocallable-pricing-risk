"""Run one hypothetical autocallable through a real index path.

Rules (same product terms as the pricer, applied to actual daily closes):
- Initial level = close on the issue date.
- Observation k (k = 1..6) is 6k calendar months after issue; if that day is not a trading day,
  we use the next trading day's close. Called if close >= trigger x initial: pays 100% + coupon x 0.5k.
- Knock-in: any close strictly after the issue date, up to and including the redemption date,
  below barrier x initial.
- At maturity (not called): no knock-in -> 100% + 3 x coupon; knocked in -> 100% x final / initial.

Assumptions: calendar-month observation dates rolled to the next trading day; payment on the
observation date; closes only (no intraday knock-in); no fees.
"""
import numpy as np
import pandas as pd


def obs_dates(closes, issue, terms):
    """Trading dates used for each observation: first trading day on or after issue + 6k months."""
    out = []
    for k in range(1, len(terms["triggers"]) + 1):
        target = issue + pd.DateOffset(months=6 * k)
        later = closes.index[closes.index >= target]
        out.append(later[0] if len(later) else None)    # None = date not in the data yet
    return out


def run_note(closes, issue, terms, coupon, today=None):
    """Replay one note issued on `issue`. If `today` is given, stop there and report the live state."""
    today = closes.index[-1] if today is None else pd.Timestamp(today)
    s0 = closes[issue]
    dates = obs_dates(closes, issue, terms)
    barrier = terms["knock_in"] * s0
    res = dict(issue=issue, initial=s0, knocked_in=False, ki_date=None, status=None,
               called_at=None, redeem_date=None, payout=np.nan, years=np.nan, ann_return=np.nan)

    for k, (d, trig) in enumerate(zip(dates, terms["triggers"]), start=1):
        if d is None or d > today:                       # not reached yet: note is still alive
            window = closes[(closes.index > issue) & (closes.index <= today)]
            res["knocked_in"] = bool((window < barrier).any())
            res["ki_date"] = window[window < barrier].index[0] if res["knocked_in"] else None
            # Scheduled date (issue + 6k months); the trading date may not be in the data yet
            res.update(status="alive", next_obs=issue + pd.DateOffset(months=6 * k), next_obs_k=k)
            return res
        window = closes[(closes.index > issue) & (closes.index <= d)]
        hits = window[window < barrier]
        if len(hits) and not res["knocked_in"]:
            res.update(knocked_in=True, ki_date=hits.index[0])
        level = closes[d] / s0
        t = 0.5 * k
        if level >= trig:                                # called (on the last date: called at maturity)
            res.update(status=f"called at obs {k}", called_at=k, redeem_date=d, payout=100 * (1 + coupon * t))
            break
        if k == len(dates):                              # maturity, below the last trigger
            res["redeem_date"] = d
            if res["knocked_in"]:
                res.update(status="capital loss", payout=100 * level)
            else:
                res.update(status="matured whole", payout=100 * (1 + coupon * t))

    res["years"] = (res["redeem_date"] - issue).days / 365.25
    res["ann_return"] = (res["payout"] / 100) ** (1 / res["years"]) - 1
    return res
