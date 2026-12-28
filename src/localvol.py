"""Autocallable pricing under a simple local-volatility skew, with numba.

Skew model (an assumption, not calibrated to market option prices):
    vol(S) = ATM vol + bump - skew * ln(S / initial), clipped to [10%, 80%]
- Below the initial level ln(S/initial) < 0, so vol rises as the index falls (equity-style skew).
- `bump` shifts the whole vol curve (+/- 1 point for vega); the clip is applied after the bump.
- skew = 0 gives flat vol, the same model as mc.py and autocallable.py.

Why numba: with skew, a path's vol depends on where the path is, so paths no longer scale with
the starting level and every level needs its own simulation. numba compiles the loop below to
machine code and runs paths in parallel. It simulates and prices each path in one pass, so it
never stores the full (paths x days) array.

Common random numbers: the caller passes the random draws Z in, and the same Z is reused for every
level, bump and skew. With skew = 0 and the same Z, the result matches price_autocallable exactly.
"""
import numpy as np
from numba import njit, prange

TRADING_DAYS = 252


@njit(parallel=True, cache=True)
def _pv_paths(z, spot, atm, bump, skew, r, q, dt, obs_steps, coupon_times, pay_times, triggers,
              barrier, coupon, ki_already):
    """Discounted payoff (% of notional) for each path. Levels are in % of initial (initial = 100).

    obs_steps   : trading days from today to each remaining observation date
    coupon_times: years since issue at each remaining date (a call there pays coupon x this)
    pay_times   : years from today to each remaining date (used for discounting); the last is maturity
    """
    n_paths, n_steps = z.shape
    pv = np.empty(n_paths)
    sqdt = np.sqrt(dt)
    for p in prange(n_paths):                       # each path runs independently, in parallel
        log_s = np.log(spot / 100.0)                # log of level / initial
        ki = ki_already or (spot / 100.0 < barrier)  # already below the barrier today = knocked in
        k = 0                                       # next observation date
        done = False
        for t in range(n_steps):
            # Local vol at the start of the day, from today's level; then one GBM step
            sig = atm + bump - skew * log_s
            sig = min(max(sig, 0.10), 0.80)
            log_s += (r - q - 0.5 * sig * sig) * dt + sig * sqdt * z[p, t]
            level = np.exp(log_s)
            if level < barrier:
                ki = True
            if t + 1 == obs_steps[k]:               # an observation date
                if level >= triggers[k]:            # called: 100% + coupon accrued since issue
                    pv[p] = 100.0 * (1.0 + coupon * coupon_times[k]) * np.exp(-r * pay_times[k])
                    done = True
                    break
                k += 1
        if not done:                                # held to maturity below the last trigger
            level = np.exp(log_s)
            payoff = 100.0 * level if ki else 100.0 * (1.0 + coupon * coupon_times[-1])
            pv[p] = payoff * np.exp(-r * pay_times[-1])
    return pv


def lv_pv(z, terms, coupon, r, q, atm, skew, spot=100.0, bump=0.0, elapsed=0.0, ki_already=False,
          steps_per_year=TRADING_DAYS):
    """Per-path discounted payoffs under local vol. `z` must have one column per trading day left."""
    all_times = [(k + 1) / terms["obs_per_year"] for k in range(len(terms["triggers"]))]
    left = [(t, trig) for t, trig in zip(all_times, terms["triggers"]) if t > elapsed + 1e-9]
    obs_times = np.array([t for t, _ in left])
    triggers = np.array([trig for _, trig in left])
    obs_steps = np.array([int(round((t - elapsed) * steps_per_year)) for t in obs_times])
    assert obs_steps[-1] == z.shape[1], "z must have exactly one column per trading day left"
    return _pv_paths(z, float(spot), atm, bump, skew, r, q, 1.0 / steps_per_year, obs_steps,
                     obs_times, obs_times - elapsed, triggers, terms["knock_in"], coupon,
                     bool(ki_already))


def pv_schedule(z, obs_steps, coupon_times, pay_times, triggers, barrier, coupon, r, q, sigma,
                spot, ki_already, bump=0.0, skew=0.0, steps_per_year=TRADING_DAYS):
    """Per-path discounted payoffs for an explicit schedule of remaining dates (used by the delta hedge).
    Uses the first obs_steps[-1] columns of z, so one big set of draws serves every day."""
    n = int(obs_steps[-1])
    assert z.shape[1] >= n, "not enough columns of random draws for the time left"
    return _pv_paths(z[:, :n], float(spot), sigma, bump, skew, r, q, 1.0 / steps_per_year,
                     np.asarray(obs_steps, dtype=np.int64), np.asarray(coupon_times, dtype=np.float64),
                     np.asarray(pay_times, dtype=np.float64), np.asarray(triggers, dtype=np.float64),
                     barrier, coupon, bool(ki_already))
