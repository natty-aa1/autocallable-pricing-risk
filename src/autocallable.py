"""Price a Korean-style step-down autocallable on simulated paths.

Product (assumed terms for a hypothetical note, not a real term sheet):
- 3 years, observed every 6 months. Autocall triggers step down: 95, 90, 85, 80, 75, 70% of initial.
- On an observation date, if the index is AT OR ABOVE that date's trigger, the note redeems at
  100% + accrued coupon (coupon p.a. x years elapsed) and stops.
- Knock-in: checked on every daily close. The note knocks in if any close is BELOW the barrier.
- At maturity (if not called): never knocked in -> 100% + full coupon;
  knocked in -> final level / initial level (the investor takes the loss).
  (If the final level is at or above 70%, the note is simply called on the last date.)

Assumptions:
- Payments are made on the observation date itself (no settlement lag).
- The coupon accrues linearly ("snowball" style): called at year t pays coupon x t. Paid only on redemption.
- The maturity payoff without knock-in pays the full 3-year coupon (100% + 3 x coupon).
- Knock-in uses simulated daily closes, the same frequency as the real barrier observation.
"""
import numpy as np

TRADING_DAYS = 252

PRODUCTS = {
    "HSCEI": dict(years=3.0, obs_per_year=2,
                  triggers=[0.95, 0.90, 0.85, 0.80, 0.75, 0.70], knock_in=0.50),
    "KOSPI 200": dict(years=3.0, obs_per_year=2,
                      triggers=[0.95, 0.90, 0.85, 0.80, 0.75, 0.70], knock_in=0.40),
}


def price_autocallable(paths, terms, coupon, r, initial=None, elapsed=0.0, knocked_in_already=False,
                       steps_per_year=TRADING_DAYS):
    """Price the note on simulated paths. Returns a dict; the price is in % of notional.

    paths  : array (n_paths, n_steps + 1) from simulate_gbm_paths; column 0 is today's level.
             The paths must cover exactly the time left: years - elapsed.
    coupon : annual coupon as a decimal (0.08 = 8% p.a.).
    initial: the note's initial (strike) level, which triggers and barrier are measured against.
             None = today's level (a new note). For Greeks by level it stays 100 while today's level moves.
    elapsed: years since issue. 0 = a new note. Only observation dates after `elapsed`
             are left, and a call at year t still pays the coupon accrued since issue (coupon x t).
             Assumes the note has not been called before today.
    knocked_in_already: True if the note knocked in before today (used in the historical replay).
    """
    n_paths = paths.shape[0]
    step_gap = steps_per_year // terms["obs_per_year"]           # 126 trading days between observations
    all_times = [(k + 1) / terms["obs_per_year"] for k in range(len(terms["triggers"]))]  # 0.5, ..., 3.0
    # Keep only the observation dates still ahead (small tolerance for rounding)
    left = [(t, trig) for t, trig in zip(all_times, terms["triggers"]) if t > elapsed + 1e-9]
    obs_times = [t for t, _ in left]                             # years since issue
    triggers = [trig for _, trig in left]
    n_obs = len(obs_times)
    obs_steps = [int(round((t - elapsed) * steps_per_year)) for t in obs_times]  # trading days from today
    assert obs_steps[-1] == paths.shape[1] - 1, "paths must end exactly on the last observation date"

    # Reference level for triggers and barrier: today's level for a new note, or a fixed initial level
    s0 = paths[:, [0]] if initial is None else np.full((n_paths, 1), float(initial))

    # Knock-in tracking. For each 6-month period, did any daily close fall below the barrier?
    # Then a running "or" gives: has the path knocked in by observation date k?
    # The first period includes today (column 0): if today's level is already below the barrier,
    # the note counts as knocked in. (For a new note today = 100%, so this changes nothing.)
    ki_by_obs = np.zeros((n_paths, n_obs), dtype=bool)
    hit = np.full(n_paths, bool(knocked_in_already))
    prev = -1
    for k, step in enumerate(obs_steps):
        period_min = paths[:, prev + 1: step + 1].min(axis=1) / s0[:, 0]
        hit |= period_min < terms["knock_in"]
        ki_by_obs[:, k] = hit
        prev = step

    # Walk through the observation dates in order. "alive" = not redeemed yet.
    payoff = np.zeros(n_paths)        # what the investor receives, % of notional
    pay_time = np.zeros(n_paths)      # when, in years
    outcome = np.full(n_paths, -1)    # 0..5 = called at that observation; 6 = held to maturity
    alive = np.ones(n_paths, dtype=bool)

    for k, (step, t, trig) in enumerate(zip(obs_steps, obs_times, triggers)):
        level = paths[:, step] / s0[:, 0]
        called = alive & (level >= trig)
        payoff[called] = 100.0 * (1.0 + coupon * t)              # 100% + coupon accrued since issue
        pay_time[called] = t - elapsed                           # years from today
        outcome[called] = k
        alive &= ~called

    # Still alive at maturity: the final level is below the last trigger (70%)
    T = obs_times[-1]                                            # maturity, years since issue
    final_level = paths[:, -1] / s0[:, 0]
    knocked_in = ki_by_obs[:, -1]
    payoff[alive] = np.where(knocked_in[alive],
                             100.0 * final_level[alive],          # lose with the index
                             100.0 * (1.0 + coupon * T))          # barrier never hit: full coupon
    pay_time[alive] = T - elapsed
    outcome[alive] = n_obs

    # Discount each payment from its own date back to today, then average across paths
    pv = payoff * np.exp(-r * pay_time)
    price = pv.mean()
    std_err = pv.std(ddof=1) / np.sqrt(n_paths)

    # Knock-in "before redemption": for called paths, by their call date; else by maturity
    ki_before_end = np.where(outcome < n_obs, ki_by_obs[np.arange(n_paths), np.minimum(outcome, n_obs - 1)],
                             knocked_in)

    return {
        "price": price,
        "std_err": std_err,
        "pv": pv,                                                  # per-path value: used for Greek standard errors
        "p_call": [(outcome == k).mean() for k in range(n_obs)],   # per observation date
        "obs_times": obs_times,
        "p_maturity_no_ki": (alive & ~knocked_in).mean(),          # held to the end, paid in full
        "p_maturity_ki": (alive & knocked_in).mean(),              # held to the end, loss
        "p_knock_in": ki_before_end.mean(),                        # knocked in while the note was alive
        "avg_life": pay_time.mean(),                               # expected remaining life in years
        "avg_loss_payoff": payoff[alive & knocked_in].mean() if (alive & knocked_in).any() else np.nan,
    }


def fair_coupon(paths, terms, r, low=0.0, high=1.0):
    """Find the annual coupon that makes the note worth exactly 100% of notional.

    Uses scipy's brentq root finder on  price(coupon) - 100 = 0, between `low` and `high`
    (0% and 100% p.a.). Every trial coupon is priced on the SAME simulated paths (common random
    numbers), so the price moves only because the coupon changed, never because of new
    random noise. That makes price(coupon) a smooth function the solver can pin down.
    """
    from scipy.optimize import brentq  # imported here: only this function needs it

    def gap(c):
        return price_autocallable(paths, terms, c, r)["price"] - 100.0

    # brentq needs the price to be below 100 at one end and above 100 at the other
    if gap(low) > 0 or gap(high) < 0:
        raise ValueError("No fair coupon between the bounds: widen low/high")
    return brentq(gap, low, high, xtol=1e-8)
