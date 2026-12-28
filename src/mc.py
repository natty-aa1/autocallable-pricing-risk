"""Monte Carlo engine (geometric Brownian motion) and the Black-Scholes check.

Model assumptions:
- The index follows GBM: constant vol, constant interest rate r, constant dividend yield q.
- We simulate under the risk-neutral measure, so the drift is r - q (not the index's real-world growth).
- 252 trading days per year, one simulation step per trading day.
"""
import numpy as np
from scipy.stats import norm

TRADING_DAYS = 252


def simulate_gbm_paths(spot, r, q, sigma, years, n_paths, seed, steps_per_year=TRADING_DAYS):
    """Simulate daily index paths under GBM.

    Returns an array of shape (n_paths, n_steps + 1): one row per path, column 0 is today (= spot).

    Each step uses the exact GBM solution, so there is no discretisation error:
        S(t+dt) = S(t) * exp((r - q - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z),  Z ~ N(0, 1)
    The -sigma^2/2 term makes the *average* price grow at r - q, as risk-neutral pricing requires.
    """
    n_steps = int(round(years * steps_per_year))
    dt = years / n_steps

    # Fixed seed: the same inputs always give the same paths (needed later for stable Greeks).
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))

    # Turn the random draws into daily log returns, for every path and day at once.
    # "In place" (*=, +=, out=) reuses the same memory: 3-year paths x 100k is ~600 MB per array.
    z *= sigma * np.sqrt(dt)
    z += (r - q - 0.5 * sigma**2) * dt

    # Add up the log returns along each path: column t becomes log(S_t / S_0)
    np.cumsum(z, axis=1, out=z)

    # Build the price paths: column 0 is today (spot), then spot * exp(cumulative log return)
    paths = np.empty((n_paths, n_steps + 1))
    paths[:, 0] = spot
    np.exp(z, out=paths[:, 1:])
    paths[:, 1:] *= spot
    return paths


def bs_call(spot, strike, r, q, sigma, years):
    """Black-Scholes price of a European call on an index paying a continuous dividend yield q."""
    d1 = (np.log(spot / strike) + (r - q + 0.5 * sigma**2) * years) / (sigma * np.sqrt(years))
    d2 = d1 - sigma * np.sqrt(years)
    return spot * np.exp(-q * years) * norm.cdf(d1) - strike * np.exp(-r * years) * norm.cdf(d2)


def mc_call(paths, strike, r, years):
    """Monte Carlo price of a European call from simulated paths.

    Price = discounted average of the payoff max(S_T - K, 0).
    Also returns the standard error: how far the MC price may sit from the true price by chance alone.
    """
    payoff = np.maximum(paths[:, -1] - strike, 0.0)
    discounted = np.exp(-r * years) * payoff
    return discounted.mean(), discounted.std(ddof=1) / np.sqrt(len(discounted))
