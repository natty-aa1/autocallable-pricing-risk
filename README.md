# HSCEI / KOSPI 200 Autocallable: Pricing and Risk

A Monte Carlo pricer for a 3-year Korean-style step-down autocallable on the HSCEI and the KOSPI 200, in Python. It maps how the issuer's vega changes as the index falls and the note ages, tests how much an assumed volatility skew changes that picture, and runs hypothetical notes through real index data.

**Every note in this project is hypothetical.** The product terms are assumed, not taken from a real term sheet, and the skew is an assumption, not calibrated to option prices.

## Key findings

1. **Issuer vega peaks well above the knock-in barrier, and the peak moves towards it as the note ages.** For the HSCEI note (50% knock-in, flat 24.92% vol), peak issuer vega is 1.15% of notional per vol point at 80% of initial with 3 years left, rising to 1.53 at 60% with 6 months left. It turns negative around the barrier at every time left.
2. **Under an assumed skew, flat vol overstates peak vega.** With skew 0.25 (vol = ATM − 0.25 × ln(level/initial)), the HSCEI note is worth 1.90 points less, its fair coupon rises from 8.85% to 11.45%, and peak issuer vega falls by 50% with 3 years left (by 44% with 1 year left). The direction holds for skews of 0.15 and 0.35.
3. **Hypothetical notes on real HSCEI data mostly autocall, and the losses cluster.** Of 168 monthly notes issued from 2010 to 2023 (8% coupon), 92.9% were called early and 3.6% lost capital. All six losses were 2021 issues (6 of the 12 issued that year), with an average loss of 44.9% of notional. After daily delta hedging, the issuer's P&L is correlated with realised vol minus pricing vol: correlation +0.36 raw, and +0.71 after removing the issue margin.

![Issuer vega by index level and time left](results/figures/hscei_vega_heatmap.png)

## Product

Assumed terms in a Korean ELS style. This is not a real term sheet.

| Term | HSCEI version | KOSPI 200 version |
|---|---|---|
| Maturity | 3 years | 3 years |
| Observations | Every 6 months | Every 6 months |
| Autocall triggers | 95, 90, 85, 80, 75, 70% of initial | 95, 90, 85, 80, 75, 70% of initial |
| Knock-in barrier | 50%, any daily close | 40%, any daily close |
| Called on an observation date | 100% + coupon × years elapsed | Same |
| Maturity, no knock-in | 100% + 3 × coupon | Same |
| Maturity, knocked in, below 70% | Final level / initial level | Same |

The investor is effectively short a down-and-in put, so the issuer (short the note) is long it. Prices are quoted as % of notional. Each Greek is labelled with the side it is from.

## Data

| What | Source | Used |
|---|---|---|
| HSCEI daily closes | yfinance, ticker `^HSCE` | 2 Jan 2008 to 18 Dec 2026, 4,671 rows, 0.00% missing |
| KOSPI 200 daily closes | investing.com, downloaded by hand | 2 Jan 2008 to 18 Dec 2026, 4,680 rows, 0.00% missing |

The raw CSVs aren't in this repository. To get them:

1. **HSCEI:** run `python src/fetch_data.py --download`. This downloads `^HSCE` from yfinance and saves `data/raw/HSCE.csv`.
2. **KOSPI 200:** yfinance returns no history for `^KS200`, so download it from investing.com:
   - Open the KOSPI 200 index page and go to **Historical Data**.
   - Set the time frame to **Daily** and the dates to **01/01/2008 – 18/12/2026**, then click **Download**. A free account is needed.
   - Save the file as `data/raw/KS200_investing.csv`. The script expects investing.com's format: columns `Date` (DD/MM/YYYY), `Price`, `Open`, `High`, `Low`, `Vol.` and `Change %`.
3. Run `python src/fetch_data.py` to check both files and compute realised vol.

Both series are cut at `LAST_DATE = 2026-12-18` in `src/fetch_data.py`, the last close used in the results. To use newer data, change `LAST_DATE`, keeping it at least one trading day before the day you download. Data providers sometimes revise history, so a fresh download may give slightly different numbers.

**Checks on the data:** no duplicate dates and no zero or negative prices. For the KOSPI 200 file, the daily change computed from `Price` matches the file's own `Change %` column on every row (largest gap 0.00 points).

**Market inputs (assumptions):**

| Input | Value | Note |
|---|---|---|
| Interest rate r | 3%, constant | Assumed |
| Dividend yield q | 3% (HSCEI), 2% (KOSPI 200), constant | Assumed |
| Volatility | 3-year realised: 24.92% (HSCEI), 41.07% (KOSPI 200) | Realised vol stands in for implied vol |
| Skew (skew test only) | vol = ATM − k × ln(level/initial), clipped to 10%–80%, k = 0.25 (also 0.15 and 0.35) | Assumed, not calibrated |

Realised vol in other windows, which the pricing tests also use:

| | Full sample | Last 3 years | Last 12 months |
|---|---|---|---|
| HSCEI | 28.89% | 24.92% | 19.21% |
| KOSPI 200 | 24.58% | 41.07% | 63.80% |

![HSCEI and KOSPI 200 rebased to 100](results/figures/hscei_kospi200_rebased.png)

## Validation

- **Monte Carlo against Black-Scholes:** a 1-year at-the-money call (spot 100, r 3%, q 3%, vol 24.92%). Black-Scholes gives 9.6229. Monte Carlo with 100,000 paths gives 9.6599, standard error 0.0524, which is 0.71 standard errors away. At 10,000, 50,000 and 100,000 paths the gap is +0.81, −0.02 and +0.71 standard errors, and the standard error falls from 0.1669 to 0.0524.
- **Risk-neutral drift:** the mean simulated final price is 100.0515 against a forward of 100.
- **Zero vol:** with almost no vol, both notes are called at 6 months and price at 102.4516, which is exactly 104 × e^(−0.015).
- **Aged notes, zero vol, 6 months left:** at 100% the note pays 124.6659 and at 60% it pays the same (no knock-in), both as expected. At 45% (knocked in) it pays 44.3300, as expected.
- **Zero skew:** the local-vol engine with skew 0 reproduces the flat-vol price exactly (100.0000; difference 0.00 standard errors on the same random draws).
- **Fair coupon:** at every solved coupon the note reprices to 100.0000.
- **Gamma stability:** with a 5% bump, gamma from seeds 42, 7 and 123 agrees in sign at 19 of 19 levels. The largest spread is 0.0095, or 3.3 standard errors.

## Method

- **Paths:** geometric Brownian motion under the risk-neutral measure (drift r − q), one step per trading day, 252 days a year. This uses the exact GBM step, so there is no discretisation error. 100,000 paths with a fixed seed (42), vectorised in numpy ([src/mc.py](src/mc.py)).
- **Pricer:** checks the observation dates in order and redeems at 100% + accrued coupon when the level is at or above the trigger. It tracks daily knock-in and discounts each payment from its own date ([src/autocallable.py](src/autocallable.py)). It also handles aged notes (only the remaining dates and triggers, coupon accrued since issue) and notes that have already knocked in.
- **Fair coupon:** scipy's `brentq` on price − 100, with every trial coupon priced on the same paths (common random numbers).
- **Greeks:** bump and reprice with common random numbers. Delta uses ±1% of initial, gamma ±5%, vega ±1 vol point. Issuer Greeks are minus the note's, and each comes with a standard error.
- **Vega heatmap:** with flat vol, a path started at level L is L/100 times a path started at 100. So for each time left the vol ±1 paths are simulated once and reused at all 19 levels.
- **Skew:** with skew, paths no longer scale with the starting level, so each level gets its own simulation. A numba kernel simulates and prices each path in one pass, in parallel, reusing the same random draws for every level, bump and skew ([src/localvol.py](src/localvol.py)).
- **Historical replay:** applies the same terms to actual daily closes ([src/replay.py](src/replay.py)):
  - Observation dates are issue + 6k calendar months, rolled to the next trading day.
  - Knock-in is checked on closes strictly after the issue date.
  - Payment is on the observation date.
- **Delta hedge:** the issuer receives 100 at issue and reprices the note every trading day with its actual remaining dates, triggers and knock-in status ([src/hedge.py](src/hedge.py)):
  - It holds the note's delta in the index, with cash earning r and the index earning q.
  - Pricing vol is realised vol over the 252 trading days before issue, held fixed, so nothing uses future data.

## Results

### Prices and fair coupons

These use an 8% p.a. coupon and base-case vol, from the investor's side, as % of notional ([results/price_notes.txt](results/price_notes.txt)):

| | HSCEI | KOSPI 200 |
|---|---|---|
| Price | 99.31 (std err 0.06) | 93.01 (std err 0.09) |
| Called at 6 months | 58.1% | 52.1% |
| Knock-in while alive | 9.0% | 17.5% |
| Loss at maturity | 8.3% (average payout 47.0) | 15.9% (average payout 35.5) |
| Average life | 1.11 years | 1.28 years |
| **Fair coupon** | **8.85%** | **17.09%** |

The KOSPI 200 price ranges from 81.76 to 102.77 across the three vols (63.80% to 24.58%). Its fair coupon rises from 3.09% at 15% vol to 34.19% at 60% vol, and goes up at every step ([results/fair_coupon_vs_vol.txt](results/fair_coupon_vs_vol.txt)). These fair coupons include no issuer margin, and they use realised vol in place of implied vol.

![KOSPI 200 fair coupon against volatility](results/figures/kospi200_fair_coupon_vs_vol.png)

### Issuer Greeks (HSCEI, 3 years left)

From the issuer's side ([results/issuer_greeks.txt](results/issuer_greeks.txt)):
- **Delta:** −0.2527 per 1% index move at 100%, reaching −1.6139 at 55%, just above the barrier.
- **Gamma:** the issuer is long gamma above the barrier (0.0320 at 80%) and short from 50% down (−0.0570 at 50%, where the 5% bump reaches across the barrier).
- **Vega:** 0.6322 per vol point at 100%, peaking at 1.1543 at 80%, and changing sign at about 51.4%.

For the KOSPI 200 note (40% knock-in, 41.07% vol), issuer vega peaks at 0.9353 at 82.5% and changes sign at about 39.9%.

![HSCEI issuer Greeks](results/figures/hscei_issuer_greeks.png)

### Vega by level and time left (HSCEI)

From the issuer's side, flat vol ([results/vega_heatmap.txt](results/vega_heatmap.txt)):

| Time left | Peak level | Peak vega (std err) | Vega turns negative at |
|---|---|---|---|
| 3.0y | 80% | 1.1543 (0.0170) | about 51.4% |
| 2.5y | 75% | 1.2064 (0.0178) | about 51.8% |
| 2.0y | 75% | 1.2935 (0.0190) | about 51.9% |
| 1.5y | 70% | 1.3930 (0.0199) | about 51.7% |
| 1.0y | 65% | 1.5189 (0.0211) | about 51.2% |
| 0.5y | 60% | 1.5290 (0.0220) | about 50.5% |

The grid uses 5% steps, so peak levels are accurate to about ±2.5%. The zero crossing is interpolated between 55% and 50%.

### Skew test (HSCEI, assumed skew)

These use the coupon that is fair under flat vol, 8.85% ([results/skew_test.txt](results/skew_test.txt)):

| Skew | Price at 100% | Change vs flat | Fair coupon | Peak vega, 3y left (vs flat) | Peak vega, 1y left (vs flat) |
|---|---|---|---|---|---|
| 0 (flat) | 100.00 | | 8.85% | 1.1543 at 80% | 1.5189 at 65% |
| 0.15 | 98.57 | −1.43 | 10.75% | 0.7059 (−39%) | 1.0350 (−32%) |
| 0.25 | 98.10 | −1.90 | 11.45% | 0.5728 (−50%) | 0.8441 (−44%) |
| 0.35 | 97.83 | −2.17 | 11.88% | 0.5209 (−55%) | 0.7275 (−52%) |

With 3 years left, the level where vega turns negative depends heavily on the skew: about 51.4% flat, 41.7% at 0.25 and 31.4% at 0.35. With 1 year left it stays at about 51% to 52%.

![Issuer vega, flat vol against skew](results/figures/hscei_vega_flat_vs_skew.png)

### Historical replay (hypothetical notes)

**HSCEI:** 168 monthly notes issued from 4 Jan 2010 to 1 Dec 2023, with a 50% knock-in and an 8% coupon ([results/historical_replay.txt](results/historical_replay.txt)).

| Outcome | Share |
|---|---|
| Called early (observations 1 to 5) | 92.9% (156) |
| Called at maturity | 2.4% (4) |
| Matured whole | 1.2% (2) |
| Lost capital | 3.6% (6) |

- **Losses:** the average loss was −44.9% of notional and the worst −54.4%. The worst five issue months were February to June 2021, with annualised returns from −23.04% to −15.13%. They knocked in on 12 to 24 Oct 2022.
- **Returns:** the average annualised investor return was +7.09%.
- **Overlap:** monthly notes overlap, so these are not independent observations: one drawdown caused every loss.

![HSCEI replay returns by issue date](results/figures/hscei_replay_returns.png)

**KOSPI 200, 2026:** two notes, as of 18 Dec 2026.

| | Issued 2 Jan 2026 (624.17) | Issued at the June peak, 22 Jun 2026 (1,477.22) |
|---|---|---|
| Today, % of initial | 126.7% | 53.5% |
| Knocked in | no | no (lowest close 49.0% of initial) |
| Status | called on 2 Jul 2026, paid 104.0% | alive, 2.51 years left |
| Distance to barrier | — | a further 25.3% fall |
| Issuer vega today | — | 0.5139 per vol point, past its vega peak of 0.8147 at 75% |

![KOSPI 200 June 2026 note on its vega map](results/figures/kospi200_2026_notes_vega.png)

### Delta hedge (hypothetical HSCEI notes)

All P&L is issuer-side, as % of notional, at redemption, with no transaction costs ([results/delta_hedge.txt](results/delta_hedge.txt)).

**One note, issued 1 Feb 2021:**
- **Its path:** it knocked in on 12 Oct 2022 and paid 45.6% on 1 Feb 2024.
- **Vols:** the pricing vol was 24.34%, against 29.59% realised over the note's life.
- **Issuer P&L:**

| Hedge | Issuer P&L |
|---|---|
| None | +63.81 |
| Weekly | −1.55 |
| Daily | +2.09 (+2.43 with a different seed) |

The result depends on how often the issuer rebalances: +2.09 with daily hedging but −1.55 with weekly hedging. So one note doesn't show a reliable hedged profit.

![Delta hedge of the February 2021 note](results/figures/hscei_hedge_feb2021.png)

**56 quarterly notes, 2010 to 2023, hedged daily:**
- **Spread of results:** hedged P&L has a mean of +0.71 and a standard deviation of 4.70, against 11.02 unhedged.
- **Raw fit:** against realised minus pricing vol, the slope is +0.250% of notional per vol point (correlation +0.36).
- **Issue margin:** the coupon is fixed at 8% while pricing vol varies, so the issue margin moves against the vol gap (correlation −0.67).
- **Margin taken out:** the slope is +0.561% per vol point (correlation +0.71). For the 24 notes not called at 6 months, it is +0.872% (correlation +0.81).

![Hedged P&L against realised minus pricing vol](results/figures/hscei_hedge_pnl_vs_vol.png)

## Limitations

- **Skew is assumed, not calibrated.** The local-vol formula and its strengths (0.15, 0.25, 0.35) are assumptions, and the same skew applies at every maturity.
- **Realised vol stands in for implied vol.** A desk would price from implied vol, including skew and term structure.
- **Rates and dividends are constant** (r 3%; q 3% for HSCEI and 2% for KOSPI 200).
- **Greeks near the barrier are noisy.** Bump-and-reprice Monte Carlo Greeks jump near the trigger and barrier. Gamma needs a 5% bump to be stable, which smooths it over a 10-point range of levels.
- **The notes are hypothetical and overlap.** The product terms are assumed, and the monthly and quarterly notes overlap in time, so their outcomes aren't independent.
- **No transaction costs:** no fees, no bid/ask and no funding spread. Trades happen at the close.
- **No vol hedge.** The delta hedge leaves the issuer long vol. A dealer would also sell vol to hedge vega, and that hedge isn't modelled.

## Running it

Requires Python 3.11.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Get the data (see [Data](#data)), then run the scripts from the repository root. Each one prints its results; the saved outputs are in `results/*.txt` and the charts in `results/figures/`.

| Script | What it does |
|---|---|
| `src/fetch_data.py` | Data checks, rebased chart, realised vol (`--download` fetches HSCEI) |
| `src/mc_vs_black_scholes.py` | Monte Carlo against Black-Scholes, convergence |
| `src/price_notes.py` | Prices both notes at an 8% coupon, outcome probabilities |
| `src/fair_coupon_vs_vol.py` | Fair coupons, and KOSPI 200 fair coupon against vol |
| `src/issuer_greeks.py` | HSCEI issuer Greeks by level, gamma seed check, KOSPI 200 vega |
| `src/vega_heatmap.py` | Issuer vega by level and time left |
| `src/skew_test.py` | Flat vol against assumed skew: prices and vega |
| `src/historical_replay.py` | Hypothetical HSCEI and KOSPI 200 notes on real data |
| `src/delta_hedge.py` | Issuer delta hedge on real data (about 6 minutes) |

Library modules: `mc.py` (paths, Black-Scholes), `autocallable.py` (pricer, fair coupon), `localvol.py` (numba local-vol engine), `replay.py` (one note on a real path), `hedge.py` (the hedge).
