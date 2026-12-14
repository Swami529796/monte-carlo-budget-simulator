"""Create the sample budget model and the history used to check two of its ranges.

Writes two files into data/:

    budget_model.yaml        the FY 2027-28 profit budget of Sahyadri Forge & Components Ltd,
                             a made-up mid-sized steel forging company in Pune that sells to
                             Indian OEMs and exports to the US and Europe. 13 uncertain inputs,
                             constants, 6 correlations, the formulas for every P&L line and
                             four mitigation scenarios. Amounts are in Rs crore
                             (1 crore = 10 million rupees).
    historical_actuals.csv   68 months of actuals (Apr 2021 to Nov 2026): INR/USD, imported
                             steel price, domestic and export prices and volumes.

Patterns planted on purpose in the history (fixed seed, so the file is always the same):
    - the rupee drifts weaker by about 2.5% a year, with month-to-month noise
    - steel prices spike for about six months in 2022, then fall back: the reason the steel
      range in the budget has a long upside (prices can jump far more than they can fall)
    - the domestic selling price partly follows steel (pass-through), and months with a
      higher price than the trend sell less volume (volume and price move in opposite
      directions): the reason for the -0.4 correlation in the budget model. The steel part
      of the price is modelled in the budget as a price-adjustment clause (70% pass-through)
Data problems planted on purpose (the simulator reports each one with a reason):
    - Mar 2023: steel price missing (the price index was not received)
    - Jul 2024: INR/USD typed as 8.4 instead of 84 (decimal slip)
    - Jan 2025: the month appears twice (exported twice)

The budget figures are single-point guesses as a finance team would make them: the most
likely value of each driver. The ranges are deliberately uneven where the business is:
volumes have more room to fall than to rise, steel and freight have more room to rise.

Usage:
    python make_sample_data.py

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/monte-carlo-budget-simulator
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = HERE / "data"
SEED = 2027

BUDGET_YAML = """\
# Driver-based profit budget: Sahyadri Forge & Components Ltd (made-up company), FY 2027-28.
# All money lines are in Rs crore (1 crore = 10 million rupees; 1 lakh = 100,000 rupees).
#
# inputs       uncertain drivers. Each has a base value (the single-point figure used in the budget)
#              and an uncertainty:
#                triangular  low / mode / high      (mode = most likely = the budget figure)
#                normal      base + spread_pct      (spread_pct = one standard deviation as % of base;
#                                                    or give sd in the input's own unit)
#                uniform     low / high [/ base]    (any value in the range equally likely)
#                event       probability / impact   (yes/no risk: the input is 0 in the budget and in
#                                                    a simulated year, equals impact with this probability)
#                fixed       value                  (no uncertainty)
# constants    numbers that are not uncertain (or are decisions, such as the hedge ratio)
# correlations [input, input, correlation between -1 and 1]; the rest are independent
# lines        formulas, worked out top to bottom. A formula may use numbers, inputs, constants,
#              lines above it, + - * / ** ( ) and min, max, abs, sqrt, exp, log. Nothing else.
# scenarios    what-ifs compared with the plan: set a constant or fix an input (set), change an
#              input's parameter (set input.parameter), fix inputs at their base (fix) or move a
#              range by a percentage (shift_pct)

model:
  name: Sahyadri Forge FY 2027-28 profit budget
  units: Rs crore
  result: profit_before_tax          # the line the risk analysis is about

simulation:
  runs: 20000
  seed: 42
  convergence_checkpoints: [500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
  convergence_tolerance: 0.10        # Rs crore: P50 and P90 count as stable when they move less than this
  seed_repeats: 20                   # extra seeds used to measure how much P50 and P90 depend on the seed
  sample_runs: 1000                  # simulated years written to the workbook

inputs:
  vol_domestic:
    label: Domestic volume
    unit: tonnes
    dist: triangular
    low: 9300
    mode: 10000
    high: 10500
  vol_export:
    label: Export volume
    unit: tonnes
    dist: triangular
    low: 3600
    mode: 4000
    high: 4250
  price_domestic:
    label: Domestic base price
    unit: Rs per tonne, before the steel surcharge
    dist: normal
    base: 145000
    spread_pct: 2
  price_export_usd:
    label: Export price
    unit: USD per tonne
    dist: normal
    base: 1900
    spread_pct: 2.5
  inr_usd:
    label: INR/USD rate
    unit: Rs per USD
    dist: triangular
    low: 83.5
    mode: 85.0
    high: 88.0
  steel_usd:
    label: Imported steel price
    unit: USD per tonne
    dist: triangular
    low: 560
    mode: 650
    high: 800
  power_rs_per_t:
    label: Power cost
    unit: Rs per tonne
    dist: uniform
    low: 5900
    high: 6900
    base: 6250                       # current tariff; a revision of up to 10% is possible
  headcount:
    label: Headcount
    unit: people
    dist: triangular
    low: 640
    mode: 650
    high: 675
  avg_wage_lakh:
    label: Average wage
    unit: Rs lakh per person
    dist: normal
    base: 6.0
    spread_pct: 3
  freight_usd_per_t:
    label: Export freight
    unit: USD per tonne
    dist: triangular
    low: 80
    mode: 95
    high: 140
  overheads:
    label: Other overheads
    unit: Rs crore
    dist: normal
    base: 28
    spread_pct: 4
  customer_loss_t:
    label: Loss of key domestic customer
    unit: tonnes lost
    dist: event
    probability: 0.15
    impact: 1500
  downtime_days:
    label: Major plant breakdown
    unit: days lost
    dist: event
    probability: 0.10
    impact: 25

constants:
  steel_yield: 1.12                  # tonnes of steel bar per tonne of finished forgings
  consumables_rs_per_t: 9000
  working_days: 330
  repair_cost_per_day: 0.06          # Rs crore per breakdown day (repairs, overtime to catch up)
  depreciation: 11.0
  interest: 8.0
  hedge_ratio: 0.0                   # share of the USD flows covered by forward contracts
  hedge_rate: 86.2                   # forward rate available today (spot 85 plus the forward premium)
  pass_through: 0.7                  # share of a steel cost change passed on to domestic customers (price-adjustment clause)
  steel_ref_usd: 650                 # steel price and rupee rate the domestic base price was agreed at
  inr_ref: 85.0
  steel_contract_share: 0.0          # share of steel bought at a fixed contract price instead of the market price
  steel_contract_usd: 670
  crore: 10000000

correlations:
  - [vol_domestic, price_domestic, -0.4]     # a higher price than planned loses volume (history: see the workbook)
  - [vol_export, price_export_usd, -0.3]
  - [steel_usd, price_export_usd, 0.4]
  - [inr_usd, vol_export, 0.25]              # a weaker rupee makes exports more competitive
  - [steel_usd, freight_usd_per_t, 0.3]      # commodity and shipping cycles move together

lines:
  uptime: 1 - downtime_days / working_days
  sold_domestic_t: max(vol_domestic * uptime - customer_loss_t, 0)
  sold_export_t: vol_export * uptime
  output_t: sold_domestic_t + sold_export_t
  fx_rate: hedge_ratio * hedge_rate + (1 - hedge_ratio) * inr_usd
  steel_paid_usd: steel_contract_share * steel_contract_usd + (1 - steel_contract_share) * steel_usd
  steel_surcharge: pass_through * steel_yield * (steel_usd * inr_usd - steel_ref_usd * inr_ref)
  revenue_domestic: sold_domestic_t * (price_domestic + steel_surcharge) / crore
  revenue_export: sold_export_t * price_export_usd * fx_rate / crore
  revenue: revenue_domestic + revenue_export
  raw_material: output_t * steel_yield * steel_paid_usd * fx_rate / crore
  power: output_t * power_rs_per_t / crore
  consumables: output_t * consumables_rs_per_t / crore
  wages: headcount * avg_wage_lakh / 100
  freight: sold_export_t * freight_usd_per_t * fx_rate / crore
  other_overheads: overheads
  breakdown_repairs: downtime_days * repair_cost_per_day
  total_costs: raw_material + power + consumables + wages + freight + other_overheads + breakdown_repairs
  ebitda: revenue - total_costs
  depreciation_and_interest: depreciation + interest
  profit_before_tax: ebitda - depreciation_and_interest

report_lines: [revenue_domestic, revenue_export, revenue, raw_material, power, consumables, wages, freight,
               other_overheads, breakdown_repairs, total_costs, ebitda, profit_before_tax]

scenarios:
  - name: Hedge 50% of USD flows
    note: Forward contracts at Rs 86.2 for half of the dollar receipts and payments
    set: {hedge_ratio: 0.5}
  - name: Fixed-price steel contract
    note: 60% of the steel bought at a fixed USD 670 per tonne, 3% above the most-likely price
    set: {steel_contract_share: 0.6}
  - name: Multi-year deal with key customer
    note: A 3-year supply agreement cuts the chance of losing the customer from 15% to 5%, at a 0.5% price discount
    set: {customer_loss_t.probability: 0.05}
    shift_pct: {price_domestic: -0.5}
  - name: Second press line as standby
    note: Breakdown impact cut from 25 to 8 days; standby costs Rs 0.4 crore a year
    set: {downtime_days.impact: 8}
    shift_pct: {overheads: 1.43}

history:
  file: historical_actuals.csv       # relative to this file
  date_column: month
  max_jump_pct: 25                   # a value this far from the median of the months around it is treated as an entry error
  range_checks:                      # does the budget range cover how far the next 12-month average moved in the past?
    - {input: inr_usd, column: inr_usd}
    - {input: steel_usd, column: steel_usd_per_t}
  correlation_checks:                # do month-on-month changes move together as the correlation assumes?
    - {inputs: [vol_domestic, price_domestic], columns: [domestic_volume_t, domestic_price_rs_per_t]}
"""


def make_history(rng: np.random.Generator) -> pd.DataFrame:
    months = pd.period_range("2021-04", "2026-11", freq="M")
    n = len(months)
    t = np.arange(n) / 12.0                                     # years since the start

    # Rupee: a random walk drifting weaker by about 2.5% a year.
    fx = 73.6 * np.exp(np.cumsum(0.0021 + 0.0070 * rng.standard_normal(n)))

    # Steel: mean-reverting around USD 640 with a spike in 2022.
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.80 * ar[i - 1] + 0.045 * rng.standard_normal()
    spike = 0.32 * np.exp(-0.5 * ((np.arange(n) - 13) / 2.6) ** 2)  # peaks around May 2022
    steel = 640 * np.exp(ar + spike)
    steel_dev = np.log(steel / 640)

    # Domestic price: trend + half of the steel move + its own noise.
    own = 0.018 * rng.standard_normal(n)
    price_dom = 112000 * np.exp(0.05 * t + 0.5 * steel_dev + own)
    # Domestic volume: trend; months priced above trend (own noise) sell less.
    vol_dom = 700 * np.exp(0.03 * t - 1.1 * own + 0.022 * rng.standard_normal(n))

    price_exp = 1650 * np.exp(0.025 * t + 0.4 * steel_dev + 0.015 * rng.standard_normal(n))
    vol_exp = 290 * np.exp(0.045 * t + 0.05 * rng.standard_normal(n))

    frame = pd.DataFrame({
        "month": months.strftime("%Y-%m"),
        "inr_usd": fx.round(2),
        "steel_usd_per_t": steel.round(0),
        "domestic_price_rs_per_t": (price_dom / 100).round(0) * 100,
        "domestic_volume_t": vol_dom.round(0),
        "export_price_usd_per_t": price_exp.round(0),
        "export_volume_t": vol_exp.round(0),
    })
    frame["steel_usd_per_t"] = frame["steel_usd_per_t"].astype(object)
    # Planted data problems.
    frame.loc[frame["month"] == "2023-03", "steel_usd_per_t"] = ""          # index not received
    slip = frame["month"] == "2024-07"
    frame.loc[slip, "inr_usd"] = (frame.loc[slip, "inr_usd"] / 10).round(2)  # decimal slip
    dup = frame[frame["month"] == "2025-01"]
    frame = pd.concat([frame, dup]).sort_values("month", kind="stable").reset_index(drop=True)
    return frame


def main() -> None:
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    (DATA / "budget_model.yaml").write_text(BUDGET_YAML, encoding="utf-8")
    history = make_history(rng)
    history.to_csv(DATA / "historical_actuals.csv", index=False)
    print(f"Wrote data/budget_model.yaml and data/historical_actuals.csv ({len(history)} rows, "
          f"{history['month'].min()} to {history['month'].max()})")


if __name__ == "__main__":
    main()
