# Monte Carlo Budget Risk Simulator (Python)

Turns a single-point profit budget into a range. Every uncertain driver (volumes, prices, the rupee, steel, wages, freight, a customer loss, a plant breakdown) gets a range instead of one number, the inputs move together where they really do, and 20,000 possible years are simulated in a fraction of a second. On the sample budget, the board's figure of Rs 12.4 crore profit has only a **20% chance** of being met; the median year makes Rs 7.7 crore and one year in seven makes a loss. The tool also shows why the median is lower than the budget, which assumptions drive the risk, and what each mitigation would change.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat&logo=scipy&logoColor=white)
![Excel](https://img.shields.io/badge/Excel-openpyxl-217346?style=flat&logo=microsoftexcel&logoColor=white)
![Tests](https://img.shields.io/badge/tests-9%20passing-brightgreen?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)

---

## The Problem

Sahyadri Forge & Components (a made-up steel forging company in Pune) sells to Indian vehicle makers and exports to the US and Europe. Its FY 2027-28 budget says **profit before tax Rs 12.4 crore** (1 crore = 10 million rupees). That figure is built from one guess per driver: 10,000 tonnes sold in India, 4,000 tonnes exported, Rs 85 to the dollar, imported steel at USD 650 a tonne, 650 people at Rs 6 lakh each (1 lakh = 100,000 rupees), and so on.

Management treats the Rs 12.4 crore as a promise. Nobody can answer the questions that matter:

- How likely is it that we actually make Rs 12.4 crore?
- What does a bad year realistically look like? Could we make a loss?
- Most guesses were the *most likely* value. Volumes can fall a lot further than they can rise; steel can spike far more than it can drop. What does that do to the total?
- The budget assumes we keep our biggest customer and the presses do not break down. What if one of them goes wrong?
- Which assumptions should the team spend its time on, and is hedging the dollar or fixing the steel price worth it?

## The Solution

```bash
python budget_simulator.py
```

1. **Read the budget model** from YAML: 13 uncertain inputs, each with a base value and a range (triangular low / most likely / high; normal with a spread; uniform; or a yes/no event with a probability and an impact), constants, 5 correlations and 21 formulas that build every P&L line.
2. **Check the formulas safely.** They are parsed into a syntax tree with Python's `ast` module and only numbers, names defined in the model, `+ - * / **` and `min, max, abs, sqrt, exp, log` are allowed. Nothing is passed to `eval()`. Attribute access, imports, indexing, comparisons and unknown names are rejected with a message.
3. **Simulate** 20,000 years with a fixed seed. Inputs are drawn together through a *Gaussian copula*: independent normal numbers are multiplied by the Cholesky factor of the correlation matrix, turned into uniform scores, and each input's own distribution turns its score into a value. Each input keeps its own shape, but related inputs move together.
4. **Report** P10, P50 and P90 (the values that 10%, 50% and 90% of simulated years fall below) for every line, the chance of meeting the budget and of a loss, and the *expected shortfall*: the average profit of the worst 10% of years.
5. **Explain the gap** between the budget and the simulated median, and **rank the inputs** two ways: a tornado chart and a simulation-based importance.
6. **Compare** the risk with and without the correlations, **check convergence**, **check two ranges and one correlation against history**, and **run what-ifs** (hedging, a fixed steel contract, a customer deal, a standby press) on the same random draws.
7. **Write** an Excel workbook and three charts.

```mermaid
flowchart LR
    A[budget_model.yaml<br>inputs, ranges, events,<br>correlations, formulas] --> B[Safe formula parser<br>ast allow-list]
    A --> C[Gaussian copula<br>Cholesky on normal scores]
    C --> D[20,000 simulated years<br>NumPy, fixed seed]
    B --> D
    D --> E[P10 / P50 / P90<br>chance of budget, loss,<br>expected shortfall]
    D --> F[Tornado and<br>rank-correlation importance]
    D --> G[What-if scenarios<br>same random draws]
    H[historical_actuals.csv] --> I[Range and correlation<br>check against history]
    E & F & G & I --> J[budget_risk.xlsx<br>+ PNG charts]
```

## Results on the Sample Budget

### 1. The budget is a 1-in-5 outcome, not a promise

![Distribution of simulated profit](images/profit_distribution.png)

```
Model: Sahyadri Forge FY 2027-28 profit budget  (13 inputs, 5 correlations, 21 lines)
Simulated 20,000 years in 0.02 s (seed 42)

profit_before_tax (Rs crore)
  Single-point budget (every input at its base)      12.39
  Simulated mean                                      6.97
  P10 / P50 / P90                -1.68 / 7.70 / 14.49
  Chance of meeting the budget                       19.7%
  Chance of a loss                                   14.3%
  Expected shortfall (average of the worst 10%)      -5.32
```

**What this says:** the realistic range for next year's profit is a loss of Rs 1.7 crore (P10) to a profit of Rs 14.5 crore (P90). Only one simulated year in five reaches the budget, one in seven makes a loss, and the worst tenth of years lose Rs 5.3 crore on average. The hump on the left of the chart is the years in which the key customer is lost or the plant breaks down.

The budget figure for each line against its simulated range (from the *Percentiles by line* sheet, Rs crore):

| Line | Budget | P10 | P50 | P90 | Chance below budget |
|---|---|---|---|---|---|
| Domestic revenue | 145.00 | 124.86 | 143.49 | 151.19 | 59% |
| Export revenue | 64.60 | 59.75 | 63.75 | 67.26 | 62% |
| Raw material | 86.63 | 76.77 | 86.72 | 97.44 | 50% |
| Freight | 3.23 | 2.96 | 3.47 | 4.16 | 30% |
| EBITDA | 31.39 | 17.32 | 26.70 | 33.49 | 80% |
| Profit before tax | 12.39 | -1.68 | 7.70 | 14.49 | 80% |

### 2. Why the median is Rs 4.7 crore below the budget

```
Why the median is not the budget
  Budget                                             12.39
  Uneven ranges (more room down than up)             -2.95  -> 9.44 median without the yes/no events
  Discrete risks (yes/no events)                     -1.74  -> 7.70 median
```

Nothing in the budget is "wrong": each figure is the most likely value. But the most likely value is not the average when a range is lopsided. The sales team's 10,000 tonnes can fall to 9,300 but only rise to 10,500; steel at USD 650 can drop to 560 but spike to 800. Every lopsided range pulls the same way. And the budget quietly assumes that the two yes/no risks do not happen.

Effect on profit of using each input's average instead of its most-likely value, one at a time (from the *Sensitivity* sheet):

| Input | Budget value | Average | Effect on profit (Rs crore) |
|---|---|---|---|
| Loss of key domestic customer (15% chance of 1,500 t) | 0 t | 225 t | -1.53 |
| Imported steel price (560 / 650 / 800) | USD 650 | USD 670 | -1.33 |
| Major plant breakdown (10% chance of 25 days) | 0 days | 2.5 days | -0.90 |
| Domestic volume (9,300 / 10,000 / 10,500) | 10,000 t | 9,933 t | -0.45 |
| Export volume (3,600 / 4,000 / 4,250) | 4,000 t | 3,950 t | -0.38 |
| Export freight (80 / 95 / 140) | USD 95 | USD 105 | -0.34 |
| Headcount (640 / 650 / 675) | 650 | 655 | -0.30 |
| Power cost (uniform 5,900 to 6,900) | Rs 6,250 | Rs 6,400 | -0.21 |
| INR/USD (83.5 / 85 / 88) | 85.0 | 85.5 | +0.11 |

Together these come to Rs -5.33 crore, close to the gap between the budget and the simulated mean (12.39 to 6.97, Rs -5.42 crore); the small difference is from inputs acting on each other.

### 3. What drives the risk: two views that answer different questions

![Tornado and simulation importance](images/sensitivity.png)

```
Sensitivity (largest tornado swing first)
  Input                          Range used             Profit low Profit high   Swing  Rank corr  Var share
  Loss of key domestic customer  event (15% chance)          12.39        2.21   10.18      -0.52        31%
  Major plant breakdown          event (10% chance)          12.39        3.43    8.95      -0.39        17%
  Imported steel price           P10 to P90                  15.29        6.39    8.90      -0.44        22%
  Domestic base price            P10 to P90                   8.67       16.10    7.43      +0.34        13%
  Domestic volume                P10 to P90                   9.60       14.12    4.51      +0.09         1%
  Export price                   P10 to P90                  10.32       14.46    4.14      -0.00         0%
  Average wage                   P10 to P90                  13.89       10.89    3.00      -0.19         4%
  Other overheads                P10 to P90                  13.82       10.95    2.87      -0.18         4%
  Export volume                  P10 to P90                  10.57       13.32    2.76      +0.09         1%
  Headcount                      P10 to P90                  12.63       11.45    1.18      -0.07         1%
  Export freight                 P10 to P90                  12.58       11.42    1.16      -0.22         5%
  Power cost                     P10 to P90                  12.74       11.62    1.12      -0.06         0%
  INR/USD rate                   P10 to P90                  12.24       12.78    0.53      +0.07         1%
```

- **Tornado chart (left):** move one input from its P10 to its P90 while every other input stays at its budget value, and measure how far profit moves. It answers "how much does this assumption matter on its own?" and is easy to explain in a meeting. A yes/no event is shown as "does not happen" against "happens", with its probability next to the name.
- **Simulation importance (right):** the *rank correlation* (Spearman's rho, from -1 to +1) between each input and profit across all 20,000 years, squared and scaled to 100% as an approximate share of the spread. It answers "in the years that turned out well or badly, which inputs were responsible?", so it accounts for how likely each move is and for inputs moving together.

The two views disagree in useful ways. **Domestic volume** and **export price** have big tornado bars but almost no simulated importance: a high domestic price comes with lower volume (correlation -0.4), and a high export price comes with dear steel (+0.4), so their effects are cancelled in the years where they happen. Export freight shows 5% because freight moves with steel (+0.3); part of that is really steel's effect showing through, which is the known weakness of this measure when inputs are correlated. Both views agree on the top three: **losing the key customer, the steel price and a plant breakdown.**

The rupee barely matters, and for an interesting reason: the dollars received from exports and the domestic steel surcharge (customers pay 70% of a steel cost change, in rupees, under a price-adjustment clause) roughly offset the dollars paid for imported steel.

### 4. Correlations reduce the risk in this budget

```
Correlations on vs off
                                           Correlated Independent
  P10                                           -1.68       -2.35
  P50                                            7.70        7.48
  P90                                           14.49       15.45
  Std dev                                        6.32        6.91
  Chance of meeting budget                      19.7%       22.6%
  Chance of a loss                              14.3%       16.0%
  Expected shortfall (avg of worst 10%)         -5.32       -6.12
```

Treating the inputs as independent overstates the spread here (standard deviation 6.91 against 6.32), because the strongest links are natural offsets: price against volume, and export price against steel. This is not a general rule. Correlations that push the same way, such as domestic and export volume both falling in a downturn, would widen the range instead; the point is to model them rather than assume either. Links that are structural are written into the formulas instead: one INR/USD input drives export revenue, the steel bill, freight and the steel surcharge.

### 5. What-if: which mitigation is worth it?

![Mitigation comparison](images/mitigation.png)

```
Scenarios (same random draws as the plan)
  Scenario                             Mean    P10    P50    P90   Meet   Loss   ES10
  Plan (no mitigation)                 6.97  -1.68   7.70  14.49    20%    14%  -5.32
  Hedge 50% of USD flows               6.86  -1.78   7.56  14.42    19%    15%  -5.44
  Fixed-price steel contract           6.95  -1.32   7.84  13.61    16%    14%  -4.61
  Multi-year deal with key customer    7.26  -0.26   7.76  14.10    18%    11%  -3.75
  Second press line as standby         7.19  -0.81   7.72  14.16    18%    12%  -4.10
```

*Meet = chance of meeting the budget; Loss = chance of a loss; ES10 = expected shortfall, the average of the worst 10% of years.* Every scenario uses the same 20,000 random draws as the plan (*common random numbers*), so the differences come from the change and not from luck.

- **Hedging half of the dollar flows does not help.** The contractual dollar flows are net payments, but the steel surcharge already moves with the rupee, so the business as a whole is slightly long dollars. Buying dollars forward at Rs 86.2 (spot 85 plus the forward premium) adds a small cost and a little risk.
- **A fixed-price steel contract** for 60% of the steel at USD 670 narrows the range at both ends (P10 -1.68 to -1.32, P90 14.49 to 13.61) for about the same average. It is insurance: because 70% of steel moves are passed on to customers anyway, locking the cost also gives up the gain when steel falls.
- **A multi-year deal with the key customer** (risk of losing it cut from 15% to 5%, for a 0.5% price discount) is the best option: P10 improves by Rs 1.4 crore, the chance of a loss falls from 14% to 11%, and the average profit rises. The discount slightly lowers the chance of hitting the full budget.
- **A standby press line** (breakdown cut from 25 to 8 days, Rs 0.4 crore a year) also improves the downside, by less.

### 6. Enough runs: convergence and seed check

```
Convergence (P50 and P90 on the first n runs of one long simulation)
      500 runs   P50   7.16   P90  14.53
    1,000 runs   P50   7.46   P90  14.63   change +0.30 / +0.10
    2,000 runs   P50   7.45   P90  14.56   change -0.01 / -0.07
    5,000 runs   P50   7.63   P90  14.48   change +0.17 / -0.09
   10,000 runs   P50   7.70   P90  14.47   change +0.08 / -0.00
   20,000 runs   P50   7.70   P90  14.49   change -0.00 / +0.02
   50,000 runs   P50   7.72   P90  14.51   change +0.02 / +0.02
  100,000 runs   P50   7.75   P90  14.54   change +0.03 / +0.04
  Stable within 0.10 from 5,000 runs on.
  Across 20 other seeds at 20,000 runs, P50 varies by sd 0.053 and P90 by sd 0.072.
```

The P50 and P90 stop moving (by more than Rs 0.10 crore) from 5,000 runs on. At the default 20,000 runs, a different seed moves the median by about Rs 0.05 crore, far less than the differences between scenarios above.

### 7. Are the ranges realistic? A check against history

```
History check
  inr_usd          next-12-month average vs level: history P10 -2.3%, P90 +4.1%, largest rise +4.7%; model P10 -0.8%, P90 +2.2%
  steel_usd        next-12-month average vs level: history P10 -14.1%, P90 +18.8%, largest rise +34.7%; model P10 -6.7%, P90 +13.8%
  vol_domestic / price_domestic    monthly changes: history -0.45 over 67 months; model -0.40
  3 data issue(s) in the history file:
    row 25, 2023-03 steel_usd_per_t: missing or not a number -> value left blank
    row 48, 2025-01: month appears more than once -> later copy ignored
    row 41, 2024-07 inr_usd: -90% from the months around it (likely entry error) -> value left blank
```

For each month of history, the check compares the average of the following 12 months with the level at that time: exactly the gap a budget is exposed to. The **price-volume correlation is supported** (-0.45 in history against -0.40 assumed). The **rupee and steel ranges are narrower than history**: in the past, steel's next-year average moved from -14% to +19% (P10 to P90), against -7% to +14% in the budget. Part of that is the 2022 spike, but the warning stands. Widening the steel range to match history, from the command line:

```bash
python budget_simulator.py --set steel_usd.high=860 --name "Steel range widened to history"
```

```
  Steel range widened to history       5.67  -3.32   6.29  13.82    16%    20%  -7.17
```

The chance of a loss rises from 14% to 20%. This is the kind of question the tool is for: the risk depends on the ranges, so the ranges deserve as much review as the base figures.

## Output

`output/budget_risk.xlsx` contains:

| Sheet | Contents |
|---|---|
| Summary | Budget, mean, P10/P50/P90, chances, expected shortfall, the budget-to-median bridge |
| Inputs | Every input: distribution, base, mean, P10, P50, P90, simulated mean |
| Percentiles by line | P5 to P95, mean, standard deviation and chance below budget for every P&L line |
| Sensitivity | Tornado values, rank correlation, share of variance, effect of the average vs the base |
| Correlation effect | Risk with and without the correlations |
| Scenarios | Every what-if against the plan |
| Convergence | P10/P50/P90 by number of runs, and the spread across seeds |
| History check | Ranges and correlations against the history file |
| Data issues | Every problem found in the history file, with the action taken |
| Simulated runs | The first 1,000 simulated years: every input and every line |

## What It Handles

| Situation | What the simulator does |
|---|---|
| A driver with a lopsided range | Triangular low / most likely / high; the budget uses the most likely value, the simulation the full range |
| A driver known to within a few percent | Normal with `spread_pct` (or `sd` in its own unit) |
| A yes/no risk (lose a customer, a breakdown) | `event` with a probability and an impact; 0 in the budget |
| Drivers that move together | Correlation pairs, joined through a Gaussian copula; each input keeps its own shape |
| Correlations that contradict each other | Stops with a message (the matrix must be positive definite) |
| A formula with code in it (`__import__`, `a.b`, `x[0]`, `if`) | Rejected before the run: only arithmetic and six functions are allowed |
| A formula using a name defined later or misspelt | Rejected, naming the line and the unknown name |
| Division by zero in a simulated year | Stops, naming the line and how many runs were affected |
| A what-if on a constant, an input or one parameter of an input | `--set hedge_ratio=0.5`, `--set steel_usd=670`, `--set customer_loss_t.probability=0.05` |
| Removing an input's uncertainty, or moving its whole range | `--fix inr_usd`, `--shift vol_export=-10` |
| Missing, duplicated or mistyped months in the history | Reported with the row and the reason; the bad value is left out of the checks |

## How to Use

```bash
pip install -r requirements.txt
```

```bash
python make_sample_data.py
```

```bash
python budget_simulator.py
```

Add a what-if on the command line. It is compared with the plan and every scenario in the model, and appears in the workbook and the chart:

```bash
python budget_simulator.py --set hedge_ratio=1.0 --name "Hedge all USD flows"
```

```bash
python budget_simulator.py --set customer_loss_t.probability=0.05 --shift price_domestic=-0.5
```

Use your own budget: copy `data/budget_model.yaml`, change the inputs, ranges and formulas, then run:

```bash
python budget_simulator.py --model my_budget.yaml --runs 50000 --seed 7
```

Run the tests:

```bash
python -m pytest
```

| Option | Default | Description |
|---|---|---|
| `--model` | `data/budget_model.yaml` | The budget model |
| `--runs`, `--seed` | from the model (20,000 and 42) | Simulated years and random seed |
| `--set NAME=VALUE` | none | Set a constant, fix an input at a value, or set `input.parameter` (repeatable) |
| `--fix INPUT` | none | Fix an input at its base value (repeatable) |
| `--shift INPUT=PCT` | none | Move an input's whole range by a percentage (repeatable) |
| `--name` | `Command-line what-if` | Label for the command-line scenario |
| `--history` | from the model | History CSV used for the range checks |
| `--output`, `--images`, `--no-charts` | `output/`, `images/`, off | Where the workbook and charts go |

The model file, in short:

```yaml
model:
  result: profit_before_tax
inputs:
  steel_usd:      {label: Imported steel price, dist: triangular, low: 560, mode: 650, high: 800}
  price_domestic: {label: Domestic base price, dist: normal, base: 145000, spread_pct: 2}
  power_rs_per_t: {label: Power cost, dist: uniform, low: 5900, high: 6900, base: 6250}
  customer_loss_t: {label: Loss of key domestic customer, dist: event, probability: 0.15, impact: 1500}
constants:
  hedge_ratio: 0.0
correlations:
  - [vol_domestic, price_domestic, -0.4]
lines:
  fx_rate: hedge_ratio * hedge_rate + (1 - hedge_ratio) * inr_usd
  raw_material: output_t * steel_yield * steel_paid_usd * fx_rate / crore
  profit_before_tax: ebitda - depreciation_and_interest
scenarios:
  - name: Hedge 50% of USD flows
    set: {hedge_ratio: 0.5}
```

## About the Data and the Limits

The sample data is made up. `make_sample_data.py` writes the budget model for Sahyadri Forge & Components (a made-up company) and 68 months of history (Apr 2021 to Nov 2026) with a fixed seed. The history has a rupee that drifts weaker, a steel spike in 2022, a domestic price that partly follows steel and volumes that fall when the price is above trend, plus three planted data problems (a missing value, a decimal slip and a duplicated month). The budget ranges were set by hand as a finance team would set them, and the history check shows that two of them are narrower than the history: that was left as it is rather than tuned away.

Limits of the method:

- **The answer is only as good as the ranges.** A Monte Carlo simulation does not know the future; it works out the consequences of the ranges you give it. Review the ranges with the people who own each driver, and check them against history where you can.
- **Correlations are approximate.** The copula is set with correlations of normal scores; the resulting rank correlation between two inputs is very close but not identical (for example 0.40 becomes about 0.38). A Gaussian copula also has no extra "everything goes wrong at once" tail; a crisis year is more likely than it assumes.
- **Share of variance is an approximation** when inputs are correlated: an input that moves with an important one borrows some of its importance (export freight here).
- **One year, no timing.** The model works on annual totals: no months, no inventory, no working capital, no lag between a steel price change and the surcharge.
- **Events are independent of everything else** unless you add a correlation, and each has a fixed impact.
- **Normal inputs are not truncated**, so a very wide normal range could produce a negative price; use a triangular range for drivers that are bounded.

## Project Structure

```
monte-carlo-budget-simulator/
├── budget_simulator.py       # model loading, safe formula parser, copula simulation, sensitivity, scenarios, workbook, charts
├── make_sample_data.py       # recreates the sample data (fixed seed)
├── data/
│   ├── budget_model.yaml     # the FY 2027-28 budget: inputs, ranges, correlations, formulas, scenarios
│   └── historical_actuals.csv  # 68 months of rupee, steel, price and volume actuals (3 planted problems)
├── tests/
│   └── test_simulator.py     # 9 tests, including closed-form checks
├── images/                   # charts shown in this README
├── requirements.txt
├── README.md
└── LICENSE
```

## Roadmap

- [ ] Monthly model with timing: steel surcharge lag, working capital and cash
- [ ] Fit ranges directly from history (and show the fit) instead of only checking them
- [ ] A t-copula option for "everything goes wrong at once" years

---

**Author:** [Swaminathan Narayanan](https://www.linkedin.com/in/swaminathan-narayanan-9781a7154/): Data Analytics | Excel & VBA Automation | Python | SQL | Power BI
