![Strategy Forge](docs/banner.png)

# Strategy Forge

A Streamlit research terminal for building **multi-asset portfolios** and
systematic equity strategies, saving them, re-running them, comparing them, and
working out why they behaved the way they did. Alongside it sits a data
inspection layer for yield curves, FX, the asset sets and a catalogue of macro
indicators, and a regime detector that sorts market history into calm,
unsettled and stressed periods and reads every result by regime.

> UI/UX co-authored with Claude (Anthropic).

| Area | What it covers |
| --- | --- |
| Asset classes | Equities, government bonds, inflation-linked bonds, corporate & EM credit, real estate, commodities, gold, alternatives; every fund and index named |
| Portfolios | Built from **sleeves**: semi-portfolios with their own names, method and settings, held at fixed budgets, plus an optional cash sleeve |
| Construction | Passive rules, the PM classics (min variance, risk parity, max Sharpe, max diversification) and bond rules (duration, target duration, carry) |
| Bonds | Synthetic constant-maturity government bonds (US Treasuries, Bunds, EUR AAA) priced from the curve, back to 1990 |
| Currency | USD or EUR base, ECB FX rates, per-currency forward hedging with a per-sleeve override |
| Risk and funding | Funding-aware volatility targeting, cash at SOFR or €STR, long/short optimizers |
| Regimes | Detectors you build and name (market, macro, VIX, MOVE, factor tilts), with robustness checks; regime bands and performance by regime on the Forge and Compare |
| Research | Diagnostics, holdings by sleeve and currency, comparison with benchmarks (e.g. SPY), Monte Carlo |
| Persistence | Strategies, portfolios, saved results and regime detectors, kept apart from any one execution |

Repository: <https://github.com/CalaveraJack/portfolio_balancing>

---

## Quick start

### 1) FRED API key

The rates data and the funding-aware overlay come from FRED.

- Create an account at <https://fred.stlouisfed.org/> and generate a key
- Put it in a `.env` file:

```bash
FRED_API_KEY=your_api_key_here
```

`.env` is gitignored. Treat the key like a password and never commit it.

### 2) Install

```bash
uv venv
uv sync
```

### 3) Run

```bash
uv run streamlit run app.py
```

Open the URL Streamlit prints (by default <http://localhost:8501>).

### Sidebar

Only what applies to every tab:

- **Working set**: the asset set Universe, Strategy Forge and Compare use, with
  its real date range.
- **Regime bands**: a saved regime detector to colour the Strategy Forge and
  Compare charts by regime, and its **Reading**, hindsight or real-time (see
  *Regime detection*). *Off* by default.
- **Settings** (closed by default): data mode, **History from** (2022 to
  1990), reload, and **Data status**, the latest observation of every source
  and any failures. History before 2022 needs one refresh the first time.
  Before SOFR (April 2018) cash earns the effective fed funds rate.

| Data mode | Behaviour |
| --- | --- |
| Cache only | Never call external APIs; read the local cache only. |
| Refresh, fall back to cache | Fetch fresh data, fall back to the cache if that fails. |
| Refresh, fail on errors | Fetch fresh data; stop on price or rates errors. |

Macro and curve failures never stop the app; they show in Data status and as a
warning on the affected view.

![Sidebar with Settings open, over the Universe overview](docs/screenshots/settings.png)

Controls that need explaining carry an info button (ⓘ / ?).

---

## The four tabs

| Tab | What it is for |
| --- | --- |
| **Data Inspection** | Rates, FX, Universe and Macro, chosen with pills, over one shared window (1Y to Max) |
| **Regimes** | Build, inspect and save regime detectors |
| **Strategy Forge** | Build a single strategy or a multi-asset portfolio of sleeves; save, backtest, diagnose and simulate it |
| **Compare** | Saved results, single stocks and benchmarks side by side, also by regime |

Each tab has its own accent colour. Buttons that save work (*Save strategy*,
*Save results*, *Save detector*) are green on every tab.

### Rates

Pick a curve, **USD Treasury** (FRED), **EUR AAA government** (ECB) or **German
Bunds** (Bundesbank), each with its funding rate (SOFR or €STR). Then one of
four views:

- **Snapshot**: two dated curves, the change between them, and key levels.
- **Over time**: the whole curve as a 3D surface or a heatmap (of yields, or of
  changes over 21 trading days), and beneath it the same picks as slices: the
  chosen tenors through time, the overnight rate as a dashed line, and one
  spread shaded between its legs with a strip that turns blue when inverted.
  The tenors picked are also drawn on the surface, with the Snapshot curve.

- **Factors**: level, slope and curvature, either as principal
  components of yield changes (loadings, variance explained, cumulative factor
  moves) or model-free from the 2y, 5y and 10y. The 1-month bill is left out of
  the PCA by default; it moves on bill supply and debt-ceiling news and would
  otherwise take over the second component.
- **Moves**: every daily, weekly or monthly move of a short/long pair
  (2s10s, 3m10y, 5s30s, 2s30s) named as a bull or bear steepener or flattener,
  a twist, or a parallel shift, with how often each happened and how large it was.

![Rates](docs/screenshots/rates.png)

![US Treasury curve over time](docs/screenshots/rates_surface.png)

![Rates factors](docs/screenshots/rates_factors.png)

![Curve moves: steepeners, flatteners and twists](docs/screenshots/rates_moves.png)

![EUR AAA government curve](docs/screenshots/rates_eur.png)

### FX

A currency pair against the base (USD or EUR), the hedge carry (the base minus
the foreign overnight rate), and a foreign bond three ways: in its own
currency, converted unhedged, and with a rolling forward hedge.

![FX](docs/screenshots/fx.png)

### Universe

Four views: an overview grouped by asset class (return, volatility, Sharpe,
drawdown per name); performance (growth of 100 and drawdowns for up to eight
names); correlation of daily returns ordered by class; and a single name.

![Universe](docs/screenshots/universe.png)

![Correlation by asset class](docs/screenshots/universe_correlation.png)

### Macro

A catalogue of 34 indicators for the US, the euro area and Germany: growth,
labour, inflation, sentiment, rates and money, credit and stress, FX. The
catalogue table shows each one's latest reading and change on the year; click a
row to open it. The inspector shows one indicator as a
level, a change on the previous period, a change on a year earlier, or indexed
to 100, with a complementary second chart, key figures (including where today's
value sits in its ten-year range) and a CSV download.

Changes are computed on the full history before cutting to the window. A
level changes in percent; a rate (unemployment, a yield) in percentage points.

![Macro](docs/screenshots/macro.png)

### Asset sets

The sidebar picks which instruments are loaded. Single-stock sets and
multi-asset sets ship with the app:

| Set | Names |
| --- | --- |
| Pharma & Healthcare | 45 |
| Mega-cap Core | 10 |
| Diversified + ETFs | 21 |
| Multi-asset (ETFs) | 17 |
| Government bonds (synthetic) | 12 |
| Multi-asset, long history | 17 |

Switching reloads the data and clears selections made against the previous set,
since they are not valid against the new one.

Stock sets are identified internally by a stable key, never by the name on
screen, so a label can be reworded without orphaning anything saved against it.
Definitions live in `index_lib/config/universes.py`.

### Asset classes

Every ticker belongs to one of eight asset classes: equities, government bonds,
inflation-linked bonds, corporate & EM credit, real estate, commodities, gold,
and alternatives (managed futures, market-neutral, tail hedges, currency
funds). Every ETF (about 250) and every index has a plain name and a class in
`index_lib/config/catalogue.py`, merged by `index_lib/config/asset_classes.py`;
anything untagged is a single stock and so an equity, which is why the equity
sets need no tagging. Mining and infrastructure funds count as equities.

**Synthetic government bonds.** `UST2Y` to `UST30Y`, `DE2Y` to `DE30Y` and
`EUAAA2Y` to `EUAAA30Y` are constant-maturity bonds priced from the yield
curves: exact daily repricing with coupon income and roll-down. They track
SHY, IEF and TLT within 0.1–0.4 pp a year after fees since 2002, and reach
back to 1990 (Treasuries), 1997 (Bunds) and 2004 (EUR AAA). EUR bonds are in
local currency. They stand in for real bond data, which will replace them
under the same ids. Method, validation and limitations: `docs/BONDS.md`.

The **Multi-asset (ETFs)** set holds proxies for each class: SPY, IWM, VEA, VGK,
EWJ, EEM; SHY, IEF, TLT, BWX; TIP; LQD, HYG, EMB; VNQ; DBC; GLD. Bond returns
are total returns from the adjusted close.

---

## Regime detection

A **regime detector** is an object you build, name and save, like a strategy.
It looks at a market and the economy around it month by month and sorts the
history into a few regimes: **calm**, **unsettled**, **stress** (2 or 4 are
possible too). Saved detectors colour the Strategy Forge and Compare charts and
split their results by regime.

![Regimes](docs/screenshots/regimes.png)

### Building a detector

The Regimes tab is laid out like the Strategy Forge:

| Row | Holds |
|---|---|
| Detector | *Load detector*, *Save detector*, the market index, **your own name for the market**, and whose macro data describe it (US, euro area, Germany) |
| Model | the number of regimes, the inputs (a button that opens a checklist by kind), and the *Method* settings |
| Bar | the views on the left; *Hindsight / Real-time* on the right |

![The inputs, picked from a list by kind](docs/screenshots/regimes_build.png)

The market is named by you, not inferred: the app does not assume that the
S&P 500 is "the US". Indices offered: S&P 500, Nasdaq-100, Dow Jones, Russell
2000, DAX, Euro Stoxx 50. Choosing one fills in its usual economy and a name.

| Inputs | Kind | Each month |
|---|---|---|
| Market return, volatility, drawdown | Market | over the window (3 months by default) |
| VIX, MOVE | Fear gauges | monthly average of the level |
| Curve slope | Rates | US 10y − 3m; euro area and Germany 10y − 2y |
| Credit stress | Credit and stress | NFCI (US), CISS (euro area, Germany) |
| Inflation, growth | Economy | CPI or HICP and industrial production, against a year earlier |
| Unemployment change | Economy | change over 12 months |
| Min-vol, momentum, quality, value, small caps vs market | Factor tilts | the fund's return less SPY's over the window |

The default set is market return and volatility, VIX, credit stress, curve
slope, inflation, growth and unemployment. The history runs over the months
where every input has data, so one late input (the factor funds start in
2011–2013) shortens it; the *Inputs* view names the input that limits it.

### What it shows

| View | Shows |
|---|---|
| Overview | the latest regime and how sure the model is; the index on a log scale with regime bands; the probability of each regime over time |
| Regimes | per regime: share of history, spells, typical length, the market's return, volatility, worst month and up months; the inputs' average in each; the names; what usually follows (transition table, expected length); every stress episode |
| Inputs | coverage per input and the one that limits the history; each input charted with the bands |
| Robustness | nine checks, each with a value and a verdict (✓ / ! / ✕) |

Regimes are **named automatically** from what sets them apart, for example
*Stress · contraction* or *Unsettled · high inflation*, and can be renamed.

| Robustness check | Asks |
|---|---|
| History | enough years to see several cycles? |
| Data per regime | does the rarest regime have enough months? |
| Confidence | are months clearly in one regime? |
| Persistence | do regimes last long enough to act on? |
| Separation | are the regimes different from each other? |
| Number of regimes | does an information criterion (BIC) prefer fewer? |
| Same answer on refitting | do other starting points give the same regimes? |
| Stable over time | does a model of the first half agree with the whole? |
| Real-time vs hindsight | did knowing only the past give the same regimes? |

![What each regime looks like, what comes next, and every stress episode](docs/screenshots/regimes_profile.png)

![Inputs over time, with the regime bands](docs/screenshots/regimes_inputs.png)

![Robustness checks](docs/screenshots/regimes_robustness.png)

### Hindsight and real-time

**Hindsight** fits one model on the whole history: the clearest picture of the
past. **Real-time** refits the model every year (adjustable) on the data known
then and classifies each month with the latest model: what a strategy could
actually have acted on. Macro data are used from the month they were published
in both. Anything that decides or forecasts should use the real-time reading.

### Regimes on the other tabs

Choose a saved detector under **Regime bands** in the sidebar:

- **Strategy Forge → Performance**: bands on the index and drawdown charts, and
  a **By regime** table (days, annualised return and volatility, Sharpe, worst
  fall, up days).
- **Compare**: bands on growth, drawdowns and relative charts, and a **By
  regime** view with one block per pick.

A detector classifies months; a chart shows days, and a month's regime covers
its days. Under each chart the colour key says how much of the period is
classified, and notes say where the chart runs before or after the detector's
history, and when a line moves little with the detector's market (monthly
correlation below 0.3), in which case its regimes may not describe it.

![The Bookshelf by regime on the Strategy Forge](docs/screenshots/forge_by_regime.png)

![The Bookshelf and SPY by regime on Compare](docs/screenshots/compare_by_regime.png)

---

## Building a strategy

A single strategy and a multi-asset portfolio are the same object: a
portfolio of sleeves. One sleeve is a plain strategy; **Add sleeve** or **By
class** turns it into a multi-asset book, for example equities on risk parity,
government bonds on target duration and hedged to the base currency, gold, and
a cash sleeve, each at a fixed budget.

![Strategy Forge](docs/screenshots/strategy_forge.png)

### Construction methods

#### Passive rules

- Equal Weight
- Cap Weight
- Price Weight
- Inverse Volatility

#### PM classics

- Minimum Variance
- Risk Parity / ERC
- Maximum Sharpe
- Maximum Diversification

#### Bond rules (synthetic government bonds)

| Rule | Weights |
|---|---|
| Equal Duration Risk | inversely to modified duration: each bond adds the same sensitivity to a parallel rate move |
| Target Duration | the two bonds either side of a target duration (years), blended to hit it |
| Carry Tilt | by positive carry: yield plus roll-down over a year if the curve stays put |

Duration and carry come from the same curve the bond is priced from, as known
the day before each rebalance.

#### Which methods a sleeve offers

Only those that fit every name it holds. Cap Weight needs a market cap for each
name (synthetic bonds have none); Price Weight only means something for single
stocks; the bond rules need every name to be a synthetic bond. Equal, Inverse
Volatility and the optimizers work for any mix, so a sleeve may span classes.
The optimizers take at most 150 names per sleeve: they solve one problem at
every rebalance, and the cost grows steeply with the names (max Sharpe: about
1 s per rebalance at 100 names, 3 s at 150, 6 s at 200). When a backtest would
take more than a minute, the Forge says how long before you run it.

Optimizers run **long-only or long/short**. Long/short exposes net exposure,
maximum gross exposure and a short borrow spread. Shorting is financed at the
loaded SOFR plus that spread, the same way the volatility overlay finances
leverage — so a zero spread is not free, it is SOFR. The rate reaches the
optimizer as well as the charge, so a return-seeking method will short less when
financing is dear. Note that a book with net and
gross exposure both at 100% cannot short at all: shorting requires gross above
net.

Covariance estimators: **sample**, **EWMA**, **Ledoit-Wolf**, **OAS**.

### Portfolio and sleeves

| Level | Holds | On screen |
|---|---|---|
| Portfolio | what the sleeves share | base currency, rebalance, start, end; ⚙ drift band, hedge cost, volatility target |
| Sleeve | a semi-portfolio | one line: name, budget, method, **Names** (filter and tick), ⚙ its own settings, delete |

The Forge opens with one sleeve, which is a plain strategy: the first six names
of a single-class set, or for a set spanning classes all its names up to 30 and
otherwise the first three of each class. **Add sleeve** adds
an empty one; **By class** splits a sleeve into one per asset class of its names.
Each sleeve is backtested on its own names and settings; the book holds the
sleeves at their budgets and puts them back on every rebalance, or whenever one
drifts further than the drift band. A name held by two sleeves carries both
weights.

| In a sleeve's ⚙ | Shown when |
|---|---|
| Lookback | inverse volatility |
| Weight cap | always: the optimizer's constraint and the simple rules' trim |
| Target duration | Target Duration |
| Own hedge ratio | it holds names in another currency |
| Net and gross exposure | the optimizer is long/short |
| Hedged (%) | it holds names in another currency |
| Optimizer settings | its method is an optimizer |

Only methods that apply to a sleeve's names are offered: no cap weight without a
market cap for every name (synthetic bonds have none), no price weight for funds
or bonds. Settings that differ from their default are named in one line under
the sleeves, so nothing changes out of sight.

**Add cash** adds a sleeve holding no names that earns the base currency's
overnight rate at its budget. Cash in a long-only book is held this way, not
as a sleeve's net exposure.

Names marked **beta** are synthetic: constant-maturity government bonds priced
from the yield curve (see [docs/BONDS.md](docs/BONDS.md)). They give long
history but are not funds you can buy.

Strategies saved by v0.4 drafts with class budgets open as one sleeve per class.

### Currency and hedging

Results, cash and funding are in the base currency (USD: SOFR, EUR: €STR).
Foreign holdings are converted at ECB reference rates. ETFs are US listings, in
USD; synthetic euro bonds are in EUR; indices carry their own currency (DAX and
Euro Stoxx EUR, FTSE GBP, Nikkei JPY, Hang Seng HKD).

| Where | What |
|---|---|
| Portfolio row | one hedge ratio per currency the book holds besides the base |
| A sleeve's ⚙ | *Own hedge ratio*, overriding the book's for that sleeve (bonds often fully hedged) |
| Sleeve line | the foreign currencies it holds, e.g. *4 names · EUR* |
| Holdings → Currency | per currency: held, hedged, open; which sleeve it sits in; open exposure over time |
 The hedge is a forward
rolled daily at the covered-interest-parity price, so a fully hedged holding
swaps the currency move for the overnight rate differential. See *Methodology
→ FX hedging*.

### How much is invested

Cash is a sleeve (*Add cash*), earning the base currency's overnight rate.
**Net exposure** exists only for long/short optimizers, where it is longs minus
shorts; gross is limited separately.

Exposure is reported as it actually is, including the volatility overlay: a book
running at 0.34x shows as 34% exposed, not 100%.

### Rebalancing and constraints

Rebalance daily, weekly, monthly or quarterly. Weights drift between rebalances.

Constraints available: a construction-level weight cap with automatic
redistribution, a per-method maximum weight, a minimum weight, and the
exposure limits above. Where the construction cap and the method maximum
disagree, the stricter of the two binds.

Not yet available: per-name short-side caps.

### Funding-aware volatility targeting

An optional overlay that scales the whole strategy return stream without
touching the construction weights:

- λ < 1 — the uninvested part earns the cash rate
- λ > 1 — the borrowed part pays SOFR plus your borrow spread

You set the target volatility, the volatility lookback, minimum and maximum
leverage, and the borrow spread. **Risk → Overlay** shows what it did: the
leverage over time, the volatility it saw, and the cash and borrowing rates.

![Overlay: a volatility brake on The Bookshelf](docs/screenshots/forge_overlay.png)

---

## Saving your work

On the Strategy Forge, **Load strategy** and **Save strategy** open the
portfolio row; **Save results** sits on the results bar beside *Run backtest*.
On the Regimes tab, **Load detector** and **Save detector** sit in the same
places. Save buttons are green.

Four different things can be kept, and the difference between them is the point.

### Strategy

Construction logic only: sleeves, methods, rebalance, constraints, covariance
estimator, currency and hedging, overlay settings. It carries **no names and no
dates**, so the same logic can be re-run on any asset set over any period.

### Portfolio

The same logic **plus the names you picked**. Reopening one restores the asset
set as well, switching the sidebar if needed. Saving with or without the names
is a toggle in *Save strategy*, and the button says which one you are about to
do. A portfolio naming an instrument that has since left the data loads the
rest and tells you which one it dropped.

### Saved results

One historical execution: the logic, the names, the dates, **the results**, and
which data produced them. A record rather than a definition: it is never
edited, and reopening it (from *Save results*) shows the numbers exactly as
they were. Saved results are what Compare compares. Two saved under the same
name are both kept and shown as "Name" and "Name (2)".

If the price data has been refreshed since results were saved, the app says so
and offers a choice with the cost of each stated:

- **Re-run** picks up corrections and any history added since, but the figures
  move, so anything you concluded from them may change.
- **Keep it** preserves the record and keeps it comparable with other results of
  the same vintage, but it may rest on data that has since been corrected and it
  stops at the older end date.

### Regime detector

The recipe: market, your name for it, economy, inputs, number of regimes,
method settings and any regime names you wrote. The regimes themselves are
recomputed from the data in hand, so they follow every data refresh. Saving
under an existing name replaces that detector, after a warning.

Everything is written under `saved_strategies/` as JSON and parquet, on your
machine only; the folder is gitignored.

### A ready-made test portfolio

```bash
uv run python scripts/seed_bookshelf.py
```

seeds **The Bookshelf**: a balanced global portfolio for a euro investor (44%
equity, 33% bonds, 10% real assets, 8% diversifiers, 5% cash) in ten sleeves
using nine construction methods, half the dollars hedged, a drift band and a
volatility brake; its saved results; and the detector *US equities · macro*.
Load it with *History from* 2015. From the cache, 2015–2026 in EUR: about 5% a
year at 7% volatility, worst fall about −14%.

---

## Diagnostics

Alongside the performance statistics, every backtest reports:

- **Exposure** — net, gross, long and short over time. Net and gross coincide for
  a long-only book and separate as soon as it shorts.
- **Holdings** (above the diagnostics) — the latest weights and stacked bars at
  each rebalance, for the book (sleeves just before each rebalance, so drift
  shows) or for one sleeve's names; **Currency** shows what the book holds in
  each currency, how much is hedged, what is left open, and which sleeve it
  sits in.
- **Asset classes** — weight by class over time.
- **Concentration** — weight in the top five positions, the Herfindahl index, and
  the effective number of equally weighted holdings (its reciprocal).
- **Turnover** — one-way, halved because every sale funds a purchase.
- **Drawdowns** — the deepest episodes with start, trough, recovery and depth.
- **What the optimizer did** — for the PM classics, what the solver reported at
  each rebalance: the return and volatility it expected from the weights it
  chose, its gross exposure, the maximum weight that bound, and whether it solved
  at all.

Those expected figures come from the estimates the optimizer worked with, not
from what was realized. They say what it was aiming at, not what it achieved.

![Holdings by sleeve](docs/screenshots/holdings.png)

![One sleeve's names](docs/screenshots/holdings_sleeve.png)

![Currency exposure](docs/screenshots/holdings_currency.png)

![Diagnostics](docs/screenshots/strategy_diagnostics.png)

---

## Comparison

A benchmark is a role, not a type. Saved results, a single stock and an index
ETF are all a named series of levels, so any of them can sit on either side of a
comparison.

Align over the **shared period**, which is like for like, or **since each start**,
which shows full track records but over different market environments.

Outputs: rebased growth, drawdowns, a performance table (CAGR, volatility,
Sharpe, maximum drawdown, hit rate), relative performance against a baseline you
choose, the correlation of daily returns, and performance **by regime** when a
detector is chosen in the sidebar (which also adds regime bands to the time
charts).

The built-in benchmarks:

| Group | Tickers |
| --- | --- |
| Broad market | SPY, QQQ, IWM, ACWI |
| Sectors | XLK, XLV, XLF, XLY, XLP, XLE, XLI, XLB, XLU, XLRE, XLC |
| Factor & style | MTUM, QUAL, USMV, VLUE, SIZE |
| Other assets | TLT, IEF, GLD, DBC |

These are downloaded on demand. In `cache` mode only those already cached are
available, and the app names the ones that need a refresh.

Comparison works on **saved results**, so press *Save results* after a
backtest to compare it.

![Compare](docs/screenshots/compare.png)

![Drawdowns with regime bands](docs/screenshots/compare_drawdowns.png)

---

## Monte Carlo simulation

Forward simulation that respects the construction method, simulating asset
returns, rebalancing, weight drift, volatility targeting and the funding overlay.

![Monte Carlo](docs/screenshots/monte_carlo.png)

### Engines, by construction method

**Passive rules** (Equal, Price, Inverse Volatility) — constituent block
bootstrap, or correlated GBM.

**Cap Weight** — constituent block bootstrap only. It samples historical
constituent-return rows together with the aligned historical market-cap rows at
simulated rebalance dates, which keeps the cap state tied to observed market
structure rather than a static latest-cap vector. GBM is disabled here because
the engine does not simulate shares outstanding, corporate actions or cap-rank
dynamics.

**PM classics, sleeves, other currencies** — strategy return bootstrap. These
resample the realized return stream of the historical backtest rather than
re-optimizing inside every simulated constituent path, which is not
implemented. A book of sleeves takes this route too, since the constituent
engines apply one weighting rule across every name.

### Funding

Two independent stochastic layers. The asset process is one of the engines above;
the funding process is fixed at the last observed SOFR, an OU-inspired
mean-reverting process estimated from SOFR, or a bootstrap that preserves
empirical rate shocks. Simulated funding paths can be inspected individually
against the mean.

---

## Methodology

### Portfolio return

$$
R_t^{port} = w_t^T r_t
$$

Names without a price on a given day are treated as **stale, not sold**: the
position is carried forward at unchanged value and keeps its place in the book,
while the day's return comes only from the names that actually priced.

### Volatility targeting

$$
\lambda_t = \frac{\sigma_{target}}{\hat{\sigma}_{t-1}}
$$

### Funding-aware overlay

$$
R_t^{VC} = \lambda_t R_t^{port} + \max(1-\lambda_t,0) \cdot r_t^{cash} - \max(\lambda_t-1,0) \cdot r_t^{borrow}
$$

### GBM

$$
x_t = \log(1 + r_t)
$$

$$
x_t^{sim} = (\mu - 0.5 \cdot diag(\Sigma)) + L z_t
$$

$$
r_t^{sim} = e^{x_t^{sim}} - 1
$$

### Bootstrap

Block sampling:

$$
r_{t_1}, \ldots, r_{t_1+L-1}, r_{t_2}, \ldots
$$

### Cap-weight bootstrap

At simulated rebalance dates:

$$
w_{i,t}^{cap} = \frac{MCAP_{i,t}}{\sum_j MCAP_{j,t}}
$$

If every sampled market cap is unavailable for a simulation row, that row falls
back to equal weight.

### Sleeves

Each sleeve $s$ is backtested alone, giving daily returns $r_{s,t}$. With
budgets $b_s$ (scaled to sum to one) and start-of-day shares $v_{s,t}$:

$$
r_t = \sum_s v_{s,t}\, r_{s,t}, \qquad
v_{s,t+1} = \frac{v_{s,t}(1 + r_{s,t})}{1 + r_t}
$$

and $v_{s,t} = b_s$ on rebalance dates, or on any day when
$\max_s |v_{s,t} - b_s|$ exceeds the drift band. A holding's weight in the book
is $\sum_s v_{s,t}\, w_{i,s,t}$, so a name in two sleeves adds up.

### FX hedging

A foreign asset with local return $r_\ell$, spot return $r_{fx}$ (base per
foreign), hedge ratio $h$, overnight rates $r_b$, $r_f$ and cost $c$:

$$r = (1+r_\ell)(1+r_{fx}) - 1 + h\,\big((r_b - r_f)\,\Delta t - r_{fx}\big) - h\,c\,\Delta t$$

At $h = 1$ the currency move cancels and the rate differential is earned or
paid; at $h = 0$ the full currency move comes through.

### Curve factors

Principal components of the covariance of yield changes $\Delta y_t$ (in bp).
Signs are fixed so that level is positive when yields rise, slope when the long
end rises against the short end, and curvature when the belly (2y to 10y) rises
against the wings. The paths shown are cumulative projections of the changes on
the loadings.

### Curve moves

For a short and a long tenor with changes $\Delta s$ and $\Delta l$:

$$
\Delta \text{level} = \tfrac{1}{2}(\Delta s + \Delta l) \qquad
\Delta \text{slope} = \Delta l - \Delta s
$$

Bull or bear is the sign of the level change, and steepener or flattener is the
sign of the slope change. Opposite signs at the two ends make a twist, and a
slope change inside the band (1 bp by default) makes a parallel shift. Windows
do not overlap.

### Regime detection

Each input becomes one value per month-end, as known then: market data at
once, macro values shifted by their publication lag (US one month; euro-area
and German growth and unemployment two). The values are standardised and
capped at four standard deviations,

$$
z_{t,j} = \operatorname{clip}\!\left(\frac{x_{t,j} - \bar x_j}{s_j},\ -4,\ 4\right)
$$

so one extreme month informs the model without taking it over (uncapped, the
2021 rebound in growth and jobs landed in the stress regime, the widest one,
though it pointed to recovery; a tighter cap makes the fit less repeatable),

and a Gaussian mixture with $K$ components (independent or correlated inputs)
gives each month a probability of each regime, $p_{t,k}$. Probabilities are
averaged over the last $m$ months (smoothing, past months only) and each month
takes its most likely regime.

Regimes are ordered from calmest to most stressed by a stress score, the
average of the inputs signed by their direction (volatility, VIX, MOVE,
credit stress and rising unemployment count up; returns, drawdown, growth and
the curve slope count down), weighted by each regime's probabilities. The
order is therefore the same in every refit. Expected length comes from the
monthly transition table: $1 / (1 - p_{kk})$.

The real-time reading refits on months $1..t$ every $n$ months, after a first
training span, and standardises new months with the means and deviations known
at the refit. The draft model ignores the order of months except through
smoothing; Markov switching, which learns how long regimes last, is next.

### Diagnostics

$$
\text{net} = \sum_i w_i \qquad \text{gross} = \sum_i |w_i| \qquad \text{HHI} = \sum_i w_i^2
$$

$$
\text{turnover}_t = \tfrac{1}{2} \sum_i |w_{i,t} - w_{i,t-1}|
$$

---

## Data and caching

| Source | What | Cache |
| --- | --- | --- |
| Yahoo Finance | Close and volume | `data/*.parquet` |
| Yahoo Finance | Market caps, sector metadata | `data/*.parquet` |
| FRED | SOFR, effective fed funds, and the Treasury curve | `data/*.parquet` |
| FRED, ECB, Eurostat, Bundesbank | Macro indicators | `data/macro_series.parquet` |
| FRED, ECB, Bundesbank | Inspectable curves, SOFR, €STR | `data/curves_series.parquet` |

### Price quality

Before any view or backtest, each price series is screened: too few prices or
too little coverage of the window and it is left out (thresholds in Settings).
One-day bad ticks are removed: a move of more than 20% that the next day undoes
by at least 80% (Yahoo serves a few, e.g. CPER in 2014–15, BTAL in 2015). A jump
that lasts, such as a split or an unadjusted spin-off, is left alone. Under
Settings → Data status, *Price eligibility details* lists, per name, valid
prices, coverage, bad ticks removed and whether it passed.

### Macro indicators

Every indicator is one row of `index_lib/config/macro_catalogue.csv`: id, name,
category, region, frequency, kind (level or rate), unit, and a source key whose
prefix names the provider (`fred:`, `ecb:`, `estat:`, `bbk:`). Adding an
indicator means adding a row. Then test the key against its source:

```bash
uv run python scripts/check_macro_catalogue.py          # all
uv run python scripts/check_macro_catalogue.py ecb      # one provider
```

It reports observations, first and last period, and flags keys that have stopped
updating. Euro area aggregates change: since Bulgaria joined in 2026, EA20
series have stopped and EA21 carries on.

Each refresh fetches an indicator's whole history; where it has a date the
cache has too, the new value wins, since macro data is revised. Older dates the
source no longer serves are kept (FRED now serves the ICE BofA credit spreads
for three years only). Observations are dated at the start of their
period. A series that fails to refresh keeps its cached values and is flagged
(an error in `refresh` mode, a warning in `auto` mode); it never stops the rest
of the app.

### Known approximations

**Market caps are approximate.** They are historical close × *current* shares
outstanding, which ignores issuance and buybacks. Cap-weighted backtests inherit
that.

**Credit spreads have three years of history.** FRED only keeps three years
of the ICE BofA option-adjusted spreads, and a refresh replaces the cached
history, so it does not build up.

**Regime publication lags are fixed per series**, not taken from release
calendars, and macro data are the latest vintage, not what was first
published. VIX and the factor funds are US measures, also when a detector is
built on a European market.

**ETF market caps are not market weights.** For ETFs the "market cap" is roughly
fund size, and Yahoo has no share count for VEA, BWX or EMB. Cap-weighting the
multi-asset set is therefore not a market portfolio.

**Fundamentals are not point-in-time.** Sector metadata is fetched but not yet
surfaced; no other fundamentals are used.

In `cache` mode nothing is fetched, and any missing market-cap values are treated
as unavailable, which can become zero in cap-weight calculations. The loaded
panel is trimmed to dates where at least one of the selected names actually
priced, so a stock set refreshed less recently reports its true range rather than
the range of the whole cache file.

---

## Project layout

### Engine

Framework-free, so it can be driven from a notebook or a script:

```text
index_lib/strategy.py      validated strategy / overlay / MC configuration
index_lib/runner.py        backtest and Monte Carlo runners
index_lib/datasets.py      data loading and the loaded panels
index_lib/library.py       saved strategies and portfolios
index_lib/runs.py          saved runs
index_lib/diagnostics.py   exposure, concentration, turnover, drawdowns
index_lib/allocation.py    weight by asset class
index_lib/core/sleeves.py  a book of sleeves held at their budgets
index_lib/macro.py         indicator views, key figures, catalogue status
index_lib/compare.py       comparables and comparison statistics
index_lib/regimes/         regime detection: inputs, detector spec and
                           storage, the model and its checks, overlay maths
```

Nothing here imports Streamlit, and a test enforces it.

### Core mechanics

```text
index_lib/core/backtest.py                      index construction loop
index_lib/core/weighting.py                     weighting rules and caps
index_lib/core/rebalancing.py                   rebalance calendars
index_lib/core/overlays.py                      volatility targeting
index_lib/portfolio/optimization.py             PM-classic optimizers
index_lib/portfolio/covariance.py               covariance estimators
index_lib/simulation/                           funding paths, strategy bootstrap
index_lib/vectorization_utilities/              vectorized MC engines
index_lib/core/rates.py                         curve factors and curve moves
index_lib/core/bonds.py                         constant-maturity bond returns from yields
index_lib/loaders/synthetic_bonds.py            synthetic bond prices for the price panel
index_lib/config/universes.py                   stock sets and benchmarks
index_lib/config/asset_classes.py               asset classes and ETF tags
index_lib/config/catalogue.py                   names and classes of every ETF and index
index_lib/config/macro_catalogue.csv            the macro indicator catalogue
index_lib/loaders/macro_cache.py                FRED and SDMX fetchers, series cache
index_lib/config/curves.py                      inspectable curves and funding rates
index_lib/loaders/curve_cache.py                curves built from the series cache
```

### Interface

`app.py` is the entry point. The UI layer only renders:

```text
index_lib/ui/cache.py       Streamlit caching in front of the runner
index_lib/ui/session.py     session state and how it maps onto the controls
index_lib/ui/settings.py    sidebar settings and data status
index_lib/ui/inspection.py  Data Inspection: view pills and shared window
index_lib/ui/rates.py       Data Inspection: Rates
index_lib/ui/universe.py    Data Inspection: Universe
index_lib/ui/macro.py       Data Inspection: Macro
index_lib/ui/forge.py       Strategy Forge tab
index_lib/ui/comparison.py  Compare tab
index_lib/ui/regimes.py     Regimes tab
index_lib/ui/regime_overlay.py  sidebar detector, regime bands, by-regime tables
index_lib/ui/figures.py     Plotly figure builders
index_lib/ui/tables.py      summary tables
index_lib/ui/theme.py       page chrome, stylesheet, Plotly template
```

---

## Tests

275 tests, none of which need network access — they run against the local
cache, and the macro loader is tested against a stub.

```bash
uv run pytest
```

They cover the storage layers, the diagnostics and comparison maths, and the app
itself end to end through Streamlit's `AppTest`: saving and reopening strategies,
portfolios and saved results, switching asset sets, the comparison tab, and
building, saving and applying regime detectors. Sleeves are checked against the
engine: shares near budget, methods inside each sleeve, overlapping names
adding up, and drafts with class budgets loading as sleeves. The regime model
is checked on a made-up market with known stress spells, and on the cache
(October 2008 is stress for the S&P 500 and the DAX).

Screenshots are generated from the running app, so they cannot drift from it:

```bash
uv run python -m playwright install chromium   # once
uv run python scripts/screenshots.py
```

It starts the app on its own port, seeds a couple of saved strategies and runs so
the library and comparison views have something to show, captures each view, and
removes the demo work afterwards.

Before a release:

```bash
uv run ruff check index_lib app.py tests
uv run ruff format --check index_lib app.py tests
uv run pytest
uv run streamlit run app.py
```

---

## 📜 Version log

### 2026-12-20 — v0.4 released

Multi-asset research platform: asset classes and sleeves, synthetic government
bonds back to 1990, FX and hedging, the macro layer, regime detection and
performance by regime. Release fixes: a macro refresh now keeps older history
the source no longer serves (FRED's credit spreads), indices carry their own
currency (DAX and Euro Stoxx in EUR, FTSE in GBP, Nikkei in JPY, Hang Seng in
HKD, now an ECB currency), the price screen removes one-day bad ticks and
reports them, the S&P 500 list loads without lxml, BNDX counts as international
government bonds in the exposure groups. Nothing hangs on a large set: optimizers
take at most 150 names with a time estimate before long runs, a multi-class set
opens with a few names per class, market caps are fetched in parallel and funds
without them are not asked again for 30 days, and the price screen, universe
overview and regime bands are cached or drawn at once (a rerun on the 500-name
default set went from 11 s to 1.5 s). Prices refreshed from 1990 for every set and
the S&P 500.

### 2026-12-19 — v0.4 (development)

**Regime detection**: a Regimes tab to build, inspect and save detectors (named
market, macro, VIX, MOVE, factor tilts; 2–4 regimes; hindsight and real-time
readings; nine robustness checks; automatic, renamable regime names), regime
bands on the Forge and Compare charts, performance by regime, and notes where a
detector does not cover a chart. Every ETF and index named, an *Alternatives*
class. Interface rework of every tab (run on demand, saved results, Compare
leaders), save buttons in one colour, a seeded test portfolio.

### 2026-10-17 — v0.4 (development)

Data Inspection tab with Rates & Funding (3D curve surface and heatmap, PCA and
model-free curve factors, steepener/flattener classification), Universe (asset
class overview, relative performance, correlation) and Macro Indicators (34
series from FRED, the ECB, Eurostat and the Bundesbank, catalogue as CSV with a
key checker). Asset classes, a multi-asset ETF set, synthetic government bonds
(beta), FX hedging, portfolios of sleeves with a cash sleeve and bond rules in
the Strategy Forge.

### 2026-09-19 — v0.3

Streamlit interface replacing Dash; selectable stock sets; saved strategies,
portfolios and runs; strategy diagnostics and optimizer reporting; comparison
against runs, stocks and benchmarks.

Also fixed: a one-day gap in a stock's prices was liquidating that holding and
sharing its weight among the others until the next rebalance.

### 2026-05-26

PM classics and method-aware Monte Carlo

### 2026-05-17

Release cleanup: core / app / data separation

### 2026-05-16

Caching modes and cap-weighted balancing

### 2026-03-28

Funding-aware overlay and Monte Carlo funding

### 2026-03-18

Rates inspector

### 2026-03-01

Vectorized Monte Carlo

### 2026-02-20

Equal-weight correction

---

## 📌 Status

A research prototype. Backtests assume no trading costs, no slippage, no taxes
and no market impact; short-borrow cost is modelled only where noted.

v0.3 set out to make the object model solid — what a strategy *is*, how it is
stored, how one execution is compared with another — before adding more on top.
v0.4 makes it multi-asset: eight asset classes, synthetic government bonds with
history back to 1990, FX and hedging, portfolios of sleeves with bond rules and
a cash sleeve, the macro layer, and regime detection built on it. Next:
Monte Carlo that moves between regimes, and more regime models (Markov
switching first), with a home of their own on each tab instead of the sidebar.
After that: fundamentals, factor strategies, trend following and
attribution.
