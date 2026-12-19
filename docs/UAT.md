# Strategy Forge v0.4 — User Acceptance Tests

| | |
| --- | --- |
| Build | after `f06cdf7` (Major UI overhaul: run-on-demand Forge, saved results, new Compare) plus the regime detector draft (section N), branch `strategy-forge-v.04` |
| Start | `uv run streamlit run app.py`, browser at full width, then once at ~1280 px (laptop) |
| Data | Start in **Cache only**. Section A needs network. |
| Saved work | Prefix everything you save with `UAT` so it is easy to delete afterwards |
| Test portfolio | *The Bookshelf* (balanced multi-asset in EUR, ten sleeves, nine methods) with its saved results and the detector *US equities · macro*; recreate with `uv run python scripts/seed_bookshelf.py`. Load it with Settings → History from *2015*. |
| Result | Tick `[x]`, or write what happened next to the line |

Each line: **what to do** → what should happen.

---

## A. Data and settings (sidebar)

- [ ] **A1** Open the app → sidebar shows *Working set*: the *Asset set* picker on *Research | Stocks + ETFs (full)*, a line `N names · start → end`, and a closed *Settings* section.
- [ ] **A2** Open *Settings* → Data mode, History from, Reload data, *Price quality — all tabs* (switch, minimum prices, minimum coverage), Data status table (Prices, SOFR, Curves, Macro, FX), each with a date and ✓; no clipped column.
- [ ] **A3** Hover every ⓘ / ? in the sidebar → each has a readable explanation.
- [ ] **A4** Switch Data mode to *Refresh, fall back to cache*, press Reload → app reloads, dates in Data status move to today or the last business day; nothing breaks.
- [ ] **A5** Same in *Refresh, fail on errors* → reloads; no error if all sources answer.
- [ ] **A6** Disconnect from the network, *Refresh, fall back to cache*, Reload → app still loads from cache; Curves / Macro show ⚠ with a count; a warning appears on Rates or Macro, not a crash.
- [ ] **A7** Same offline, *Refresh, fail on errors* → a clear error for prices or rates that says a cache exists; macro and curve failures are listed, not fatal. Reconnect afterwards.
- [ ] **A8** Open *Adding indicators* → shows the CSV path and the check command.
- [ ] **A9** Every entry in the *Asset set* list reads as a name, none as a code (e.g. *S&P 500 — Current constituents*, not `sp500_full`).
- [ ] **A10** Switch the asset set (Curated | Balanced → Pharma & Healthcare → Multi-asset (ETFs) → Mega-cap Core) → range line updates each time, no error, no names from the previous set left in the Forge or Compare.
- [ ] **A11** *Price quality* line under the range shows `eligible / total · excluded`; switch the screen off → more names; raise *Minimum history coverage* → fewer.
- [ ] **A12** A set with no usable local prices (in Cache only, e.g. *Stocks | REITs, telecom & media* before its first refresh, or *S&P 500*) → one clear message saying why; switching back to another set works.

## B. Navigation

- [ ] **B1** Main tabs Data Inspection / Regimes / Strategy Forge / Compare look different from the view bar below them (tabs larger, views underlined in the screen's accent).
- [ ] **B2** Click the selected view again (e.g. *Rates*) → it stays selected; no empty page.
- [ ] **B3** Switch tabs back and forth → settings and picks you made on each tab are still there.
- [ ] **B4** Header shows `v0.4` and "UI/UX co-authored with Claude (Anthropic)."

## C. Data Inspection — Rates

- [ ] **C1** View *Rates*, Curve = USD Treasury, *Snapshot* → two curves (today and a year ago), change bars, strip with SOFR, 2Y, 10Y, 30Y, 2s10s and bp changes.
- [ ] **C2** Change *Snapshot date* and *Compare with* → curves, bars and strip all move together; dates outside the data cannot be picked.
- [ ] **C3** Curve = EUR AAA government → strip shows €STR; tenors 3M–30Y; numbers plausible (2–4%).
- [ ] **C4** Curve = German Bunds → €STR; tenors 1Y–30Y; no 3M in the charts.
- [ ] **C5** *Over time* → 3D surface rotates and zooms; maturities spread out; the picked tenors are lines on the surface and the white line is the Snapshot date's curve; the chart has room inside its frame.
- [ ] **C6** *Over time* → Show as *Heatmap* → Colour shows *Yield*, then *Change* → gold/blue around grey; ordinary months clearly coloured; colour bar says ±N clip; hovering the May 2023 1M cell shows its true value (~+230 bp).
- [ ] **C7** *Over time* → add and remove tenors → the surface lines and the slices chart change together; pick a spread → band between its legs and a strip below, blue while inverted (USD 2s10s: mid-2022 to late 2024); dashed overnight rate (SOFR / €STR).
- [ ] **C8** *Factors* → Principal components, Daily / Weekly / Monthly → loadings, variance explained (Level ≫ Slope > Curvature), cumulative factor moves.
- [ ] **C9** *Factors* → add 1M back into the tenors (USD) → Slope loading becomes dominated by 1M (expected; the reason it is excluded by default).
- [ ] **C10** *Factors* → Spreads → Level chart and Slope/Curvature chart.
- [ ] **C11** *Moves* → pair 2Y/10Y, window Weekly → sentence with the latest move and its kind; scatter, counts table, timeline. Shares add to 100%.
- [ ] **C12** *Moves* → raise *Parallel band* to 10 bp → more *Parallel* moves in the table.
- [ ] **C13** *Moves* on Bunds → pair list has no 3M/10Y.
- [ ] **C14** *Window* 1Y / 3Y / 5Y / 10Y / Max (top right) → Over time, Factors and Moves cut accordingly; Snapshot dates unaffected.
- [ ] **C15** Every ⓘ / ? on Rates explains its control (Curve, Show as, Method, Horizon, Tenors, Pair, Band, the moves legend); extra parameters sit behind the ⚙ next to *Window*.

## D. Data Inspection — Summary & Data

- [ ] **D1** View *Summary & Data* → four cards (Instruments, Asset classes, History, Latest prices) of equal width, directly under the view bar with no empty gap.
- [ ] **D2** *Overview* → table grouped by asset class; on Multi-asset (ETFs) all 7 classes appear, with descriptions for the ETFs.
- [ ] **D3** *Performance* → up to 8 names; a 9th cannot be added; growth of 100 and drawdowns.
- [ ] **D4** *Correlation* → heatmap ordered by class; on Multi-asset the bond block and the equity block are visible.
- [ ] **D5** *Single name* → ticker with description, asset class, statistics, price, returns histogram, drawdown.
- [ ] **D6** Window presets apply to all four views.
- [ ] **D7** On a single-class set (Pharma & Healthcare) the names in Performance have no "· Equities" suffix.

## E. Data Inspection — Macro

- [ ] **E1** Region and Category filters shrink the table and the Indicator list together.
- [ ] **E2** Tick one row → that indicator opens below; then pick another in the dropdown → the dropdown wins and does not jump back.
- [ ] **E2a** Tick two rows → *Comparing 2 indicators* panel with *One scale · Own scales · Two axes · Scatter*; inspector shows the row ticked last.
- [ ] **E2b** One scale with a rate and a level ticked → only *Standardised* offered; with two levels → *Change on a year earlier* offered too. Hover shows the actual value and unit.
- [ ] **E2c** Own scales → one panel per indicator, own units, hover shows the date across panels.
- [ ] **E2d** Two axes → left and right axes coloured like their lines; ⓘ warns not to read crossings.
- [ ] **E2e** Scatter → points coloured oldest to latest, latest ringed, correlation and month count in the title.
- [ ] **E2f** Tick five rows → warning, first four compared. Tick three → *Two axes* and *Scatter* disappear.
- [ ] **E2g** *Clear* unticks every row and hides the panel.
- [ ] **E3** Level / Change on previous period / Change on a year earlier / Index = 100 → main chart and the complementary chart below change; monthly changes show as bars, daily as lines.
- [ ] **E4** A rate (US unemployment) → no *Index* option; changes in **pp**. A level (US CPI) → changes in **%**.
- [ ] **E5** Key figures: latest, period, both changes, 10y low/high, place in range — plausible for 3 indicators of your choice.
- [ ] **E6** *Source* expander → provider, series key, frequency, fetched time.
- [ ] **E7** *Data* expander → Download CSV opens in Excel with level, change_period, change_year from the window start.
- [ ] **E8** Window presets change the charts; Max on US GDP reaches back to 1990.
- [ ] **E9** Spot-check 3 values against the source website (e.g. FRED UNRATE, ECB HICP via Eurostat, Bund 10Y).

## F. Strategy Forge — the book

- [ ] **F1** Open the tab → one row for the book (*Load strategy*, *Save strategy*, *Rebalance*, the period, ⚙), one sleeve line (*Method*, *N names*, ⚙, +), the results bar (*Performance · Holdings · Risk · Simulation*, *Save results*, *Run backtest*) and a "No backtest yet" panel. Nothing is computed yet.
- [ ] **F2** Method list shows names first, codes after (e.g. "Minimum Variance · CM.1.0").
- [ ] **F3** *N names* → list with asset-class filter, search, *All* / *None* and a Hold column; tick and untick names → the button's count follows every change, also after the list is closed.
- [ ] **F4** *None* → "Nothing to invest in yet" panel, results bar gone, no crash; tick one name → bar and *Run backtest* return.
- [ ] **F5** Equal weight → sleeve ⚙ has no lookback; Inverse volatility → Lookback; an optimizer → optimizer settings (form, covariance lookback, estimator, min/max weight, and for Max Sharpe the risk-free rate, for Long/short net, gross and short spread), each with a ⓘ.
- [ ] **F6** Weight cap 20% on 6 names, Equal → still equal (16.7%); cap 10% on Minimum variance → no name above 10%.
- [ ] **F7** Period popover → Start / End change the backtest window; End before Start is handled (no crash); dates outside the data cannot be picked.
- [ ] **F8** Book ⚙ → Base currency (with an orange note when not USD), Volatility target, Hedge cost, Drift band; each with a ⓘ.
- [ ] **F9** Every ⓘ on the book row and sleeve lines explains its control.

## G. Strategy Forge — sleeves and currency

- [ ] **G1** One sleeve → no name, budget or delete on the line.
- [ ] **G2** + → *Add sleeve* → two lines with names and budgets 50/50; the new one says *0 names* and the note under the sleeves says so.
- [ ] **G3** Open the new sleeve's names, search "JNJ", tick → note clears.
- [ ] **G4** Delete a sleeve → back to one line; budgets of the rest unchanged in ratio.
- [ ] **G5** Multi-asset, long history → + → *One sleeve per asset class* → one sleeve per class, equal budgets.
- [ ] **G6** Government bonds sleeve: method list has no Cap Weight or Price Weight but offers the three bond rules; its ⓘ says why; the names button shows *beta*.
- [ ] **G6a** Bonds sleeve → Target Duration, ⚙ target 7 → run → Holdings → the sleeve holds the two bonds either side of 7 years.
- [ ] **G6b** A sleeve with SPY and UST10Y → no bond rules, no Cap Weight; Equal and Risk Parity offered.
- [ ] **G7** + → *Add cash* at 20% → run → Risk → Avg net exposure ≈ 80%.
- [ ] **G8** Budgets totalling 90% → orange note "scaled to 100%".
- [ ] **G9** Put SPY in two sleeves → run → Holdings → Book shows SPY's weight as the sum.
- [ ] **G10** Book ⚙ → drift band 5% → orange note under the book row.
- [ ] **G11** Book with DE10Y → the bond sleeve's names button says *EUR*; run → Holdings → *Currency* → USD and EUR held, hedged, open; at 100% hedged the chart is replaced by "fully hedged".
- [ ] **G12** Bond sleeve ⚙ → *Own hedge ratio* 100% with the book at 0% → only that sleeve's EUR is hedged.
- [ ] **G13** Book ⚙ → Base EUR → US sleeves show Hedged in their ⚙; cash earns €STR. Hedge cost 50 bp → result slightly lower than at 0 bp.
- [ ] **G14** Data Inspection → *FX* → spot chart, hedge-carry chart, and for EUR a Bund shown local / unhedged / hedged.

## H. Strategy Forge — running and results

- [ ] **H1** *Run backtest* → button shows *Backtesting*, the results area is covered by the loader (not the book above); then results appear and the button reads *Up to date*.
- [ ] **H2** Change any setting (method, names, budget, rebalance) → no recalculation; results dim, button asks to be pressed again (*Run backtest*); press it → results update.
- [ ] **H3** Change a setting and change it back → button returns to *Up to date* without running.
- [ ] **H4** Switch views (Performance / Holdings / Risk / Simulation) and Holdings pills → no loader over the whole page, no jump of the bar; only the area below changes.
- [ ] **H5** Performance → five cards (Total return, CAGR, Ann. vol, Sharpe, Max drawdown), index level and drawdown charts; ⓘ on Total return explains the assumptions (no costs, prior data only).
- [ ] **H6** Optimizer method → *What the optimizer did · n of m rebalances solved*, closed; opening it shows the table.
- [ ] **H7** Holdings → *Book* and one pill per sleeve that holds names (a cash sleeve has no pill); pick a sleeve → its names.
- [ ] **H8** Risk → cards (net exposure, effective names, top-5 share, turnover; gross and short when shorting) and *Exposure · Asset classes · Concentration · Turnover · Drawdowns*; with the volatility target on, also *Overlay*.
- [ ] **H9** Simulation → Horizon, *Run*, ⚙ (Simulations, Method, Funding, Tail) → fan chart, median and two percentiles, a readable funding caption.
- [ ] **H10** Change a setting after a simulation and run the backtest again → the old simulation is gone; Simulation asks to be run again.

## I. Strategy Forge — saving

- [ ] **I1** *Save strategy* → name, optional description, toggle *Also save the N selected names* → toast; *Load strategy* lists it.
- [ ] **I2** Change settings → *Load strategy* → pick it → *Load* → settings restored, names unchanged (toggle was off); the button now reads *Strategy: name*.
- [ ] **I3** Save with names on Multi-asset (ETFs) → switch to Pharma & Healthcare → load it → asset set switches back, names restored.
- [ ] **I4** Save with sleeves, budgets and 80% invested → change them → load → all restored.
- [ ] **I5** Open a strategy saved **before** this build (from `saved_strategies/`) → loads; nothing errors.
- [ ] **I6** Save strategy with an empty name → warning that stays (not a toast).
- [ ] **I7** Before any backtest, *Save results* → says to run the backtest first.
- [ ] **I8** After a run, *Save results* with the name empty → saved as `<method> · <start> to <end>`; with a name → under that name; toast "Results saved as …".
- [ ] **I9** Save results twice under the same name → both kept; the *Saved results* list shows the second with "(2)".
- [ ] **I10** *Saved results* → *Open* → banner "Showing saved results …" with *Back to live*; Simulation says go back to live; *Back to live* returns.
- [ ] **I11** Open saved results, then switch the asset set → back to live results on the new set, no misleading warning.
- [ ] **I12** Open results saved before a data refresh (do A4 after saving) → warning with *Keep* / *Re-run on current data* explanations.
- [ ] **I13** *Delete* saved results → gone from the list and from Compare; with two of the same name, the one picked is the one deleted.

## J. Compare

- [ ] **J1** With no saved results → *Saved results* greyed out with "No saved results yet"; with nothing picked → panel explaining what to pick.
- [ ] **J2** Open Compare after saving results → only the newest is preselected.
- [ ] **J3** Add a stock and SPY → *Overview*: leader cards (highest return, best Sharpe, lowest volatility, smallest drawdown) naming the leader, growth of 100, numbers table with a ⓘ per column.
- [ ] **J4** A long saved-result name in a leader card → cut with "…", card does not spill out.
- [ ] **J5** One pick only → five cards of its own numbers instead of leaders.
- [ ] **J6** *Drawdowns*, *Relative* (pick the baseline; remove the baseline's series → falls back to another), *Correlation* (fewer than two series → explanatory note).
- [ ] **J7** Two saved results of the same name → both selectable, shown as "Name" and "Name (2)" in the picker, charts and table.
- [ ] **J8** In Cache only, pick a benchmark never downloaded → warning naming it, the rest still drawn.
- [ ] **J9** ⚙ → *Since each start* → orange note; charts change; series with no shared period give the explanatory warning.
- [ ] **J10** Switch the asset set with stocks picked → stocks not in the new set drop out; saved results stay.

## L. Bonds and long history

- [ ] **L1** Asset set *Government bonds (synthetic)* → twelve bonds, all under Government bonds; Summary & Data → Overview shows descriptions with "synthetic constant maturity".
- [ ] **L2** Settings → History from *1990* → Reload in a refreshing mode once → *Multi-asset, long history* shows SPY from 1993, EFA 2001, UST from 1990, DE10Y 1997.
- [ ] **L3** Forge on the long set → the period opens on the first day every name has a price; move it earlier → orange note naming the late names.
- [ ] **L4** Two sleeves, 60% SPY + 40% UST10Y, from 2005 → 2008 calendar year about −14%, 2022 about −17% (Risk → Drawdowns, or Compare).
- [ ] **L5** Compare UST10Y against IEF (benchmark) since 2022 → close tracking; small gap.
- [ ] **L6** 80% invested on a pre-2018 window → runs; cash earns fed funds (no flat 2018 SOFR back-fill).
- [ ] **L7** Change History from → Forge period and Snapshot dates reset without errors.

## M. Loading and stability

- [ ] **M1** Switch Data Inspection views → loader covers only the area below the view bar, appears only if loading takes longer than a moment, no white flash of the whole page.
- [ ] **M2** Changing a setting on the Forge book shows no loader at all; only *Run backtest* and the simulation's *Run* do.
- [ ] **M3** Rerunning an unchanged backtest (change and change back, or reload the tab) returns at once (cached).
- [ ] **M4** A Minimum variance run on the full 185-name set completes (expect a few minutes) and the page stays responsive to view switches afterwards.
- [ ] **M5** Click quickly through several views and settings in a row → no error, the last click wins.

## N. Regimes

- [ ] **N1** Open *Regimes* → brass accent; laid out like the Forge: first row *Load detector*, *Save detector* (green), Market index *S&P 500 index · ^GSPC*, Market name *US equities*, Macro data *US*; second row Regimes *2 / 3 / 4*, a button *8 inputs · Market return, …* that opens a checklist grouped by kind, *Method*. The *Hindsight / Real-time* switch sits on the right of the view bar.
- [ ] **N2** *Overview* → cards: latest regime with its month, confidence, history (about 1991 – 2026), checks passed; S&P 500 on a log scale with three coloured bands (2008–09 and 2020 in the stress colour); colour key; probability strip below.
- [ ] **N3** Switch *Hindsight* → *Real-time* on the bar → bands start about eight years later and differ in places; no error.
- [ ] **N4** *Regimes* → table per regime (share, months, spells, typical spell, market return and vol, worst month, up months), input averages, three name boxes showing the automatic names greyed, transition table with expected length, list of stress episodes.
- [ ] **N5** Type a name in a name box, switch to *Inputs* and back → the name is still there and used in the table and key.
- [ ] **N6** *Inputs* → coverage table (source, from, to, months) and a line naming the input that limits the history; one chart per input with bands; a short description under each.
- [ ] **N7** Inputs → tick *Min-vol vs market* → history now starts about 2012 and the coverage line names it; remove it → back to about 1991.
- [ ] **N8** Untick every input → button reads *No inputs*, "No inputs" panel, no error; *Default inputs* brings the eight back.
- [ ] **N8b** Load a saved detector → open the inputs button → its inputs show **ticked**; switch views (Regimes, Inputs) → the inputs stay (regression: they used to show unticked and the next click cleared them).
- [ ] **N9** Market *DAX 40 index (Germany)* → Macro data switches to *Germany*, Market name to *German equities* (unless you typed your own); bands now include 2001–03 and 2011.
- [ ] **N10** Regimes *2*, then *4* → names, colours and tables follow; with 4, *Robustness* flags the rare regime.
- [ ] **N11** ⚙ → change smoothing, window, *Correlated inputs*, start year → results change; hover each setting → explanation.
- [ ] **N12** *Robustness* → nine lines with ✓ / ! / ✕, a value and a plain sentence each; BIC table for 2–4 regimes.
- [ ] **N13** *Save detector* → name it `UAT US` → toast; the button reads *Saved* (no longer green) and *Load detector* reads *Detector: UAT US*; change a setting → *Save changes* (green again). Saving under an existing name shows an orange "replaces it" note first.
- [ ] **N14** Sidebar → under the *Regime bands* heading, *Detector* lists `UAT US`; choose it → *Reading* switch appears below it.
- [ ] **N15** Forge → run a backtest → index and drawdown charts show bands; colour key with the share of the period classified; note "No regimes after …" for the last weeks; *By regime* table below.
- [ ] **N16** Forge on a set that does not follow the S&P 500 (e.g. Pharma) → note that it moves little with US equities.
- [ ] **N17** Compare → Overview, Drawdowns, Relative show bands; *By regime* view shows one block per pick and regime; with *Regime bands: None* it explains where to choose a detector.
- [ ] **N18** Sidebar *Reading* → *Real-time* → Forge and Compare bands change.
- [ ] **N19** Regimes → *Load detector* → *New detector* → defaults; *Load detector* → pick `UAT US` → *Load* → all settings and names come back; *Delete* → settings stay as an unsaved detector, sidebar *Detector* back to *Off*.
- [ ] **N20** *Save strategy* and *Save results* on the Forge and *Save detector* here share the same green; the button inside each that saves is green too.

## K. Overall

- [ ] **K1** At ~1280 px width nothing overlaps or clips (sidebar table, view bars, book row, results bar, Compare picks row).
- [ ] **K2** Browser refresh (F5) → app comes back on Data Inspection with defaults; saved strategies and saved results still listed.
- [ ] **K3** No page in sections C–J shows long paragraphs; explanations are behind ⓘ.
- [ ] **K4** Time yourself on the five tasks in `docs/USER_JOURNEY.md` §3 (B1–B5) → close to the measured times in §12, or faster.
- [ ] **K5** Look: no rounded corners anywhere (buttons, inputs, tables, expanders, pills); warm black background; gold title and version badge with a cut corner.
- [ ] **K6** Accents: Data Inspection gold, Strategy Forge ember, Compare copper-rose (section headers, tags, selected views, corner brackets on charts).

After testing: delete `UAT*` items from *Load strategy* and *Saved results*.
