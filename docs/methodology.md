# Academic methodology

## Research question

Do seasonal statistical and boosted-tree models improve short-horizon observed retail sales forecasting over a seasonal-naive benchmark? Can forecast-driven weekly replenishment policies balance stock shortages against holding and ordering costs?

## Data and provenance

Source: Chen, D. (2015), *Online Retail*, UCI Machine Learning Repository, DOI 10.24432/C5BW33, CC BY 4.0. https://archive.ics.uci.edu/dataset/352/online+retail . Original ZIP SHA-256: `f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b`. The original contains 541,909 invoice lines between 2010-12-01 and 2011-12-09. We restrict to UK positive quantity/price purchases of normal product codes, exclude cancellations and non-merchandise, and end on Sunday 2011-12-04 for complete seven-day windows. Exact duplicate invoice lines are **not** indiscriminately dropped: without a unique line ID, identical lines may be legitimate purchases.

Rank products by number of invoice lines in training data only. Require first-day sale and at least 120 active training days. Select six SKUs. Sum quantity on every calendar day and calculate sales-quantity-weighted unit price. Dates with no recorded purchases have zero observed sales and their last price is forward-filled from prior events only. The earliest observed sale on every selected SKU is the first panel date. No customer IDs/invoice IDs are stored in the published derived panel. CC BY attribution applies to the derived data in `data/processed/` and data-derived outputs.

## Experimental protocol

- Train: 2010-12-01 through 2011-09-11 (285 days × 6).
- Validation: 2011-09-12 through 2011-10-23 (42 days × 6).
- Test: 2011-10-24 through 2011-12-04 (42 days × 6).
- At each of 12 weekly Monday origins, refit on all dates strictly prior to the origin. An observation from a prior test week becomes available to the next weekly origin, as in live forecasting. Generate nine daily forecasts: seven scoring days and two extra lead-time protection days. Do not score horizons 8/9 or use overlapping future actuals.
- Baseline: repeat previous seven observed daily quantities recursively.
- Statistical model: per-SKU SARIMA(1,0,1)(1,0,0,7) with intercept, fit by maximum likelihood. Weekly period 7 captures weekday effects; no future exogenous data needed. Clip negative forecasts at zero.
- XGBoost: global regressor on all six SKUs, fixed hyperparameters (240 trees, depth 4, learning rate .035, subsample .85, column sample .9, L2 8, seed 42). Features: calendar weekday/month/day-of-year sin/cos/weekend, lags 1/7/14/28, past-only rolling means 7/14/28, last price and mean historical price over seven days, SKU one-hot indicators. One-step training features exclude target date sales/price; recursively extend input with model predictions and carry forward only last observed price. Actual future prices are never needed; price elasticity is not inferred.
- Report WAPE = sum |actual-prediction| / sum |actual|, MAE, RMSE and signed relative bias. The aggregate WAPE sums all SKU-day errors in the numerator and sales in the denominator. This is not normalized MAPE; zeros are retained without individual zero division. The seasonal naive is a substantive reference, not a random split.
- Fixed model settings; no test-specific hyperparameter tuning. The study is exploratory/retrospective: the SKU-specific policy extension was developed after the initial pooled pilot, so a prospective independent holdout is recommended before production conclusions.

## Inventory simulation

Observed sales are treated as realized demand proxy. Actual lost demand, stock availability, supplier performance, warehouse costs and stock levels are unavailable. Assume deterministic 2-day supplier lead time L, 7-day periodic review R, lost sales (no backorders), holding cost £0.04/unit/day, shortage penalty £3/unit and fixed order cost £8. No capacity or minimum order quantities. Costs are illustrative—not actual financial results.

At Monday review, order-up-to target S = ceil(sum of next R+L daily forecasts + z*sigma), where sigma is empirical standard deviation of rolling nine-day historical seasonal-naive errors using dates prior to the relevant evaluation period. z is a safety-buffer multiplier, not a guaranteed normal-theory service level. Inventory position = on hand + outstanding orders. Order Q = max(0, S - inventory position).

The daily sequence is receive scheduled arrivals, review and order if scheduled, fulfill demand up to on-hand quantity, record lost demand and charge holding on ending stock. Immediate orders arrive before demand if lead time is zero. Unfulfilled demand is lost. All strategies begin each validation or test period with identical SKU-level initial stock (ceil(mean last 28 historical days × protection length + 1.645 × sigma)), no initial open orders. Initial state is hypothetical, not observed. Boundary effects: inventory is carried within the simulation but not across separate evaluation periods; no terminal salvage cost, acquisition cost, or procurement capital cost included.

Total horizon cost = 0.04 × sum daily ending stock + 3 × lost units + 8 × count of nonzero purchase orders. Unit fill rate = fulfilled / observed proxy demand. Stockout SKU-days = number of SKU-date pairs with any lost units.

### Policy comparisons

1. Fixed baseline: seasonal naive, z=1.645 for all products.
2. Pooled optimization: simulate three methods and 11 z choices on validation, choose lowest cost subject to aggregate unit fill ≥ 95%. If no feasible candidate, maximize fill then minimize cost.
3. SKU-specific optimization: candidate outcomes per product are additive. Solve a multiple-choice binary mixed-integer linear program (SciPy HiGHS) over 198 options (6 × 3 × 11) with one option per SKU. Minimize sum of chosen candidate costs, subject to total fulfilled units ≥ ceil(0.95 × validation observed demand). If infeasible, choose each SKU's maximum-fill/min-cost option. Verify solver feasibility. Replay selected options on test without adjusting them to test outcomes.

The service floor is a validation constraint, not a guaranteed future fill rate. SKU-specific choices may overfit to validation and may differ from the best point forecast. No realized financial savings are claimed. The interactive dashboard offers sensitivity analysis; changing assumptions and observing test results is exploratory, not a new untouched assessment.
