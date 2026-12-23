# Demand Forecasting and Inventory Optimization

**Academic data science project | Python · SARIMA · XGBoost · SciPy optimization · Streamlit**

Forecast retail product demand and turn forecasts into replenishment decisions. This repository includes **actual measured forecast backtests**, a simulated inventory comparison, a mixed-integer policy optimizer, daily aggregated public data, a dashboard, and reproducible Python code.

## Problem

Retailers face two competing risks: stock shortages lose sales, while excess inventory increases holding cost. This study compares a statistical time-series model and a machine-learning model, then evaluates weekly replenishment policies with explicit service and cost assumptions.

## Architecture

```mermaid
flowchart TD
    A[UCI Online Retail transaction dataset] --> B[UK merchandise filtering and daily SKU aggregation]
    B --> C[Chronological train / validation / test]
    C --> D[Past sales lags, rolling means, historical price and calendar]
    C --> E[SARIMA with weekly seasonality]
    D --> F[XGBoost global regressor]
    C --> G[Seasonal naive benchmark]
    E --> H[Rolling weekly forecasts]
    F --> H
    G --> H
    H --> I[MAE, RMSE, WAPE and bias]
    H --> J[Review plus lead time forecast]
    J --> K[Safety stock and order-up-to policy]
    K --> L[Validation-only cost and fill-rate optimization]
    L --> M[Held-out simulated inventory replay]
    I --> N[Streamlit dashboard]
    M --> N
```

## Dataset and leakage prevention

[UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) (Chen, 2015; DOI 10.24432/C5BW33; CC BY 4.0) contains 541,909 invoice-line transactions. The original workbook is downloaded by the pipeline and excluded from version control. The included derived panel has **6 products, 9,714 selected invoice lines aggregated into 2,214 daily SKU observations**. It uses UK purchases of ordinary products and excludes cancellations, nonpositive quantities and prices. SKU selection is based exclusively on training-period frequency. See [data attribution](data/processed/ATTRIBUTION.md) and [data summary](data/processed/data_summary.json).

| Split | Dates | SKU-days |
|---|---|---:|
| Initial train | 2010-12-01 to 2011-09-11 | 1,710 |
| Validation | 2011-09-12 to 2011-10-23 | 252 |
| Test | 2011-10-24 to 2011-12-04 | 252 |

Refit at each Monday using only earlier observations. Forecast seven scoring days, plus two extra days for inventory lead-time protection. No actual future selling prices or sales are used as features. Prices carry forward from the last observed price, and multi-step demand lags use previous predictions.

## Forecasting results (actual CPU backtest)

| Model | Validation WAPE | Test WAPE | Test MAE (units) | Test RMSE (units) |
|---|---:|---:|---:|---:|
| Seasonal naive | 92.98% | 94.05% | 83.56 | 198.49 |
| SARIMA | **80.10%** | **73.49%** | **65.29** | 152.38 |
| XGBoost | 82.56% | 75.88% | 67.42 | **151.02** |

SARIMA is the lowest-WAPE validation method and reduces test WAPE by approximately 21.86% relative to seasonal naive. XGBoost reduces test WAPE by approximately 19.32% relative to baseline. All 72 SARIMA fits converged. The large remaining WAPE reflects sparse, volatile product-level demand; these are not claims of near-perfect prediction. WAPE is not accuracy.

- SARIMA(1,0,1)(1,0,0,7) models weekly seasonality separately per SKU.
- XGBoost uses lagged sales (1, 7, 14, 28 days), rolling demand means, lagged unit price, calendar features and one-hot SKU identity.
- Results: [forecast metrics](results/forecast_metrics.csv), [predictions](results/forecasts.csv), [SARIMA fit diagnostics](results/sarima_diagnostics.csv), [XGBoost feature importance](results/feature_importance.csv).

![Actual forecast benchmark and simulated inventory trade-off](docs/benchmark.png)

## Inventory optimization

The dataset does **not** contain stock availability or actual cost data. Replay observed sales as a demand proxy with explicit hypothetical costs: holding £0.04/unit/day, lost sale £3/unit, £8/nonzero order, 7-day review and 2-day supplier lead time. Each review targets the forecast of protection-period demand (7 + 2 days) plus a safety buffer:

`S = ceil(sum of R+L day forecasts + z × sigma)`

`Q = max(0, S - inventory position)`

The simulation tracks arrivals, on-hand stock, sales fulfilled, lost units and costs. We compare a fixed seasonal-naive baseline, a pooled grid search, and a SKU-specific **mixed-integer linear optimization**. The latter chooses one forecast method and safety multiplier for each SKU to minimize validation cost subject to an aggregate ≥95% unit-fill target. Policies are selected on validation and then replayed on test.

### Simulated inventory test results (not actual business savings)

| Policy | Test fill rate | Test lost units | Total assumed cost | Stockout SKU-days |
|---|---:|---:|---:|---:|
| Fixed baseline | 93.80% | 1,388 | £15,330.96 | 7 |
| Pooled optimized | **95.09%** | **1,099** | £15,772.96 | **4** |
| SKU-specific optimized | 93.44% | 1,469 | **£12,570.28** | 18 |

- Pooled policy reduced missed units by 20.82% but cost 2.88% more in the test simulation.
- SKU-specific policy reduced simulated cost by 18.01% but missed the target and increased lost units; this is a real service/cost trade-off. The solution was optimal on the discrete validation candidate grid, not guaranteed optimal on future demand.
- Validation-selected SKU policy uses three SARIMA and three XGBoost choices. The validation aggregate fill rate was 99.72% for that policy, showing the risk of over-specialization to a small calibration period.
- The pooled optimum selected seasonal naive with z=2, highlighting why a point-forecast metric alone does not select the best inventory policy.

See [inventory comparisons](results/inventory_metrics.csv), [validation candidate grid](results/validation_policy_grid.csv), [SKU choices](results/sku_selected_policies.csv), [solver candidate outcomes](results/sku_policy_candidates.csv) and [daily inventory trace](results/inventory_trace.csv). The 95% validation target is not a guaranteed future service level.

## Run the dashboard

Python 3.12 recommended. The included processed data and measured results make the Streamlit dashboard runnable without downloading the original workbook.

```bash
git clone https://github.com/Akhil-2024/demand-forecasting-inventory-optimization.git
cd demand-forecasting-inventory-optimization
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The dashboard includes product and split filters, forecast curves with observed sales, error metrics, inventory cost/stock comparisons, editable cost/lead-time/service inputs and validation-based re-optimization, selected SKU policies and CSV downloads.

### Reproduce the complete pipeline

```bash
python -m demandlab.data
python -m demandlab.run_forecasts
python -m demandlab.run_inventory
python -m demandlab.plan
python -m unittest discover -s tests -v
```

Change inventory assumptions independently without retraining:

```bash
python -m demandlab.run_inventory --holding 0.04 --shortage 3 --order 8 --lead-time 2 --service 0.95
```

The plan CLI refits on all processed history through 4 Dec 2011, produces [the next historical review plan](results/next_review_plan.csv), and can calculate a replenishment quantity from explicitly given stock values:

```bash
python -m demandlab.plan --sku 20725 --on-hand 80 --on-order 20
```

This is a historical as-of demonstration, not a prediction for today's date. The CLI reads the saved inventory scenario configuration; inputs should correspond to that historical scenario. Reproduce with the pinned Linux experiment versions in `requirements-lock.txt` if desired. See the [methodology](docs/methodology.md) and [easy interview guide](docs/interview.md).

## Code structure

| Path | Description |
|---|---|
| `demandlab/data.py` | Download, checksum, cleaning, SKU selection, daily panel |
| `demandlab/forecast.py` | Expanding-window baseline/SARIMA/XGB forecasting and metrics |
| `demandlab/run_forecasts.py` | Forecast experiment runner |
| `demandlab/inventory.py` | Simulation, policy grid and binary MILP |
| `demandlab/run_inventory.py` | Inventory experiment runner |
| `demandlab/plan.py` | As-of-date forecast and order-up-to plan |
| `app.py` | Interactive Streamlit dashboard |
| `results/` | Actual benchmark CSVs and simulation traces |
| `tests/test_project.py` | Data leakage, feature, forecast, stock conservation and MILP tests |
| `docs/` | Research explanation and interview preparation |

## Limitations

The study uses actual purchased quantities, not unconstrained latent demand. No observed stock, supplier or cost data exist in the source. Costs are scenario assumptions, not financial records. This is a six-SKU retrospective single-period case study. The SKU-level policy extension was developed after the initial pooled pilot; reserve a new prospective test before making production claims. Seasonal naive, SARIMA and XGBoost have fixed model settings; richer pricing schedules, calibration, cross-validation across more periods, intermittent-demand methods and supplier uncertainty are appropriate future extensions. Eight local unit tests passed and the Streamlit app was smoke-tested (including product filters and custom optimization). See results/test_log.txt and results/dashboard_test.txt. Run python scripts/smoke_dashboard.py to repeat the dashboard check; optional python scripts/make_figures.py regenerates the benchmark chart (install matplotlib first).

Data license: CC BY 4.0 (see attribution); the original raw workbook is not distributed.
