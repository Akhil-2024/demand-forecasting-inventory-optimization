# Interview explanation (easy words)

**Problem.** A retailer must decide how many units to purchase before customers arrive. Too little stock causes missed sales; too much stock increases holding cost. The aim is to forecast demand and convert predictions into a practical replenishment decision.

**Architecture:** public invoice data → clean and aggregate by product/day → chronological split → SARIMA and XGBoost + seasonal naive → seven-day forecast evaluation → nine-day protection forecast → safety stock and order-up-to policy → simulated receipts, sales and shortages → validation-only policy optimization → test comparison → dashboard.

**Why SARIMA?** It models temporal dependence and weekly seasonality; it can capture recurring patterns in historical daily sales. AR terms use past observations, MA terms use past errors, seasonal terms repeat every seven days.

**Why XGBoost?** Gradient-boosted decision trees learn nonlinear relationships among historical sales, price and calendar effects. Use lagged features, not future sales/prices. A global model learns patterns across six products using one-hot SKU indicators.

**What is a rolling backtest?** Train only on earlier dates and predict the next week, then move the origin forward. Previous week observations are available for the next weekly forecast. A random split would leak future information.

**Why WAPE?** It measures absolute error relative to total observed demand and copes with days of zero sales. MAE has units; RMSE penalizes large errors.

**Inventory example.** Forecast the next 9 days because stock is reviewed every 7 days and supplier lead time is 2 days. If forecast sum is 100 units and safety buffer is 20, target = 120. If 70 units exist and 10 are in transit, order 40. This is illustrative, not a measured SKU.

**Optimization.** For each product, simulate combinations of forecast method and safety-buffer multiplier on validation. Minimize holding, shortage and ordering costs while requiring 95% aggregate unit fill rate. Use a binary mixed-integer optimization to pick one method and buffer per product.

**Results.** The six-SKU test showed SARIMA WAPE 73.49%, XGBoost 75.88%, seasonal naive 94.05%. The data is noisy and intermittent; absolute errors remain substantial. Pooled inventory optimization reduced lost units from 1,388 to 1,099, while modeled cost rose from £15,330.96 to £15,772.96. SKU-specific optimization lowered cost to £12,570.28 but fill rate declined from 93.80% to 93.44%, below the 95% target. There is a real service/cost trade-off, not a guaranteed improvement in both objectives.

**Two-minute explanation.** Basically, this project solves the retail demand forecasting and inventory planning problem. I used the public UCI Online Retail dataset and aggregated positive merchandise transactions into daily demand for six products selected using only training data. I applied SARIMA for weekly seasonality and XGBoost with lagged historical sales, past prices and calendar features. I used an expanding chronological backtest, compared against a repeat-last-week baseline and evaluated MAE, RMSE and WAPE. For the inventory part, I forecasted the review-plus-lead-time demand, added safety stock, and computed order quantities from inventory position. I ran a lost-sales simulation with transparent hypothetical costs and selected policies on validation, including a mixed-integer optimization that chooses a method and buffer independently for each SKU subject to an aggregate fill-rate target. The results showed improved forecast accuracy versus seasonal naive, but also demonstrated that lower inventory costs can conflict with better service. The dashboard allows scenario analysis and reproducing the results.

**Limitations.** Sales are a demand proxy; there are no observed inventory records. Costs/lead time are assumptions, selected products and dates are limited, and test outcomes are retrospective. For a real deployment, collect stockout/price plans, procurement costs and supplier lead times, and validate prospectively.
